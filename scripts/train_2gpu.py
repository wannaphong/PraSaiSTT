#!/usr/bin/env python3
"""Multi-GPU (jax.pmap) Whistle LoRA finetuning script.

Uses all available GPUs with data parallelism (pmean gradient sync) and saves
adapter.safetensors in the exact format expected by `cactus whistle build`.
"""

import argparse
import functools
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import optax

from cactus.model.checkpoints import is_safetensors, write_adapter
from cactus.model.finetune import _training_rng, init_lora, lora_target_paths
from cactus.model.quantize import WEIGHT_BITS, configure_deploy, cq_ste_params
from cactus.model.whistle import Whistle
from cactus.model.whistle_finetune import (
    DEFAULT_BASE,
    SECONDS,
    WhistleTokenizer,
    _arrays,
    initial_rows,
    load_base,
    read_clips,
    read_tokens,
    token_pieces,
    tuned_params,
)


def _save_adapter(out, train_host, scale, base_path, rank, seed, pieces, languages):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    write_adapter(out, {
        "lora": {"/".join(p): {"A": np.asarray(v["A"]), "B": np.asarray(v["B"])} for p, v in train_host["lora"].items()},
        "rows": np.asarray(train_host["rows"]),
        "scale": float(scale),
        "base": base_path,
        "rank": rank,
        "seed": seed,
        "pieces": list(pieces),
        "languages": list(languages),
    })


def _shard_batch(arrays, n_devices):
    wav, lengths, tokens = arrays
    b = wav.shape[0]
    per_dev = b // n_devices
    usable = per_dev * n_devices
    return (
        wav[:usable].reshape(n_devices, per_dev, *wav.shape[1:]),
        lengths[:usable].reshape(n_devices, per_dev),
        tokens[:usable].reshape(n_devices, per_dev, *tokens.shape[1:]),
    )


def main():
    parser = argparse.ArgumentParser(description="Multi-GPU (jax.pmap) Whistle LoRA finetuning.")
    parser.add_argument("train", help="Path to train.jsonl")
    parser.add_argument("validation", help="Path to validation.jsonl")
    parser.add_argument("test", help="Path to test.jsonl")
    parser.add_argument("--language", default="th")
    parser.add_argument("--tokens", required=True, help="Path to tokens.txt")
    parser.add_argument("--checkpoint", default=None, help="Base whistle.safetensors path")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16, help="Per-GPU batch size")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=25000, help="Save intermediate adapter every N steps")
    parser.add_argument("--out", required=True, help="Output adapter.safetensors path")
    args = parser.parse_args()

    if not is_safetensors(args.out):
        raise SystemExit(f"--out must be a .safetensors file, got {args.out}")

    devices = jax.devices("gpu") if jax.default_backend().lower() == "gpu" else jax.devices()
    n_dev = len(devices)
    global_batch = args.batch_size * n_dev
    print(f"  {'backend':<9} {jax.default_backend().lower()}  float32  devices={n_dev}  "
          f"batch={args.batch_size}/gpu (global {global_batch})", flush=True)

    base_path = args.checkpoint or DEFAULT_BASE
    params_host, cfg = load_base(base_path)
    params_host = jax.tree.map(lambda a: np.asarray(a).astype(np.float32), params_host)

    splits, skipped = [], 0
    for path in (args.train, args.validation, args.test):
        clips, dropped = read_clips(path, args.language)
        if not clips:
            raise SystemExit("no usable clips in " + path)
        splits.append(clips)
        skipped += dropped

    codes = {lang for *_, lang in splits[0]}
    languages = tuple(cfg.languages) + tuple(sorted(codes - set(cfg.languages)))
    tokens = read_tokens(args.tokens)
    pieces = token_pieces(WhistleTokenizer().sp, tokens)
    tokenizer = WhistleTokenizer(pieces, languages)
    tuned = replace(cfg, text=tokenizer.text, languages=languages)

    note = f"  {skipped} skipped (empty, or over {SECONDS} s)" if skipped else ""
    print(f"  {'data':<9} {len(splits[0])} train, {len(splits[1])} validation, {len(splits[2])} test clips"
          f"  (lazy-loaded on the fly){note}", flush=True)
    added = [lang for lang in languages if lang not in cfg.languages]
    print(f"  {'vocab':<9} {len(tokens)} tokens  {len(pieces)} new pieces"
          + (f"  new languages {', '.join(added)}" if added else ""), flush=True)

    def encode(clips):
        return [(samples, [cfg.bos, tuned.tag(lang), *tokenizer.encode(text), cfg.eos], text)
                for samples, text, lang in clips]

    encoded = [encode(clips) for clips in splits]
    long = sum(len(ids) > cfg.max_tokens + 1 for clips in encoded for _, ids, _ in clips)
    items, validation, test = ([item for item in clips if len(item[1]) <= cfg.max_tokens + 1] for clips in encoded)
    if long:
        print(f"  {'skipped':<9} {long} clips with transcripts over {cfg.max_tokens} tokens", flush=True)

    configure_deploy(act_bits=8, kv_bits=8)
    model = Whistle(tuned)
    print(f"  {'numerics':<9} CQ W{WEIGHT_BITS} STE + A8 (matches export)", flush=True)

    paths = lora_target_paths(params_host)
    scale = args.lora_alpha / args.lora_rank
    rng = _training_rng(args.seed)
    lora_init = init_lora(params_host, paths, args.lora_rank, jax.random.PRNGKey(args.seed))
    train_init = {
        "lora": lora_init,
        "rows": np.asarray(initial_rows(params_host["embedding"]["embedding"], cfg, tokenizer)),
    }
    print(f"  {'lora':<9} rank {args.lora_rank}  alpha {args.lora_alpha:g}  {len(paths)} weight groups"
          f"  +{len(train_init['rows'])} vocabulary rows", flush=True)

    count = len(items)
    steps_per_epoch = count // global_batch
    total_steps = args.epochs * steps_per_epoch
    warmup = min(max(1, total_steps // 20), max(1, total_steps - 1))

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0, peak_value=args.lr,
        warmup_steps=warmup, decay_steps=total_steps,
    )
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule))
    opt_state_init = optimizer.init(train_init)
    print(f"  {'schedule':<9} {total_steps} steps ({steps_per_epoch}/epoch)  warmup {warmup}  "
          f"cosine decay  clip 1.0  (compiling on {n_dev} GPUs...)", flush=True)

    def loss_fn(train, params, wav, lengths, tok_ids):
        merged = cq_ste_params(tuned_params(params, cfg, tokenizer, train["lora"], scale, train["rows"]), WEIGHT_BITS)
        logits = model.apply({"params": merged}, wav, lengths, tok_ids[:, :-1], quant=True)
        targets = tok_ids[:, 1:]
        mask = targets != cfg.pad
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, targets)
        return (ce * mask).sum() / jnp.maximum(mask.sum(), 1.0)

    @functools.partial(jax.pmap, axis_name="batch")
    def train_step(train, opt_state, params, wav, lengths, tok_ids):
        loss, grads = jax.value_and_grad(loss_fn)(train, params, wav, lengths, tok_ids)
        grads = jax.lax.pmean(grads, axis_name="batch")
        loss = jax.lax.pmean(loss, axis_name="batch")
        updates, opt_state = optimizer.update(grads, opt_state, train)
        return optax.apply_updates(train, updates), opt_state, loss

    @functools.partial(jax.pmap, axis_name="batch")
    def eval_step(train, params, wav, lengths, tok_ids):
        loss = loss_fn(train, params, wav, lengths, tok_ids)
        return jax.lax.pmean(loss, axis_name="batch")

    params_rep = jax.device_put_replicated(params_host, devices)
    train_rep = jax.device_put_replicated(train_init, devices)
    opt_state_rep = jax.device_put_replicated(opt_state_init, devices)

    prefetch_pool = ThreadPoolExecutor(max_workers=2)
    every = max(1, total_steps // 100)
    step_i = 0
    t_train = time.time()

    for epoch in range(args.epochs):
        order = rng.permutation(count)
        usable_count = steps_per_epoch * global_batch
        last = 0.0
        fut = prefetch_pool.submit(_arrays, items, order[0:global_batch], cfg)
        for start in range(0, usable_count, global_batch):
            batch_arrays = _shard_batch(fut.result(), n_dev)
            next_start = start + global_batch
            if next_start < usable_count:
                fut = prefetch_pool.submit(_arrays, items, order[next_start:next_start + global_batch], cfg)
            train_rep, opt_state_rep, loss_rep = train_step(train_rep, opt_state_rep, params_rep, *batch_arrays)
            last = float(loss_rep[0])
            step_i += 1
            if step_i % every == 0:
                el = time.time() - t_train
                sps = step_i / max(el, 1e-6)
                eta_h = (total_steps - step_i) / max(sps, 1e-6) / 3600.0
                print(f"  {'step':<9} {step_i}/{total_steps}  loss {last:.4f}  "
                      f"({sps:.2f} steps/s, ETA {eta_h:.1f}h)", flush=True)
            if args.save_every > 0 and step_i % args.save_every == 0:
                train_host = jax.tree.map(lambda x: np.asarray(x[0]), train_rep)
                _save_adapter(args.out, train_host, scale, base_path, args.lora_rank, args.seed, pieces, languages)
                print(f"  {'saved':<9} intermediate checkpoint at step {step_i} -> {args.out}", flush=True)

        val_usable = (len(validation) // global_batch) * global_batch
        val_losses = []
        for i in range(0, val_usable, global_batch):
            v_batch = _shard_batch(_arrays(validation, range(i, i + global_batch), cfg), n_dev)
            val_losses.append(float(eval_step(train_rep, params_rep, *v_batch)[0]))
        val = float(np.mean(val_losses)) if val_losses else 0.0
        print(f"  {'epoch':<9} {epoch + 1}/{args.epochs}  loss {last:.4f}  val {val:.4f}", flush=True)

        train_host = jax.tree.map(lambda x: np.asarray(x[0]), train_rep)
        _save_adapter(args.out, train_host, scale, base_path, args.lora_rank, args.seed, pieces, languages)

    print(f"  {'adapter':<9} {args.out}", flush=True)
    print(f"  {'next':<9} cactus whistle build --lora {args.out}", flush=True)


if __name__ == "__main__":
    main()
