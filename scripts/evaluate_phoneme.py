#!/usr/bin/env python3
"""Evaluate PraSaiSTT (ปราศรัย Speech-To-Text) .cact model on test.jsonl (CER + Syllable/Phoneme Error Rate).

Runs single-process because cactus.transcribe() already parallelizes internally across CPU cores.
"""

import argparse
import json
import os
import tempfile
import time
import wave
from typing import Dict, List, Tuple

import cactus
import numpy as np
import soundfile
import soxr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)


def edit_distance(ref: List[str], hyp: List[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def compute_cer(ref: str, hyp: str) -> Tuple[int, int]:
    r = list(ref.replace(" ", ""))
    h = list(hyp.replace(" ", ""))
    return edit_distance(r, h), len(r)


def compute_ser(ref: str, hyp: str) -> Tuple[int, int]:
    r = ref.split()
    h = hyp.split()
    return edit_distance(r, h), len(r)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PraSaiSTT (ปราศรัย Speech-To-Text) .cact model.")
    parser.add_argument(
        "--weights",
        default=os.path.join(PROJECT_DIR, "output", "prasaistt.cact"),
    )
    parser.add_argument(
        "--test-jsonl",
        default=os.path.join(PROJECT_DIR, "dataset", "test.jsonl"),
    )
    parser.add_argument(
        "--out-json",
        default=os.path.join(PROJECT_DIR, "eval_results.json"),
    )
    parser.add_argument(
        "--limit-per-source",
        type=int,
        default=0,
        help="Evaluate up to N clips per source (commonvoice & gigaspeech2). 0 = all clips.",
    )
    args = parser.parse_args()

    t0 = time.time()
    base_dir = os.path.dirname(os.path.abspath(args.test_jsonl))
    cv_records: List[Dict[str, str]] = []
    gs2_records: List[Dict[str, str]] = []

    with open(args.test_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["audio"].startswith("gigaspeech2_audio/"):
                gs2_records.append(rec)
            else:
                cv_records.append(rec)

    if args.limit_per_source > 0:
        cv_records = cv_records[: args.limit_per_source]
        gs2_records = gs2_records[: args.limit_per_source]

    records = cv_records + gs2_records
    print(
        f"Evaluating {len(records):,} test clips "
        f"(CommonVoice={len(cv_records):,}, GigaSpeech2={len(gs2_records):,}) "
        f"on {args.weights}...",
        flush=True,
    )

    totals = {
        "overall": [0, 0, 0, 0, 0],  # edits_c, units_c, edits_s, units_s, count
        "commonvoice": [0, 0, 0, 0, 0],
        "gigaspeech2": [0, 0, 0, 0, 0],
    }
    samples = {"commonvoice": [], "gigaspeech2": []}

    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp_wav:
        for idx, rec in enumerate(records, 1):
            audio_rel = rec["audio"]
            audio_path = os.path.join(base_dir, audio_rel)
            if audio_path.endswith(".wav"):
                wav_path = audio_path
            else:
                data, sr = soundfile.read(audio_path, dtype="float32", always_2d=True)
                s = data.mean(1)
                if sr != 16000:
                    s = soxr.resample(s, sr, 16000, quality="HQ")
                pcm = np.clip(s * 32768.0, -32768, 32767).astype(np.int16)
                with wave.open(tmp_wav.name, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(pcm.tobytes())
                wav_path = tmp_wav.name

            res = cactus.transcribe(wav_path, weights=args.weights, language="th")
            hyp = res["text"].strip()
            ref = rec["text"].strip()

            ec, nc = compute_cer(ref, hyp)
            es, ns = compute_ser(ref, hyp)

            bucket = "gigaspeech2" if audio_rel.startswith("gigaspeech2_audio/") else "commonvoice"
            for key in ("overall", bucket):
                s_arr = totals[key]
                s_arr[0] += ec
                s_arr[1] += nc
                s_arr[2] += es
                s_arr[3] += ns
                s_arr[4] += 1

            if len(samples[bucket]) < 5:
                samples[bucket].append({"audio": audio_rel, "ref": ref, "hyp": hyp})

            if idx % 200 == 0 or idx == len(records):
                el = time.time() - t0
                oc = 100.0 * totals["overall"][0] / max(1, totals["overall"][1])
                os_ = 100.0 * totals["overall"][2] / max(1, totals["overall"][3])
                print(
                    f"  [{idx:>6,}/{len(records):,}] {el:5.1f}s ({idx/el:.1f} clips/s) | "
                    f"running CER: {oc:.2f}% | SER: {os_:.2f}%",
                    flush=True,
                )

    dt = time.time() - t0
    summary = {
        "weights": args.weights,
        "test_jsonl": args.test_jsonl,
        "elapsed_seconds": round(dt, 2),
        "metrics": {},
        "samples": samples,
    }

    print(f"\n=== PraSaiSTT Evaluation ({dt:.1f}s) ===")
    for k in ("overall", "commonvoice", "gigaspeech2"):
        ec, nc, es, ns, cnt = totals[k]
        if cnt == 0:
            continue
        cer = 100.0 * ec / max(1, nc)
        ser = 100.0 * es / max(1, ns)
        summary["metrics"][k] = {
            "clips": cnt,
            "cer_pct": round(cer, 2),
            "ser_pct": round(ser, 2),
            "char_edits": ec,
            "char_total": nc,
            "syl_edits": es,
            "syl_total": ns,
        }
        print(f"  {k:<12} ({cnt:>6,} clips) | CER: {cer:6.2f}% | Syllable/Phoneme ER: {ser:6.2f}%")

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSaved full results to {args.out_json}")

    for b in ("commonvoice", "gigaspeech2"):
        if samples[b]:
            print(f"\nSample predictions ({b}):")
            for s in samples[b][:3]:
                print(f"  REF: {s['ref']}")
                print(f"  HYP: {s['hyp']}\n")


if __name__ == "__main__":
    main()
