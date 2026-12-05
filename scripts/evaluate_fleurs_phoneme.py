#!/usr/bin/env python3
"""Evaluate PraSaiSTT (ปราศรัย Speech-To-Text) .cact model(s) on Google FLEURS (th_th) test set.

Converts FLEURS reference transcripts to space-separated Thai Phonemes using the same
custom_dict.tsv + data.csv + pythainlp w2p pipeline used during training.
"""

import argparse
import json
import os
import re
import tarfile
import time
from typing import Dict, List, Tuple

import cactus
from huggingface_hub import hf_hub_download
from pythainlp.tokenize import word_tokenize
from pythainlp.transliterate import pronunciate
from pythainlp.util import digit_to_text, normalize, num_to_thaiword, thai_digit_to_arabic_digit

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

THAI_CONSONANTS = set("กขฃคฅฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ")
VALID_PHONEME_RE = re.compile(r"^[\u0E00-\u0E7F\-]+$")
REGEX_CLEAN = re.compile(r"[^\w\u0E00-\u0E7Fa-zA-Z]")
CLEAN_WS = re.compile(r"\s+")
THAI_ONLY_RE = re.compile(r"^[ \u0E00-\u0E7F]+$")
HAS_DIGIT_RE = re.compile(r"[0-9\u0E50-\u0E59]")


def convert_numbers_to_thai(text: str) -> str:
    text = thai_digit_to_arabic_digit(text)
    text = re.sub(r"(?<=\d),(?=\d)", "", text)

    def replace_decimal(m):
        int_part, dec_part = m.group(1), m.group(2)
        try:
            int_word = num_to_thaiword(int(int_part)) if int_part else ""
        except Exception:
            int_word = digit_to_text(int_part)
        dec_word = digit_to_text(dec_part)
        return f" {int_word}จุด{dec_word} "

    text = re.sub(r"(\d+)\.(\d+)", replace_decimal, text)

    def replace_int(m):
        s = m.group(0)
        if (len(s) > 1 and s.startswith("0")) or len(s) > 12:
            return f" {digit_to_text(s)} "
        try:
            return f" {num_to_thaiword(int(s))} "
        except Exception:
            return f" {digit_to_text(s)} "

    return re.sub(r"\d+", replace_int, text)


def clean_text(s: str) -> str:
    s = s.replace("ํา", "ำ")
    s = convert_numbers_to_thai(s)
    s = normalize(s.strip())
    s = re.sub(
        r"\s\s+",
        " ",
        REGEX_CLEAN.sub(" ", s).replace("  ", " ").replace("“", "").replace(" ”", "").replace("”", ""),
    ).strip()
    return CLEAN_WS.sub(" ", " ".join(word_tokenize(s, engine="newmm"))).strip()


def load_phoneme_converter(dict_path: str, custom_dict_path: str):
    custom: Dict[str, str] = {"ก็": "ก้อ"}
    if custom_dict_path and os.path.isfile(custom_dict_path):
        with open(custom_dict_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                    custom[parts[0].strip()] = parts[1].strip()

    w2p_dict: Dict[str, str] = {}
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            w, p = parts[0].strip(), parts[1].strip()
            p = re.sub(r"-+", "-", p.replace("–", "-").replace("—", "-")).strip("-")
            if w and p and VALID_PHONEME_RE.match(p) and w not in w2p_dict:
                w2p_dict[w] = p

    cache: Dict[str, str] = {}

    def to_phoneme(tokenized_text: str) -> str:
        out: List[str] = []
        for w in tokenized_text.split():
            if w in custom:
                p = custom[w]
            elif w in w2p_dict:
                p = w2p_dict[w]
            elif len(w) == 1 and w in THAI_CONSONANTS:
                p = f"{w}อ"
            elif w in cache:
                p = cache[w]
            else:
                p = pronunciate(w, engine="w2p")
                p = re.sub(r"-+", "-", p.replace("–", "-").replace("—", "-")).strip("-")
                if not p or "<unk>" in p:
                    p = w
                cache[w] = p
            out.append(p.replace("-", " "))
        return CLEAN_WS.sub(" ", " ".join(out)).strip()

    return to_phoneme


def edit_distance(ref: List[str], hyp: List[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def compute_cer(ref: str, hyp: str) -> Tuple[int, int]:
    r, h = list(ref.replace(" ", "")), list(hyp.replace(" ", ""))
    return edit_distance(r, h), len(r)


def compute_ser(ref: str, hyp: str) -> Tuple[int, int]:
    r, h = ref.split(), hyp.split()
    return edit_distance(r, h), len(r)


def evaluate_model(weights: str, records: List[Tuple[str, str, str, bool]]) -> Dict:
    t0 = time.time()
    stats = {
        "all": [0, 0, 0, 0, 0],        # edits_c, units_c, edits_s, units_s, count
        "pure_thai": [0, 0, 0, 0, 0],
    }
    samples = []
    for idx, (wav_path, raw_ref, phon_ref, is_pure_thai) in enumerate(records, 1):
        res = cactus.transcribe(wav_path, weights=weights, language="th")
        hyp = res["text"].strip()
        ec, nc = compute_cer(phon_ref, hyp)
        es, ns = compute_ser(phon_ref, hyp)

        buckets = ("all", "pure_thai") if is_pure_thai else ("all",)
        for b in buckets:
            s = stats[b]
            s[0] += ec
            s[1] += nc
            s[2] += es
            s[3] += ns
            s[4] += 1

        if idx <= 5:
            samples.append({"raw_ref": raw_ref, "phon_ref": phon_ref, "hyp": hyp})

        if idx % 250 == 0 or idx == len(records):
            el = time.time() - t0
            cer_all = 100.0 * stats["all"][0] / max(1, stats["all"][1])
            cer_th = 100.0 * stats["pure_thai"][0] / max(1, stats["pure_thai"][1])
            print(
                f"  [{os.path.basename(weights)}] {idx:>4}/{len(records)} ({el:5.1f}s, {idx/el:.1f} clips/s) | "
                f"ALL CER: {cer_all:.2f}% | Pure-Thai CER: {cer_th:.2f}%",
                flush=True,
            )

    out = {"weights": weights, "elapsed_seconds": round(time.time() - t0, 2), "metrics": {}, "samples": samples}
    for k in ("all", "pure_thai"):
        ec, nc, es, ns, cnt = stats[k]
        out["metrics"][k] = {
            "clips": cnt,
            "cer_pct": round(100.0 * ec / max(1, nc), 2),
            "ser_pct": round(100.0 * es / max(1, ns), 2),
            "char_edits": ec,
            "char_total": nc,
            "syl_edits": es,
            "syl_total": ns,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PraSaiSTT (ปราศรัย Speech-To-Text) model(s) on FLEURS (th_th) test set.")
    parser.add_argument(
        "--weights",
        nargs="+",
        default=[
            os.path.join(PROJECT_DIR, "output", "PraSaiSTT.cact"),
        ],
    )
    parser.add_argument("--extract-dir", default=os.path.join(PROJECT_DIR, "data", "fleurs_th"))
    parser.add_argument("--dict-path", default=os.path.join(PROJECT_DIR, "resources", "data.csv"))
    parser.add_argument("--custom-dict", default=os.path.join(PROJECT_DIR, "resources", "custom_dict.tsv"))
    parser.add_argument("--out-json", default=os.path.join(PROJECT_DIR, "fleurs_eval_results.json"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    tsv_path = hf_hub_download(repo_id="google/fleurs", filename="data/th_th/test.tsv", repo_type="dataset")
    tar_path = hf_hub_download(repo_id="google/fleurs", filename="data/th_th/audio/test.tar.gz", repo_type="dataset")

    audio_dir = os.path.join(args.extract_dir, "test")
    if not os.path.isdir(audio_dir) or len(os.listdir(audio_dir)) < 1000:
        os.makedirs(args.extract_dir, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(args.extract_dir)

    to_phoneme = load_phoneme_converter(args.dict_path, args.custom_dict)

    records: List[Tuple[str, str, str, bool]] = []
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            wav_path = os.path.join(audio_dir, parts[1])
            if not os.path.isfile(wav_path):
                continue
            cleaned = clean_text(parts[3].strip())
            if not cleaned:
                continue
            is_pure_thai = bool(not HAS_DIGIT_RE.search(cleaned) and THAI_ONLY_RE.match(cleaned))
            phon_ref = to_phoneme(cleaned)
            records.append((wav_path, cleaned, phon_ref, is_pure_thai))

    if args.limit > 0:
        records = records[: args.limit]

    pure_cnt = sum(1 for r in records if r[3])
    print(f"Loaded {len(records)} FLEURS (th_th) test clips ({pure_cnt} pure-Thai).", flush=True)

    all_results = []
    for w in args.weights:
        if not os.path.isfile(w):
            print(f"Skipping missing model: {w}")
            continue
        res = evaluate_model(w, records)
        all_results.append(res)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print("\n=== Google FLEURS (th_th) Thai Phoneme Results ===")
    for res in all_results:
        name = os.path.basename(res["weights"])
        m_all = res["metrics"]["all"]
        m_th = res["metrics"]["pure_thai"]
        print(
            f"  {name:<32} | ALL ({m_all['clips']}): CER {m_all['cer_pct']:5.2f}%, SER {m_all['ser_pct']:5.2f}% "
            f"| Pure-Thai ({m_th['clips']}): CER {m_th['cer_pct']:5.2f}%, SER {m_th['ser_pct']:5.2f}%"
        )
    print(f"\nSaved to {args.out_json}")


if __name__ == "__main__":
    main()
