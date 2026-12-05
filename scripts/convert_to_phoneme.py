#!/usr/bin/env python3
"""Convert Whistle ASR JSONL datasets + optional full GigaSpeech2 Thai to Thai Phoneme (W2P).

Uses the Thai W2P pronunciation dictionary (data.csv from wannaphong/thai_w2p)
and/or PyThaiNLP's neural w2p engine (pythainlp.transliterate.pronunciate).

Modes:
  - hybrid (default): Look up each word in data.csv first; fall back to pythainlp w2p for OOV words.
  - dict:             Use data.csv dictionary only (optionally drop rows with OOV words via --drop-oov).
  - w2p:              Use pythainlp w2p neural model for all words.
"""

import argparse
import json
import os
import re
import time

# Prevent BLAS/OpenMP thread contention when using ProcessPoolExecutor with NumPy-based w2p
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Iterator, List, Optional, Tuple

# High-frequency Thai words missing from data.csv where neural w2p hallucinates
DEFAULT_OVERRIDES: Dict[str, str] = {
    "ก็": "ก้อ",
}

THAI_CONSONANTS = set("กขฃคฅฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ")
THAI_DIGIT_TRANS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")

# Valid characters in Thai W2P phoneme strings (Thai Unicode block including phinthu ฺ, plus hyphen)
VALID_PHONEME_RE = re.compile(r"^[\u0E00-\u0E7F\-]+$")
HAS_LATIN_RE = re.compile(r"[a-zA-Z]")
DIGITS_RE = re.compile(r"\d+")
NON_THAI_RE = re.compile(r"[^\u0E00-\u0E7F\s]")
MULTI_SPACE_RE = re.compile(r"\s+")

# Base Thai characters (including phinthu ฺ U+0E3A used in thai_w2p)
BASE_THAI_CHARS = [
    "ก", "ข", "ฃ", "ค", "ฅ", "ฆ", "ง", "จ", "ฉ", "ช", "ซ", "ฌ", "ญ", "ฎ", "ฏ", "ฐ", "ฑ", "ฒ", "ณ",
    "ด", "ต", "ถ", "ท", "ธ", "น", "บ", "ป", "ผ", "ฝ", "พ", "ฟ", "ภ", "ม", "ย", "ร", "ฤ", "ล", "ฦ",
    "ว", "ศ", "ษ", "ส", "ห", "ฬ", "อ", "ฮ", "ฯ", "ะ", "ั", "า", "ำ", "ิ", "ี", "ึ", "ื", "ุ", "ู",
    "ฺ", "เ", "แ", "โ", "ใ", "ไ", "ๅ", "ๆ", "็", "่", "้", "๊", "๋", "์", "ํ",
]

# Globals initialized in worker processes for Pass 3 (avoids re-pickling huge dict per chunk)
_WORKER_W2P_MAP: Dict[str, Optional[str]] = {}
_WORKER_SYLLABLE_SEP: str = "space"
_WORKER_STRIP_PHINTHU: bool = False
_WORKER_GS2_EXTRACTED_DIR: str = ""
_WORKER_CHECK_AUDIO: bool = True


def load_w2p_dict(dict_path: str) -> Dict[str, str]:
    """Load wannaphong/thai_w2p data.csv (tab-separated word -> hyphenated phoneme)."""
    mapping: Dict[str, str] = {}
    skipped = 0
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                skipped += 1
                continue
            word, pron = parts[0].strip(), parts[1].strip()
            if not word or not pron:
                skipped += 1
                continue
            pron = pron.replace("–", "-").replace("—", "-")
            pron = re.sub(r"-+", "-", pron).strip("-")
            if not pron or not VALID_PHONEME_RE.match(pron):
                skipped += 1
                continue
            if word not in mapping:
                mapping[word] = pron
    print(f"Loaded {len(mapping):,} entries from {dict_path} (skipped {skipped:,} malformed/non-Thai rows)")
    return mapping


def clean_gs2_text(text: str) -> str:
    """Normalize a GigaSpeech2 Thai transcript into clean pure-Thai text."""
    from pythainlp.util import num_to_thaiword

    if not text:
        return ""
    if HAS_LATIN_RE.search(text):
        return ""
    text = text.replace("ํา", "ำ").translate(THAI_DIGIT_TRANS)

    if DIGITS_RE.search(text):
        def _repl(m: re.Match) -> str:
            s = m.group(0)
            if len(s) > 15:
                return ""
            try:
                return num_to_thaiword(int(s))
            except Exception:
                return ""
        text = DIGITS_RE.sub(_repl, text)

    text = NON_THAI_RE.sub(" ", text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def gs2_rel_audio_path(utt_id: str, split_kind: str) -> Optional[str]:
    """Map GigaSpeech2 utterance ID to relative path under gigaspeech2_audio/."""
    parts = utt_id.split("-")
    if split_kind == "train":
        if len(parts) < 3:
            return None
        return f"train/{parts[0]}/{parts[1]}/{utt_id}.wav"
    elif split_kind in ("dev", "test"):
        if len(parts) < 2:
            return None
        return f"{split_kind}/{parts[0]}/{utt_id}.wav"
    return None


def iter_filtered_gs2_chunks(
    tsv_path: str,
    split_kind: str,
    existing_rels: Optional[set],
    chunk_size: int = 20000,
) -> Iterator[List[str]]:
    """Stream TSV lines that exist in existing_rels (if provided) in chunks."""
    buf: List[str] = []
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            if existing_rels is not None:
                tab = line.find("\t")
                if tab <= 0:
                    continue
                rel = gs2_rel_audio_path(line[:tab].strip(), split_kind)
                if not rel or rel not in existing_rels:
                    continue
            buf.append(line)
            if len(buf) >= chunk_size:
                yield buf
                buf = []
    if buf:
        yield buf


def scan_extracted_gs2(extracted_dir: str, split_kind: str) -> set:
    """Fast os.walk index of all extracted .wav relative paths (e.g. 'train/0/685/0-685-9.wav')."""
    base = os.path.join(extracted_dir, split_kind)
    found = set()
    if not os.path.isdir(base):
        return found
    prefix_len = len(extracted_dir.rstrip("/")) + 1
    for root, _, files in os.walk(base):
        rel_dir = root[prefix_len:]
        for fn in files:
            if fn.endswith(".wav"):
                found.add(f"{rel_dir}/{fn}")
    return found


def _gs2_vocab_worker(lines: List[str]) -> Counter:
    """Pass 1 worker: normalize + word_tokenize pre-filtered GigaSpeech2 TSV lines and count words."""
    from pythainlp.tokenize import word_tokenize

    counts: Counter = Counter()
    for line in lines:
        parts = line.rstrip("\n").split("\t", 1)
        if len(parts) != 2:
            continue
        cleaned = clean_gs2_text(parts[1])
        if not cleaned:
            continue
        for w in word_tokenize(cleaned, engine="newmm"):
            w = w.strip()
            if w:
                counts[w] += 1
    return counts


def _w2p_worker(words_chunk: List[str]) -> List[Tuple[str, str]]:
    """Worker process for batch pythainlp w2p inference."""
    from pythainlp.transliterate import pronunciate

    results: List[Tuple[str, str]] = []
    for word in words_chunk:
        if word in DEFAULT_OVERRIDES:
            pred = DEFAULT_OVERRIDES[word]
        elif len(word) == 1 and word in THAI_CONSONANTS:
            pred = f"{word}อ"
        else:
            pred = pronunciate(word, engine="w2p")
            pred = pred.replace("–", "-").replace("—", "-")
            pred = re.sub(r"-+", "-", pred).strip("-")
            if not pred or "<unk>" in pred:
                pred = word
        results.append((word, pred))
    return results


def predict_w2p_batch(words: List[str], num_workers: int = 16) -> Dict[str, str]:
    """Run pythainlp w2p over a list of unique words in parallel."""
    if not words:
        return {}
    t0 = time.time()
    num_workers = max(1, min(num_workers, len(words)))
    if num_workers == 1 or len(words) < 100:
        out = dict(_w2p_worker(words))
    else:
        chunk_size = (len(words) + num_workers - 1) // num_workers
        chunks = [words[i : i + chunk_size] for i in range(0, len(words), chunk_size)]
        out = {}
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            for chunk_res in ex.map(_w2p_worker, chunks):
                out.update(chunk_res)
    dt = time.time() - t0
    print(f"Predicted {len(out):,} unique words with pythainlp w2p in {dt:.2f}s ({num_workers} workers)")
    return out


def format_phoneme(pron: str, syllable_sep: str, strip_phinthu: bool) -> str:
    """Format a word's hyphenated pronunciation according to user options."""
    if strip_phinthu:
        pron = pron.replace("ฺ", "")
    if syllable_sep == "space":
        pron = pron.replace("-", " ")
    return pron


def _init_gs2_convert_worker(
    w2p_map: Dict[str, Optional[str]],
    syllable_sep: str,
    strip_phinthu: bool,
    gs2_extracted_dir: str,
    check_audio: bool,
) -> None:
    global _WORKER_W2P_MAP, _WORKER_SYLLABLE_SEP, _WORKER_STRIP_PHINTHU
    global _WORKER_GS2_EXTRACTED_DIR, _WORKER_CHECK_AUDIO
    _WORKER_W2P_MAP = w2p_map
    _WORKER_SYLLABLE_SEP = syllable_sep
    _WORKER_STRIP_PHINTHU = strip_phinthu
    _WORKER_GS2_EXTRACTED_DIR = gs2_extracted_dir
    _WORKER_CHECK_AUDIO = check_audio


def _gs2_convert_worker(task: Tuple[str, List[str]]) -> Tuple[List[str], Counter, int, int, List[Dict[str, str]]]:
    """Pass 3 worker: convert GigaSpeech2 TSV lines to JSONL strings + syllable counts."""
    from pythainlp.tokenize import word_tokenize

    split_kind, lines = task
    out_lines: List[str] = []
    syl_counts: Counter = Counter()
    dropped = 0
    missing_audio = 0
    samples: List[Dict[str, str]] = []

    w2p_map = _WORKER_W2P_MAP
    sep = _WORKER_SYLLABLE_SEP
    strip_p = _WORKER_STRIP_PHINTHU
    extracted_dir = _WORKER_GS2_EXTRACTED_DIR
    check_audio = _WORKER_CHECK_AUDIO

    for line in lines:
        parts = line.rstrip("\n").split("\t", 1)
        if len(parts) != 2:
            dropped += 1
            continue
        utt_id, raw_text = parts[0].strip(), parts[1].strip()
        rel = gs2_rel_audio_path(utt_id, split_kind)
        if not rel:
            dropped += 1
            continue

        cleaned = clean_gs2_text(raw_text)
        if not cleaned:
            dropped += 1
            continue

        words = [w.strip() for w in word_tokenize(cleaned, engine="newmm") if w.strip()]
        if not words:
            dropped += 1
            continue

        phoneme_words: List[str] = []
        has_missing = False
        for w in words:
            pron = w2p_map.get(w)
            if pron is None:
                has_missing = True
                break
            clean_pron = pron.replace("ฺ", "") if strip_p else pron
            for syl in clean_pron.split("-"):
                if syl:
                    syl_counts[syl] += 1
            phoneme_words.append(clean_pron.replace("-", " ") if sep == "space" else clean_pron)

        if has_missing or not phoneme_words:
            dropped += 1
            continue

        phoneme_text = MULTI_SPACE_RE.sub(" ", " ".join(phoneme_words)).strip()
        row = {
            "audio": f"gigaspeech2_audio/{rel}",
            "text": phoneme_text,
            "language": "th",
        }
        out_lines.append(json.dumps(row, ensure_ascii=False) + "\n")
        if len(samples) < 3:
            samples.append({"original": cleaned, "phoneme": phoneme_text})

    return out_lines, syl_counts, dropped, missing_audio, samples


def build_tokens_file(
    syllable_counts: Counter,
    output_tokens_path: str,
    syllable_sep: str,
    strip_phinthu: bool,
    max_vocab: int,
) -> int:
    """Build Whistle tokens.txt from base Thai chars + top Thai phoneme syllables."""
    base_chars = [c for c in BASE_THAI_CHARS if not (strip_phinthu and c == "ฺ")]
    if syllable_sep == "hyphen":
        base_chars = base_chars + ["-"]

    top_syllables: List[str] = []
    valid_chars = set(base_chars)
    for syl, _ in syllable_counts.most_common():
        if len(top_syllables) + len(base_chars) >= max_vocab:
            break
        if syl and all(c in valid_chars for c in syl):
            top_syllables.append(syl)

    tokens = list(dict.fromkeys(base_chars + top_syllables))
    with open(output_tokens_path, "w", encoding="utf-8") as f:
        for tok in tokens:
            f.write(tok + "\n")

    try:
        from cactus.model.whistle_finetune import WhistleTokenizer, token_pieces

        base_sp = WhistleTokenizer().sp
        pieces = token_pieces(base_sp, tokens)
        print(
            f"Saved {len(tokens):,} tokens to {output_tokens_path} "
            f"(Whistle SentencePiece expansion: {len(pieces):,} new pieces)"
        )
    except Exception as e:
        print(f"Saved {len(tokens):,} tokens to {output_tokens_path} (skipped WhistleTokenizer check: {e})")

    return len(tokens)


def symlink_audio_dirs(
    source_dir: str,
    output_dir: str,
    gs2_extracted_dir: Optional[str] = None,
) -> List[str]:
    """Create symlinks in output_dir for all audio directories in source_dir (+ gigaspeech2_audio)."""
    linked: List[str] = []
    skip_names = {"checkpoints", ".ipynb_checkpoints", "__pycache__"}
    if source_dir and os.path.isdir(source_dir):
        for entry in sorted(os.listdir(source_dir)):
            if entry in skip_names:
                continue
            src_path = os.path.join(source_dir, entry)
            if os.path.isdir(src_path) or os.path.islink(src_path):
                real_target = os.path.realpath(src_path)
                if not os.path.isdir(real_target):
                    continue
                dst_path = os.path.join(output_dir, entry)
                if os.path.lexists(dst_path):
                    if os.path.islink(dst_path):
                        os.unlink(dst_path)
                    else:
                        continue
                os.symlink(real_target, dst_path)
                linked.append(entry)

    if gs2_extracted_dir and os.path.isdir(gs2_extracted_dir):
        dst_path = os.path.join(output_dir, "gigaspeech2_audio")
        if os.path.lexists(dst_path) and os.path.islink(dst_path):
            os.unlink(dst_path)
        if not os.path.lexists(dst_path):
            os.symlink(os.path.realpath(gs2_extracted_dir), dst_path)
            linked.append("gigaspeech2_audio")

    return linked


def main() -> None:
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(
        description="Convert Whistle ASR JSONL datasets (+ full GigaSpeech2 Thai) to Thai Phoneme (W2P)."
    )
    parser.add_argument(
        "--source-dir",
        default=os.path.join(project_dir, "data", "dataset_whistle_combined"),
        help="Source Whistle dataset directory containing train/validation/test.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(project_dir, "dataset"),
        help="Output directory for phoneme JSONL files, tokens.txt, and audio symlinks",
    )
    parser.add_argument(
        "--dict-path",
        default=os.path.join(project_dir, "resources", "data.csv"),
        help="Path to wannaphong/thai_w2p data.csv dictionary",
    )
    parser.add_argument(
        "--custom-dict",
        default=os.path.join(project_dir, "resources", "custom_dict.tsv"),
        help="Optional tab-separated custom overrides file (highest priority over data.csv and w2p)",
    )
    parser.add_argument(
        "--gigaspeech2-dir",
        default=os.path.join(project_dir, "data", "gigaspeech2_th"),
        help="Root directory of GigaSpeech2 Thai (contains data/th/*.tsv and extracted/)",
    )
    parser.add_argument(
        "--include-gigaspeech2",
        action="store_true",
        default=True,
        help="Include full GigaSpeech2 Thai (train_refined.tsv, dev.tsv, test.tsv) (default: True)",
    )
    parser.add_argument(
        "--no-gigaspeech2",
        action="store_false",
        dest="include_gigaspeech2",
        help="Exclude GigaSpeech2 Thai",
    )
    parser.add_argument(
        "--no-check-audio",
        action="store_true",
        help="Skip os.path.isfile check for GigaSpeech2 extracted WAV files",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "dict", "w2p"],
        default="hybrid",
        help="Conversion mode: 'hybrid' (dict + pythainlp w2p fallback), 'dict' only, or 'w2p' only",
    )
    parser.add_argument(
        "--syllable-sep",
        choices=["space", "hyphen"],
        default="space",
        help="Syllable separator: 'space' (สา มาด พาบ พะ ยน) or 'hyphen' (สา-มาด พาบ-พะ-ยน)",
    )
    parser.add_argument(
        "--strip-phinthu",
        action="store_true",
        help="Remove phinthu (ฺ U+0E3A) from phoneme outputs (default: keep as in thai_w2p)",
    )
    parser.add_argument(
        "--drop-oov",
        action="store_true",
        help="Only for --mode dict: drop utterances containing OOV words instead of keeping raw word",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train.jsonl", "validation.jsonl", "test.jsonl"],
        help="JSONL split files to convert",
    )
    parser.add_argument(
        "--max-vocab",
        type=int,
        default=2500,
        help="Maximum number of tokens in tokens.txt (base Thai chars + top syllables)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(24, os.cpu_count() or 4),
        help="Number of worker processes for tokenization & pythainlp w2p inference",
    )
    parser.add_argument(
        "--no-symlinks",
        action="store_true",
        help="Do not create symlinks to audio directories in --output-dir",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    t_start = time.time()

    # 1. Load custom overrides + main dictionary if needed
    custom_overrides: Dict[str, str] = dict(DEFAULT_OVERRIDES)
    if args.custom_dict and os.path.isfile(args.custom_dict):
        with open(args.custom_dict, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                    custom_overrides[parts[0].strip()] = parts[1].strip()
        print(f"Loaded {len(custom_overrides):,} custom overrides from {args.custom_dict}")

    w2p_dict: Dict[str, str] = {}
    if args.mode in ("hybrid", "dict"):
        if not os.path.isfile(args.dict_path):
            raise FileNotFoundError(
                f"Dictionary not found at {args.dict_path}. "
                "Download it from https://raw.githubusercontent.com/wannaphong/thai_w2p/master/data.csv"
            )
        w2p_dict = load_w2p_dict(args.dict_path)

    # 2. Pass 1: Collect unique words across existing JSONLs + GigaSpeech2 TSVs
    existing_splits = [
        s for s in args.splits if args.source_dir and os.path.isfile(os.path.join(args.source_dir, s))
    ]
    word_counts: Counter = Counter()

    for split in existing_splits:
        src_file = os.path.join(args.source_dir, split)
        with open(src_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                text = (row.get("text") or "").strip()
                if text:
                    for w in text.split():
                        word_counts[w] += 1

    print(
        f"Base dataset ({args.source_dir}): {len(word_counts):,} unique words "
        f"({sum(word_counts.values()):,} tokens) across {existing_splits}"
    )

    gs2_th_dir = os.path.join(args.gigaspeech2_dir, "data", "th")
    gs2_extracted_dir = os.path.join(args.gigaspeech2_dir, "extracted")
    gs2_split_map = {
        "train.jsonl": ("train", os.path.join(gs2_th_dir, "train_refined.tsv")),
        "validation.jsonl": ("dev", os.path.join(gs2_th_dir, "dev.tsv")),
        "test.jsonl": ("test", os.path.join(gs2_th_dir, "test.tsv")),
    }

    check_audio = not args.no_check_audio
    gs2_existing: Dict[str, Optional[set]] = {}

    if args.include_gigaspeech2:
        t_gs2 = time.time()
        for split_name in args.splits:
            if split_name not in gs2_split_map:
                continue
            split_kind, _ = gs2_split_map[split_name]
            if check_audio:
                rels = scan_extracted_gs2(gs2_extracted_dir, split_kind)
                gs2_existing[split_kind] = rels
                print(f"Indexed {len(rels):,} extracted GigaSpeech2 {split_kind} WAVs in {time.time() - t_gs2:.2f}s")
            else:
                gs2_existing[split_kind] = None

        print(f"Scanning GigaSpeech2 Thai TSVs in {gs2_th_dir} with {args.workers} workers...")
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for split_name in args.splits:
                if split_name not in gs2_split_map:
                    continue
                split_kind, tsv_path = gs2_split_map[split_name]
                if not os.path.isfile(tsv_path):
                    print(f"  Warning: {tsv_path} not found, skipping.")
                    continue
                chunks = iter_filtered_gs2_chunks(tsv_path, split_kind, gs2_existing.get(split_kind), chunk_size=20000)
                for chunk_counter in ex.map(_gs2_vocab_worker, chunks):
                    word_counts.update(chunk_counter)
        print(
            f"After GigaSpeech2 scan ({time.time() - t_gs2:.1f}s): "
            f"{len(word_counts):,} unique words ({sum(word_counts.values()):,} total word tokens)"
        )

    # 3. Build complete word -> phoneme lookup table
    word_to_phoneme: Dict[str, Optional[str]] = {}
    oov_for_w2p: List[str] = []

    if args.mode == "w2p":
        for w in word_counts:
            if w in custom_overrides:
                word_to_phoneme[w] = custom_overrides[w]
            else:
                oov_for_w2p.append(w)
    else:
        for w in word_counts:
            if w in custom_overrides:
                word_to_phoneme[w] = custom_overrides[w]
            elif w in w2p_dict:
                word_to_phoneme[w] = w2p_dict[w]
            elif args.mode == "hybrid":
                oov_for_w2p.append(w)
            else:
                word_to_phoneme[w] = None if args.drop_oov else w

    w2p_preds: Dict[str, str] = {}
    if oov_for_w2p:
        w2p_preds = predict_w2p_batch(oov_for_w2p, num_workers=args.workers)
        word_to_phoneme.update(w2p_preds)

    if w2p_preds:
        oov_cache_path = os.path.join(args.output_dir, "oov_w2p_cache.json")
        with open(oov_cache_path, "w", encoding="utf-8") as f:
            json.dump(
                {w: w2p_preds[w] for w in sorted(w2p_preds, key=lambda x: -word_counts[x])[:50000]},
                f,
                ensure_ascii=False,
                indent=2,
            )

    # 4. Pass 3: Convert JSONL files + GigaSpeech2 TSVs and collect syllable frequencies
    syllable_counts: Counter = Counter()
    split_stats: Dict[str, Dict[str, int]] = {}
    sample_examples: List[Dict[str, str]] = []
    gs2_sample_examples: List[Dict[str, str]] = []

    check_audio = not args.no_check_audio

    for split in args.splits:
        dst_file = os.path.join(args.output_dir, split)
        base_kept = base_dropped = 0
        gs2_kept = gs2_dropped = gs2_missing_audio = 0

        with open(dst_file, "w", encoding="utf-8") as fout:
            # 4a. Convert base Whistle JSONL split
            src_file = os.path.join(args.source_dir, split) if args.source_dir else ""
            if src_file and os.path.isfile(src_file):
                with open(src_file, "r", encoding="utf-8") as fin:
                    for line in fin:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        raw_text = (row.get("text") or "").strip()
                        if not raw_text:
                            base_dropped += 1
                            continue
                        words = raw_text.split()
                        phoneme_words: List[str] = []
                        has_missing = False
                        for w in words:
                            pron = word_to_phoneme.get(w)
                            if pron is None:
                                has_missing = True
                                break
                            clean_pron = pron.replace("ฺ", "") if args.strip_phinthu else pron
                            for syl in clean_pron.split("-"):
                                if syl:
                                    syllable_counts[syl] += 1
                            phoneme_words.append(format_phoneme(pron, args.syllable_sep, args.strip_phinthu))
                        if has_missing or not phoneme_words:
                            base_dropped += 1
                            continue
                        phoneme_text = MULTI_SPACE_RE.sub(" ", " ".join(phoneme_words)).strip()
                        out_row = {
                            "audio": row["audio"],
                            "text": phoneme_text,
                            "language": row.get("language", "th"),
                        }
                        fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                        base_kept += 1
                        if split == "validation.jsonl" and len(sample_examples) < 5:
                            sample_examples.append({"original": raw_text, "phoneme": phoneme_text})

            # 4b. Append GigaSpeech2 Thai split
            if args.include_gigaspeech2 and split in gs2_split_map:
                split_kind, tsv_path = gs2_split_map[split]
                if os.path.isfile(tsv_path):
                    t_conv = time.time()
                    with ProcessPoolExecutor(
                        max_workers=args.workers,
                        initializer=_init_gs2_convert_worker,
                        initargs=(
                            word_to_phoneme,
                            args.syllable_sep,
                            args.strip_phinthu,
                            gs2_extracted_dir,
                            check_audio,
                        ),
                    ) as ex:
                        tasks = (
                            (split_kind, chunk)
                            for chunk in iter_filtered_gs2_chunks(
                                tsv_path, split_kind, gs2_existing.get(split_kind), chunk_size=20000
                            )
                        )
                        for out_lines, chunk_syls, c_drop, c_miss, c_samples in ex.map(_gs2_convert_worker, tasks):
                            fout.writelines(out_lines)
                            syllable_counts.update(chunk_syls)
                            gs2_kept += len(out_lines)
                            gs2_dropped += c_drop
                            gs2_missing_audio += c_miss
                            if split == "validation.jsonl" and len(gs2_sample_examples) < 5:
                                gs2_sample_examples.extend(c_samples[: 5 - len(gs2_sample_examples)])
                    print(
                        f"  GigaSpeech2 {split_kind} converted in {time.time() - t_conv:.1f}s: "
                        f"kept={gs2_kept:,}, dropped={gs2_dropped:,}, missing_audio={gs2_missing_audio:,}"
                    )

        split_stats[split] = {
            "total_kept": base_kept + gs2_kept,
            "base_kept": base_kept,
            "base_dropped": base_dropped,
            "gigaspeech2_kept": gs2_kept,
            "gigaspeech2_dropped": gs2_dropped,
            "gigaspeech2_missing_audio": gs2_missing_audio,
        }
        print(
            f"Finished {split}: total={base_kept + gs2_kept:,} "
            f"(base={base_kept:,}, gigaspeech2={gs2_kept:,}) -> {dst_file}"
        )

    # 5. Build tokens.txt for Whistle
    tokens_path = os.path.join(args.output_dir, "tokens.txt")
    num_tokens = build_tokens_file(
        syllable_counts=syllable_counts,
        output_tokens_path=tokens_path,
        syllable_sep=args.syllable_sep,
        strip_phinthu=args.strip_phinthu,
        max_vocab=args.max_vocab,
    )

    # 6. Symlink audio directories
    linked_dirs: List[str] = []
    if not args.no_symlinks:
        linked_dirs = symlink_audio_dirs(
            args.source_dir,
            args.output_dir,
            gs2_extracted_dir=gs2_extracted_dir if args.include_gigaspeech2 else None,
        )
        print(f"Symlinked audio directories: {linked_dirs}")

    # 7. Write stats summary
    in_dict_types = sum(1 for w in word_counts if w in w2p_dict)
    in_dict_tokens = sum(c for w, c in word_counts.items() if w in w2p_dict)
    total_word_tokens = sum(word_counts.values())

    stats = {
        "source_dir": args.source_dir,
        "gigaspeech2_dir": args.gigaspeech2_dir if args.include_gigaspeech2 else None,
        "output_dir": args.output_dir,
        "mode": args.mode,
        "syllable_sep": args.syllable_sep,
        "strip_phinthu": args.strip_phinthu,
        "dict_size": len(w2p_dict),
        "unique_words": len(word_counts),
        "total_word_tokens": total_word_tokens,
        "dict_coverage_types_pct": round(100.0 * in_dict_types / max(1, len(word_counts)), 2),
        "dict_coverage_tokens_pct": round(100.0 * in_dict_tokens / max(1, total_word_tokens), 2),
        "oov_words_predicted_by_w2p": len(w2p_preds),
        "unique_syllables": len(syllable_counts),
        "tokens_txt_size": num_tokens,
        "splits": split_stats,
        "symlinked_audio_dirs": linked_dirs,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "sample_conversions_base": sample_examples,
        "sample_conversions_gigaspeech2": gs2_sample_examples,
    }
    stats_path = os.path.join(args.output_dir, "conversion_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\nDone in {stats['elapsed_seconds']}s! Stats saved to {stats_path}")
    print("\nSample conversions (base validation.jsonl):")
    for ex in sample_examples[:3]:
        print(f"  ORIG: {ex['original']}")
        print(f"  PHON: {ex['phoneme']}\n")
    if gs2_sample_examples:
        print("Sample conversions (GigaSpeech2 dev.tsv):")
        for ex in gs2_sample_examples[:3]:
            print(f"  ORIG: {ex['original']}")
            print(f"  PHON: {ex['phoneme']}\n")


if __name__ == "__main__":
    main()
