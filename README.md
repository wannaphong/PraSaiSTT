# PraSaiSTT (ปราศรัย Speech-To-Text)

**PraSaiSTT** (**ปราศรัย Speech-To-Text**) is a compact (~31.3 MB, W4A8 quantized) on-device Thai Phoneme Automatic Speech Recognition (ASR) model built on **Whistle** (`cactus-compute`) and trained on ~11,300 hours (~10.5M clips) of Thai speech.

Instead of predicting Thai orthography directly, PraSaiSTT transcribes Thai speech into **space-separated Thai pronunciation syllables (คำอ่าน / Thai W2P phonemes)** — making it lightweight, fast on CPU/edge devices, and easy to pair with a downstream Phoneme-to-Word (P2W) decoder or lexicon.

- **Live Web Demo (In-Browser WASM):** [https://github.wannaphong.com/PraSaiSTT/demo/](https://github.wannaphong.com/PraSaiSTT/demo/)
- **Pretrained Model Release:** [https://github.com/wannaphong/PraSaiSTT/releases/tag/model](https://github.com/wannaphong/PraSaiSTT/releases/tag/model)
- **Training & Replication Guide:** [training.md](training.md)
- **License:** [Apache License 2.0](LICENSE)

---

## Model Highlights

| Property | Value |
| :--- | :--- |
| Architecture | Whistle (8 decoder layers) + LoRA (merged into standalone `.cact`) |
| Quantization | W4A8 (`act_bits=8, kv_bits=8`, QAT with CQ W4 STE) |
| Model Size | ~31.3 MB (`prasaistt.cact`) |
| Output | Space-separated Thai pronunciation syllables (คำอ่าน) |
| Training Data | ~11,300 hours (~10.5M clips): Common Voice 27.0 Thai, GigaSpeech2 Thai, Google FLEURS (`th_th`), Thai Dialect Corpus, Thai Elderly Speech, Typhoon Isan Speech |

---

## Installation

Install `cactus-compute` to run inference with `prasaistt.cact`:

```bash
pip install cactus-compute>=4.0.1
```

If you also want to transcribe MP3 or non-16 kHz audio files (or run the evaluation scripts), install the audio utilities:

```bash
pip install soundfile soxr numpy
```

---

## Download the Model

Download `prasaistt.cact` from the [GitHub Release](https://github.com/wannaphong/PraSaiSTT/releases/tag/model):

```bash
curl -fL -o prasaistt.cact \
  https://github.com/wannaphong/PraSaiSTT/releases/download/model/prasaistt.cact
```

---

## Quick Start

### 1. Transcribe a 16 kHz Mono WAV File

```python
import cactus

result = cactus.transcribe(
    "sample.wav",
    weights="prasaistt.cact",
    language="th",
)
print(result["text"])
# Example output: สะ หวัด ดี คฺรับ ทุก คน
```

### 2. Transcribe MP3 / Any Sample Rate Audio

Whistle expects 16 kHz mono 16-bit PCM WAV audio. You can resample any audio format before calling `cactus.transcribe`:

```python
import tempfile
import wave
import cactus
import numpy as np
import soundfile
import soxr


def transcribe_audio(audio_path: str, weights: str = "prasaistt.cact") -> str:
    data, sr = soundfile.read(audio_path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        mono = soxr.resample(mono, sr, 16000, quality="HQ")
    pcm16 = np.clip(mono * 32768.0, -32768, 32767).astype(np.int16)

    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        with wave.open(tmp.name, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm16.tobytes())
        result = cactus.transcribe(tmp.name, weights=weights, language="th")
        return result["text"].strip()


print(transcribe_audio("sample.mp3"))
```

---

## Output Format (Thai Phonemes / คำอ่าน)

PraSaiSTT outputs space-separated Thai pronunciation syllables following the `wannaphong/thai_w2p` + PyThaiNLP `w2p` convention (preserving phinthu `ฺ` for consonant clusters such as `คฺรับ`, `กฺลับ`, `หฺยู่`):

| Spoken Thai | PraSaiSTT Output (คำอ่าน) |
| :--- | :--- |
| สัญญา โทรศัพท์ | `สัน ยา โท ระ สับ` |
| ตลาด นะ ครับ | `ตะ หฺลาด นะ คฺรับ` |
| เทศบาล นคร เชียงใหม่ | `เทด สะ บาน นะ คอน เชียง ไหฺม่` |

To convert PraSaiSTT's phoneme output back into standard Thai orthography, pair it with a Thai Pronunciation-to-Word (P2W) decoder (such as an N-gram lattice decoder or seq2seq P2W model).

---

## Evaluation Benchmarks

Evaluated using `cactus.transcribe(..., language="th")` on both in-domain test splits and Google FLEURS (`th_th`):

| Benchmark | Split | Clips | CER (%) | Syllable/Phoneme ER (%) |
| :--- | :--- | ---: | ---: | ---: |
| `test.jsonl` (500/source) | Overall | 1,000 | 15.06 | 19.78 |
| `test.jsonl` (500/source) | CommonVoice | 500 | 6.06 | 9.49 |
| `test.jsonl` (500/source) | GigaSpeech2 | 500 | 23.89 | 30.21 |
| Google FLEURS (`th_th`) | All | 1,021 | 10.88 | 15.10 |
| Google FLEURS (`th_th`) | Pure-Thai | 880 | 9.19 | 13.20 |

### Run Evaluation Yourself

Evaluate on Google FLEURS (`th_th`) test set:

```bash
python3 scripts/evaluate_fleurs_phoneme.py \
  --weights prasaistt.cact \
  --out-json fleurs_eval_results.json
```

Evaluate on a local phoneme `test.jsonl`:

```bash
python3 scripts/evaluate_phoneme.py \
  --weights prasaistt.cact \
  --test-jsonl dataset/test.jsonl \
  --limit-per-source 500 \
  --out-json eval_results.json
```

---

## Training & Replication

To reproduce dataset preparation, phoneme conversion, 2×GPU LoRA QAT training, and `.cact` export from scratch, see **[training.md](training.md)**.

---

## Acknowledgements

- [Cactus Compute / Whistle](https://github.com/cactus-compute/cactus) for the base quantized ASR architecture and runtime
- [Mozilla Common Voice 27.0 (Thai)](https://mozilladatacollective.com) & [wannaphong/thai_commonvoice_dataset](https://github.com/wannaphong/thai_commonvoice_dataset)
- [GigaSpeech2 (Thai)](https://huggingface.co/datasets/speechcolab/gigaspeech2)
- [Google FLEURS (`th_th`)](https://huggingface.co/datasets/google/fleurs)
- [Thai Dialect Corpus](https://huggingface.co/datasets/n-order/Thai-dialect-corpus), [Thai Elderly Speech](https://huggingface.co/datasets/huangjianbyte2024/thai_Elderly_Speech_dataset), and [Typhoon Isan Dataset](https://huggingface.co/datasets/typhoon-ai/thai-dialect-isan-dataset)
- [wannaphong/thai_w2p](https://github.com/wannaphong/thai_w2p) & [PyThaiNLP](https://github.com/PyThaiNLP/pythainlp)

## License

This project is licensed under the [Apache License 2.0](LICENSE). Note that individual training datasets are governed by their respective licenses.
