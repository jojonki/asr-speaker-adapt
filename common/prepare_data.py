#!/usr/bin/env python3
"""Build NeMo-style training / evaluation manifests for speaker adaptation.

Input layout for every recording set (``--train`` / ``--eval``)::

    <dir>/metadata.csv   # pipe-separated, header "id|text" (extra columns such as "category" are kept)
    <dir>/wavs/<id>.wav  # any sample rate / channel count; converted to 16 kHz mono

What it does:
  * Converts every target recording to 16 kHz mono PCM16.
  * Augments each training recording to ``--augment`` copies (original + speed 0.93x / 1.07x,
    random gain, light Gaussian noise). 3x worked best; 6x overfitted.
  * Mixes in ``--anchor-count`` utterances sampled from ``--anchor-manifest``: general speech of the
    same speaker (or anyone) that keeps the model from collapsing onto the small target set.
  * Normalizes transcripts to the model vocabulary (``--tokens``: sherpa-onnx tokens.txt) and fails
    on out-of-vocabulary characters instead of letting them fall back to bytes silently.
  * Fails if any training transcript also appears in an evaluation set (leak check).

Output::

    <out>/wavs/...                      # converted / augmented audio
    <out>/manifests/train.jsonl         # target (augmented) + anchor, shuffled
    <out>/manifests/eval_<name>.jsonl   # one per --eval set
    <out>/bundle_info.json

``audio_filepath`` values are written as ``<path-prefix>/wavs/...`` so the bundle can be moved
(e.g. tarred to Google Drive and extracted to /content/data on Colab).
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import random
import re
import subprocess
import unicodedata

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000
STRIP_CHARS = ("-", "・", "「", "」", "(", ")", "/", "_", "？", "！")


# ---------------------------------------------------------------- text
def load_vocab_chars(tokens_path: pathlib.Path) -> set[str]:
    chars: set[str] = set()
    for line in tokens_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        tok = parts[0]
        if tok.startswith("<") and tok.endswith(">"):
            continue
        chars.update(tok.replace("▁", " "))
    return chars


def load_text_map(path: pathlib.Path | None) -> list[tuple[str, str]]:
    """TSV of "written<TAB>spoken" pairs, e.g. "PyTorch\tパイトーチ". Longest keys are applied first."""
    if path is None:
        return []
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        src, dst = line.split("\t", 1)
        pairs.append((src, dst.strip()))
    return sorted(pairs, key=lambda p: len(p[0]), reverse=True)


def normalize_text(text: str, vocab: set[str], text_map: list[tuple[str, str]]) -> tuple[str, list[str]]:
    s = unicodedata.normalize("NFKC", text)
    for src, dst in text_map:
        s = s.replace(src, dst)
    # The Haas-ja vocabulary has lowercase Latin letters only; uppercase would become byte tokens.
    s = "".join(c.lower() if "A" <= c <= "Z" else c for c in s)
    for ch in STRIP_CHARS:
        s = s.replace(ch, "")
    s = re.sub(r"\s+", " ", s).strip()
    oov = sorted({c for c in s if c != " " and c not in vocab})
    return s, oov


# ---------------------------------------------------------------- audio
def load_16k_mono(src: pathlib.Path) -> np.ndarray:
    data, sr = sf.read(str(src), dtype="float32")
    if data.ndim > 1:  # keep the loudest channel
        data = data[:, int(np.argmax(np.sum(data * data, axis=0)))]
    if sr != TARGET_SR:
        g = int(np.gcd(sr, TARGET_SR))
        data = resample_poly(data, TARGET_SR // g, sr // g).astype(np.float32)
    return data


def change_speed(src_wav: pathlib.Path, speed: float, tempo_only: bool) -> np.ndarray:
    # asetrate: classic speed perturbation (tempo + pitch). atempo: tempo only (pitch kept).
    af = f"atempo={speed:.3f}" if tempo_only else f"asetrate={int(TARGET_SR * speed)},aresample={TARGET_SR}"
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src_wav), "-af", af,
         "-ac", "1", "-ar", str(TARGET_SR), "-f", "f32le", "pipe:1"]
    )
    return np.frombuffer(raw, dtype=np.float32).copy()


def write_wav(path: pathlib.Path, audio: np.ndarray) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio, -0.99, 0.99), TARGET_SR, subtype="PCM_16")
    return round(float(audio.size / TARGET_SR), 3)


# ---------------------------------------------------------------- io
def parse_named_dir(spec: str) -> tuple[str, pathlib.Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"expected NAME=DIR, got {spec!r}")
    name, d = spec.split("=", 1)
    return name, pathlib.Path(d)


def read_metadata(d: pathlib.Path) -> list[dict]:
    with (d / "metadata.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="|"))


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=parse_named_dir, action="append", default=[], metavar="NAME=DIR",
                    help="target-condition recordings used for training (repeatable)")
    ap.add_argument("--eval", type=parse_named_dir, action="append", default=[], metavar="NAME=DIR",
                    help="held-out recordings, never trained on (repeatable)")
    ap.add_argument("--anchor-manifest", type=pathlib.Path, default=None,
                    help="jsonl (audio_filepath, text, duration) of general speech to blend in")
    ap.add_argument("--anchor-count", type=int, default=400)
    ap.add_argument("--anchor-path-prefix", type=str, default=None,
                    help="rewrite anchor audio_filepath directories to this prefix (keeps file names)")
    ap.add_argument("--tokens", type=pathlib.Path, required=True, help="sherpa-onnx tokens.txt of the base model")
    ap.add_argument("--text-map", type=pathlib.Path, default=None, help="TSV written->spoken replacements")
    ap.add_argument("--augment", type=int, default=3, choices=[1, 2, 3], help="copies per training utterance")
    ap.add_argument("--tempo-only", action="store_true", help="atempo instead of asetrate speed perturbation")
    ap.add_argument("--gain-db", type=float, nargs=2, default=(-4.5, 4.5), metavar=("MIN", "MAX"))
    ap.add_argument("--noise-std", type=float, default=0.0015)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--path-prefix", type=str, default="/content/data",
                    help="directory the bundle will live in at training time")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    vocab = load_vocab_chars(args.tokens)
    text_map = load_text_map(args.text_map)
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    prefix = args.path_prefix.rstrip("/")

    def rel(p: pathlib.Path) -> str:
        return f"{prefix}/{p.relative_to(args.out).as_posix()}"

    # 1. evaluation sets
    eval_texts: set[str] = set()
    eval_counts = {}
    for name, d in args.eval:
        rows = []
        for r in read_metadata(d):
            raw = unicodedata.normalize("NFKC", r["text"]).strip()
            spoken, _ = normalize_text(raw, vocab, text_map)
            dst = args.out / "wavs" / "eval" / name / f"{r['id']}.wav"
            dur = write_wav(dst, load_16k_mono(d / "wavs" / f"{r['id']}.wav"))
            rows.append({"id": r["id"], "category": r.get("category", ""), "audio_filepath": rel(dst),
                         "text": raw, "spoken_text": spoken, "duration": dur, "source": f"eval_{name}"})
            eval_texts.update({raw, spoken})
        write_jsonl(args.out / "manifests" / f"eval_{name}.jsonl", rows)
        eval_counts[name] = len(rows)

    # 2. target training sets (+ augmentation)
    speeds = [0.93, 1.07][: args.augment - 1]
    target_rows: list[dict] = []
    target_real_sec = 0.0
    for name, d in args.train:
        for r in read_metadata(d):
            text, oov = normalize_text(r["text"], vocab, text_map)
            if oov:
                raise SystemExit(f"OOV characters in {name}/{r['id']}: {oov} | {text}\n"
                                 f"-> add a written->spoken entry to --text-map")
            orig = args.out / "wavs" / "train" / name / f"{r['id']}.wav"
            dur = write_wav(orig, load_16k_mono(d / "wavs" / f"{r['id']}.wav"))
            target_real_sec += dur
            target_rows.append({"id": r["id"], "audio_filepath": rel(orig), "text": text,
                                "duration": dur, "source": f"{name}_orig"})
            for sp in speeds:
                aug = change_speed(orig, sp, args.tempo_only)
                aug = aug * float(10.0 ** (rng.uniform(*args.gain_db) / 20.0))
                if args.noise_std > 0:
                    aug = aug + np_rng.normal(0.0, args.noise_std, size=aug.shape).astype(np.float32)
                tag = f"sp{int(round(sp * 100)):03d}"
                dst = args.out / "wavs" / "train" / name / f"{r['id']}_{tag}.wav"
                target_rows.append({"id": f"{r['id']}_{tag}", "audio_filepath": rel(dst), "text": text,
                                    "duration": write_wav(dst, aug), "source": f"{name}_{tag}"})

    # 3. anchor speech
    anchor_rows: list[dict] = []
    if args.anchor_manifest is not None and args.anchor_count > 0:
        cands = []
        for line in args.anchor_manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            text, oov = normalize_text(r["text"], vocab, text_map)
            if oov or len(text) < 6:
                continue
            path = r["audio_filepath"]
            if args.anchor_path_prefix:
                path = f"{args.anchor_path_prefix.rstrip('/')}/{pathlib.Path(path).name}"
            cands.append({"audio_filepath": path, "text": text, "duration": r["duration"], "source": "anchor"})
        rng.shuffle(cands)
        anchor_rows = cands[: args.anchor_count]

    # 4. checks + write
    train_rows = target_rows + anchor_rows
    rng.shuffle(train_rows)
    for r in train_rows:
        bad = [c for c in r["text"] if c != " " and c not in vocab]
        assert not bad, f"OOV left: {bad} | {r['text']}"
        assert r["text"] not in eval_texts, f"train/eval leak: {r['text']}"
    write_jsonl(args.out / "manifests" / "train.jsonl", train_rows)

    info = {
        "target_real_utts": sum(1 for r in target_rows if r["source"].endswith("_orig")),
        "target_real_min": round(target_real_sec / 60, 2),
        "target_total_utts": len(target_rows),
        "anchor_utts": len(anchor_rows),
        "anchor_min": round(sum(r["duration"] for r in anchor_rows) / 60, 2),
        "train_total_utts": len(train_rows),
        "train_total_min": round(sum(r["duration"] for r in train_rows) / 60, 2),
        "eval_sets": eval_counts,
        "checks": "PASS (0 OOV, 0 uppercase, 0 train/eval leaks)",
    }
    (args.out / "bundle_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
