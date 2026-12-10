#!/usr/bin/env python3
"""Evaluate one or more sherpa-onnx transducer models on NeMo-style jsonl manifests (CPU).

Each manifest line needs ``audio_filepath`` and ``text``; ``spoken_text`` (how it was actually
spoken, e.g. katakana for English terms) and ``id`` / ``category`` are optional.

Metrics:
  cer          character error rate on NFKC / punctuation-stripped text
  reading_cer  CER after converting both sides to hiragana (ignores kanji / kana spelling variants)
  exact        normalized hypothesis == normalized reference
  p50/p95 ms   per-utterance latency

``--app-preprocess`` mimics a push-to-talk app: lift quiet input to a target peak, trim leading /
trailing silence by frame RMS, pad the edges and split long input at the quietest point.

Example:
  python evaluate_sherpa.py \
      --model base=models/haas-ja-v1.0-q --model tuned=models/my-tuned-q \
      --manifest normal=data/manifests/eval_normal.jsonl \
      --manifest whisper=data/manifests/eval_whisper.jsonl \
      --app-preprocess --out results.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
import unicodedata

import numpy as np
import pykakasi
import sherpa_onnx
import soundfile as sf

NORM_REMOVE_RE = re.compile(r"[\s。．.、，,！!？?…・「」『』（）()【】\[\]\"'’`]+")

# push-to-talk style preprocessing
SILENCE_PEAK, TARGET_PEAK, MAX_GAIN = 0.02, 0.5, 10.0
FRAME_SECONDS, SPEECH_RMS, MIN_SPEECH_SECONDS, TRIM_MARGIN_SECONDS = 0.02, 0.004, 0.12, 0.25
MAX_SEGMENT_SECONDS, EDGE_PADDING_SECONDS = 25.0, 0.15

ENCODER_CANDIDATES = ("encoder.quantized.onnx", "encoder.q8.onnx", "encoder.int8.onnx", "encoder.onnx")


def normalize(text: str) -> str:
    return NORM_REMOVE_RE.sub("", unicodedata.normalize("NFKC", text)).lower()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, c1 in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, c2 in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (c1 != c2))
        prev = curr
    return prev[-1]


def to_reading(kks: pykakasi.kakasi, text: str) -> str:
    return normalize("".join(p["hira"] for p in kks.convert(normalize(text))))


def frame_rms(x: np.ndarray, frame: int) -> list[float]:
    return [float(np.sqrt(np.mean(x[i : i + frame] ** 2))) for i in range(0, x.size, frame)]


def app_preprocess(x: np.ndarray, sr: int) -> list[np.ndarray]:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if SILENCE_PEAK <= peak < TARGET_PEAK:
        x = x * min(TARGET_PEAK / peak, MAX_GAIN)
    frame = max(1, int(sr * FRAME_SECONDS))
    rms = frame_rms(x, frame)
    voiced = [i for i, r in enumerate(rms) if r >= SPEECH_RMS]
    if len(voiced) * FRAME_SECONDS < MIN_SPEECH_SECONDS:
        return []
    margin = int(sr * TRIM_MARGIN_SECONDS)
    x = x[max(0, voiced[0] * frame - margin) : min(x.size, (voiced[-1] + 1) * frame + margin)]

    max_len, segs, start = int(sr * MAX_SEGMENT_SECONDS), [], 0
    while x.size - start > max_len:
        search_from = start + (max_len * 6) // 10
        r = frame_rms(x[search_from : start + max_len], frame)
        cut = min(search_from + int(np.argmin(r)) * frame + frame // 2, start + max_len)
        segs.append(x[start:cut])
        start = cut
    segs.append(x[start:])
    pad = np.zeros(int(sr * EDGE_PADDING_SECONDS), dtype=np.float32)
    return [np.concatenate([pad, s, pad]) for s in segs]


def build_recognizer(model_dir: pathlib.Path, args) -> sherpa_onnx.OfflineRecognizer:
    enc = args.encoder or next((n for n in ENCODER_CANDIDATES if (model_dir / n).exists()), None)
    if enc is None:
        raise SystemExit(f"No encoder found in {model_dir}")
    kw = dict(
        encoder=str(model_dir / enc),
        decoder=str(model_dir / "decoder.onnx"),
        joiner=str(model_dir / "joiner.onnx"),
        tokens=str(model_dir / "tokens.txt"),
        num_threads=args.threads,
        decoding_method=args.decoding,
    )
    if args.model_type:
        kw["model_type"] = args.model_type
    if args.decoding == "modified_beam_search":
        kw["max_active_paths"] = args.beam
    return sherpa_onnx.OfflineRecognizer.from_transducer(**kw)


def evaluate(rec, kks, manifest: pathlib.Path, use_app: bool) -> dict:
    rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    t_ref = t_dist = t_rref = t_rdist = exact = 0
    lat, items = [], []
    for r in rows:
        x, sr = sf.read(r["audio_filepath"], dtype="float32")
        if x.ndim > 1:
            x = x[:, int(np.argmax(np.sum(x * x, axis=0)))]
        t0 = time.perf_counter()
        segs = app_preprocess(x, sr) if use_app else [x]
        parts = []
        for seg in segs:
            st = rec.create_stream()
            st.accept_waveform(sr, seg)
            rec.decode_stream(st)
            if st.result.text.strip():
                parts.append(st.result.text.strip())
        hyp = "".join(parts)
        lat.append((time.perf_counter() - t0) * 1000.0)

        ref_n, hyp_n = normalize(r["text"]), normalize(hyp)
        d = levenshtein(ref_n, hyp_n)
        rref = to_reading(kks, r.get("spoken_text") or r["text"])
        rhyp = to_reading(kks, hyp)
        rd = levenshtein(rref, rhyp)
        t_ref, t_dist, t_rref, t_rdist = t_ref + len(ref_n), t_dist + d, t_rref + len(rref), t_rdist + rd
        ok = ref_n == hyp_n
        exact += ok
        items.append({"id": r.get("id", pathlib.Path(r["audio_filepath"]).stem), "ref": r["text"], "hyp": hyp,
                      "cer": round(d / max(len(ref_n), 1), 4), "reading_cer": round(rd / max(len(rref), 1), 4),
                      "exact": ok, "ms": round(lat[-1], 1)})
    lat.sort()
    return {
        "summary": {
            "count": len(rows),
            "cer_pct": round(100.0 * t_dist / max(t_ref, 1), 2),
            "reading_cer_pct": round(100.0 * t_rdist / max(t_rref, 1), 2),
            "exact": exact,
            "p50_ms": round(lat[len(lat) // 2], 1) if lat else None,
            "p95_ms": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 1) if lat else None,
        },
        "items": items,
    }


def named_path(spec: str) -> tuple[str, pathlib.Path]:
    name, _, p = spec.partition("=")
    return (name, pathlib.Path(p)) if p else (pathlib.Path(name).stem, pathlib.Path(name))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=named_path, action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--manifest", type=named_path, action="append", required=True, metavar="NAME=JSONL")
    ap.add_argument("--encoder", default=None, help="encoder file name inside each model dir (auto-detected)")
    ap.add_argument("--model-type", default="nemo_transducer",
                    help="sherpa-onnx model_type ('nemo_transducer' for Haas; '' to let sherpa-onnx decide)")
    ap.add_argument("--decoding", default="greedy_search", choices=["greedy_search", "modified_beam_search"])
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--app-preprocess", action="store_true")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    kks = pykakasi.kakasi()
    results: dict = {}
    for mname, mdir in args.model:
        rec = build_recognizer(mdir, args)
        for dname, mf in args.manifest:
            res = evaluate(rec, kks, mf, args.app_preprocess)
            results.setdefault(mname, {})[dname] = res
            s = res["summary"]
            print(f"{mname:<16} {dname:<16} CER {s['cer_pct']:6.2f}%  reading-CER {s['reading_cer_pct']:6.2f}%  "
                  f"exact {s['exact']:>3}/{s['count']:<3}  p50 {s['p50_ms']} ms")
    if args.out:
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
