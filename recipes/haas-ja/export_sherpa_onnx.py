#!/usr/bin/env python3
"""Export a (fine-tuned) Haas-ja-v1.0 .nemo to sherpa-onnx: FP32 and 4-bit MatMul / int8 Conv (~459 MB).

Runs on CPU only (no GPU needed) using the fla_cpu_shim from oboroge0/Haas-ja-v1.0-onnx-quantized.
Stages run as separate invocations so peak RAM stays below Colab's 12.7 GB CPU runtime.

Usage:
  Stage 1 (export FP32 encoder, decoder, joiner, tokens):
    python export_haas_to_sherpa_onnx.py --stage export --nemo <path> --out-dir <dir> --shim-dir <dir>
  Stage 2 (quantize FP32 encoder -> 4-bit MatMul + int8 pointwise Conv + sherpa metadata):
    python export_haas_to_sherpa_onnx.py --stage quantize --out-dir <dir>
  Stage 3 (evaluate FP32 and quantized models with sherpa-onnx on a NeMo-style jsonl manifest):
    python export_haas_to_sherpa_onnx.py --stage verify --out-dir <dir> --test-manifest <jsonl>
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import re
import shutil
import sys
import time
import unicodedata

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

SHERPA_META = {
    "vocab_size": "3072",
    "normalize_type": "per_feature",
    "pred_rnn_layers": "2",
    "pred_hidden": "20480",
    "subsampling_factor": "8",
    "feat_dim": "128",
    "url": "https://huggingface.co/third-intelligence/Haas-ja-v1.0#tdt",
    "model_type": "EncDecRNNTBPEModel",
}

NORM_REMOVE_RE = re.compile(r"[\s。．.、，,！!？?…・「」『』（）()【】\[\]\"'’`]+")


def add_sherpa_metadata(onnx_path: pathlib.Path) -> None:
    import onnx

    m = onnx.load(str(onnx_path), load_external_data=False)
    for prop in list(m.metadata_props):
        m.metadata_props.remove(prop)
    for k, v in SHERPA_META.items():
        e = m.metadata_props.add()
        e.key = k
        e.value = v
    onnx.save(m, str(onnx_path))
    print(f"[meta] Updated sherpa-onnx metadata on {onnx_path}")


def stage_export(nemo_path: pathlib.Path, out_dir: pathlib.Path, shim_dir: pathlib.Path) -> None:
    sys.path.insert(0, str(shim_dir))
    import fla_cpu_shim  # noqa: F401
    import haas_asr
    from haas_asr.prednet import _LayerCache
    import onnx
    import torch
    from torch import nn

    fp32_dir = out_dir / "fp32"
    raw_enc_dir = out_dir / "_raw_fp32_enc"
    if raw_enc_dir.exists():
        shutil.rmtree(raw_enc_dir)
    if fp32_dir.exists():
        shutil.rmtree(fp32_dir)
    raw_enc_dir.mkdir(parents=True)
    fp32_dir.mkdir(parents=True)

    print(f"[export] Loading {nemo_path} on CPU...")
    t0 = time.perf_counter()
    model = haas_asr.load_model(str(nemo_path), device="cpu")
    model.eval()
    print(f"[export] Loaded in {time.perf_counter()-t0:.1f}s")

    # 1. Export FP32 encoder via NeMo's exporter, then consolidate external tensors into single encoder.data
    raw_enc = raw_enc_dir / "encoder.onnx"
    t1 = time.perf_counter()
    model.encoder.eval().export(str(raw_enc), check_trace=False)
    print(f"[export] Raw FP32 encoder exported in {time.perf_counter()-t1:.1f}s")

    fp32_enc = fp32_dir / "encoder.onnx"
    m_enc = onnx.load(str(raw_enc), load_external_data=True)
    onnx.save(
        m_enc,
        str(fp32_enc),
        save_as_external_data=True,
        location="encoder.data",
        all_tensors_to_one_file=True,
    )
    del m_enc
    shutil.rmtree(raw_enc_dir)
    add_sherpa_metadata(fp32_enc)
    gc.collect()

    # 2. Export sherpa-compatible KDA Decoder and Joiner
    dec, joint = model.decoder.eval(), model.joint.eval()
    net = dec.prediction["dec_rnn"]
    lay = net.layout
    L, W, BLANK = net.num_layers, lay.width, dec.blank_idx
    print(f"[export] Decoder layout: L={L}, W={W}, blank={BLANK}, recurrent={lay.recurrent_size}, conv={lay.conv_sizes}")

    class SherpaDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = dec.prediction["embed"]
            self.net = net

        def forward(self, targets, target_length, s0, s1):
            B = s0.shape[1]
            x = self.embed(targets.long())
            rec = s0[:, :, : lay.recurrent_size].reshape(L, B, lay.num_v_heads, lay.head_k_dim, lay.head_v_dim)
            q, k, v = torch.split(s1[:, :, : lay.conv_total], list(lay.conv_sizes), dim=-1)
            q = q.reshape(L, B, lay.key_dim, lay.conv_size)
            k = k.reshape(L, B, lay.key_dim, lay.conv_size)
            v = v.reshape(L, B, lay.value_dim, lay.conv_size)
            cache = _LayerCache([{"recurrent_state": rec[i], "conv_state": (q[i], k[i], v[i])} for i in range(L)])
            for layer, norm in zip(self.net.layers, self.net.norms):
                o, _, _ = layer(hidden_states=norm(x), past_key_values=cache, use_cache=True)
                x = x + o
            x = self.net.final_norm(x)
            st = cache.states
            rec_out = torch.stack([d["recurrent_state"] for d in st]).reshape(L, B, -1)
            conv_out = torch.stack([torch.cat([c.reshape(B, -1) for c in d["conv_state"]], dim=-1) for d in st])
            if rec_out.shape[-1] < W:
                rec_out = torch.cat([rec_out, torch.zeros(L, B, W - rec_out.shape[-1], dtype=rec_out.dtype)], dim=-1)
            if conv_out.shape[-1] < W:
                conv_out = torch.cat([conv_out, torch.zeros(L, B, W - conv_out.shape[-1], dtype=conv_out.dtype)], dim=-1)
            return x.transpose(1, 2), target_length, rec_out, conv_out

    class SherpaJoiner(nn.Module):
        def __init__(self):
            super().__init__()
            self.joint = joint

        def forward(self, encoder_outputs, decoder_outputs):
            return self.joint.joint(encoder_outputs.transpose(1, 2), decoder_outputs.transpose(1, 2))

    dec_path = fp32_dir / "decoder.onnx"
    join_path = fp32_dir / "joiner.onnx"
    y = torch.tensor([[BLANK]], dtype=torch.int32)
    yl = torch.tensor([1], dtype=torch.int32)
    enc_h = getattr(joint, "encoder_hidden", 1024)
    dec_h = net.hidden_size
    with torch.inference_mode(False), torch.no_grad():
        torch.onnx.export(
            SherpaDecoder().eval(),
            (y, yl, torch.zeros(L, 1, W), torch.zeros(L, 1, W)),
            str(dec_path),
            dynamo=False,
            opset_version=17,
            input_names=["targets", "target_length", "states.1", "states.2"],
            output_names=["outputs", "prednet_lengths", "states", "states_2"],
        )
        torch.onnx.export(
            SherpaJoiner().eval(),
            (torch.zeros(1, enc_h, 1), torch.zeros(1, dec_h, 1)),
            str(join_path),
            dynamo=False,
            opset_version=17,
            input_names=["encoder_outputs", "decoder_outputs"],
            output_names=["outputs"],
        )

    # 3. Export tokens.txt (vocab + <blk> at index 3072)
    tok_lines = []
    sp = getattr(model.tokenizer, "tokenizer", None)
    if sp is not None and hasattr(sp, "id_to_piece"):
        for idx in range(sp.get_piece_size()):
            tok_lines.append(f"{sp.id_to_piece(idx)} {idx}")
        tok_lines.append(f"<blk> {sp.get_piece_size()}")
    else:
        vocab = model.tokenizer.vocab
        for idx, piece in enumerate(vocab):
            tok_lines.append(f"{piece} {idx}")
        tok_lines.append(f"<blk> {len(vocab)}")
    (fp32_dir / "tokens.txt").write_text("\n".join(tok_lines) + "\n", encoding="utf-8")

    total_mb = sum(p.stat().st_size for p in fp32_dir.iterdir()) / (1024**2)
    print(f"[export] FP32 sherpa bundle ready in {fp32_dir} ({total_mb:.1f} MiB)")
    for p in sorted(fp32_dir.iterdir()):
        print(f"  - {p.name}: {p.stat().st_size / (1024**2):.2f} MiB")


def stage_quantize(out_dir: pathlib.Path) -> None:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    fp32_dir = out_dir / "fp32"
    q_dir = out_dir / "quantized"
    if q_dir.exists():
        shutil.rmtree(q_dir)
    q_dir.mkdir(parents=True)

    fp32_enc = fp32_dir / "encoder.onnx"
    m = onnx.load(str(fp32_enc), load_external_data=False)
    depthwise = [
        n.name
        for n in m.graph.node
        if n.op_type == "Conv" and any(a.name == "group" and a.i > 1 for a in n.attribute)
    ]
    all_conv = [n.name for n in m.graph.node if n.op_type == "Conv"]
    print(f"[quant] Conv nodes={len(all_conv)}, depthwise excluded={len(depthwise)}")
    del m

    # int8 pointwise Conv + 4-bit symmetric MatMulNBits (block_size=32, accuracy_level=4)
    t0 = time.perf_counter()
    c_tmp = q_dir / "conv_only.onnx"
    quantize_dynamic(
        str(fp32_enc),
        str(c_tmp),
        op_types_to_quantize=["Conv"],
        weight_type=QuantType.QInt8,
        nodes_to_exclude=depthwise,
        use_external_data_format=True,
    )
    print(f"[quant] Conv int8 done in {time.perf_counter()-t0:.1f}s")

    t1 = time.perf_counter()
    q = MatMulNBitsQuantizer(
        onnx.load(str(c_tmp), load_external_data=True),
        block_size=32,
        is_symmetric=True,
        accuracy_level=4,
        bits=4,
    )
    q.process()
    q_enc = q_dir / "encoder.quantized.onnx"
    onnx.save(
        q.model.model,
        str(q_enc),
        save_as_external_data=True,
        location="encoder.data",
        all_tensors_to_one_file=True,
    )
    del q
    gc.collect()

    # Cleanup temp conv_only files
    for p in list(q_dir.iterdir()):
        if p.name.startswith("conv_only"):
            p.unlink()

    add_sherpa_metadata(q_enc)

    # Copy decoder.onnx, joiner.onnx, tokens.txt from fp32_dir
    for fname in ("decoder.onnx", "joiner.onnx", "tokens.txt"):
        shutil.copy2(fp32_dir / fname, q_dir / fname)

    total_mb = sum(p.stat().st_size for p in q_dir.iterdir()) / (1024**2)
    print(f"[quant] Quantized sherpa bundle ready in {q_dir} ({total_mb:.1f} MiB, {time.perf_counter()-t1:.1f}s)")
    for p in sorted(q_dir.iterdir()):
        print(f"  - {p.name}: {p.stat().st_size / (1024**2):.2f} MiB")


def _norm(s: str) -> str:
    return NORM_REMOVE_RE.sub("", unicodedata.normalize("NFKC", s)).lower()


def _lev(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, c1 in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, c2 in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (c1 != c2))
        prev = curr
    return prev[-1]



def _eval_sherpa(model_dir: pathlib.Path, enc_name: str, test_manifest: pathlib.Path, out_json: pathlib.Path) -> dict:
    import pykakasi
    import sherpa_onnx
    import soundfile as sf

    kks = pykakasi.kakasi()
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(model_dir / enc_name),
        decoder=str(model_dir / "decoder.onnx"),
        joiner=str(model_dir / "joiner.onnx"),
        tokens=str(model_dir / "tokens.txt"),
        num_threads=2,
        decoding_method="greedy_search",
        model_type="nemo_transducer",
    )

    rows = [json.loads(l) for l in open(test_manifest, encoding="utf-8")]
    t_ref = t_dist = t_rref = t_rdist = t_sref = t_sdist = exact_cnt = 0
    items = []
    latencies = []

    for r in rows:
        audio, sr = sf.read(r["audio_filepath"], dtype="float32")
        t0 = time.perf_counter()
        stream = rec.create_stream()
        stream.accept_waveform(sr, audio)
        rec.decode_stream(stream)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)
        hyp = stream.result.text.strip()

        rn, hn = _norm(r["text"]), _norm(hyp)
        d = _lev(rn, hn)
        t_ref += len(rn)
        t_dist += d

        rref = _norm("".join(p["hira"] for p in kks.convert(rn)))
        rhyp = _norm("".join(p["hira"] for p in kks.convert(hn)))
        rd = _lev(rref, rhyp)
        t_rref += len(rref)
        t_rdist += rd

        sref = _norm("".join(p["hira"] for p in kks.convert(_norm(r.get("spoken_text", r["text"])))))
        sd = _lev(sref, rhyp)
        t_sref += len(sref)
        t_sdist += sd

        exact = rn == hn
        if exact:
            exact_cnt += 1
        items.append(
            {
                "id": r.get("id", pathlib.Path(r["audio_filepath"]).stem),
                "ref": r["text"],
                "spoken_ref": r.get("spoken_text", r["text"]),
                "hyp": hyp,
                "cer": round(d / max(len(rn), 1), 4),
                "spoken_rcer": round(sd / max(len(sref), 1), 4),
                "exact": exact,
                "lat_ms": round(lat_ms, 1),
            }
        )

    latencies.sort()
    summary = {
        "model": f"{model_dir.name}/{enc_name}",
        "count": len(rows),
        "cer_pct": round(100.0 * t_dist / max(t_ref, 1), 2),
        "reading_cer_pct": round(100.0 * t_rdist / max(t_rref, 1), 2),
        "spoken_reading_cer_pct": round(100.0 * t_sdist / max(t_sref, 1), 2),
        "exact_match_count": exact_cnt,
        "exact_match_pct": round(100.0 * exact_cnt / max(len(rows), 1), 2),
        "p50_ms": round(latencies[len(latencies) // 2], 1),
        "p95_ms": round(latencies[int(len(latencies) * 0.95)], 1),
    }
    out_json.write_text(json.dumps({"summary": summary, "items": items}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def stage_verify(out_dir: pathlib.Path, test_manifest: pathlib.Path) -> None:
    print("=== Verifying FP32 ONNX (sherpa-onnx CPU) ===")
    _eval_sherpa(out_dir / "fp32", "encoder.onnx", test_manifest, out_dir / "eval_sherpa_fp32.json")
    print("\n=== Verifying quantized ONNX (sherpa-onnx CPU) ===")
    _eval_sherpa(out_dir / "quantized", "encoder.quantized.onnx", test_manifest, out_dir / "eval_sherpa_quantized.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["export", "quantize", "verify"], required=True)
    parser.add_argument("--nemo", type=pathlib.Path, default=None)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--shim-dir", type=pathlib.Path, default=None)
    parser.add_argument("--test-manifest", type=pathlib.Path, default=None)
    args = parser.parse_args()

    if args.stage == "export":
        assert args.nemo and args.shim_dir
        stage_export(args.nemo, args.out_dir, args.shim_dir)
    elif args.stage == "quantize":
        stage_quantize(args.out_dir)
    elif args.stage == "verify":
        assert args.test_manifest
        stage_verify(args.out_dir, args.test_manifest)


if __name__ == "__main__":
    main()
