#!/usr/bin/env python3
"""Speaker-adaptive fine-tuning of third-intelligence/Haas-ja-v1.0 (NeMo, CUDA GPU).

Modes:
  eval_only     Evaluate --base-nemo on --test-manifest.
  smoke         3-step sanity run (finite TDT loss, BatchNorm invariance, .nemo save/restore).
  encoder_only  Freeze prediction/joint networks; train the top --encoder-top-k encoder layers
                (0 = all 24 layers). This is the recipe that worked best.
  full          Train every parameter (baseline; overfits easily on small data).
  wise_ft       Weight-space merge w = w_anchor + alpha * (w_ft - w_anchor), sweeping --alphas
                on --test-manifest and saving the best blend as .nemo.

Safeguards:
  - Every BatchNorm layer is pinned to eval() on every step; running stats are asserted unchanged.
  - The TDT joint runs with fuse_loss_wer and a small fused_batch_size to fit T4 / L4 VRAM.
"""

from __future__ import annotations

import os

# Avoid transformers auto-importing Colab's preinstalled TensorFlow (protobuf 6 vs NeMo's protobuf 5)
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("FLA_CACHE_RESULTS", "1")
os.environ.setdefault("TRITON_CACHE_DIR", "/content/triton_cache")

import argparse
import gc
import io
import json
import pathlib
import re
import tarfile
import time
import unicodedata

import numpy as np

# Skip multi-minute per-shape Triton autotune sweeps in flash-linear-attention for short FT runs.
# Keeping the single lowest-resource (smallest num_warps/num_stages) config preserves identical math
# while cutting 8+ min/shape autotune stalls down to a few seconds.
if os.environ.get("HAAS_FULL_AUTOTUNE", "0") != "1":
    try:
        import triton

        _orig_autotune = triton.autotune

        def _fast_autotune(configs, *args, **kwargs):
            if configs and len(configs) > 1:
                best = min(
                    configs,
                    key=lambda c: (
                        getattr(c, "num_stages", 2),
                        getattr(c, "num_warps", 4),
                    ),
                )
                configs = [best]
            return _orig_autotune(configs, *args, **kwargs)

        triton.autotune = _fast_autotune
    except Exception as _e:
        print(f"[WARN] Could not patch triton.autotune: {_e}")

import haas_asr  # noqa: F401  # Registers KDATransducerDecoder with NeMo
import lightning.pytorch as pl
import torch
import torch.nn as nn
from nemo.collections.asr.models import ASRModel
from omegaconf import open_dict

NORM_REMOVE_RE = re.compile(r"[\s。．.、，,！!？?…・「」『』（）()【】\[\]\"'’`]+")


def normalize_for_cer(text: str) -> str:
    s = unicodedata.normalize("NFKC", text)
    s = NORM_REMOVE_RE.sub("", s)
    return s.lower()


def levenshtein(ref: str, hyp: str) -> int:
    if ref == hyp:
        return 0
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        curr = [i] + [0] * len(hyp)
        for j, hc in enumerate(hyp, 1):
            cost = 0 if rc == hc else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]



def snapshot_bn_stats(model: nn.Module) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    snap: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            if mod.running_mean is not None and mod.running_var is not None:
                snap[name] = (
                    mod.running_mean.detach().cpu().clone(),
                    mod.running_var.detach().cpu().clone(),
                )
    return snap


def assert_bn_unchanged(
    model: nn.Module, snap: dict[str, tuple[torch.Tensor, torch.Tensor]]
) -> None:
    changed = []
    for name, mod in model.named_modules():
        if name in snap:
            rm0, rv0 = snap[name]
            rm1 = mod.running_mean.detach().cpu()
            rv1 = mod.running_var.detach().cpu()
            if not (torch.equal(rm0, rm1) and torch.equal(rv0, rv1)):
                changed.append(name)
    if changed:
        raise RuntimeError(f"BatchNorm running stats mutated in {len(changed)} layers: {changed[:5]}")
    print(f"[OK] BatchNorm invariance verified across {len(snap)} layers.")


class FreezeBatchNormCallback(pl.Callback):
    """Force all BatchNorm modules into eval() mode on every train epoch/batch."""

    @staticmethod
    def _freeze_bn(pl_module: pl.LightningModule) -> None:
        for mod in pl_module.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                mod.eval()

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._freeze_bn(pl_module)

    def on_train_batch_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, batch, batch_idx: int
    ) -> None:
        self._freeze_bn(pl_module)


class StepProgressCallback(pl.Callback):
    """Print percentage + ETA progress to stdout and an optional progress file."""

    def __init__(self, every_n_batches: int = 50, progress_file: pathlib.Path | None = None) -> None:
        self.every_n_batches = every_n_batches
        self.progress_file = progress_file
        self.t0 = 0.0
        self.epoch_losses: list[float] = []

    def _emit(self, line: str) -> None:
        print(line, flush=True)
        if self.progress_file is not None:
            try:
                self.progress_file.parent.mkdir(parents=True, exist_ok=True)
                with self.progress_file.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError:
                pass

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self.t0 = time.perf_counter()
        self._emit(f"[progress] start: max_epochs={trainer.max_epochs}")

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self.epoch_losses = []

    def on_train_batch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx: int
    ) -> None:
        loss = outputs["loss"].item() if isinstance(outputs, dict) and "loss" in outputs else float("nan")
        if not np.isnan(loss):
            self.epoch_losses.append(loss)
        num_batches = trainer.num_training_batches
        if batch_idx == 0 or (batch_idx + 1) % self.every_n_batches == 0 or (batch_idx + 1) == num_batches:
            elapsed_m = (time.perf_counter() - self.t0) / 60.0
            max_ep = max(trainer.max_epochs or 1, 1)
            frac = (trainer.current_epoch + (batch_idx + 1) / max(num_batches, 1)) / max_ep
            eta_m = elapsed_m * (1.0 - frac) / max(frac, 1e-6) if frac > 0.005 else 0.0
            self._emit(
                f"[progress] Epoch {trainer.current_epoch + 1}/{max_ep} "
                f"({batch_idx + 1}/{num_batches} batch, total {frac * 100:5.1f}%) | "
                f"loss={loss:.4f} | elapsed {elapsed_m:.1f}min / ETA {eta_m:.1f}min"
            )

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        elapsed_m = (time.perf_counter() - self.t0) / 60.0
        max_ep = max(trainer.max_epochs or 1, 1)
        done_ep = trainer.current_epoch + 1
        avg_loss = float(np.mean(self.epoch_losses)) if self.epoch_losses else float("nan")
        eta_m = elapsed_m * (max_ep - done_ep) / max(done_ep, 1)
        self._emit(
            f"=== [Epoch {done_ep}/{max_ep} done] avg_loss={avg_loss:.4f} | "
            f"elapsed {elapsed_m:.1f}min / ETA {eta_m:.1f}min ==="
        )


def configure_trainable_layers(model: ASRModel, mode: str, encoder_top_k: int = 0) -> None:
    if mode == "full":
        for p in model.parameters():
            p.requires_grad = True
    elif mode == "encoder_only":
        # Acoustic-only adaptation: freeze Prediction Network (KDA) and Joint Network
        # so the pretrained language/token distribution cannot drift.
        for p in model.parameters():
            p.requires_grad = False
        if encoder_top_k > 0:
            total_layers = len(model.encoder.layers)
            start_idx = max(0, total_layers - encoder_top_k)
            for idx in range(start_idx, total_layers):
                for p in model.encoder.layers[idx].parameters():
                    p.requires_grad = True
            print(f"[encoder_only] Unfreezing top {total_layers - start_idx}/{total_layers} encoder layers")
        else:
            for p in model.encoder.parameters():
                p.requires_grad = True
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    # Keep BatchNorm affine params frozen too when BN stats are frozen (safer for small-data FT)
    for mod in model.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params ({mode}): {trainable/1e6:.2f}M / {total/1e6:.2f}M ({100*trainable/total:.1f}%)")


def evaluate_manifest(
    model: ASRModel,
    test_manifest: pathlib.Path,
    out_json: pathlib.Path,
    batch_size: int = 8,
) -> dict:
    try:
        import pykakasi

        kks = pykakasi.kakasi()
    except ImportError:
        kks = None

    rows = [json.loads(l) for l in open(test_manifest, encoding="utf-8")]
    import soundfile as sf

    audios = [sf.read(r["audio_filepath"], dtype="float32")[0] for r in rows]

    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        hyps = model.transcribe(audios, batch_size=batch_size, verbose=False)
    elapsed_s = time.perf_counter() - t0

    details = []
    total_ref = total_dist = total_rref = total_rdist = total_sref = total_sdist = exact_cnt = 0
    for row, hyp_obj in zip(rows, hyps, strict=True):
        hyp_text = hyp_obj.text if hasattr(hyp_obj, "text") else str(hyp_obj)
        hyp_text = hyp_text.strip()
        ref_n = normalize_for_cer(row["text"])
        hyp_n = normalize_for_cer(hyp_text)
        dist = levenshtein(ref_n, hyp_n)
        total_ref += len(ref_n)
        total_dist += dist

        if kks is not None:
            rref = normalize_for_cer("".join(p["hira"] for p in kks.convert(ref_n)))
            rhyp = normalize_for_cer("".join(p["hira"] for p in kks.convert(hyp_n)))
            rdist = levenshtein(rref, rhyp)
            total_rref += len(rref)
            total_rdist += rdist
            rcer = round(rdist / max(len(rref), 1), 4)

            spoken_ref_raw = row.get("spoken_text", row["text"])
            sref = normalize_for_cer("".join(p["hira"] for p in kks.convert(normalize_for_cer(spoken_ref_raw))))
            sdist = levenshtein(sref, rhyp)
            total_sref += len(sref)
            total_sdist += sdist
            scer = round(sdist / max(len(sref), 1), 4)
        else:
            rcer = -1.0
            scer = -1.0

        exact = ref_n == hyp_n
        if exact:
            exact_cnt += 1

        details.append(
            {
                "id": row.get("id", pathlib.Path(row["audio_filepath"]).stem),
                "category": row.get("category", ""),
                "ref": row["text"],
                "spoken_ref": row.get("spoken_text", row["text"]),
                "hyp": hyp_text,
                "cer": round(dist / max(len(ref_n), 1), 4),
                "rcer": rcer,
                "spoken_rcer": scer,
                "exact": exact,
            }
        )

    summary = {
        "count": len(rows),
        "cer_pct": round(100.0 * total_dist / max(total_ref, 1), 2),
        "reading_cer_pct": round(100.0 * total_rdist / max(total_rref, 1), 2) if kks else None,
        "spoken_reading_cer_pct": round(100.0 * total_sdist / max(total_sref, 1), 2) if kks else None,
        "exact_match_count": exact_cnt,
        "exact_match_pct": round(100.0 * exact_cnt / max(len(rows), 1), 2),
        "eval_elapsed_s": round(elapsed_s, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"summary": summary, "items": details}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"=== EVAL {test_manifest.name} (NeMo GPU) ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def _load_nemo_state_dict_cpu(nemo_path: pathlib.Path) -> dict[str, torch.Tensor]:
    """Load model_weights.ckpt directly from .nemo tar to avoid instantiating a 2nd full model in RAM."""
    try:
        with tarfile.open(nemo_path, "r:*") as tf:
            for member in tf.getmembers():
                if member.name.endswith("model_weights.ckpt"):
                    f = tf.extractfile(member)
                    if f is not None:
                        buf = io.BytesIO(f.read())
                        sd = torch.load(buf, map_location="cpu", weights_only=True)
                        return sd
    except Exception as e:
        print(f"[WARN] Direct ckpt load fallback ({e}); using ASRModel.restore_from")
    tmp = ASRModel.restore_from(str(nemo_path), map_location="cpu")
    sd = {k: v.detach().cpu().clone() for k, v in tmp.state_dict().items()}
    del tmp
    gc.collect()
    return sd


def run_wise_ft_sweep(
    base_nemo: pathlib.Path,
    ft_nemo: pathlib.Path,
    test_manifest: pathlib.Path,
    out_dir: pathlib.Path,
    alphas: list[float],
) -> None:
    """Memory-efficient WiSE-FT / model-soup merge: w(alpha) = w_anchor + alpha * (w_ft - w_anchor).

    The anchor (--base-nemo) can be the original model (WiSE-FT) or a previous fine-tuned model (soup).
    The best alpha is chosen by spoken-reading CER, then CER, on --test-manifest; use a validation
    manifest here, not your final test set.
    """
    print(f"Loading base={base_nemo} and ft={ft_nemo} for WiSE-FT sweep {alphas}")
    model = ASRModel.restore_from(str(base_nemo), map_location="cuda")
    model_sd = model.state_dict()

    ft_sd = _load_nemo_state_dict_cpu(ft_nemo)
    base_changed: dict[str, torch.Tensor] = {}
    delta_fp16: dict[str, torch.Tensor] = {}
    for k, v_gpu in model_sd.items():
        if not v_gpu.is_floating_point() or "running_mean" in k or "running_var" in k:
            continue
        v0 = v_gpu.detach().cpu()
        v1 = ft_sd[k].detach().cpu()
        diff = v1.float() - v0.float()
        if diff.abs().max().item() > 0.0:
            base_changed[k] = v0.clone()
            delta_fp16[k] = diff.to(torch.float16)
    del ft_sd
    gc.collect()
    print(f"[WiSE-FT] Tracked {len(delta_fp16)} modified tensors (low-RAM delta mode)")

    sweep_results = []
    best_key = (float("inf"), float("inf"))
    best_alpha = alphas[0]

    for alpha in alphas:
        with torch.no_grad():
            for k, d16 in delta_fp16.items():
                target = model_sd[k]
                blended = base_changed[k].float() + alpha * d16.float()
                target.copy_(blended.to(device=target.device, dtype=target.dtype))
        out_json = out_dir / f"eval_wise_a{int(round(alpha*100)):03d}.json"
        summary = evaluate_manifest(model, test_manifest, out_json)
        sweep_results.append({"alpha": alpha, **summary})
        score_key = (
            summary.get("spoken_reading_cer_pct") if summary.get("spoken_reading_cer_pct") is not None else summary["cer_pct"],
            summary["cer_pct"],
        )
        if score_key < best_key:
            best_key = score_key
            best_alpha = alpha

    # Apply best alpha in-place and save .nemo
    with torch.no_grad():
        for k, d16 in delta_fp16.items():
            target = model_sd[k]
            blended = base_changed[k].float() + best_alpha * d16.float()
            target.copy_(blended.to(device=target.device, dtype=target.dtype))
    del base_changed, delta_fp16
    gc.collect()
    torch.cuda.empty_cache()
    best_nemo = out_dir / f"haas_ja_merged_a{int(round(best_alpha*100)):03d}.nemo"
    model.save_to(str(best_nemo))
    report = {"best_alpha": best_alpha, "best_nemo": str(best_nemo), "sweep": sweep_results}
    (out_dir / "wise_ft_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== WiSE-FT SWEEP COMPLETE ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-nemo", type=pathlib.Path, required=True)
    parser.add_argument("--ft-nemo", type=pathlib.Path, default=None)
    parser.add_argument("--train-manifest", type=pathlib.Path, default=None)
    parser.add_argument("--val-manifest", type=pathlib.Path, default=None)
    parser.add_argument("--test-manifest", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--mode", choices=["eval_only", "smoke", "encoder_only", "full", "wise_ft"], default="encoder_only")
    parser.add_argument("--alphas", type=str, default="0.25,0.5,0.75,1.0")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--fused-batch-size", type=int, default=4)
    parser.add_argument("--encoder-top-k", type=int, default=0)
    parser.add_argument("--progress-file", type=pathlib.Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pl.seed_everything(args.seed, workers=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "wise_ft":
        if args.ft_nemo is None:
            raise ValueError("--ft-nemo is required for --mode wise_ft")
        alphas = [float(x) for x in args.alphas.split(",")]
        run_wise_ft_sweep(args.base_nemo, args.ft_nemo, args.test_manifest, args.out_dir, alphas)
        return

    print(f"Loading model: {args.base_nemo}")
    model = ASRModel.restore_from(str(args.base_nemo), map_location="cuda")

    if args.mode == "eval_only":
        evaluate_manifest(model, args.test_manifest, args.out_dir / "eval.json")
        return

    if args.train_manifest is None or args.val_manifest is None:
        raise ValueError("--train-manifest and --val-manifest are required for training modes")

    # Save BatchNorm running stats snapshot before training
    bn_snap = snapshot_bn_stats(model)

    sys_ram_gb = (
        os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3)
        if hasattr(os, "sysconf")
        else 32.0
    )
    low_ram = sys_ram_gb < 20.0
    num_workers = 0 if low_ram else 2
    precision = "bf16-mixed" if torch.cuda.is_bf16_supported() else "16-mixed"
    print(
        f"[env] GPU={torch.cuda.get_device_name(0)} | precision={precision} | "
        f"sys_ram={sys_ram_gb:.1f}GB | num_workers={num_workers} | encoder_top_k={args.encoder_top_k}"
    )

    # Reduce TDT loss fused_batch_size for VRAM safety
    if hasattr(model.joint, "set_fused_batch_size"):
        model.joint.set_fused_batch_size(args.fused_batch_size)
    with open_dict(model.cfg):
        model.cfg.joint.fuse_loss_wer = True
        model.cfg.joint.fused_batch_size = args.fused_batch_size

        model.cfg.train_ds = {
            "manifest_filepath": str(args.train_manifest),
            "sample_rate": 16000,
            "batch_size": args.batch_size,
            "shuffle": True,
            "num_workers": num_workers,
            "pin_memory": not low_ram,
            "max_duration": 16.5,
            "min_duration": 0.5,
            "trim_silence": False,
        }
        model.cfg.validation_ds = {
            "manifest_filepath": str(args.val_manifest),
            "sample_rate": 16000,
            "batch_size": args.batch_size,
            "shuffle": False,
            "num_workers": num_workers,
            "pin_memory": not low_ram,
            "max_duration": 20.0,
            "min_duration": 0.5,
        }
        model.cfg.optim = {
            "name": "adamw",
            "lr": args.lr,
            "betas": [0.9, 0.98],
            "weight_decay": 1e-3,
            "sched": {
                "name": "CosineAnnealing",
                "warmup_ratio": 0.08,
                "min_lr": args.lr * 0.1,
            },
        }

    train_mode = "encoder_only" if args.mode == "smoke" else args.mode
    configure_trainable_layers(model, train_mode, encoder_top_k=args.encoder_top_k)
    model.setup_training_data(model.cfg.train_ds)
    model.setup_validation_data(model.cfg.validation_ds)
    model.setup_optimization(model.cfg.optim)

    max_steps = 3 if args.mode == "smoke" else args.max_steps
    max_epochs = 1 if args.mode == "smoke" else args.epochs
    grad_accum = 1 if args.mode == "smoke" else args.grad_accum

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        precision=precision,
        max_epochs=max_epochs,
        max_steps=max_steps,
        accumulate_grad_batches=grad_accum,
        gradient_clip_val=1.0,
        log_every_n_steps=1 if args.mode == "smoke" else 10,
        val_check_interval=1.0 if args.mode != "smoke" else 3,
        limit_val_batches=2 if args.mode == "smoke" else 1.0,
        callbacks=[
            FreezeBatchNormCallback(),
            StepProgressCallback(
                every_n_batches=1 if args.mode == "smoke" else 50,
                progress_file=args.progress_file,
            ),
        ],
        default_root_dir=str(args.out_dir / "lightning_logs"),
        enable_checkpointing=False,
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    trainer.fit(model)
    train_elapsed = time.perf_counter() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"Training finished in {train_elapsed/60:.2f} min | Peak VRAM: {peak_vram_gb:.2f} GB")

    # Free optimizer & trainer state before saving .nemo (crucial on T4 12.7GB system RAM)
    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    # Verify BatchNorm invariance
    assert_bn_unchanged(model, bn_snap)

    # Save .nemo checkpoint
    out_nemo = args.out_dir / f"haas_ja_ft_{args.mode}.nemo"
    model.save_to(str(out_nemo))
    print(f"Saved .nemo checkpoint -> {out_nemo}")

    # Evaluate on the test manifest (in-memory on low-RAM T4; restore round-trip on L4/A100)
    if low_ram:
        eval_summary = evaluate_manifest(
            model, args.test_manifest, args.out_dir / f"eval_{args.mode}.json"
        )
    else:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        restored = ASRModel.restore_from(str(out_nemo), map_location="cuda")
        assert_bn_unchanged(restored, bn_snap)
        eval_summary = evaluate_manifest(
            restored, args.test_manifest, args.out_dir / f"eval_{args.mode}.json"
        )

    run_meta = {
        "mode": args.mode,
        "encoder_top_k": args.encoder_top_k,
        "precision": precision,
        "lr": args.lr,
        "epochs": max_epochs,
        "max_steps": max_steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "fused_batch_size": args.fused_batch_size,
        "train_elapsed_min": round(train_elapsed / 60, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "out_nemo": str(out_nemo),
        "test_eval": eval_summary,
    }
    (args.out_dir / f"run_meta_{args.mode}.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
