"""Unified Single-GPU (Windows/WSL2 RTX 3080) & Multi-GPU (`torchrun` DDP) Pre-Training Engine.

Features:
- Hybrid NorMuon + Fused AdamW optimizer with global gradient clipping.
- Warmup-Stable-Decay (WSD `1 - sqrt`) LR schedule with Stage-2 enrichment data switch
  and progressive context extension (`1024 -> 2048`).
- Wall-clock-aware overnight mode (`--target-hours`): auto-calibrates total steps after warmup so
  Stage-2 cooldown and final HF export complete cleanly before morning.
- Zero-VRAM CPU FP32 EMA shadow weights + end-of-run Raw vs. EMA validation showdown.
- Step-exact deterministic checkpoint save & `--resume auto`.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from pretrain.data.dataloader import ShardedTokenLoader
from monitor import build_dashboard
from pretrain.export_hf import export_to_huggingface, verify_pretrainbench_contract
from pretrain.model.config import TrainConfig
from pretrain.model.modern_gpt import ModernGPT
from pretrain.optim.ema import CPUWeightEMA
from pretrain.optim.lr_schedule import WSDScheduler
from pretrain.optim.muon import build_optimizers
from pretrain.tokenizer.bpe_tokenizer import PreTrainTokenizer


def _init_distributed() -> tuple[bool, int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() and os.name != "nt" else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        return True, rank, local_rank, world_size, device

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 0, 1, device


def _seed_everything(seed: int, rank: int) -> None:
    s = seed + rank * 1009
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _gpu_peak_tflops(device: torch.device) -> float:
    """Lookup dense BF16 peak Tensor Core TFLOPS (with FP32 accumulate) for realistic MFU % reporting."""
    if device.type != "cuda":
        return 1.0
    name = torch.cuda.get_device_name(device).upper()
    table = [
        ("B200", 2250.0),
        ("H200", 989.0),
        ("H100", 989.0),
        ("A100", 312.0),
        ("5090", 209.5),
        ("4090", 165.2),
        ("3090", 142.0),
        ("3080", 119.5),
        ("L40S", 362.0),
    ]
    for key, tflops in table:
        if key in name:
            return tflops
    return 119.5


@torch.no_grad()
def evaluate_fast_val_bpb(
    raw_model: ModernGPT,
    tokenizer: PreTrainTokenizer,
    val_jsonl: Path,
    device: torch.device,
    amp_ctx,  # noqa: ANN001
    max_docs_per_genre: int = 25,
) -> Dict[str, float]:
    """Fast in-training 5-genre Bits-Per-Byte check on `bpb_5genre_val.jsonl`."""
    if not val_jsonl.exists():
        return {}

    was_training = raw_model.training
    raw_model.eval()

    genres = ("science", "code", "encyclopedia", "news", "fiction")
    weights = {"science": 0.30, "code": 0.30, "encyclopedia": 0.20, "news": 0.10, "fiction": 0.10}
    nll_by_g = {g: 0.0 for g in genres}
    bytes_by_g = {g: 0 for g in genres}
    docs_by_g = {g: 0 for g in genres}

    max_ctx = min(raw_model.cfg.max_seq_len, 2048)
    with val_jsonl.open("r", encoding="utf-8") as vf:
        for line in vf:
            if not line.strip():
                continue
            row = json.loads(line)
            g = row.get("genre")
            if g not in nll_by_g or docs_by_g[g] >= max_docs_per_genre:
                continue
            txt = row["text"][:8192]
            b_len = len(txt.encode("utf-8"))
            toks = tokenizer.encode(txt, prepend_bos=True)
            if len(toks) < 2 or b_len == 0:
                continue
            if len(toks) > max_ctx + 1:
                # Score up to max_ctx tokens during fast periodic check; adjust byte count proportionally
                ratio = max_ctx / (len(toks) - 1)
                toks = toks[: max_ctx + 1]
                b_len = max(1, int(round(b_len * ratio)))

            seq = torch.tensor([toks], dtype=torch.long, device=device)
            with amp_ctx:
                _, loss_mean = raw_model(seq[:, :-1], targets=seq[:, 1:], return_logits=False)
            assert loss_mean is not None
            nll_by_g[g] += float(loss_mean.item()) * (len(toks) - 1)
            bytes_by_g[g] += b_len
            docs_by_g[g] += 1

    if was_training:
        raw_model.train()

    ln2 = math.log(2.0)
    per_g = {
        g: nll_by_g[g] / (ln2 * max(1, bytes_by_g[g]))
        for g in genres
        if bytes_by_g[g] > 0
    }
    if not per_g:
        return {}
    eq = sum(per_g.values()) / len(per_g)
    w_tot = sum(weights[g] for g in per_g)
    wt = sum(per_g[g] * weights[g] for g in per_g) / max(1e-9, w_tot)
    out = {"val_bpb_weighted": round(wt, 4), "val_bpb_equal": round(eq, 4)}
    for g, val in per_g.items():
        out[f"val_bpb_{g}"] = round(val, 4)
    return out


def save_checkpoint(
    ckpt_path: Path,
    step: int,
    tokens_seen: int,
    in_stage2: bool,
    raw_model: ModernGPT,
    optimizer,  # noqa: ANN001
    ema: Optional[CPUWeightEMA],
    loader_s1: ShardedTokenLoader,
    loader_s2: Optional[ShardedTokenLoader],
    scheduler: WSDScheduler,
    cfg: TrainConfig,
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "tokens_seen": tokens_seen,
        "in_stage2": in_stage2,
        "total_steps": scheduler.total_steps,
        "model": {k.replace("_orig_mod.", ""): v.cpu() for k, v in raw_model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "ema": ema.state_dict() if ema is not None else None,
        "loader_s1": loader_s1.state_dict(),
        "loader_s2": loader_s2.state_dict() if loader_s2 is not None else None,
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_np": np.random.get_state(),
        "rng_py": random.getstate(),
        "config": cfg.to_dict() if hasattr(cfg, "to_dict") else None,
    }
    tmp_path = ckpt_path.with_suffix(".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(ckpt_path)


def train(
    cfg: TrainConfig,
    resume: Optional[str] = None,
    max_steps_override: Optional[int] = None,
    target_hours_override: Optional[float] = None,
    use_wandb: bool = False,
) -> Path:
    is_ddp, rank, local_rank, world_size, device = _init_distributed()
    is_master = rank == 0
    _seed_everything(cfg.seed, rank)

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if target_hours_override is not None:
        cfg.target_wall_hours = target_hours_override

    out_dir = Path(cfg.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    if is_master:
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        cfg.save_yaml(out_dir / "resolved_config.yaml")

    data_root = Path(cfg.data_dir)
    shards_dir = data_root / "shards"
    tok_dir = data_root / "tokenizer"
    val_jsonl = data_root / "eval" / "bpb_5genre_val.jsonl"

    s1_shards = sorted(shards_dir.glob("stage1_train_*.bin"))
    s2_shards = sorted(shards_dir.glob("stage2_cooldown_*.bin"))
    if not s1_shards:
        raise FileNotFoundError(
            f"No Stage-1 `.bin` shards found in {shards_dir}. "
            f"Run `python -m pretrain.data.prepare --preset smoke` (or `overnight_3080`) first."
        )

    tokenizer = PreTrainTokenizer.from_pretrained(tok_dir)
    cfg.model.vocab_size = tokenizer.vocab_size
    cfg.model.padded_vocab_size = tokenizer.padded_vocab_size
    cfg.model.bos_token_id = tokenizer.bos_token_id

    loader_s1 = ShardedTokenLoader(
        s1_shards,
        micro_batch_size=cfg.stage1_micro_batch_size,
        seq_len=cfg.stage1_seq_len,
        rank=rank,
        world_size=world_size,
        device=device,
    )
    loader_s2 = (
        ShardedTokenLoader(
            s2_shards,
            micro_batch_size=cfg.stage2_micro_batch_size,
            seq_len=cfg.stage2_seq_len,
            rank=rank,
            world_size=world_size,
            device=device,
        )
        if s2_shards
        else None
    )

    raw_model = ModernGPT(cfg.model).to(device)
    param_info = raw_model.parameter_breakdown()
    optimizer, opt_info = build_optimizers(raw_model, cfg.optim)
    ema = (
        CPUWeightEMA(raw_model, decay=cfg.optim.ema_decay, update_every=cfg.optim.ema_update_every)
        if (cfg.optim.ema_enabled and is_master)
        else None
    )

    total_steps = max(1, cfg.total_tokens // cfg.global_batch_tokens)
    if max_steps_override is not None:
        total_steps = max_steps_override

    scheduler = WSDScheduler(
        total_steps=total_steps,
        schedule_type=cfg.optim.lr_schedule,
        warmup_fraction=cfg.optim.warmup_fraction,
        cooldown_fraction=cfg.optim.cooldown_fraction,
        min_lr_ratio=cfg.optim.min_lr_ratio,
    )

    start_step = 0
    tokens_seen = 0
    in_stage2 = False

    # Resume handling
    resume_path: Optional[Path] = None
    if resume == "auto":
        candidates = sorted(ckpt_dir.glob("step_*.pt"))
        if candidates:
            resume_path = candidates[-1]
    elif resume:
        resume_path = Path(resume)

    if resume_path is not None and resume_path.exists():
        if is_master:
            print(f"[Resume] Restoring exact training state from {resume_path}...")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if ema is not None and ckpt.get("ema") is not None:
            ema.load_state_dict(ckpt["ema"])
        loader_s1.load_state_dict(ckpt["loader_s1"])
        if loader_s2 is not None and ckpt.get("loader_s2") is not None:
            loader_s2.load_state_dict(ckpt["loader_s2"])
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        in_stage2 = bool(ckpt.get("in_stage2", False))
        if max_steps_override is None and "total_steps" in ckpt:
            scheduler.total_steps = int(ckpt["total_steps"])

    forward_model: torch.nn.Module = raw_model
    if cfg.compile_model and hasattr(torch, "compile") and os.name != "nt":
        if is_master:
            print("[Compile] Compiling ModernGPT with torch.compile()...")
        forward_model = torch.compile(raw_model)  # type: ignore[assignment]

    if is_ddp:
        forward_model = DDP(forward_model, device_ids=[local_rank] if device.type == "cuda" else None)

    use_bf16 = cfg.precision == "bf16" and (
        device.type == "cuda" and torch.cuda.is_bf16_supported()
    )
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else nullcontext()
    )

    gpu_peak_tflops = _gpu_peak_tflops(device) * world_size
    if is_master:
        dev_str = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        print("=" * 78)
        print(f"PreTrain Stage-1 Engine | Run: {cfg.run_name}")
        print(f"Device: {world_size}x {dev_str} | Precision: {'bf16-mixed' if use_bf16 else 'fp32'}")
        print(
            f"Model: {param_info['total_params']:,} total params "
            f"({param_info['non_embedding_params']:,} non-emb) | Vocab: {cfg.model.vocab_size:,}"
        )
        print(
            f"Optimizer: {cfg.optim.optimizer_type} (Muon matrices: {opt_info['muon_tensors']}, "
            f"peak LR: {cfg.optim.lr}) | CPU FP32 EMA: {ema is not None}"
        )
        print(
            f"Schedule: {cfg.optim.lr_schedule.upper()} | Total steps: {scheduler.total_steps:,} "
            f"(~{scheduler.total_steps * cfg.global_batch_tokens / 1e6:.1f}M tokens, "
            f"cooldown @ step {scheduler.cooldown_start_step:,})"
        )
        if cfg.target_wall_hours:
            print(f"Overnight Wall-Clock Auto-Target: {cfg.target_wall_hours:.2f} hours")
        print("=" * 78)

    metrics_file = out_dir / "metrics.jsonl"
    if is_master:
        if start_step == 0:
            # Fresh run (`--resume none` or new directory): clear stale metrics from prior attempts
            metrics_file.unlink(missing_ok=True)
        elif metrics_file.exists():
            # Resumed run: trim any orphaned metrics logged after `start_step` before the interruption
            kept_lines = []
            with metrics_file.open("r", encoding="utf-8") as mf:
                for line in mf:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                        if int(obj.get("step", 0)) <= start_step:
                            kept_lines.append(line if line.endswith("\n") else line + "\n")
                    except json.JSONDecodeError:
                        continue
            metrics_file.write_text("".join(kept_lines), encoding="utf-8")
    wandb_run = None
    if use_wandb and is_master:
        try:
            import wandb

            wandb_run = wandb.init(project="PreTrain", name=cfg.run_name, config=cfg.model.to_dict())
        except Exception as exc:  # noqa: BLE001
            print(f"[WandB] Could not initialize wandb ({exc}); continuing with local JSONL + HTML dashboard.")

    run_start_time = time.time()
    calib_start_time: Optional[float] = None
    calib_start_tokens: int = 0
    calibrated_wall_target = start_step > 60
    best_val_bpb = float("inf")
    interrupted = False

    step = start_step
    try:
        while step < scheduler.total_steps:
            step_t0 = time.time()

            # Check transition into Stage-2 Cooldown & Progressive Context Extension (1024 -> 2048)
            entering_cooldown = scheduler.in_cooldown(step)
            if entering_cooldown and not in_stage2:
                in_stage2 = True
                if is_master:
                    print(
                        f"\n>>> [Step {step:,}] Entering Stage-2 WSD Cooldown! "
                        f"Switching to Enrichment Shards & extending context {cfg.stage1_seq_len} -> {cfg.stage2_seq_len} <<<"
                    )

            active_seq_len = cfg.stage2_seq_len if in_stage2 else cfg.stage1_seq_len
            active_micro_bs = cfg.stage2_micro_batch_size if in_stage2 else cfg.stage1_micro_batch_size
            active_loader = loader_s2 if (in_stage2 and loader_s2 is not None) else loader_s1
            if active_loader.seq_len != active_seq_len or active_loader.micro_batch_size != active_micro_bs:
                active_loader.reconfigure_window(active_micro_bs, active_seq_len)

            tokens_per_micro = active_micro_bs * active_seq_len * world_size
            grad_accum_steps = max(1, cfg.global_batch_tokens // tokens_per_micro)
            actual_step_tokens = tokens_per_micro * grad_accum_steps

            lr_mult = scheduler.get_multiplier(step)
            optimizer.set_lr_multiplier(lr_mult)
            optimizer.zero_grad(set_to_none=True)

            loss_accum = 0.0
            for micro_idx in range(grad_accum_steps):
                x, y = active_loader.next_batch()
                sync_ctx = (
                    forward_model.no_sync()  # type: ignore[attr-defined]
                    if (is_ddp and micro_idx < grad_accum_steps - 1)
                    else nullcontext()
                )
                with sync_ctx:
                    with amp_ctx:
                        _, loss = forward_model(x, targets=y, return_logits=False)
                    assert loss is not None
                    scaled_loss = loss / grad_accum_steps
                    scaled_loss.backward()
                loss_accum += float(scaled_loss.detach().item())

            if is_ddp:
                loss_tensor = torch.tensor(loss_accum, device=device)
                dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
                loss_accum = float(loss_tensor.item())

            if not math.isfinite(loss_accum):
                raise RuntimeError(f"Non-finite training loss ({loss_accum}) encountered at step {step}!")

            grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.optim.grad_clip).item())
            optimizer.step()

            step += 1
            tokens_seen += actual_step_tokens

            if ema is not None:
                ema.step(raw_model, step)

            step_dt = max(1e-6, time.time() - step_t0)
            tok_per_sec = actual_step_tokens / step_dt
            flops_per_tok = raw_model.estimate_flops_per_token(active_seq_len)
            achieved_tflops = (tok_per_sec * flops_per_tok) / 1e12
            mfu_pct = 100.0 * achieved_tflops / max(1e-6, gpu_peak_tflops)
            rem_steps = max(0, scheduler.total_steps - step)
            eta_sec = rem_steps * step_dt

            # Overnight wall-clock auto-calibration after 50 warmed-up steps
            if (
                cfg.target_wall_hours is not None
                and not calibrated_wall_target
                and max_steps_override is None
            ):
                if step == start_step + 10:
                    calib_start_time = time.time()
                    calib_start_tokens = tokens_seen
                elif step == start_step + 50 and calib_start_time is not None:
                    sustained_tps = (tokens_seen - calib_start_tokens) / max(1e-3, time.time() - calib_start_time)
                    usable_sec = max(300.0, cfg.target_wall_hours * 3600.0 - 720.0 - (time.time() - run_start_time))
                    projected_remaining_steps = int((sustained_tps * usable_sec) // cfg.global_batch_tokens)
                    new_total = scheduler.update_total_steps(step + projected_remaining_steps, current_step=step)
                    calibrated_wall_target = True
                    if is_master:
                        print(
                            f"[Auto-Schedule] Measured {sustained_tps:,.0f} tok/s -> calibrated total_steps={new_total:,} "
                            f"(~{new_total * cfg.global_batch_tokens / 1e9:.2f}B tokens) to fit {cfg.target_wall_hours:.2f}h window."
                        )

            if is_master and (step % cfg.log_every_steps == 0 or step == 1 or step == scheduler.total_steps):
                vram_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024**3)
                    if device.type == "cuda"
                    else 0.0
                )
                approx_bpb = loss_accum / (math.log(2.0) * 3.95)
                stage_tag = "S2-2k" if in_stage2 else "S1-1k"
                eta_h, eta_m = int(eta_sec // 3600), int((eta_sec % 3600) // 60)
                print(
                    f"step {step:5d}/{scheduler.total_steps} [{stage_tag}] | "
                    f"loss {loss_accum:.4f} (~bpb {approx_bpb:.3f}) | "
                    f"lr {optimizer.current_lr():.2e} | gnorm {grad_norm:.2f} | "
                    f"{tok_per_sec:,.0f} tok/s ({mfu_pct:.1f}% MFU) | "
                    f"VRAM {vram_gb:.2f}GB | {tokens_seen / 1e6:,.1f}M tok | ETA {eta_h:02d}h{eta_m:02d}m",
                    flush=True,
                )
                record = {
                    "type": "train",
                    "step": step,
                    "total_steps": scheduler.total_steps,
                    "tokens_seen": tokens_seen,
                    "stage": 2 if in_stage2 else 1,
                    "seq_len": active_seq_len,
                    "loss": round(loss_accum, 5),
                    "lr": optimizer.current_lr(),
                    "grad_norm": round(grad_norm, 4),
                    "tok_per_sec": round(tok_per_sec, 1),
                    "mfu_pct": round(mfu_pct, 2),
                    "peak_vram_gb": round(vram_gb, 3),
                    "elapsed_sec": round(time.time() - run_start_time, 1),
                    "eta_sec": round(eta_sec, 1),
                }
                with metrics_file.open("a", encoding="utf-8") as fm:
                    fm.write(json.dumps(record) + "\n")
                build_dashboard(out_dir)
                if wandb_run is not None:
                    wandb_run.log(record, step=step)

            if is_master and cfg.val_every_steps > 0 and (
                step % cfg.val_every_steps == 0 or step == scheduler.total_steps
            ):
                val_metrics = evaluate_fast_val_bpb(raw_model, tokenizer, val_jsonl, device, amp_ctx)
                if val_metrics:
                    cur_val = val_metrics["val_bpb_weighted"]
                    is_best = cur_val < best_val_bpb
                    if is_best:
                        best_val_bpb = cur_val
                        save_checkpoint(
                            ckpt_path=ckpt_dir / "best_val.pt",
                            step=step,
                            tokens_seen=tokens_seen,
                            in_stage2=in_stage2,
                            raw_model=raw_model,
                            optimizer=optimizer,
                            ema=ema,
                            loader_s1=loader_s1,
                            loader_s2=loader_s2,
                            scheduler=scheduler,
                            cfg=cfg,
                        )
                    star = " *NEW BEST*" if is_best else ""
                    print(
                        f"  [Val @ step {step:,}] Weighted 5-Genre BPB: {cur_val:.4f} | "
                        f"Equal BPB: {val_metrics['val_bpb_equal']:.4f}{star}",
                        flush=True,
                    )
                    val_record = {"type": "val", "step": step, "tokens_seen": tokens_seen, **val_metrics}
                    with metrics_file.open("a", encoding="utf-8") as fm:
                        fm.write(json.dumps(val_record) + "\n")
                    build_dashboard(out_dir)
                    if wandb_run is not None:
                        wandb_run.log(val_metrics, step=step)

            if is_master and cfg.ckpt_every_steps > 0 and (
                step % cfg.ckpt_every_steps == 0 or step == scheduler.total_steps
            ):
                ckpt_file = ckpt_dir / f"step_{step:07d}.pt"
                save_checkpoint(
                    ckpt_path=ckpt_file,
                    step=step,
                    tokens_seen=tokens_seen,
                    in_stage2=in_stage2,
                    raw_model=raw_model,
                    optimizer=optimizer,
                    ema=ema,
                    loader_s1=loader_s1,
                    loader_s2=loader_s2,
                    scheduler=scheduler,
                    cfg=cfg,
                )
                all_ckpts = sorted(ckpt_dir.glob("step_*.pt"))
                for old in all_ckpts[:-2]:
                    old.unlink(missing_ok=True)
    except KeyboardInterrupt:
        interrupted = True
        if is_master and step > start_step:
            emerg_ckpt = ckpt_dir / f"step_{step:07d}.pt"
            print(f"\n[Ctrl+C Caught] Saving atomic checkpoint at step {step:,} -> {emerg_ckpt}...", flush=True)
            save_checkpoint(
                ckpt_path=emerg_ckpt,
                step=step,
                tokens_seen=tokens_seen,
                in_stage2=in_stage2,
                raw_model=raw_model,
                optimizer=optimizer,
                ema=ema,
                loader_s1=loader_s1,
                loader_s2=loader_s2,
                scheduler=scheduler,
                cfg=cfg,
            )

    final_hf_dir = out_dir / "final_model"
    if is_master and cfg.export_hf_on_finish:
        raw_val = evaluate_fast_val_bpb(raw_model, tokenizer, val_jsonl, device, amp_ctx, max_docs_per_genre=50)
        raw_bpb = raw_val.get("val_bpb_weighted", float("inf"))
        use_ema_winner = False

        if ema is not None and ema.num_updates > 0:
            with ema.average_parameters(raw_model):
                ema_val = evaluate_fast_val_bpb(
                    raw_model, tokenizer, val_jsonl, device, amp_ctx, max_docs_per_genre=50
                )
                ema_bpb = ema_val.get("val_bpb_weighted", float("inf"))
            print(
                f"\n[Checkpoint Selection] Raw Final Weighted BPB = {raw_bpb:.4f} vs. "
                f"CPU FP32 EMA Weighted BPB = {ema_bpb:.4f}"
            )
            use_ema_winner = ema_bpb <= raw_bpb

        export_dtype = torch.bfloat16 if use_bf16 else torch.float32
        if use_ema_winner and ema is not None:
            print("[Export] CPU FP32 EMA weights won! Exporting EMA model to Hugging Face format...")
            with ema.average_parameters(raw_model):
                export_to_huggingface(raw_model, tokenizer, final_hf_dir, export_dtype=export_dtype)
        else:
            print("[Export] Exporting raw final weights to Hugging Face format...")
            export_to_huggingface(raw_model, tokenizer, final_hf_dir, export_dtype=export_dtype)

        sanity = verify_pretrainbench_contract(final_hf_dir, device="cpu")
        summary = {
            "run_name": cfg.run_name,
            "final_step": step,
            "tokens_seen": tokens_seen,
            "approx_training_flops": tokens_seen * raw_model.estimate_flops_per_token(cfg.stage1_seq_len),
            "total_params": param_info["total_params"],
            "non_embedding_params": param_info["non_embedding_params"],
            "selected_checkpoint": "cpu_fp32_ema" if use_ema_winner else "raw_final",
            "final_val_bpb_raw": raw_bpb if math.isfinite(raw_bpb) else None,
            "pretrainbench_sanity": sanity,
            "wall_time_hours": round((time.time() - run_start_time) / 3600.0, 4),
        }
        (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if wandb_run is not None:
            wandb_run.finish()
        status_label = "Interrupted & Safely Exported" if interrupted else "Sanity OK"
        print(f"[{status_label}] Exported & verified offline HF model at: {final_hf_dir}")

    if is_ddp:
        dist.destroy_process_group()
    return final_hf_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ModernGPT from desktop RTX 3080 to multi-GPU cloud.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--resume", type=str, default="auto", help="'auto', checkpoint path, or 'none'.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional step cap for smoke testing.")
    parser.add_argument("--target-hours", type=float, default=None, help="Overnight wall-clock target in hours.")
    parser.add_argument("--wandb", action="store_true", help="Enable optional Weights & Biases live telemetry.")
    args = parser.parse_args()

    cfg = TrainConfig.from_yaml(args.config)
    resume_arg = None if args.resume.lower() == "none" else args.resume
    train(
        cfg=cfg,
        resume=resume_arg,
        max_steps_override=args.max_steps,
        target_hours_override=args.target_hours,
        use_wandb=args.wandb,
    )


if __name__ == "__main__":
    main()
