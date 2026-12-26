"""Shared PyTorch training, checkpointing, AMP, EarlyStopping, and prediction utilities."""
from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.step2.config import Step2Config
from src.step2.dataset import DayAheadWindowDataset, Step1Bundle
from src.step2.losses_and_metrics import PinballLoss, compute_metrics, postprocess_forecasts


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict_torch_model(
    model: nn.Module,
    loader: DataLoader,
    x_stat_t: torch.Tensor,
    y_mean_t: torch.Tensor,
    y_std_t: torch.Tensor,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference returning post-processed (p50, p90, y_true) in raw passenger scale."""
    model.eval()
    p50_all, p90_all, y_all, c_all = [], [], [], []
    for batch in loader:
        x_hist = batch["x_hist"].to(device, non_blocking=True)
        x_fut = batch["x_fut"].to(device, non_blocking=True)
        y_anchor = batch["y_anchor"].to(device, non_blocking=True)
        p50, p90 = model(x_hist, x_fut, x_stat_t, y_anchor, y_mean_t, y_std_t)
        p50_all.append(p50.float().cpu().numpy())
        p90_all.append(p90.float().cpu().numpy())
        y_all.append(batch["y_true"].numpy())
        c_all.append(batch["closed_mask"].numpy())

    p50_np = np.concatenate(p50_all, axis=0)
    p90_np = np.concatenate(p90_all, axis=0)
    y_np = np.concatenate(y_all, axis=0)
    c_np = np.concatenate(c_all, axis=0)
    p50_pp, p90_pp = postprocess_forecasts(p50_np, p90_np, closed_mask=c_np)
    return p50_pp, p90_pp, y_np


def train_torch_model(
    name: str,
    model: nn.Module,
    bundle: Step1Bundle,
    cfg: Step2Config,
    train_origins: np.ndarray,
    val_origins: np.ndarray,
    test_origins: np.ndarray,
    device: torch.device,
    max_epochs: int | None = None,
    patience: int | None = None,
    batch_size: int | None = None,
    checkpoint_path: Path | None = None,
    verbose: bool = True,
) -> Dict[str, object]:
    """Train a PyTorch quantile model with EarlyStopping, ReduceLROnPlateau, and AMP."""
    bs = batch_size if batch_size is not None else cfg.batch_size
    epochs = max_epochs if max_epochs is not None else cfg.max_epochs
    pat = patience if patience is not None else cfg.patience
    use_amp = bool(cfg.use_amp and device.type == "cuda")

    tr_ds = DayAheadWindowDataset(bundle, train_origins, cfg.lookback, cfg.horizon)
    va_ds = DayAheadWindowDataset(bundle, val_origins, cfg.lookback, cfg.horizon)
    te_ds = DayAheadWindowDataset(bundle, test_origins, cfg.lookback, cfg.horizon)

    pin = device.type == "cuda"
    tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=cfg.num_workers, pin_memory=pin)
    va_loader = DataLoader(va_ds, batch_size=cfg.eval_batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin)
    te_loader = DataLoader(te_ds, batch_size=cfg.eval_batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin)

    model = model.to(device)
    x_stat_t = torch.tensor(bundle.X_stat_scaled, dtype=torch.float32, device=device)
    y_mean_t = torch.tensor(bundle.y_mean, dtype=torch.float32, device=device)
    y_std_t = torch.tensor(bundle.y_std, dtype=torch.float32, device=device)

    criterion = PinballLoss(cfg.quantiles)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, pat // 3), min_lr=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad_epochs = 0
    history_rows = []
    t_total = time.time()

    n_params = count_parameters(model)
    if verbose:
        print(f"[{name}] device={device}, params={n_params:,}, train_win={len(tr_ds)}, val_days={len(va_ds)}, bs={bs}, amp={use_amp}")

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        n_batches = 0

        for batch in tr_loader:
            x_hist = batch["x_hist"].to(device, non_blocking=True)
            x_fut = batch["x_fut"].to(device, non_blocking=True)
            y_anchor = batch["y_anchor"].to(device, non_blocking=True)
            y_true = batch["y_true"].to(device, non_blocking=True)
            active = ~batch["closed_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                p50, p90 = model(x_hist, x_fut, x_stat_t, y_anchor, y_mean_t, y_std_t)
            # Compute Pinball loss in float32 for numerical stability
            loss = criterion(p50.float(), p90.float(), y_true.float(), active_mask=active)
            if not torch.isfinite(loss):
                raise RuntimeError(f"[{name}] Non-finite training loss detected at epoch {epoch}!")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += float(loss.item())
            n_batches += 1

        train_loss = tr_loss_sum / max(1, n_batches)

        # Validation in float32 raw scale
        model.eval()
        va_loss_sum = 0.0
        va_batches = 0
        va_p50_l, va_p90_l, va_y_l, va_c_l = [], [], [], []
        with torch.no_grad():
            for batch in va_loader:
                x_hist = batch["x_hist"].to(device, non_blocking=True)
                x_fut = batch["x_fut"].to(device, non_blocking=True)
                y_anchor = batch["y_anchor"].to(device, non_blocking=True)
                y_true = batch["y_true"].to(device, non_blocking=True)
                c_mask = batch["closed_mask"].to(device, non_blocking=True)
                p50, p90 = model(x_hist, x_fut, x_stat_t, y_anchor, y_mean_t, y_std_t)
                v_loss = criterion(p50.float(), p90.float(), y_true.float(), active_mask=~c_mask)
                va_loss_sum += float(v_loss.item())
                va_batches += 1
                va_p50_l.append(p50.float().cpu().numpy())
                va_p90_l.append(p90.float().cpu().numpy())
                va_y_l.append(batch["y_true"].numpy())
                va_c_l.append(batch["closed_mask"].numpy())

        val_loss = va_loss_sum / max(1, va_batches)
        va_p50_np = np.concatenate(va_p50_l, axis=0)
        va_p90_np = np.concatenate(va_p90_l, axis=0)
        va_y_np = np.concatenate(va_y_l, axis=0)
        va_c_np = np.concatenate(va_c_l, axis=0)
        va_p50_pp, va_p90_pp = postprocess_forecasts(va_p50_np, va_p90_np, closed_mask=va_c_np)
        vm = compute_metrics(va_y_np, va_p50_pp, va_p90_pp, active_mask=~va_c_np)

        scheduler.step(val_loss)
        lr_now = float(optimizer.param_groups[0]["lr"])
        ep_sec = time.time() - ep_t0

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_mae": vm["mae"],
                "val_wape_pct": vm["wape_pct"],
                "val_pinball_p50": vm["pinball_p50"],
                "val_pinball_p90": vm["pinball_p90"],
                "val_p90_cov_active_pct": vm["p90_cov_active_pct"],
                "lr": lr_now,
                "epoch_sec": round(ep_sec, 2),
            }
        )

        improved = val_loss < best_val_loss - 1e-4
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_state, checkpoint_path)
        else:
            bad_epochs += 1

        if verbose:
            mark = " *" if improved else ""
            print(
                f"  ep {epoch:02d}/{epochs} | tr={train_loss:.3f} | va={val_loss:.3f} | "
                f"wape={vm['wape_pct']:.2f}% | cov90={vm['p90_cov_active_pct']:.1f}% | "
                f"lr={lr_now:.1e} | {ep_sec:.1f}s{mark}"
            )
        if bad_epochs >= pat:
            if verbose:
                print(f"[{name}] Early stopping at epoch {epoch} (best={best_epoch}, val_loss={best_val_loss:.4f})")
            break

    model.load_state_dict(best_state)
    val_p50, val_p90, _ = predict_torch_model(model, va_loader, x_stat_t, y_mean_t, y_std_t, device)
    test_p50, test_p90, _ = predict_torch_model(model, te_loader, x_stat_t, y_mean_t, y_std_t, device)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0
    )

    return {
        "name": name,
        "params": n_params,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "history": pd.DataFrame(history_rows),
        "val_p50": val_p50,
        "val_p90": val_p90,
        "test_p50": test_p50,
        "test_p90": test_p90,
        "peak_vram_mb": peak_vram_mb,
        "runtime_sec": round(time.time() - t_total, 2),
        "model": model,
    }
