"""
Train the forecaster and measure it against reference baselines.

A temperature prediction is only interesting if it beats the obvious guesses, so
this script always reports three baselines alongside the network:

  CLIMATOLOGY        "it will be normal for the date"   (anomaly = 0)
  PERSISTENCE        "it will be like today"            (anomaly = today's)
  DAMPED PERSISTENCE today's anomaly, shrunk toward normal by a factor fitted
                     on the training set -- a surprisingly strong baseline
  RIDGE              linear regression on the same inputs the network sees,
                     which separates "the features are informative" from
                     "the nonlinearity is doing something"

Scores are MAE and RMSE in degrees F, plus a SKILL score: the percentage
reduction in RMSE relative to climatology (0% = no better than guessing the
seasonal normal, 100% = perfect).

Usage:
    python train.py                  # train the 5-model ensemble, full report
    python train.py --epochs 60      # quick run
    python train.py --ensemble 1     # single model
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config
import dataset as ds
from model import WeatherGRU, count_parameters


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def scores(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """MAE and RMSE per target and overall. pred/truth are (n, 2) anomalies."""
    err = pred - truth
    out = {}
    for i, name in enumerate(config.TARGETS):
        out[f"mae_{name}"] = float(np.abs(err[:, i]).mean())
        out[f"rmse_{name}"] = float(np.sqrt((err[:, i] ** 2).mean()))
    out["mae"] = float(np.abs(err).mean())
    out["rmse"] = float(np.sqrt((err ** 2).mean()))
    return out


def report_table(rows: list[tuple[str, dict]], clim_rmse: float) -> str:
    hdr = (f"{'model':<22} {'MAE':>6} {'RMSE':>6} │ "
           f"{'MAE_hi':>7} {'RMSE_hi':>7} {'MAE_lo':>7} {'RMSE_lo':>7} │ {'skill':>6}")
    lines = [hdr, "─" * len(hdr)]
    for name, s in rows:
        skill = 100.0 * (1.0 - s["rmse"] / clim_rmse)
        lines.append(
            f"{name:<22} {s['mae']:6.2f} {s['rmse']:6.2f} │ "
            f"{s['mae_TMAX']:7.2f} {s['rmse_TMAX']:7.2f} "
            f"{s['mae_TMIN']:7.2f} {s['rmse_TMIN']:7.2f} │ {skill:5.1f}%")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def fit_damping(persist_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Per-target least-squares factor a minimising ||a*persistence - truth||."""
    a = np.empty(persist_train.shape[1])
    for i in range(persist_train.shape[1]):
        p, t = persist_train[:, i], y_train[:, i]
        a[i] = float((p @ t) / (p @ p))
    return a


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float = 30.0) -> np.ndarray:
    """Closed-form ridge regression on flattened windows, with a bias column."""
    A = np.concatenate([X.reshape(len(X), -1), np.ones((len(X), 1))], axis=1)
    n_f = A.shape[1]
    P = np.eye(n_f) * lam
    P[-1, -1] = 0.0                      # never penalise the intercept
    return np.linalg.solve(A.T @ A + P, A.T @ y)


def apply_ridge(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    A = np.concatenate([X.reshape(len(X), -1), np.ones((len(X), 1))], axis=1)
    return A @ W


def tune_ridge(splits: ds.Splits,
               lambdas=(1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5),
               verbose: bool = True) -> tuple[np.ndarray, float, float]:
    """Fit ridge on train, pick the penalty on validation.

    Returns (coefficients, best lambda, best validation RMSE). The chosen
    solution becomes both a reported baseline and the frozen linear core of the
    network, so the penalty is selected honestly on the validation split.
    """
    best = (None, None, float("inf"))
    for lam in lambdas:
        W = fit_ridge(splits.X["train"], splits.y["train"], lam=lam)
        rmse = float(np.sqrt(((apply_ridge(W, splits.X["val"])
                               - splits.y["val"]) ** 2).mean()))
        if verbose:
            print(f"    lambda {lam:>9.0f}  val RMSE {rmse:.4f}"
                  + ("   <-- best so far" if rmse < best[2] else ""))
        if rmse < best[2]:
            best = (W, lam, rmse)
    return best


# --------------------------------------------------------------------------- #
# Training one network
# --------------------------------------------------------------------------- #
def train_one(splits: ds.Splits, hp: config.HParams, seed: int,
              device: torch.device, quiet: bool = False,
              ridge_W: np.ndarray | None = None) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xtr = torch.from_numpy(splits.X["train"])
    ytr = torch.from_numpy(splits.y["train"])
    Xva = torch.from_numpy(splits.X["val"]).to(device)
    yva = torch.from_numpy(splits.y["val"]).to(device)

    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=hp.batch_size,
                        shuffle=True, drop_last=False)

    net = WeatherGRU(Xtr.shape[-1], hp.hidden, hp.layers, hp.dropout,
                     hp.head_hidden, len(config.TARGETS),
                     lookback=Xtr.shape[1], skip=hp.skip).to(device)

    # Install the closed-form linear solution and freeze it. The network now
    # starts out exactly equal to the ridge regression, so the recurrent part
    # has only the nonlinear residual left to learn.
    if hp.skip and ridge_W is not None:
        # float32: the ridge system is solved in double precision, but Apple's
        # MPS backend has no float64.
        W = torch.from_numpy(np.ascontiguousarray(ridge_W[:-1], dtype=np.float32))
        b = torch.from_numpy(np.ascontiguousarray(ridge_W[-1], dtype=np.float32))
        net.load_linear(W.to(device), b.to(device), freeze=True)

    opt = torch.optim.AdamW(net.param_groups(hp.weight_decay, hp.skip_weight_decay),
                            lr=hp.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=hp.lr, total_steps=hp.epochs * max(1, len(loader)), pct_start=0.15)

    # SmoothL1 (Huber) rather than plain MSE: temperature records contain a few
    # genuine extremes, and squared error would let those few days dominate the
    # gradient. Huber is quadratic for small errors and linear for large ones.
    loss_fn = nn.SmoothL1Loss(beta=hp.huber_beta)

    best = {"val_rmse": float("inf"), "epoch": -1, "state": None}
    history = []

    for epoch in range(hp.epochs):
        net.train()
        tot, nb = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if hp.noise_std > 0:
                # Jitter the inputs. This is a regularizer, and it specifically
                # prepares the model for prediction time, when the last few days
                # are reconstructed from live observations and are slightly
                # noisier than the archived training values.
                xb = xb + torch.randn_like(xb) * hp.noise_std
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item(); nb += 1

        net.eval()
        with torch.no_grad():
            pv = net(Xva)
            val_rmse = torch.sqrt(((pv - yva) ** 2).mean()).item()
            val_mae = (pv - yva).abs().mean().item()
        history.append({"epoch": epoch, "train_loss": tot / nb,
                        "val_rmse": val_rmse, "val_mae": val_mae})

        if val_rmse < best["val_rmse"] - 1e-4:
            best = {"val_rmse": val_rmse, "val_mae": val_mae, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}}

        if not quiet and (epoch % 20 == 0 or epoch == hp.epochs - 1):
            print(f"    epoch {epoch:3d}  train {tot/nb:6.3f}  "
                  f"val RMSE {val_rmse:6.3f}  (best {best['val_rmse']:6.3f} @ {best['epoch']})")

        if epoch - best["epoch"] >= hp.patience:
            if not quiet:
                print(f"    early stop at epoch {epoch} "
                      f"(no improvement for {hp.patience} epochs)")
            break

    net.load_state_dict(best["state"])
    net.eval()
    return net, {"best_epoch": best["epoch"], "val_rmse": best["val_rmse"],
                 "history": history}


@torch.no_grad()
def predict_np(net: nn.Module, X: np.ndarray, device: torch.device,
               batch: int = 1024) -> np.ndarray:
    net.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device)
        out.append(net(xb).cpu().numpy())
    return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=config.HP.epochs)
    ap.add_argument("--ensemble", type=int, default=config.HP.ensemble)
    ap.add_argument("--hidden", type=int, default=config.HP.hidden)
    ap.add_argument("--layers", type=int, default=config.HP.layers)
    ap.add_argument("--dropout", type=float, default=config.HP.dropout)
    ap.add_argument("--lr", type=float, default=config.HP.lr)
    ap.add_argument("--lookback", type=int, default=config.LOOKBACK)
    ap.add_argument("--horizon", type=int, default=config.HORIZON)
    ap.add_argument("--noise-std", type=float, default=config.HP.noise_std)
    ap.add_argument("--weight-decay", type=float, default=config.HP.weight_decay)
    ap.add_argument("--skip-weight-decay", type=float,
                    default=config.HP.skip_weight_decay)
    ap.add_argument("--no-skip", action="store_true",
                    help="train without the linear shortcut path")
    ap.add_argument("--elements", default=",".join(config.DEFAULT_ELEMENTS),
                    help="comma-separated GHCN elements to use as features")
    ap.add_argument("--start", default=f"{config.START_YEAR}-01-01",
                    help="first date of the record to use (YYYY-MM-DD)")
    ap.add_argument("--stations", default="all", choices=["all", "local"],
                    help="use the full network or only the 10 local stations")
    ap.add_argument("--out", default=str(config.MODEL_PATH))
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    args = ap.parse_args()

    hp = config.HParams(hidden=args.hidden, layers=args.layers, dropout=args.dropout,
                        lr=args.lr, epochs=args.epochs, ensemble=args.ensemble,
                        noise_std=args.noise_std, weight_decay=args.weight_decay,
                        skip=not args.no_skip,
                        skip_weight_decay=args.skip_weight_decay)
    elements = tuple(e.strip().upper() for e in args.elements.split(",") if e.strip())
    station_keys = config.LOCAL_KEYS if args.stations == "local" else config.ALL_KEYS

    device = torch.device("cpu") if args.cpu else torch.device(
        "mps" if torch.backends.mps.is_available() else
        "cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 78)
    print("Atlanta +3 day high/low temperature forecaster")
    print("=" * 78)
    print(f"device: {device}")
    splits = ds.prepare(lookback=args.lookback, horizon=args.horizon,
                        elements=elements, start=args.start,
                        station_keys=station_keys)
    n_feat = splits.X["train"].shape[-1]

    # ---------------- baselines ---------------- #
    clim_rmse_test = float(np.sqrt((splits.y["test"] ** 2).mean()))
    damp = fit_damping(splits.persistence["train"], splits.y["train"])

    print("\nfitting the linear core (ridge), penalty chosen on validation:")
    ridge_W, ridge_lam, ridge_val = tune_ridge(splits)
    print(f"  chosen lambda {ridge_lam:.0f}, validation RMSE {ridge_val:.3f} F")

    base_rows = [
        ("climatology", scores(np.zeros_like(splits.y["test"]), splits.y["test"])),
        ("persistence", scores(splits.persistence["test"], splits.y["test"])),
        ("damped persistence", scores(splits.persistence["test"] * damp, splits.y["test"])),
        (f"ridge, lambda={ridge_lam:.0f}",
         scores(apply_ridge(ridge_W, splits.X["test"]), splits.y["test"])),
    ]
    print(f"\ndamping factors fitted on train: "
          f"TMAX {damp[0]:.3f}, TMIN {damp[1]:.3f}")

    # ---------------- the network ---------------- #
    _probe = WeatherGRU(n_feat, hp.hidden, hp.layers, hp.dropout, hp.head_hidden,
                        len(config.TARGETS), lookback=args.lookback, skip=hp.skip)
    print(f"\nmodel: GRU hidden={hp.hidden} layers={hp.layers} "
          f"dropout={hp.dropout}, linear skip={hp.skip} "
          f"-> {count_parameters(_probe):,} params")
    print(f"training an ensemble of {hp.ensemble} model(s), up to {hp.epochs} epochs each\n")

    nets, metas = [], []
    t0 = time.time()
    for k in range(hp.ensemble):
        seed = hp.seed + 1000 * k
        print(f"  [model {k + 1}/{hp.ensemble}] seed={seed}")
        net, meta = train_one(splits, hp, seed, device, ridge_W=ridge_W)
        nets.append(net); metas.append(meta)
        print(f"    -> best val RMSE {meta['val_rmse']:.3f} F "
              f"at epoch {meta['best_epoch']}")
    train_secs = time.time() - t0
    print(f"\ntotal training time: {train_secs:.1f}s")

    # Ensemble prediction = mean of members. Averaging independently-initialised
    # models cancels part of each one's random error and is reliably better than
    # any single member.
    preds = {sp: np.mean([predict_np(n, splits.X[sp], device) for n in nets], axis=0)
             for sp in splits.X}

    net_rows = []
    if hp.ensemble > 1:
        single = predict_np(nets[0], splits.X["test"], device)
        net_rows.append(("neural net (1 model)", scores(single, splits.y["test"])))
    net_rows.append((f"NEURAL NET (ens of {hp.ensemble})",
                     scores(preds["test"], splits.y["test"])))

    print("\n" + "=" * 78)
    print(f"HELD-OUT TEST SET  ({splits.target_dates['test'].min().date()} .. "
          f"{splits.target_dates['test'].max().date()}, "
          f"{len(splits.y['test']):,} days)")
    print("=" * 78)
    print(report_table(base_rows + net_rows, clim_rmse_test))
    print("\n(skill = % reduction in RMSE vs. climatology; errors in degrees F)")

    print("\nvalidation set, for reference:")
    clim_rmse_val = float(np.sqrt((splits.y["val"] ** 2).mean()))
    print(report_table([("NEURAL NET (ensemble)", scores(preds["val"], splits.y["val"]))],
                       clim_rmse_val))

    # ---------------- residual spread, for prediction intervals ---------------- #
    resid = preds["val"] - splits.y["val"]
    resid_std = resid.std(axis=0)
    resid_bias = resid.mean(axis=0)
    print(f"\nvalidation residuals: bias TMAX {resid_bias[0]:+.2f} F, "
          f"TMIN {resid_bias[1]:+.2f} F;  std TMAX {resid_std[0]:.2f} F, "
          f"TMIN {resid_std[1]:.2f} F")

    # ---------------- save ---------------- #
    ckpt = {
        "format": 2,
        "state_dicts": [{k: v.cpu() for k, v in n.state_dict().items()} for n in nets],
        "n_features": n_feat,
        "hparams": vars(hp),
        "lookback": args.lookback,
        "horizon": args.horizon,
        "scaler_mean": splits.mean,
        "scaler_std": splits.std,
        "climatology": splits.clim.to_dict(),
        "feature_names": splits.feature_names,
        "station_keys": list(splits.station_keys),
        "column_medians": splits.info["column_medians"],
        "stations": [s.key for s in config.STATIONS],
        "elements": list(elements),
        "start": args.start,
        "data_info": splits.info,
        "targets": list(config.TARGETS),
        "resid_std": resid_std,
        "resid_bias": resid_bias,
        "ridge_lambda": float(ridge_lam),
        "ridge_val_rmse": float(ridge_val),
        "test_scores": scores(preds["test"], splits.y["test"]),
        "val_scores": scores(preds["val"], splits.y["val"]),
        "baselines": {n: s for n, s in base_rows},
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_seconds": train_secs,
        "data_end": str(splits.target_dates["test"].max().date()),
    }
    torch.save(ckpt, args.out)
    print(f"\nsaved model -> {args.out}")

    # Name the report after the model, so training a second variant (say
    # --horizon 4) does not overwrite the first one's record.
    stem = pathlib.Path(args.out).stem
    log = config.ARTIFACT_DIR / f"training_report_{stem}.json"
    log.write_text(json.dumps({
        "trained_at": ckpt["trained_at"],
        "device": str(device),
        "train_seconds": train_secs,
        "hparams": vars(hp),
        "lookback": args.lookback, "horizon": args.horizon,
        "n_features": n_feat,
        "elements": list(elements), "start": args.start,
        "stations": args.stations, "n_stations": len(station_keys),
        "windows": {k: int(len(v)) for k, v in splits.X.items()},
        "test_scores": ckpt["test_scores"],
        "val_scores": ckpt["val_scores"],
        "baselines": {n: s for n, s in base_rows},
        "per_model_val_rmse": [m["val_rmse"] for m in metas],
        "ridge_lambda": float(ridge_lam), "ridge_val_rmse": float(ridge_val),
        "resid_std": resid_std.tolist(), "resid_bias": resid_bias.tolist(),
    }, indent=2, default=float))
    print(f"saved report -> {log}")


if __name__ == "__main__":
    main()
