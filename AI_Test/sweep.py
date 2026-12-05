"""
Hyperparameter / data-configuration search, scored on the VALIDATION split.

Model selection must never look at the test set, so every number this script
prints is validation performance. Only the single configuration chosen here is
afterwards run against the held-out test set by `train.py`.

Each trial trains one model (not an ensemble) with a short epoch budget, which
is enough to rank configurations even though the final model trains longer.

Usage:
    python sweep.py --stage data      # which variables / how much history
    python sweep.py --stage arch      # network size and regularization
    python sweep.py --stage final     # confirm the chosen config
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np
import torch

import config
import dataset as ds
from train import (apply_ridge, fit_damping, fit_ridge, predict_np,
                   scores, train_one, tune_ridge)

# Element sets worth comparing. Wind only exists from 1996, so richer features
# cost training years -- the central trade-off for this dataset.
# Note on start dates: Huntsville's record begins 1958 and Greer's 1962, so
# 1964-01-01 is the earliest date on which all ten stations report. Starting
# earlier would mean inventing data for the missing stations.
ELEMENT_SETS = {
    "temp only":            (("TMAX", "TMIN"), "1965-01-01"),
    "temp+precip":          (("TMAX", "TMIN", "PRCP"), "1965-01-01"),
    "pressure only":        (("PMSL",), "1965-01-01"),
    "temp+precip+pressure": (("TMAX", "TMIN", "PRCP", "PMSL"), "1965-01-01"),
    "+wind (1996 only)":    (("TMAX", "TMIN", "PRCP", "PMSL",
                              "AWND", "WSF2", "WDF2"), "1996-01-01"),
    # Middle ground: mean wind speed starts in 1984, a decade before the
    # gust/direction fields, so this keeps half again as much history.
    "+mean wind (1984)":    (("TMAX", "TMIN", "PRCP", "PMSL", "AWND"),
                             "1984-01-01"),
}


LOOKBACKS = (7, 14)


def run_trial(splits: ds.Splits, hp: config.HParams, device, seeds=(1337,),
              ridge_W=None) -> dict:
    """Train `len(seeds)` models and return averaged validation scores."""
    preds, per_seed = [], []
    for sd in seeds:
        net, meta = train_one(splits, hp, sd, device, quiet=True, ridge_W=ridge_W)
        p = predict_np(net, splits.X["val"], device)
        preds.append(p)
        per_seed.append(float(np.sqrt(((p - splits.y["val"]) ** 2).mean())))
    ens = np.mean(preds, axis=0)
    s = scores(ens, splits.y["val"])
    s["per_seed_rmse"] = per_seed
    s["n_train"] = int(len(splits.X["train"]))
    s["n_features"] = int(splits.X["train"].shape[-1])
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage",
                    choices=["stations", "data", "arch", "skip", "residual"],
                    default="data")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seeds", type=int, default=1)
    args = ap.parse_args()

    device = torch.device("cpu")
    clim_rmse = None
    results = []

    def show(label: str, s: dict) -> None:
        skill = 100.0 * (1.0 - s["rmse"] / clim_rmse)
        print(f"  {label:<44} val RMSE {s['rmse']:6.3f}  MAE {s['mae']:5.3f}  "
              f"skill {skill:5.1f}%   (n_train {s['n_train']:,}, feat {s['n_features']})")
        results.append({"label": label, **s, "skill": skill})

    t0 = time.time()

    if args.stage == "residual":
        # With the linear core frozen, the GRU is only fitting the residual.
        # The default learning rate overfits that residual within one epoch,
        # so this searches for a pace at which it learns something real.
        key = ("temp+precip+pressure" if config.PRESSURE_CSV.exists()
               else "temp+precip")
        els, start = ELEMENT_SETS[key]
        sp = ds.prepare(elements=els, start=start, lookback=config.LOOKBACK,
                        station_keys=config.ALL_KEYS, verbose=True)
        clim_rmse = float(np.sqrt((sp.y["val"] ** 2).mean()))
        print(f"\nSTAGE 4 -- residual learning rate  ('{key}')\n")
        ridge_W, lam, ridge_val = tune_ridge(sp, verbose=False)
        print(f"  frozen linear core: lambda {lam:.0f}, "
              f"val RMSE {ridge_val:.4f}  <-- the floor to beat\n")

        for lr, drop, noise, wd in [
            (2e-3, 0.3, 0.05, 1e-2),
            (5e-4, 0.3, 0.05, 1e-2),
            (2e-4, 0.3, 0.05, 1e-2),
            (5e-5, 0.3, 0.05, 1e-2),
            (2e-4, 0.5, 0.10, 1e-2),
            (2e-4, 0.5, 0.20, 1e-1),
            (5e-5, 0.5, 0.20, 1e-1),
        ]:
            hp = config.HParams(hidden=64, layers=1, dropout=drop, lr=lr,
                                weight_decay=wd, noise_std=noise,
                                epochs=args.epochs, patience=20, ensemble=1,
                                skip=True)
            s_n = run_trial(sp, hp, device, seeds=range(1337, 1337 + args.seeds),
                            ridge_W=ridge_W)
            gain = ridge_val - s_n["rmse"]
            show(f"lr={lr:g} drop={drop} noise={noise} wd={wd:g} "
                 f"(gain {gain:+.4f})", s_n)

    elif args.stage == "skip":
        key = ("temp+precip+pressure" if config.PRESSURE_CSV.exists()
               else "temp+precip")
        els, start = ELEMENT_SETS[key]
        sp = ds.prepare(elements=els, start=start, lookback=config.LOOKBACK,
                        station_keys=config.ALL_KEYS, verbose=True)
        clim_rmse = float(np.sqrt((sp.y["val"] ** 2).mean()))
        print(f"\nSTAGE 3 -- the linear shortcut path  ('{key}', "
              f"climatology val RMSE {clim_rmse:.3f})\n")

        # Where ridge regression alone lands, for reference.
        best_ridge = None
        for lam in (1e3, 1e4, 1e5):
            W = fit_ridge(sp.X["train"], sp.y["train"], lam=lam)
            s_r = scores(apply_ridge(W, sp.X["val"]), sp.y["val"])
            s_r["n_train"] = int(len(sp.X["train"]))
            s_r["n_features"] = int(sp.X["train"].shape[-1])
            show(f"[reference] ridge lambda={lam:g}", s_r)
            if best_ridge is None or s_r["rmse"] < best_ridge:
                best_ridge = s_r["rmse"]
        print()

        for skip, swd in [(False, 0.0), (True, 0.1), (True, 0.3), (True, 1.0),
                          (True, 3.0), (True, 10.0), (True, 30.0)]:
            hp = config.HParams(hidden=64, layers=1, dropout=0.3,
                                weight_decay=1e-2, epochs=args.epochs,
                                patience=15, ensemble=1,
                                skip=skip, skip_weight_decay=swd)
            label = ("GRU only (no skip)" if not skip
                     else f"GRU + skip, skip wd={swd:g}")
            show(label, run_trial(sp, hp, device,
                                  seeds=range(1337, 1337 + args.seeds)))
        print(f"\n  best ridge-only val RMSE was {best_ridge:.3f} — the GRU+skip "
              f"model should beat it.")

    elif args.stage == "stations":
        print("STAGE 0 -- does the wider upstream network help?\n"
              "A 3-day forecast needs to see weather that is still 3 days away,\n"
              "so this compares the 10 local stations against the full network.\n")
        hp = config.HParams(hidden=64, layers=1, dropout=0.3, weight_decay=1e-3,
                            epochs=args.epochs, patience=15, ensemble=1)
        networks = {
            "local only (10 stn)": config.LOCAL_KEYS,
            "local + upstream (36 stn)": config.ALL_KEYS,
        }
        for label, keys in networks.items():
            for lookback in (7, 14):
                sp = ds.prepare(elements=("TMAX", "TMIN", "PRCP"),
                                start="1965-01-01", lookback=lookback,
                                station_keys=keys, verbose=False)
                clim_rmse = float(np.sqrt((sp.y["val"] ** 2).mean()))
                show(f"{label}  lookback={lookback}",
                     run_trial(sp, hp, device, seeds=range(1337, 1337 + args.seeds)))

    elif args.stage == "data":
        print("STAGE 1 -- which variables, and how many years of history?\n"
              "Each feature set gets its own ridge penalty tuned on validation,\n"
              "reported both alone ([linear core]) and with the GRU on top.\n")
        hp = config.HParams(hidden=64, layers=1, dropout=0.3, weight_decay=1e-2,
                            epochs=args.epochs, patience=20, ensemble=1,
                            skip=True)
        for name, (els, start) in ELEMENT_SETS.items():
            for lookback in LOOKBACKS:
                sp = ds.prepare(elements=els, start=start, lookback=lookback,
                                station_keys=config.ALL_KEYS, verbose=False)
                clim_rmse = float(np.sqrt((sp.y["val"] ** 2).mean()))
                # Each feature set gets its own tuned linear core, so the
                # comparison is between feature sets and not between penalties.
                ridge_W, lam, ridge_val = tune_ridge(sp, verbose=False)
                s_r = scores(apply_ridge(ridge_W, sp.X["val"]), sp.y["val"])
                s_r["n_train"] = int(len(sp.X["train"]))
                s_r["n_features"] = int(sp.X["train"].shape[-1])
                show(f"{name:<22} lb={lookback:<3} [linear core]", s_r)
                show(f"{name:<22} lb={lookback:<3} [+ GRU]",
                     run_trial(sp, hp, device,
                               seeds=range(1337, 1337 + args.seeds),
                               ridge_W=ridge_W))

    elif args.stage == "arch":
        # Pressure is optional (it needs fetch_pressure.py); fall back to the
        # always-available element set so the architecture search still runs.
        key = ("temp+precip+pressure" if config.PRESSURE_CSV.exists()
               else "temp+precip")
        print(f"  (architecture searched on the '{key}' feature set)")
        els, start = ELEMENT_SETS[key]
        sp = ds.prepare(elements=els, start=start, lookback=7,
                        station_keys=config.ALL_KEYS, verbose=True)
        clim_rmse = float(np.sqrt((sp.y["val"] ** 2).mean()))
        print(f"\nSTAGE 2 -- network size and regularization "
              f"(climatology val RMSE {clim_rmse:.3f})\n")
        # A well-tuned linear model is the honest reference point: if the GRU
        # cannot beat ridge regression on the same inputs, its nonlinearity is
        # not earning anything.
        print("  reference: ridge regression, lambda tuned on validation")
        for lam in (1e1, 1e2, 1e3, 1e4, 1e5):
            W = fit_ridge(sp.X["train"], sp.y["train"], lam=lam)
            s_r = scores(apply_ridge(W, sp.X["val"]), sp.y["val"])
            s_r["n_train"] = int(len(sp.X["train"]))
            s_r["n_features"] = int(sp.X["train"].shape[-1])
            show(f"ridge lambda={lam:g}", s_r)
        print()

        # A focused grid rather than a full cross-product. The first training
        # run (hidden 96, 2 layers, dropout 0.25, weight decay 1e-4) overfitted
        # so fast that its best validation score came at epoch 2, so the
        # question here is only how small and how strongly regularized the
        # network should be.
        grid = [
            (32, 1, 0.3, 1e-3),
            (64, 1, 0.3, 1e-3),
            (64, 1, 0.5, 1e-2),
            (64, 2, 0.3, 1e-3),
            (96, 1, 0.3, 1e-2),
            (96, 2, 0.4, 1e-2),
            (128, 1, 0.5, 1e-2),
        ]
        for hidden, layers, dropout, wd in grid:
            hp = config.HParams(hidden=hidden, layers=layers, dropout=dropout,
                                weight_decay=wd, epochs=args.epochs,
                                patience=15, ensemble=1)
            show(f"hidden={hidden} layers={layers} drop={dropout} wd={wd}",
                 run_trial(sp, hp, device, seeds=range(1337, 1337 + args.seeds)))

    print(f"\nelapsed {time.time() - t0:.0f}s")
    best = min(results, key=lambda r: r["rmse"])
    print(f"\nBEST: {best['label']}  val RMSE {best['rmse']:.3f} "
          f"(skill {best['skill']:.1f}%)")
    out = config.ARTIFACT_DIR / f"sweep_{args.stage}.json"
    out.write_text(json.dumps(results, indent=2, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
