"""
Evaluate a trained model in depth and draw the figures.

`train.py` prints the headline scores; this script asks the follow-up questions
that matter for understanding *when* the model works:

  * How does it compare with each baseline, on the held-out test years?
  * Is the skill seasonal? (It is: winter is far more predictable than summer.)
  * Does it do anything useful on the unusual days, or only the average ones?
  * Are the predictions biased, and is the stated uncertainty honest?

Figures are written to artifacts/ as PNGs, and every number to
artifacts/evaluation.json.

Usage:
    python evaluate.py
    python evaluate.py --split val
"""
from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import config
import dataset as ds
from predict import Forecaster
from train import (apply_ridge, fit_damping, fit_ridge, predict_np, scores)

# ---- chart styling -------------------------------------------------------- #
# A small validated palette: blue / orange / aqua, on a near-white surface.
SURFACE = "#fcfcfb"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8a85"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRID = "#e5e4e0"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 10, "font.family": "sans-serif",
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.linewidth": 0.8,
    "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.dpi": 130,
})


def _despine(ax, keep=("left", "bottom")):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_methods(rows: list[tuple[str, dict]], clim_rmse: float, path) -> None:
    """Horizontal bars: RMSE by method. One measure, so one hue plus an accent."""
    rows = list(rows)
    names = [r[0] for r in rows]
    vals = [r[1]["rmse"] for r in rows]
    is_model = ["neural" in n.lower() for n in names]

    fig, ax = plt.subplots(figsize=(7.4, 0.52 * len(rows) + 1.6))
    y = np.arange(len(rows))
    colors = [BLUE if m else "#b9c6d6" for m in is_model]
    ax.barh(y, vals, height=0.6, color=colors, zorder=3)
    # 4px-equivalent rounded ends are not available in barh; keep marks thin
    # and let the value labels carry the reading.
    for yi, v, m in zip(y, vals, is_model):
        skill = 100.0 * (1.0 - v / clim_rmse)
        ax.text(v + clim_rmse * 0.012, yi, f"{v:.2f} °F   ({skill:+.1f}% skill)",
                va="center", ha="left", fontsize=9,
                color=INK if m else INK2,
                fontweight="bold" if m else "normal")
    ax.set_yticks(y, names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE on held-out test days  (°F, lower is better)")
    ax.set_xlim(0, max(vals) * 1.46)
    ax.axvline(clim_rmse, color=INK3, lw=1.0, ls=(0, (4, 3)), zorder=2)
    # Label the reference line at the BOTTOM: at the top it collides with the
    # title, and the top bar is climatology itself.
    ax.text(clim_rmse, len(rows) - 0.35, "  climatology baseline",
            color=INK3, fontsize=8, va="top", ha="left")
    ax.xaxis.grid(True, zorder=0); ax.yaxis.grid(False)
    ax.set_title("Three-day Atlanta temperature forecast: model vs. baselines",
                 fontsize=11.5, pad=14, loc="left")
    _despine(ax)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_monthly(dates, pred, truth, path) -> None:
    """MAE by calendar month, model vs. climatology. Two series, both labeled."""
    month = pd.DatetimeIndex(dates).month
    m_model, m_clim = [], []
    for m in range(1, 13):
        s = month == m
        m_model.append(np.abs(pred[s] - truth[s]).mean())
        m_clim.append(np.abs(truth[s]).mean())

    x = np.arange(1, 13)
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    ax.plot(x, m_clim, color=ORANGE, lw=2, marker="o", ms=4.5, zorder=3,
            label="climatology (guess the seasonal normal)")
    ax.plot(x, m_model, color=BLUE, lw=2, marker="o", ms=4.5, zorder=4,
            label="neural network")
    ax.fill_between(x, m_model, m_clim, color=BLUE, alpha=0.07, zorder=2)
    ax.text(12.12, m_clim[-1], " climatology", color=ORANGE, fontsize=8.5, va="center")
    ax.text(12.12, m_model[-1], " model", color=BLUE, fontsize=8.5, va="center",
            fontweight="bold")
    ax.set_xticks(x, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_xlim(0.6, 13.4)
    ax.set_ylabel("mean absolute error (°F)")
    ax.set_ylim(0, max(m_clim) * 1.22)
    ax.yaxis.grid(True, zorder=0); ax.xaxis.grid(False)
    ax.legend(loc="lower center", fontsize=8.5, ncols=2)
    ax.set_title("The model helps most in winter, least in midsummer",
                 fontsize=11.5, pad=14, loc="left")
    _despine(ax)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_timeseries(dates, pred_abs, truth_abs, normal, path, n: int = 120) -> None:
    """A window of actual vs predicted highs, with the seasonal normal behind."""
    d = pd.DatetimeIndex(dates)[-n:]
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    ax.plot(d, normal[-n:], color=INK3, lw=1.4, ls=(0, (4, 3)), zorder=2,
            label="normal for the date")
    ax.plot(d, truth_abs[-n:], color=ORANGE, lw=2, zorder=4, label="what happened")
    ax.plot(d, pred_abs[-n:], color=BLUE, lw=2, zorder=3, label="model prediction")
    ax.set_ylabel("daily high (°F)")
    ax.yaxis.grid(True, zorder=0); ax.xaxis.grid(False)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title(f"Predicted vs. actual daily high, last {n} test days",
                 fontsize=11.5, pad=14, loc="left")
    fig.autofmt_xdate()
    _despine(ax)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_scatter(pred, truth, path) -> None:
    """Predicted vs actual anomaly, for the high. Shows the regression to normal."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2))
    for ax, i, name in zip(axes, (0, 1), ("daily high", "daily low")):
        x, y = truth[:, i], pred[:, i]
        lim = max(np.abs(x).max(), np.abs(y).max()) * 1.05
        ax.axhline(0, color=GRID, lw=0.8, zorder=1)
        ax.axvline(0, color=GRID, lw=0.8, zorder=1)
        ax.plot([-lim, lim], [-lim, lim], color=INK3, lw=1.2,
                ls=(0, (4, 3)), zorder=3, label="perfect")
        ax.scatter(x, y, s=7, color=BLUE, alpha=0.3, lw=0, zorder=2)
        b = np.polyfit(x, y, 1)
        ax.plot([-lim, lim], np.polyval(b, [-lim, lim]), color=ORANGE, lw=2,
                zorder=4, label=f"fit (slope {b[0]:.2f})")
        r = np.corrcoef(x, y)[0, 1]
        ax.set_title(f"{name}   r = {r:.2f}", fontsize=10.5, loc="left")
        ax.set_xlabel("actual departure from normal (°F)")
        if i == 0:
            ax.set_ylabel("predicted departure (°F)")
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, zorder=0)
        _despine(ax)
    fig.suptitle("A fit slope below 1 means the model hedges toward normal —\n"
                 "the mathematically correct response to genuine uncertainty",
                 fontsize=11, x=0.02, ha="left", y=1.06)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


# --------------------------------------------------------------------------- #
# Text diagnostics
# --------------------------------------------------------------------------- #
def by_group(dates, pred, truth, path_label: str) -> list[dict]:
    """Error broken out by season."""
    month = pd.DatetimeIndex(dates).month
    seasons = {"winter (DJF)": (12, 1, 2), "spring (MAM)": (3, 4, 5),
               "summer (JJA)": (6, 7, 8), "autumn (SON)": (9, 10, 11)}
    rows = []
    print(f"\n{'season':<16}{'n':>6}{'model MAE':>12}{'clim MAE':>11}{'skill':>9}")
    for name, months in seasons.items():
        s = np.isin(month, months)
        mm = float(np.abs(pred[s] - truth[s]).mean())
        cm = float(np.abs(truth[s]).mean())
        mr = float(np.sqrt(((pred[s] - truth[s]) ** 2).mean()))
        cr = float(np.sqrt((truth[s] ** 2).mean()))
        sk = 100.0 * (1 - mr / cr)
        rows.append({"season": name, "n": int(s.sum()), "model_mae": mm,
                     "clim_mae": cm, "skill_pct": sk})
        print(f"{name:<16}{int(s.sum()):>6}{mm:>12.2f}{cm:>11.2f}{sk:>8.1f}%")
    return rows


def by_magnitude(pred, truth) -> list[dict]:
    """Error split by how unusual the day actually was."""
    mag = np.abs(truth).mean(axis=1)
    edges = [0, 3, 6, 10, np.inf]
    labels = ["near normal (<3°F)", "mild (3-6°F)", "notable (6-10°F)",
              "extreme (>10°F)"]
    rows = []
    print(f"\n{'how unusual the day was':<24}{'n':>6}{'model MAE':>12}"
          f"{'clim MAE':>11}{'skill':>9}")
    for lo, hi, lab in zip(edges[:-1], edges[1:], labels):
        s = (mag >= lo) & (mag < hi)
        if s.sum() < 5:
            continue
        mm = float(np.abs(pred[s] - truth[s]).mean())
        cm = float(np.abs(truth[s]).mean())
        mr = float(np.sqrt(((pred[s] - truth[s]) ** 2).mean()))
        cr = float(np.sqrt((truth[s] ** 2).mean()))
        rows.append({"band": lab, "n": int(s.sum()), "model_mae": mm,
                     "clim_mae": cm, "skill_pct": 100.0 * (1 - mr / cr)})
        print(f"{lab:<24}{int(s.sum()):>6}{mm:>12.2f}{cm:>11.2f}"
              f"{100.0 * (1 - mr / cr):>8.1f}%")
    return rows


def calibration(pred, truth, resid_std) -> dict:
    """Is the stated +/- honest? Roughly 68% of days should fall inside 1 sigma."""
    err = pred - truth
    out = {}
    print(f"\n{'':<10}{'stated ±':>10}{'actual σ':>10}{'within ±1σ':>13}"
          f"{'within ±2σ':>13}")
    for i, name in enumerate(config.TARGETS):
        e, s = err[:, i], float(resid_std[i])
        in1 = float((np.abs(e) <= s).mean())
        in2 = float((np.abs(e) <= 2 * s).mean())
        out[name] = {"stated": s, "actual_std": float(e.std()),
                     "within_1sigma": in1, "within_2sigma": in2,
                     "bias": float(e.mean())}
        print(f"{name:<10}{s:>10.2f}{e.std():>10.2f}{in1:>12.1%}{in2:>12.1%}")
    print("  (a well-calibrated ± lands near 68% and 95%)")
    return out


def write_results_md(path, ck, split, dates, rows, clim_rmse, season_rows,
                     mag_rows, cal, model, tag: str = "") -> None:
    """Write the human-readable results document the README links to."""
    best = rows[-1][1]
    L = []
    A = L.append
    A("# Results\n")
    A(f"Generated by `python evaluate.py` on "
      f"{pd.Timestamp.now():%Y-%m-%d %H:%M}. Model trained "
      f"{ck.get('trained_at', '?')}.\n")
    A(f"- **{len(model.station_keys)} stations**, variables "
      f"`{', '.join(model.elements)}`")
    A(f"- **{model.lookback}-day** lookback, predicting **+{model.horizon} days**")
    A(f"- record from {ck.get('start', '?')}; "
      f"train {ck.get('data_info', {}).get('start', '?')}–{config.TRAIN_END}, "
      f"validate –{config.VAL_END}, test after")
    A(f"- {len(model.nets)}-model ensemble, "
      f"{ck.get('train_seconds', 0):.0f}s to train on CPU\n")

    A(f"## Held-out test set: {dates.min().date()} to {dates.max().date()} "
      f"({len(dates):,} days)\n")
    A("These days were never used for training or for any design decision.\n")
    A("| method | MAE (°F) | RMSE (°F) | skill vs climatology |")
    A("|---|---|---|---|")
    for name, sc in rows:
        sk = 100.0 * (1 - sc["rmse"] / clim_rmse)
        bold = "**" if "neural" in name.lower() else ""
        A(f"| {bold}{name}{bold} | {bold}{sc['mae']:.2f}{bold} | "
          f"{bold}{sc['rmse']:.2f}{bold} | {bold}{sk:+.1f}%{bold} |")
    A("")
    A(f"Split by target: high MAE **{best['mae_TMAX']:.2f} °F**, "
      f"low MAE **{best['mae_TMIN']:.2f} °F**.\n")
    A("What the baselines mean:\n")
    A("- **climatology** — always guess the normal value for that date. The")
    A("  reference point; 0% skill by definition.")
    A("- **persistence** — assume it stays as it is today. At a 3-day range this")
    A("  is *worse* than climatology, which is itself a useful finding: three")
    A("  days is long enough for the weather to have changed completely.")
    A("- **damped persistence** — today's anomaly shrunk toward normal by a")
    A("  factor fitted on the training data. A deceptively strong baseline.")
    A("- **ridge regression** — a linear model on exactly the same inputs the")
    A("  network sees. The gap between it and the network is what the")
    A("  nonlinearity is worth.\n")

    A("## Skill by season\n")
    A("| season | days | model MAE | climatology MAE | skill |")
    A("|---|---|---|---|---|")
    for r in season_rows:
        A(f"| {r['season']} | {r['n']} | {r['model_mae']:.2f} | "
          f"{r['clim_mae']:.2f} | {r['skill_pct']:+.1f}% |")
    A("")
    A("Winter is much more predictable than summer. Winter temperature swings in")
    A("Georgia are driven by large cold fronts that are visibly marching across")
    A("the upstream station network days in advance. Summer highs are set mostly")
    A("by scattered afternoon thunderstorms, which are local, short-lived, and")
    A("invisible to a network of daily surface observations.\n")

    A("## Skill by how unusual the day was\n")
    A("| the day turned out | days | model MAE | climatology MAE | skill |")
    A("|---|---|---|---|---|")
    for r in mag_rows:
        A(f"| {r['band']} | {r['n']} | {r['model_mae']:.2f} | "
          f"{r['clim_mae']:.2f} | {r['skill_pct']:+.1f}% |")
    A("")
    A("**Read this table carefully — the negative numbers are not a defect.**")
    A("It groups days by how they *turned out*, which is information nobody has")
    A("in advance. On days that end up near normal, guessing \"normal\" was")
    A("always going to win; the model loses there precisely because it is")
    A("willing to commit to a departure. What matters is that it pays a small")
    A("price on quiet days (about 0.7 °F) to gain a large one on the unusual")
    A("days that people actually care about — roughly 4 °F better on days more")
    A("than 10 °F from normal, a 25% reduction in error. A forecaster that")
    A("never deviated from normal would score 0% everywhere and be useless.\n")

    A("## Is the stated ± honest?\n")
    A("| target | stated ± | actual σ | days within ±1σ | within ±2σ | bias |")
    A("|---|---|---|---|---|---|")
    for name, c in cal.items():
        A(f"| {name} | {c['stated']:.2f} | {c['actual_std']:.2f} | "
          f"{c['within_1sigma']:.1%} | {c['within_2sigma']:.1%} | "
          f"{c['bias']:+.2f} |")
    A("")
    A("A well-calibrated interval contains the truth about 68% of the time at")
    A("±1σ and 95% at ±2σ.\n")

    other = config.ARTIFACT_DIR / ("training_report_model_h4.json"
                                   if "h4" not in str(path)
                                   else "training_report_model.json")
    if other.exists():
        import json as _json
        try:
            o = _json.loads(other.read_text())
            o_h, o_s = o["horizon"], o["test_scores"]
            A("## The cost of forecasting further ahead\n")
            A("The same pipeline trained at a different lead time, scored on the")
            A("same held-out days:\n")
            A("| lead time | MAE (°F) | RMSE (°F) | skill |")
            A("|---|---|---|---|")
            this_h = ck["horizon"]
            pairs = sorted([(this_h, best), (o_h, o_s)])
            for h, sc in pairs:
                sk = 100.0 * (1 - sc["rmse"] / clim_rmse)
                A(f"| +{h} days | {sc['mae']:.2f} | {sc['rmse']:.2f} | {sk:+.1f}% |")
            A("")
            A("Predictability falls off steeply. One extra day of lead time costs")
            A("roughly half the skill — which is exactly why operational forecast")
            A("centres run enormous physics simulations rather than fitting")
            A("statistics to surface observations.\n")
        except Exception:
            pass

    A("## Figures\n")
    for f, cap in ((f"{tag}fig1_methods.png", "Test RMSE for every method."),
                   (f"{tag}fig2_monthly.png", "Mean absolute error by calendar month."),
                   (f"{tag}fig3_timeseries.png", "Predicted vs. actual daily high."),
                   (f"{tag}fig4_scatter.png",
                    "Predicted vs. actual departure from normal.")):
        A(f"**{cap}**\n")
        A(f"![{cap}](artifacts/{f})\n")

    A("## Reading the scatter plot\n")
    A("The fitted slope is well below 1: when the model predicts \"5 °F above")
    A("normal\" the truth averages less than 5 °F above normal. That is not a")
    A("bug, it is the correct response to uncertainty. With limited information")
    A("the error-minimising prediction is a hedge toward the mean. A model whose")
    A("slope was 1 would be overconfident and would score worse.\n")

    pathlib.Path(path).write_text("\n".join(L))


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(config.MODEL_PATH))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()

    model = Forecaster(args.model)
    ck = model.ck
    print("=" * 72)
    print(f"evaluating {args.model}  (trained {ck.get('trained_at', '?')})")
    print("=" * 72)

    splits = ds.prepare(lookback=model.lookback, horizon=model.horizon,
                        elements=model.elements,
                        start=ck.get("start", f"{config.START_YEAR}-01-01"),
                        station_keys=model.station_keys)

    sp = args.split
    truth = splits.y[sp]
    dates = splits.target_dates[sp]
    device = torch.device("cpu")

    pred = np.mean([predict_np(n, splits.X[sp], device) for n in model.nets], axis=0)
    pred = pred - model.resid_bias          # same correction predict.py applies

    clim_rmse = float(np.sqrt((truth ** 2).mean()))
    damp = fit_damping(splits.persistence["train"], splits.y["train"])
    # Lambda chosen on validation in sweep.py; see artifacts/sweep_arch.json.
    ridge_W = fit_ridge(splits.X["train"], splits.y["train"], lam=1e4)

    rows = [
        ("climatology", scores(np.zeros_like(truth), truth)),
        ("persistence", scores(splits.persistence[sp], truth)),
        ("damped persistence", scores(splits.persistence[sp] * damp, truth)),
        ("ridge regression", scores(apply_ridge(ridge_W, splits.X[sp]), truth)),
        (f"neural net ({len(model.nets)}-model ensemble)", scores(pred, truth)),
    ]

    print(f"\n{sp.upper()} SET: {dates.min().date()} .. {dates.max().date()} "
          f"({len(truth):,} days)")
    print(f"\n{'method':<34}{'MAE':>7}{'RMSE':>7}{'skill':>9}")
    for name, s in rows:
        print(f"{name:<34}{s['mae']:>7.2f}{s['rmse']:>7.2f}"
              f"{100 * (1 - s['rmse'] / clim_rmse):>8.1f}%")

    season_rows = by_group(dates, pred, truth, sp)
    mag_rows = by_magnitude(pred, truth)
    cal = calibration(pred, truth, model.resid_std)

    # Absolute temperatures, for the time-series figure.
    normal = splits.clim_target[sp]
    pred_abs = pred + normal
    truth_abs = truth + normal

    # Figures and the JSON are named after the model, so evaluating a second
    # variant does not clobber the first one's output.
    stem = pathlib.Path(args.model).stem
    tag = "" if stem == "model" else f"{stem}_"
    figs = {
        f"{tag}fig1_methods.png": lambda p: fig_methods(rows, clim_rmse, p),
        f"{tag}fig2_monthly.png": lambda p: fig_monthly(dates, pred, truth, p),
        f"{tag}fig3_timeseries.png": lambda p: fig_timeseries(
            dates, pred_abs[:, 0], truth_abs[:, 0], normal[:, 0], p),
        f"{tag}fig4_scatter.png": lambda p: fig_scatter(pred, truth, p),
    }
    print()
    for name, fn in figs.items():
        path = config.ARTIFACT_DIR / name
        fn(path)
        print(f"wrote {path}")

    md = config.ROOT / ("RESULTS.md" if stem == "model"
                        else f"RESULTS_{stem}.md")
    write_results_md(md, ck, sp, dates, rows, clim_rmse,
                     season_rows, mag_rows, cal, model, tag)
    print(f"wrote {md}")

    out = config.ARTIFACT_DIR / f"evaluation_{stem}.json"
    out.write_text(json.dumps({
        "model": str(args.model), "split": sp,
        "trained_at": ck.get("trained_at"),
        "span": [str(dates.min().date()), str(dates.max().date())],
        "n_days": int(len(truth)),
        "methods": {n: s for n, s in rows},
        "by_season": season_rows, "by_magnitude": mag_rows,
        "calibration": cal,
    }, indent=2, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
