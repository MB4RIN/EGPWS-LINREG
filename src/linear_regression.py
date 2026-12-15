"""Linear regression that predicts height above terrain 60 s ahead.

Compares three predictors on airports the model has never seen:
  1. Persistence        AGL stays as it is now
  2. Rule-based         straight-line TAWS look-ahead (keep vertical speed and track)
  3. Linear regression  learns a correction from the flight data

It also turns each prediction into a simple terrain caution
("height above terrain in 60 s below 500 ft") and counts hits and false alerts.

Run:  python src/linear_regression.py      (after src/prepare_data.py)
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "approach_dataset.csv"
RES = ROOT / "results"

FEATURES = ["agl_ft", "vertical_rate", "groundspeed", "terrain_ft", "terrain_ahead_ft"]
TARGET = "target_agl60_ft"
ALERT_FT = 500
TEST_AIRPORTS = ["funchal", "nice", "kingston", "vienna", "london_gatwick", "kiruna"]

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def metrics(y, p):
    return {"MAE_ft": mean_absolute_error(y, p),
            "RMSE_ft": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p)}


def alert_stats(y, p):
    real, pred = y < ALERT_FT, p < ALERT_FT
    tp, fp = int((real & pred).sum()), int((~real & pred).sum())
    fn = int((real & ~pred).sum())
    return {"real_alerts": int(real.sum()), "caught": tp, "missed": fn,
            "false_alerts": fp, "recall": tp / max(real.sum(), 1),
            "precision": tp / max(tp + fp, 1)}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    RES.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    test = df.airport.isin(TEST_AIRPORTS)
    tr, te = df[~test], df[test]

    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit(tr[FEATURES], tr[TARGET])
    y = te[TARGET].values
    preds = {"Persistence": te.agl_ft.values,
             "Rule-based look-ahead": te.baseline_agl60_ft.values,
             "Linear regression": model.predict(te[FEATURES])}

    table = pd.DataFrame({k: {**metrics(y, p), **alert_stats(y, p)} for k, p in preds.items()}).T

    # Safety first: a regression pulls extremes to the mean, so it misses low
    # clearances at the plain 500 ft limit. Pick a higher LR alert limit on the
    # TRAINING airports so that it catches at least as many as the rule-based logic.
    p_tr, y_tr = model.predict(tr[FEATURES]), tr[TARGET].values
    rule_recall_tr = ((tr.baseline_agl60_ft.values < ALERT_FT) & (y_tr < ALERT_FT)).sum() / (y_tr < ALERT_FT).sum()
    limit = next(t for t in range(ALERT_FT, 3000, 10)
                 if ((p_tr < t) & (y_tr < ALERT_FT)).sum() / (y_tr < ALERT_FT).sum() >= rule_recall_tr)
    tuned = alert_stats(y, preds["Linear regression"] - (limit - ALERT_FT))
    table.loc[f"Linear regression, alert limit {limit} ft"] = {**metrics(y, preds["Linear regression"]), **tuned}
    print(f"Train: {len(tr)} points, {tr.airport.nunique()} airports | "
          f"Test: {len(te)} points, airports {TEST_AIRPORTS}\n")
    print(table.round(3).to_string())

    # Model in physical units: y = b0 + sum(bi * xi)
    lr = LinearRegression().fit(tr[FEATURES], tr[TARGET])
    coefs = pd.Series(lr.coef_, index=FEATURES)
    print("\nEquation (feet, ft/min, knots):")
    print(f"  AGL_60s = {lr.intercept_:.1f} " +
          " ".join(f"{c:+.4f}*{f}" for f, c in coefs.items()))

    # Cross-check: 6-fold cross-validation by airport
    cv = []
    for k, (a, b) in enumerate(GroupKFold(n_splits=6).split(df, groups=df.airport)):
        m = make_pipeline(StandardScaler(), LinearRegression()).fit(
            df.iloc[a][FEATURES], df.iloc[a][TARGET])
        yt = df.iloc[b][TARGET]
        cv.append({"fold": k,
                   "MAE_LR": mean_absolute_error(yt, m.predict(df.iloc[b][FEATURES])),
                   "MAE_rule": mean_absolute_error(yt, df.iloc[b].baseline_agl60_ft)})
    cv = pd.DataFrame(cv)
    print("\nAirport-wise 6-fold CV, mean MAE (ft): LR %.0f vs rule-based %.0f"
          % (cv.MAE_LR.mean(), cv.MAE_rule.mean()))

    per_airport = te.assign(err_lr=np.abs(preds["Linear regression"] - y),
                            err_rule=np.abs(preds["Rule-based look-ahead"] - y)) \
                    .groupby("airport")[["err_lr", "err_rule"]].mean()

    # ---- save results
    table.round(3).to_csv(RES / "metrics.csv")
    per_airport.round(1).to_csv(RES / "mae_per_test_airport.csv")
    cv.round(1).to_csv(RES / "cv_by_airport.csv", index=False)
    json.dump({"intercept": lr.intercept_, "coefficients": coefs.to_dict(),
               "test_airports": TEST_AIRPORTS, "n_train": len(tr), "n_test": len(te),
               "tuned_alert_limit_ft": limit, "cv_mae_lr": cv.MAE_LR.mean(), "cv_mae_rule": cv.MAE_rule.mean()},
              open(RES / "model.json", "w"), indent=2)

    # ---- figure 1: predicted vs actual
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    for ax, (name, color) in zip(axes, [("Rule-based look-ahead", ORANGE),
                                         ("Linear regression", BLUE)]):
        p = preds[name]
        ax.scatter(y, p, s=6, alpha=0.25, color=color, linewidths=0)
        ax.plot([-1000, 5000], [-1000, 5000], color=INK2, lw=1, ls="--")
        m = metrics(y, p)
        ax.set_title(f"{name}\nMAE {m['MAE_ft']:.0f} ft, R² {m['R2']:.2f}",
                     color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Actual height above terrain in 60 s, ft", color=INK2)
        style(ax)
    axes[0].set_ylabel("Predicted, ft", color=INK2)
    axes[0].set_xlim(-500, 4500); axes[0].set_ylim(-1500, 5500)
    fig.tight_layout()
    fig.savefig(RES / "pred_vs_actual.png", dpi=160)

    # ---- figure 2: MAE per test airport
    fig, ax = plt.subplots(figsize=(8, 4))
    pa = per_airport.sort_values("err_rule")
    x = np.arange(len(pa)); w = 0.38
    ax.bar(x - w / 2 - 0.01, pa.err_rule, w, color=ORANGE, label="Rule-based look-ahead")
    ax.bar(x + w / 2 + 0.01, pa.err_lr, w, color=BLUE, label="Linear regression")
    ax.set_xticks(x, [a.replace("_", " ").title() for a in pa.index], color=INK2)
    ax.set_ylabel("Mean absolute error, ft", color=INK2)
    ax.set_title("Error on airports the model has not seen", color=INK, loc="left")
    ax.legend(frameon=False)
    style(ax); ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(RES / "mae_per_airport.png", dpi=160)

    # ---- figure 3: standardised coefficients
    std_coef = pd.Series(model[-1].coef_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh([f.replace("_", " ") for f in std_coef.index], std_coef.values, color=BLUE, height=0.55)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("Effect of +1 standard deviation on predicted AGL in 60 s, ft", color=INK2)
    ax.set_title("What drives the prediction", color=INK, loc="left")
    style(ax); ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(RES / "coefficients.png", dpi=160)
    print("\nFigures and tables saved to", RES)


if __name__ == "__main__":
    main()
