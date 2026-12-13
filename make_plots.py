#!/usr/bin/env python3
"""
Makes the report figures from your data (no numbers are typed in by hand).

  figures/fig1_price_vs_days_out.png   price vs. days before departure, with the 21-day mark
  figures/fig2_model_comparison.png    accuracy and F1: baselines vs. models (flight CV and new-route CV)
  figures/fig3_feature_importance.png  random forest feature importances

SETUP
  pip install matplotlib        (pandas and scikit-learn are already installed)

USAGE (run in the same folder as train_models.py)
  python make_plots.py --csv fare_prices_frozen.csv --live-csv fare_prices.csv

  --csv       the frozen dataset used for the model results (figures 2 and 3)
  --live-csv  your latest collected data, used for figure 1 so it can show the 1/1 flights
              passing the 21-day mark after your freeze (defaults to --csv)
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_models as tm  # noqa: E402

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)

MODEL_LABELS = {
    "baseline_always_buy": "Always buy\nnow",
    "baseline_fixed_days": "Fixed days\nbefore dep.",
    "logistic_regression": "Logistic\nregression",
    "random_forest": "Random\nforest",
    "gradient_boosting": "Gradient\nboosting",
}
MODEL_COLORS = ["#b8b8b8", "#b8b8b8", "#7aa6d6", "#3f7fbf", "#1f4e8c"]


# ----------------------------------------------------------------------------
# Figure 1: price vs. days until departure
# ----------------------------------------------------------------------------


def fig_price_vs_days_out(live_csv, source, out_path):
    m = tm.load_market_series(live_csv, source, True)
    m["dte"] = (m["departure_date"] - m["query_date"]).dt.days
    deps = sorted(m["departure_date"].unique())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Panel A: raw prices for the earliest departure date
    first_dep = deps[0]
    for route, g in m[m["departure_date"] == first_dep].groupby("route"):
        g = g.sort_values("dte")
        ax1.plot(g["dte"], g["price"], lw=1.3, alpha=0.9, label=route)
    ax1.axvline(21, ls="--", c="black", lw=1)
    ax1.text(20.8, 0.03, "21 days out", fontsize=9, transform=ax1.get_xaxis_transform())
    ax1.invert_xaxis()
    ax1.set_xlabel("Days until departure")
    ax1.set_ylabel("Lowest fare ($)")
    ax1.set_title(f"A. Flights departing {pd.Timestamp(first_dep).date()}, by route")
    ax1.legend(fontsize=7, ncol=2, frameon=False)

    # Panel B: price indexed to the fare 22 days out, median across routes
    for dep in deps:
        piv = m[m["departure_date"] == dep].pivot_table(index="dte", columns="route", values="price")
        if 22 not in piv.index:
            continue
        idx = piv.div(piv.loc[22], axis=1)
        idx = idx[(idx.index <= 32) & (idx.notna().sum(axis=1) >= 5)]
        if len(idx) < 3:
            continue
        ax2.plot(
            idx.index,
            idx.median(axis=1),
            marker="o",
            ms=3,
            lw=1.6,
            label=f"departing {pd.Timestamp(dep).date()} ({piv.shape[1]} routes)",
        )
    ax2.axvline(21, ls="--", c="black", lw=1)
    ax2.axhline(1.0, c="gray", lw=0.8)
    ax2.invert_xaxis()
    ax2.set_xlabel("Days until departure")
    ax2.set_ylabel("Fare relative to 22 days out (median across routes)")
    ax2.set_title("B. Fares around the 21-day mark")
    ax2.legend(fontsize=8, frameon=False)

    fig.suptitle("Lowest fare vs. days until departure", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Figure 2: model comparison
# ----------------------------------------------------------------------------


def cv_fold_metrics(lab, group_col, folds):
    X = lab[tm.NUM_FEATURES + tm.CAT_FEATURES]
    y = lab["label"].astype(int).to_numpy()
    groups = lab[group_col].to_numpy()
    n_splits = min(folds, lab[group_col].nunique())
    rows = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        for name, model in tm.classifiers().items():
            fitted = clone(model).fit(X.iloc[tr], y[tr])
            pred = fitted.predict(X.iloc[te])
            prob = fitted.predict_proba(X.iloc[te])[:, 1]
            rows.append({"model": name, **tm.class_metrics(y[te], pred, prob)})
    return pd.DataFrame(rows)


def fig_model_comparison(lab, out_path, folds):
    settings = [
        ("flight_id", folds, "Split by flight (5-fold)"),
        ("route", lab["route"].nunique(), "Split by route (leave-one-route-out)"),
    ]
    names = list(MODEL_LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    x = np.arange(len(names))
    w = 0.38
    for ax, (group_col, n, title) in zip(axes, settings):
        res = cv_fold_metrics(lab, group_col, n)
        for k, (metric, label, hatch) in enumerate(
            [("accuracy", "Accuracy", None), ("f1", "F1 ('wait' class)", "//")]
        ):
            means = [res.loc[res["model"] == nm, metric].mean() for nm in names]
            stds = [res.loc[res["model"] == nm, metric].std(ddof=0) for nm in names]
            ax.bar(
                x + (k - 0.5) * w,
                means,
                w,
                yerr=stds,
                capsize=3,
                color=MODEL_COLORS,
                edgecolor="white",
                hatch=hatch,
                label=label if group_col == "flight_id" else None,
            )
            for xi, mval, sval in zip(x + (k - 0.5) * w, means, stds):
                ax.text(xi, mval + sval + 0.012, f"{mval:.2f}", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[nm] for nm in names], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0)
    axes[0].set_ylabel("Score (mean across folds, bars = 1 std)")
    # legend proxies for the two metrics (solid = accuracy, hatched = F1)
    from matplotlib.patches import Patch

    axes[0].legend(
        handles=[
            Patch(facecolor="#3f7fbf", label="Accuracy"),
            Patch(facecolor="#3f7fbf", hatch="//", edgecolor="white", label="F1 ('wait' class)"),
        ],
        frameon=False,
        loc="upper left",
    )
    fig.suptitle("Baselines vs. models (buy-vs-wait classification)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Figure 3: feature importance
# ----------------------------------------------------------------------------

FEATURE_NAMES = {
    "dte": "Days until departure",
    "dte_le_21": "21 days or fewer out",
    "price": "Current price",
    "chg1": "Price change, 1 day",
    "chg3": "Price change, 3 days",
    "chg7": "Price change, 7 days",
    "ratio_to_min": "Price vs. cheapest so far",
    "ratio_to_max": "Price vs. highest so far",
    "vs_first": "Price vs. first observed",
    "n_airlines": "Number of airlines",
    "dep_month": "Departure month",
    "dep_dow": "Departure weekday",
}


def fig_feature_importance(lab, out_path):
    X = lab[tm.NUM_FEATURES + tm.CAT_FEATURES]
    y = lab["label"].astype(int).to_numpy()
    rf = clone(tm.classifiers()["random_forest"]).fit(X, y)
    names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=names)

    def pretty(n):
        if n.startswith("num__"):
            return FEATURE_NAMES.get(n[5:], n[5:])
        return "Route: " + n.replace("cat__route_", "")

    top = imp.sort_values(ascending=False).head(10)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh([pretty(n) for n in top.index], top.values, color="#3f7fbf")
    for yi, v in enumerate(top.values):
        ax.text(v + 0.003, yi, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Importance (mean decrease in impurity)")
    ax.set_title("Random forest: top 10 features", fontweight="bold")
    ax.grid(axis="y", alpha=0)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ----------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description="Make report figures")
    p.add_argument("--csv", default="fare_prices.csv", help="frozen CSV used for model results")
    p.add_argument("--live-csv", default=None, help="latest CSV for figure 1 (default: --csv)")
    p.add_argument("--source", default="fastflights")
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--threshold", type=float, default=0.05)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--outdir", default="figures")
    args = p.parse_args()

    out = Path(args.outdir)
    out.mkdir(exist_ok=True)

    print("Figure 1: price vs. days out ...")
    fig_price_vs_days_out(args.live_csv or args.csv, args.source, out / "fig1_price_vs_days_out.png")

    df = tm.build_dataset(args.csv, args.source, True, args.horizon, args.threshold)
    lab = df[df["label"].notna()].reset_index(drop=True)
    print(f"Labeled rows for models: {len(lab)} from {lab['flight_id'].nunique()} flights")

    print("Figure 2: model comparison (runs cross-validation) ...")
    fig_model_comparison(lab, out / "fig2_model_comparison.png", args.folds)

    print("Figure 3: feature importance ...")
    fig_feature_importance(lab, out / "fig3_feature_importance.png")

    print(f"Done. Figures are in {out}/")


if __name__ == "__main__":
    main()
