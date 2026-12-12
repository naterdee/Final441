#!/usr/bin/env python3
"""
Buy-vs-wait models for flight prices.

Reads fare_prices.csv (from collect_fares.py), builds one row per
(flight, query day), labels it, and compares baselines against three models
using cross-validation that splits BY FLIGHT (rows from one flight are highly
correlated, so a random row split would leak information).

DEFINITIONS
  flight       = one (route, departure_date) pair
  price        = cheapest offer for that flight on that query day (market minimum)
  label "wait" = 1 if the cheapest price over the next HORIZON days is at least
                 THRESHOLD below today's price, else 0 ("buy now")
  rows whose future window is not fully observed yet are left unlabeled
  (they are still used by --recommend)

SETUP
  pip install pandas scikit-learn

USAGE
  python train_models.py                          classification: baselines + 3 models, grouped CV
  python train_models.py --task regress           predict lowest future price (RMSE), grouped CV
  python train_models.py --holdout-from 2026-12-10   also test on the newest days (true future)
  python train_models.py --recommend LAX-ORD 2027-01-16   buy/wait advice from the latest data
  python train_models.py --csv fare_prices_1.csv --save-dataset

MODELS
  baselines : always buy now | fixed days before departure (N tuned on training folds)
  models    : logistic regression | random forest | gradient boosting
"""

import argparse
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------

MAIN_AIRLINES = {"AA", "DL", "UA", "WN", "F9", "B6", "AS", "NK", "SY", "HA"}

NUM_FEATURES = [
    "dte",           # days until departure
    "dte_le_21",     # 1 if 21 or fewer days out (tests the advance-purchase cutoff idea)
    "price",         # cheapest price today
    "chg1", "chg3", "chg7",  # % price change vs 1, 3, 7 days ago
    "ratio_to_min",  # today's price / cheapest price seen so far
    "ratio_to_max",  # today's price / highest price seen so far
    "vs_first",      # today's price / first price we observed
    "n_airlines",    # airlines offering a fare today
    "dep_month", "dep_dow",
]
CAT_FEATURES = ["route"]

# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------


def load_market_series(path, source, main_only):
    df = pd.read_csv(path)
    df = df[df["source"] == source].copy()
    if main_only:
        df = df[df["airline"].isin(MAIN_AIRLINES)]
    if df.empty:
        sys.exit(f"No rows for source={source!r} in {path}.")
    df["query_date"] = pd.to_datetime(df["query_date"])
    df["departure_date"] = pd.to_datetime(df["departure_date"])
    df["price"] = df["price"].astype(float)
    return (
        df.groupby(["route", "departure_date", "query_date"])
        .agg(price=("price", "min"), n_airlines=("airline", "nunique"))
        .reset_index()
    )


def build_dataset(path, source, main_only, horizon, threshold):
    m = load_market_series(path, source, main_only)
    out = []
    for (route, dep), g in m.groupby(["route", "departure_date"]):
        g = g.sort_values("query_date").reset_index(drop=True)
        ords = g["query_date"].dt.normalize().apply(lambda t: t.toordinal()).to_numpy()
        prices = g["price"].to_numpy(float)
        by_ord = dict(zip(ords, prices))
        dep_ord = dep.toordinal()
        last_ord = ords.max()
        # flight fully observed up to the last bookable day -> window can be cut short
        complete = last_ord >= dep_ord - 1
        cummin = np.minimum.accumulate(prices)
        cummax = np.maximum.accumulate(prices)

        for i, (o, p) in enumerate(zip(ords, prices)):
            def chg(k):
                prev = by_ord.get(o - k)
                return p / prev - 1.0 if prev else 0.0

            window = [by_ord[x] for x in range(o + 1, o + horizon + 1) if x in by_ord]
            labeled = (last_ord >= o + horizon) or complete
            fmin = min(window) if window else p
            dte = dep_ord - o
            out.append(
                {
                    "flight_id": f"{route}|{dep.date()}",
                    "route": route,
                    "departure_date": dep,
                    "query_date": g.loc[i, "query_date"],
                    "dte": dte,
                    "dte_le_21": int(dte <= 21),
                    "price": p,
                    "chg1": chg(1),
                    "chg3": chg(3),
                    "chg7": chg(7),
                    "ratio_to_min": p / cummin[i],
                    "ratio_to_max": p / cummax[i],
                    "vs_first": p / prices[0],
                    "n_airlines": g.loc[i, "n_airlines"],
                    "dep_month": dep.month,
                    "dep_dow": dep.dayofweek,
                    "future_min": fmin if labeled else np.nan,
                    "label": int(fmin <= (1.0 - threshold) * p) if labeled else np.nan,
                }
            )
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------


def make_preprocess(scale):
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [
            ("num", num, NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )


class FixedDaysBaseline(BaseEstimator, ClassifierMixin):
    """'Wait' while more than N days remain, 'buy' once N or fewer remain. N is tuned on training data."""

    def fit(self, X, y):
        dte = X["dte"].to_numpy()
        y = np.asarray(y)
        best_n, best_acc = 1, -1.0
        for n in range(1, int(dte.max()) + 1):
            acc = ((dte > n).astype(int) == y).mean()
            if acc > best_acc:
                best_n, best_acc = n, acc
        self.n_ = best_n
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return (X["dte"].to_numpy() > self.n_).astype(int)

    def predict_proba(self, X):
        p = self.predict(X).astype(float)
        return np.column_stack([1 - p, p])


def classifiers():
    return {
        "baseline_always_buy": DummyClassifier(strategy="constant", constant=0),
        "baseline_fixed_days": FixedDaysBaseline(),
        "logistic_regression": Pipeline(
            [
                ("prep", make_preprocess(True)),
                ("clf", LogisticRegression(max_iter=2000)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", make_preprocess(False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=-1
                    ),
                ),
            ]
        ),
        "gradient_boosting": Pipeline(
            [
                ("prep", make_preprocess(False)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=3, learning_rate=0.05, max_iter=200,
                        min_samples_leaf=10, random_state=0,
                    ),
                ),
            ]
        ),
    }


class TodayPriceBaseline(BaseEstimator, RegressorMixin):
    """Predicts that the lowest future price equals today's price (ratio = 1)."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.ones(len(X))


def regressors():
    return {
        "baseline_price_today": TodayPriceBaseline(),
        "ridge_regression": Pipeline(
            [("prep", make_preprocess(True)), ("reg", Ridge(alpha=1.0))]
        ),
        "random_forest": Pipeline(
            [
                ("prep", make_preprocess(False)),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=-1
                    ),
                ),
            ]
        ),
        "gradient_boosting": Pipeline(
            [
                ("prep", make_preprocess(False)),
                (
                    "reg",
                    HistGradientBoostingRegressor(
                        max_depth=3, learning_rate=0.05, max_iter=200,
                        min_samples_leaf=10, random_state=0,
                    ),
                ),
            ]
        ),
    }


# ----------------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------------


def class_metrics(y_true, pred, prob):
    try:
        auc = roc_auc_score(y_true, prob)
    except ValueError:
        auc = np.nan
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "auc": auc,
    }


def fmt_table(rows, cols):
    return pd.DataFrame(rows)[["model"] + cols].to_string(index=False)


def grouped_cv_classify(df, folds, group_col="flight_id"):
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df["label"].astype(int).to_numpy()
    groups = df[group_col].to_numpy()
    n_splits = min(folds, df[group_col].nunique())
    models = classifiers()
    oof_pred = {n: np.zeros(len(df), dtype=int) for n in models}
    oof_prob = {n: np.zeros(len(df)) for n in models}
    fold_rows = []

    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        for name, model in models.items():
            fitted = clone(model).fit(X.iloc[tr], y[tr])
            pred = fitted.predict(X.iloc[te])
            prob = fitted.predict_proba(X.iloc[te])[:, 1]
            oof_pred[name][te] = pred
            oof_prob[name][te] = prob
            fold_rows.append({"model": name, **class_metrics(y[te], pred, prob)})

    folds_df = pd.DataFrame(fold_rows)
    summary = []
    for name in models:
        sub = folds_df[folds_df["model"] == name]
        row = {"model": name}
        for m in ("accuracy", "precision", "recall", "f1"):
            row[m] = f"{sub[m].mean():.3f} +/- {sub[m].std(ddof=0):.3f}"
        pooled = class_metrics(y, oof_pred[name], oof_prob[name])
        row["auc (pooled)"] = "n/a" if np.isnan(pooled["auc"]) else f"{pooled['auc']:.3f}"
        summary.append(row)
    return models, oof_pred, summary, n_splits


def simulate_policies(df, oof_pred, fixed_n):
    """Average price paid under different buying rules, per flight, using out-of-fold predictions.

    Each flight is evaluated inside its labeled window (not necessarily through
    departure). A model policy buys on the first day the model says 'buy', or on
    the window's last day if it never does. 'buy_last_day' means always waiting.
    The fixed-lead-time policy is only defined for flights whose window contains
    fixed_n days out, so the table shows how many flights each policy covers.
    """
    rows = []
    for fid, g in df.groupby("flight_id"):
        g = g.sort_values("query_date")
        idx = g.index.to_numpy()
        row = {
            "flight": fid,
            "buy_first_day": g["price"].iloc[0],
            "buy_last_day": g["price"].iloc[-1],
            f"fixed_{fixed_n}_days_out": (
                g.loc[(g["dte"] - fixed_n).abs().idxmin(), "price"]
                if g["dte"].min() <= fixed_n <= g["dte"].max() else np.nan
            ),
            "oracle_cheapest": g["price"].min(),
        }
        for name, pred in oof_pred.items():
            if name == "baseline_always_buy":
                continue
            buy_rows = np.where(pred[idx] == 0)[0]
            pick = buy_rows[0] if len(buy_rows) else len(idx) - 1
            row[name] = g["price"].iloc[pick]
        rows.append(row)

    res = pd.DataFrame(rows)
    policies = [c for c in res.columns if c != "flight"]
    table = []
    for p in policies:
        ok = res[p].notna()
        base = res.loc[ok, "buy_first_day"]
        saved = base - res.loc[ok, p]
        table.append(
            {
                "policy": p,
                "flights": int(ok.sum()),
                "avg_price": f"${res.loc[ok, p].mean():.2f}",
                "avg_saved_vs_first_day": f"${saved.mean():+.2f}",
                "pct_vs_first_day": f"{(res.loc[ok, p] / base - 1).mean() * 100:+.1f}%",
                "cheaper_than_first_day": f"{(saved > 0).mean() * 100:.0f}%",
            }
        )
    print(f"\nDOLLARS SAVED (out-of-fold, buying inside each flight's observed window)")
    print(pd.DataFrame(table).to_string(index=False))
    print("Compared per flight against buying on the first observed day. Treat as indicative: "
          "windows end before departure and the sample is small.")


def run_classification(df, args):
    lab = df[df["label"].notna()].reset_index(drop=True)
    if lab["label"].nunique() < 2:
        sys.exit("Labels contain only one class; collect more data or change --horizon/--threshold.")
    print(f"Labeled rows: {len(lab)} from {lab['flight_id'].nunique()} flights | "
          f"'wait' rate: {lab['label'].mean() * 100:.1f}% "
          f"(always-buy accuracy would be {(1 - lab['label'].mean()) * 100:.1f}%)")

    group_col = "route" if args.group_by == "route" else "flight_id"
    folds = lab["route"].nunique() if args.group_by == "route" else args.folds
    models, oof_pred, summary, n_splits = grouped_cv_classify(lab, folds, group_col)
    split_name = ("route (each fold tests on routes never seen in training)"
                  if args.group_by == "route" else "flight")
    print(f"\nGROUPED CROSS-VALIDATION ({n_splits} folds, split by {split_name}; mean +/- std across folds)")
    print("precision/recall/F1 are for the 'wait' class")
    print(pd.DataFrame(summary).to_string(index=False))

    fixed = models["baseline_fixed_days"]
    X_all = lab[NUM_FEATURES + CAT_FEATURES]
    n_tuned = clone(fixed).fit(X_all, lab["label"].astype(int).to_numpy()).n_
    print(f"\n(fixed-days baseline tuned on all data picks N = {n_tuned} days before departure)")

    simulate_policies(lab, oof_pred, args.fixed_n)

    rf = clone(models["random_forest"]).fit(X_all, lab["label"].astype(int).to_numpy())
    names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=names)
    print("\nRANDOM FOREST: top features")
    print(imp.sort_values(ascending=False).head(8).round(3).to_string())

    if args.holdout_from:
        holdout_report(lab, args)


def holdout_report(lab, args):
    cut = pd.Timestamp(args.holdout_from)
    # train labels must not look into the test period
    train = lab[lab["query_date"] + pd.Timedelta(days=args.horizon) < cut]
    test = lab[lab["query_date"] >= cut]
    if train.empty or test.empty or test["label"].nunique() < 2:
        print(f"\nHOLDOUT from {args.holdout_from}: not enough labeled data yet "
              f"(train {len(train)}, test {len(test)}).")
        return
    rows = []
    for name, model in classifiers().items():
        fitted = clone(model).fit(
            train[NUM_FEATURES + CAT_FEATURES], train["label"].astype(int).to_numpy()
        )
        X = test[NUM_FEATURES + CAT_FEATURES]
        pred, prob = fitted.predict(X), fitted.predict_proba(X)[:, 1]
        r = class_metrics(test["label"].astype(int).to_numpy(), pred, prob)
        rows.append({"model": name, **{k: f"{v:.3f}" for k, v in r.items()}})
    print(f"\nTIME HOLDOUT: train on query days before {args.holdout_from} (labels end before the cut), "
          f"test on {args.holdout_from} onward")
    print(f"train rows {len(train)}, test rows {len(test)} ({test['flight_id'].nunique()} flights)")
    print(fmt_table(rows, ["accuracy", "precision", "recall", "f1", "auc"]))


def run_regression(df):
    lab = df[df["future_min"].notna()].reset_index(drop=True)
    X = lab[NUM_FEATURES + CAT_FEATURES]
    ratio = (lab["future_min"] / lab["price"]).to_numpy()
    groups = lab["flight_id"].to_numpy()
    n_splits = min(5, lab["flight_id"].nunique())
    models = regressors()
    fold_rows = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, ratio, groups):
        for name, model in models.items():
            fitted = clone(model).fit(X.iloc[tr], ratio[tr])
            pred_dollars = fitted.predict(X.iloc[te]) * lab["price"].to_numpy()[te]
            true = lab["future_min"].to_numpy()[te]
            fold_rows.append(
                {
                    "model": name,
                    "rmse": np.sqrt(mean_squared_error(true, pred_dollars)),
                    "mae": mean_absolute_error(true, pred_dollars),
                }
            )
    folds_df = pd.DataFrame(fold_rows)
    summary = []
    for name in models:
        sub = folds_df[folds_df["model"] == name]
        summary.append(
            {
                "model": name,
                "RMSE ($)": f"{sub['rmse'].mean():.2f} +/- {sub['rmse'].std(ddof=0):.2f}",
                "MAE ($)": f"{sub['mae'].mean():.2f} +/- {sub['mae'].std(ddof=0):.2f}",
            }
        )
    print(f"Rows: {len(lab)} from {lab['flight_id'].nunique()} flights")
    print(f"\nREGRESSION: predict the lowest price over the next days ({n_splits} grouped folds)")
    print("Models predict the ratio (future lowest / today's price); errors are reported in dollars.")
    print(pd.DataFrame(summary).to_string(index=False))


def recommend(df, route, dep, model_name):
    lab = df[df["label"].notna()].reset_index(drop=True)
    models = classifiers()
    if model_name not in models:
        sys.exit(f"--model must be one of: {', '.join(models)}")
    fitted = clone(models[model_name]).fit(
        lab[NUM_FEATURES + CAT_FEATURES], lab["label"].astype(int).to_numpy()
    )
    flight = df[(df["route"] == route) & (df["departure_date"] == pd.Timestamp(dep))]
    if flight.empty:
        known = sorted(df["flight_id"].unique())
        sys.exit(f"No data for {route} departing {dep}. Tracked flights include:\n  " + "\n  ".join(known[:12]))
    latest = flight.sort_values("query_date").iloc[[-1]]
    prob = fitted.predict_proba(latest[NUM_FEATURES + CAT_FEATURES])[0, 1]
    advice = "WAIT" if prob >= 0.5 else "BUY NOW"
    print(f"{route} departing {dep} | latest data {latest['query_date'].iloc[0].date()} "
          f"({int(latest['dte'].iloc[0])} days out)")
    print(f"Current cheapest fare: ${latest['price'].iloc[0]:.0f}")
    print(f"Model ({model_name}) chance the price drops by the threshold soon: {prob * 100:.0f}%")
    print(f"Recommendation: {advice}")


# ----------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description="Buy-vs-wait flight price models")
    p.add_argument("--csv", default="fare_prices.csv")
    p.add_argument("--source", default="fastflights", help="fastflights (default) or apify")
    p.add_argument("--all-airlines", action="store_true", help="do not filter to major airlines")
    p.add_argument("--horizon", type=int, default=5, help="days ahead the label looks")
    p.add_argument("--threshold", type=float, default=0.05, help="drop size that counts as 'wait'")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--group-by", choices=["flight", "route"], default="flight",
                   help="'route' = leave-one-route-out: test on routes the model never saw")
    p.add_argument("--fixed-n", type=int, default=21, help="days-out for the fixed-lead-time policy")
    p.add_argument("--task", choices=["classify", "regress"], default="classify")
    p.add_argument("--holdout-from", help="YYYY-MM-DD: also evaluate on the newest days")
    p.add_argument("--recommend", nargs=2, metavar=("ROUTE", "DEPARTURE_DATE"))
    p.add_argument("--model", default="gradient_boosting", help="model used by --recommend")
    p.add_argument("--save-dataset", action="store_true", help="write dataset.csv for inspection")
    args = p.parse_args()

    df = build_dataset(args.csv, args.source, not args.all_airlines, args.horizon, args.threshold)
    print(f"Source: {args.source} | flights: {df['flight_id'].nunique()} | "
          f"query days: {df['query_date'].min().date()} to {df['query_date'].max().date()} | "
          f"horizon {args.horizon}d, threshold {args.threshold:.0%}")
    if args.save_dataset:
        df.to_csv("dataset.csv", index=False)
        print("Wrote dataset.csv")

    if args.recommend:
        recommend(df, args.recommend[0], args.recommend[1], args.model)
    elif args.task == "regress":
        run_regression(df)
    else:
        run_classification(df, args)


if __name__ == "__main__":
    main()
