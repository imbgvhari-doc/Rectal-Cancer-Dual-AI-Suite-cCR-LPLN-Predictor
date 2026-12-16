"""
Internal validation of the cCR and LPLN models (TRIPOD+AI style).

What it does, for each outcome:
  * Rebuilds the outcome labels and features exactly as train_models_unified.py does.
  * Compares the XGBoost settings used in train_models_unified.py with a plain
    logistic regression on the same features.
  * Reports three kinds of performance:
      - Apparent: model trained and tested on the same patients (optimistic).
      - Repeated stratified 5-fold cross-validation (out-of-fold predictions).
      - Bootstrap optimism-corrected (Harrell's method).
  * For each: AUC (discrimination), calibration slope and intercept, Brier score,
    and sensitivity / specificity / PPV / NPV at the cut-offs used in app.py.
  * Decision-curve net benefit at a few clinical thresholds.
  * XGBoost feature importance, to check which inputs the model really uses.

Nothing is saved back to the models; the deployed .pkl files are not touched.
All imputation is fitted inside each training fold, so no information leaks
from the test patients.

Usage (runs entirely on your own computer):
    python3 validate_models.py                            # real data file
    python3 validate_models.py dummy_dataset.csv          # synthetic test data
    python3 validate_models.py data.xlsx --repeats 50 --boot 500

Outputs go to ./validation_output/ : validation_report.txt, validation_metrics.csv
and calibration plots (PNG). These contain only summary statistics, no patient rows.
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

REAL_DATA_FILES = [
    "Anonimysed Rectal Cancer Data v5.xlsx",
    "Anonimysed Rectal Cancer Data v5.xlsx - Sheet3 (2).csv",
]

# Cut-offs used in app.py: (positive call at or above, negative call at or below)
APP_CUTOFFS = {"cCR": (0.65, 0.35), "LPLN": (0.60, 0.40)}
DCA_THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]


# ---------------------------------------------------------------------------
# Data preparation: mirrors train_models_unified.py. Keep the two in step.
# ---------------------------------------------------------------------------
def load_data(path):
    if path is None:
        for candidate in REAL_DATA_FILES:
            if os.path.exists(candidate):
                path = candidate
                break
        else:
            sys.exit("No data file found. Pass a path, e.g. python3 validate_models.py dummy_dataset.csv")
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    print(f"Loaded {len(df)} records from {os.path.basename(path)}")
    return df


def find_col(df, *must_contain, last=False):
    hits = [c for c in df.columns if all(s in c for s in must_contain)]
    if not hits:
        sys.exit(f"Could not find a column containing {must_contain}")
    return hits[-1] if last else hits[0]


def prepare(df):
    df = df.copy()
    df["Age"] = pd.to_numeric(df[find_col(df, "Age")], errors="coerce")
    df["Tumor_Height"] = pd.to_numeric(df[find_col(df, "Verge")], errors="coerce")
    df["Wall_Thickness"] = pd.to_numeric(df[find_col(df, "Maximum wall")], errors="coerce")

    # cCR label: patient went on the Watch and Wait pathway
    col_surgery = find_col(df, "Surgery done")
    df["Target_cCR"] = df[col_surgery].astype(str).str.contains("Watch and Wait", case=False, na=False).astype(int)

    # LPLN subset and label
    col_node_pos = find_col(df, "Extra mesorectal lymphnodes positivity", "initial MRI")
    lpln = df[df[col_node_pos].astype(str).str.strip().str.title() == "Yes"].copy()
    col_ctrt = find_col(df, "after CTRT")
    lpln["Target_LPLN"] = lpln[col_ctrt].apply(
        lambda v: 1 if ("no activity" in str(v).lower() or "complete resolution" in str(v).lower()) else 0
    )
    lpln["Initial_LPLN_Size"] = pd.to_numeric(lpln[find_col(df, "Maximum Dimensions", "Lateral")], errors="coerce")
    col_pet = find_col(df, "Lateral pelvic", "PET", last=True)
    lpln["PET_LPLN_Positive"] = lpln[col_pet].astype(str).str.strip().str.title().apply(lambda x: 1 if "Yes" in x else 0)
    return df, lpln


# ---------------------------------------------------------------------------
# Models: same XGBoost settings as train_models_unified.py, plus logistic regression
# ---------------------------------------------------------------------------
def xgb_ccr(y):
    spw = (len(y) - y.sum()) / max(y.sum(), 1)
    return make_pipeline(
        SimpleImputer(strategy="median"),
        xgb.XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3,
                          scale_pos_weight=spw, random_state=42, verbosity=0),
    )


def xgb_lpln(y):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        xgb.XGBClassifier(n_estimators=50, learning_rate=0.05, max_depth=2, random_state=42, verbosity=0),
    )


def logistic(y):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=1e6, max_iter=5000)  # effectively unpenalised,
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _fit_logistic(X, y, offset=None, iters=100):
    """Small Newton-Raphson logistic fit (supports an offset), returns coefficients."""
    X = np.column_stack([np.ones(len(y)), X]) if X is not None else np.ones((len(y), 1))
    off = np.zeros(len(y)) if offset is None else offset
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = np.clip(X @ beta + off, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu) + 1e-9
        H = X.T @ (X * W[:, None])
        g = X.T @ (y - mu)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return np.full(X.shape[1], np.nan)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def calibration(y, p):
    lp = _logit(p)
    slope = _fit_logistic(lp, y)[1]
    citl = _fit_logistic(None, y, offset=lp)[0]  # calibration-in-the-large (intercept with slope fixed at 1)
    return slope, citl


def threshold_stats(y, p, cut):
    pred = (p >= cut).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    div = lambda a, b: a / b if b else np.nan
    return {"sens": div(tp, tp + fn), "spec": div(tn, tn + fp), "ppv": div(tp, tp + fp), "npv": div(tn, tn + fn)}


def net_benefit(y, p, t):
    n = len(y)
    tp = ((p >= t) & (y == 1)).sum(); fp = ((p >= t) & (y == 0)).sum()
    return tp / n - fp / n * t / (1 - t)


def all_metrics(y, p, cut):
    slope, citl = calibration(y, p)
    m = {"auc": roc_auc_score(y, p), "cal_slope": slope, "cal_intercept": citl, "brier": brier_score_loss(y, p)}
    m.update(threshold_stats(y, p, cut))
    return m


# ---------------------------------------------------------------------------
# Validation schemes
# ---------------------------------------------------------------------------
def repeated_cv(make_model, X, y, cut, repeats, folds, seed):
    rows, oof_last = [], None
    for r in range(repeats):
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed + r)
        oof = np.zeros(len(y))
        for tr, te in skf.split(X, y):
            model = make_model(y[tr])
            model.fit(X.iloc[tr], y[tr])
            oof[te] = model.predict_proba(X.iloc[te])[:, 1]
        rows.append(all_metrics(y, oof, cut))
        oof_last = oof if oof_last is None else oof_last + oof
    return pd.DataFrame(rows), oof_last / repeats


def bootstrap_optimism(make_model, X, y, cut, n_boot, seed):
    rng = np.random.default_rng(seed)
    full = make_model(y).fit(X, y)
    apparent = all_metrics(y, full.predict_proba(X)[:, 1], cut)
    optimism, done = [], 0
    while done < n_boot:
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        if yb.sum() < 2 or yb.sum() > len(yb) - 2:
            continue
        mb = make_model(yb).fit(X.iloc[idx], yb)
        m_boot = all_metrics(yb, mb.predict_proba(X.iloc[idx])[:, 1], cut)
        m_orig = all_metrics(y, mb.predict_proba(X)[:, 1], cut)
        optimism.append({"auc": m_boot["auc"] - m_orig["auc"], "brier": m_boot["brier"] - m_orig["brier"],
                         "slope_on_original": m_orig["cal_slope"]})
        done += 1
    opt = pd.DataFrame(optimism)
    # Calibration slope: Harrell's shrinkage estimate, i.e. the average slope of the
    # bootstrap models when applied back to the original patients.
    corrected = {"auc": apparent["auc"] - opt["auc"].mean(),
                 "cal_slope": opt["slope_on_original"].median(),
                 "brier": apparent["brier"] - opt["brier"].mean()}
    return apparent, corrected


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def fmt_ci(series):
    s = series.dropna()
    if s.empty:
        return "n/a"
    return f"{s.mean():.3f} ({s.quantile(0.025):.3f} to {s.quantile(0.975):.3f})"


def plot_calibration(results, outfile, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    for name, (y, p) in results.items():
        bins = np.quantile(p, np.linspace(0, 1, 5 + 1))
        bins[0], bins[-1] = 0, 1
        idx = np.clip(np.digitize(p, bins[1:-1]), 0, 4)
        xs = [p[idx == b].mean() for b in range(5) if (idx == b).any()]
        ys = [y[idx == b].mean() for b in range(5) if (idx == b).any()]
        ax.plot(xs, ys, "o-", label=name)
    ax.set_xlabel("Predicted probability (out-of-fold, averaged over repeats)")
    ax.set_ylabel("Observed proportion")
    ax.set_title(title)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)


def evaluate(outcome, X, y, models, args, out, csv_rows, plot_name=None):
    cut_pos, cut_neg = APP_CUTOFFS[outcome]
    events, n = int(y.sum()), len(y)
    out.append(f"\n{'=' * 78}\n{outcome}: n = {n}, events = {events} ({events / n:.1%}), "
               f"non-events = {n - events}")
    out.append(f"Events per candidate feature: {events / X.shape[1]:.1f} "
               f"(features: {', '.join(X.columns)})")
    if min(events, n - events) < 10:
        out.append("WARNING: fewer than 10 events or non-events; every estimate below is very unstable.")
    folds = min(5, events, n - events)
    calib_curves = {}
    for name, make_model in models.items():
        cv, oof_mean = repeated_cv(make_model, X, y, cut_pos, args.repeats, folds, args.seed)
        apparent, corrected = bootstrap_optimism(make_model, X, y, cut_pos, args.boot, args.seed)
        calib_curves[name] = (y, oof_mean)
        out.append(f"\n-- {name}")
        out.append(f"   Apparent (train = test):    AUC {apparent['auc']:.3f} | cal. slope {apparent['cal_slope']:.2f} "
                   f"| Brier {apparent['brier']:.3f}")
        out.append(f"   Bootstrap optimism-corrected ({args.boot} resamples): AUC {corrected['auc']:.3f} "
                   f"| cal. slope {corrected['cal_slope']:.2f} | Brier {corrected['brier']:.3f}")
        out.append(f"   Repeated {folds}-fold CV x {args.repeats} (mean, 2.5th to 97.5th percentile across repeats):")
        out.append(f"      AUC            {fmt_ci(cv['auc'])}")
        out.append(f"      Cal. slope     {fmt_ci(cv['cal_slope'])}   (1 = ideal; <1 too extreme; >1 too timid)")
        out.append(f"      Cal. intercept {fmt_ci(cv['cal_intercept'])}   (0 = ideal)")
        out.append(f"      Brier          {fmt_ci(cv['brier'])}")
        out.append(f"      At app cut-off >= {cut_pos:.2f}: sens {fmt_ci(cv['sens'])}, spec {fmt_ci(cv['spec'])}")
        out.append(f"                              PPV {fmt_ci(cv['ppv'])}, NPV {fmt_ci(cv['npv'])}")
        out.append(f"      Patients called 'low' (<= {cut_neg:.2f}) who actually had the event: "
                   f"{int(((oof_mean <= cut_neg) & (y == 1)).sum())} of {events}; called 'high' (>= {cut_pos:.2f}) "
                   f"without the event: {int(((oof_mean >= cut_pos) & (y == 0)).sum())} of {n - events}")
        nb = ", ".join(f"{t:.1f}: {net_benefit(y, oof_mean, t):+.3f} (treat-all {net_benefit(y, np.ones(n), t):+.3f})"
                       for t in DCA_THRESHOLDS)
        out.append(f"      Net benefit by threshold: {nb}")

        if "XGBoost" in name:
            fitted = make_model(y).fit(X, y)
            booster = fitted[-1].get_booster()
            gain = booster.get_score(importance_type="gain")
            weight = booster.get_score(importance_type="weight")
            imp = ", ".join(f"{c}: {gain.get(f'f{i}', gain.get(c, 0.0)):.2f} gain / "
                            f"{int(weight.get(f'f{i}', weight.get(c, 0)))} splits"
                            for i, c in enumerate(X.columns))
            out.append(f"   Feature use (full-data fit): {imp}")

        csv_rows.append({"outcome": plot_name or outcome, "model": name, "n": n, "events": events,
                         "apparent_auc": apparent["auc"], "apparent_cal_slope": apparent["cal_slope"],
                         "optimism_corrected_auc": corrected["auc"],
                         "optimism_corrected_cal_slope": corrected["cal_slope"],
                         **{f"cv_{k}_mean": cv[k].mean() for k in cv.columns},
                         **{f"cv_{k}_p2.5": cv[k].quantile(0.025) for k in cv.columns},
                         **{f"cv_{k}_p97.5": cv[k].quantile(0.975) for k in cv.columns}})
    plot_calibration(calib_curves, os.path.join(args.outdir, f"calibration_{plot_name or outcome}.png"),
                     f"{outcome} calibration (cross-validated)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="?", default=None, help="Excel or CSV file (default: the institutional v5 file)")
    ap.add_argument("--repeats", type=int, default=20, help="CV repeats (default 20)")
    ap.add_argument("--boot", type=int, default=200, help="bootstrap resamples (default 200)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--outdir", default="validation_output")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df, lpln = prepare(load_data(args.data))
    out = ["Internal validation report",
           "Apparent performance is optimistic and should not be quoted as model performance.",
           "For XGBoost, quote the repeated cross-validation figures: the bootstrap correction",
           "under-estimates optimism for tree models that memorise duplicated patients.",
           "For logistic regression, both the bootstrap and cross-validation figures are valid."]
    csv_rows = []

    f3 = ["Age", "Tumor_Height", "Wall_Thickness"]
    evaluate("cCR", df[f3].reset_index(drop=True), df["Target_cCR"].to_numpy(),
             {"XGBoost (as trained)": xgb_ccr, "Logistic regression": logistic}, args, out, csv_rows)

    f5 = f3 + ["Initial_LPLN_Size", "PET_LPLN_Positive"]
    X5 = lpln[f5].reset_index(drop=True)
    pet_var = X5["PET_LPLN_Positive"].nunique()
    size_missing = X5["Initial_LPLN_Size"].isna().mean()
    out_note = (f"\nLPLN subset: PET-positive values take {pet_var} distinct value(s); "
                f"baseline node size missing in {size_missing:.0%}.")
    out.append(out_note)
    y_l = lpln["Target_LPLN"].to_numpy()
    # The deployed LPLN model uses 5 inputs; the study summary describes 3. Validate both.
    evaluate("LPLN", X5, y_l, {"XGBoost 5 features (as trained)": xgb_lpln},
             args, out, csv_rows, plot_name="LPLN_5features")
    evaluate("LPLN", X5[f3], y_l, {"XGBoost 3 features (as described)": xgb_lpln,
                                   "Logistic regression 3 features": logistic},
             args, out, csv_rows, plot_name="LPLN_3features")

    report = "\n".join(out)
    print(report)
    with open(os.path.join(args.outdir, "validation_report.txt"), "w") as fh:
        fh.write(report + "\n")
    pd.DataFrame(csv_rows).to_csv(os.path.join(args.outdir, "validation_metrics.csv"), index=False)
    print(f"\nSaved report, metrics CSV and calibration plots to ./{args.outdir}/")


if __name__ == "__main__":
    main()
