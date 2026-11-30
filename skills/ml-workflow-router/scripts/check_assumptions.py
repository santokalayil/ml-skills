#!/usr/bin/env python3
"""Assumption checks and a coefficient table for a linear or logistic model.

Usage:
  python check_assumptions.py data.csv --target price --kind linear
  python check_assumptions.py data.csv --target churn --kind logistic \
      --features age,tenure,plan --json

Each check prints OK, WARN or FAIL with the number behind it. These are
diagnostics, not pass/fail laws. Linearity, constant variance, normality and
independence matter most when you interpret coefficients and p-values. If you
only need predictions, judge the model by held-out error instead.

Coefficient p-values are corrected for the number of predictors (Holm).
"""
import argparse
import json
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera


def design(df, target, features):
    if features is None:
        features = [c for c in df.columns if c != target]
    x = pd.get_dummies(df[features], drop_first=True, dtype=float)
    y = df[target].astype(float)
    ok = x.notna().all(axis=1) & y.notna()
    return x[ok].reset_index(drop=True), y[ok].reset_index(drop=True)


def item(name, status, value, note):
    return {"check": name, "status": status, "value": value, "note": note}


def p_status(p, alpha):
    return "OK" if p >= alpha else "WARN"


def vif_check(x):
    if x.shape[1] < 2:
        return item("multicollinearity (VIF)", "OK", None,
                    "Only one predictor, nothing to compare.")
    xc = sm.add_constant(x)
    vifs = {c: float(variance_inflation_factor(xc.values, i))
            for i, c in enumerate(xc.columns) if c != "const"}
    worst = max(vifs, key=vifs.get)
    v = vifs[worst]
    status = "FAIL" if v > 10 else "WARN" if v > 5 else "OK"
    return item("multicollinearity (VIF)", status, {"max_vif": round(v, 2),
                "column": worst},
                "VIF above 5 means a predictor is largely explained by others; "
                "its coefficient and p-value become unstable.")


def influence_check(cooks, n):
    cut = 4.0 / n
    flagged = int((cooks > cut).sum())
    top = float(cooks.max())
    # About 3-6% of rows exceed 4/n even in clean data, so only a large
    # maximum or a large share is flagged.
    status = "WARN" if (top > 0.5 or flagged / n > 0.10) else "OK"
    return item("influential points (Cook's distance)", status,
                {"above_4_over_n": flagged, "max": round(top, 3)},
                "Refit without the largest rows. If conclusions change, they "
                "depend on a few cases.")


def linear_checks(x, y, alpha):
    xc = sm.add_constant(x)
    res = sm.OLS(y, xc).fit()
    n, k = x.shape
    out = []
    out.append(item("sample size per predictor", "OK" if n / k >= 10 else "WARN",
                    round(n / k, 1), "At least about 10 rows per predictor."))
    cont = [c for c in x.columns if x[c].nunique() > 2]
    if cont:
        xs = xc.copy()
        for c in cont:
            xs[f"{c}^2"] = x[c] ** 2
        r2 = sm.OLS(y, xs).fit()
        p = float(r2.compare_f_test(res)[1])
        worst = min(cont, key=lambda c: r2.pvalues[f"{c}^2"])
        out.append(item("linearity (squared terms added)", p_status(p, alpha),
                        {"p": round(p, 4), "most_curved": worst},
                        "Small p means at least one predictor has a curved effect. "
                        "Plot residuals against that predictor, then add a "
                        "transform or use a tree model."))
    else:
        out.append(item("linearity (squared terms added)", "OK", None,
                        "Skipped: no continuous predictor."))
    p = float(het_breuschpagan(res.resid, res.model.exog)[1])
    out.append(item("constant variance (Breusch-Pagan)", p_status(p, alpha),
                    {"p": round(p, 4)},
                    "Small p means error size changes with the predictors. "
                    "Use robust standard errors or transform the target."))
    p = float(jarque_bera(res.resid)[1])
    out.append(item("residual normality (Jarque-Bera)", p_status(p, alpha),
                    {"p": round(p, 4)},
                    "Matters mainly for small samples; large samples tolerate "
                    "non-normal residuals."))
    dw = float(durbin_watson(res.resid))
    out.append(item("independence (Durbin-Watson)",
                    "OK" if 1.5 <= dw <= 2.5 else "WARN", round(dw, 2),
                    "Meaningful only when rows have a natural order such as time. "
                    "Values far from 2 mean neighbouring errors are correlated."))
    out.append(vif_check(x))
    out.append(influence_check(res.get_influence().cooks_distance[0], n))
    return res, out


def logistic_checks(x, y, alpha):
    if not set(np.unique(y)) <= {0.0, 1.0}:
        sys.exit("For --kind logistic the target must be coded 0/1.")
    n, k = x.shape
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    out = []
    epv = min(n1, n0) / k
    out.append(item("events per predictor", "FAIL" if epv < 5 else "WARN" if epv < 10
                    else "OK", round(epv, 1),
                    "Rows in the rarer class divided by predictors; below 10 "
                    "the estimates are unreliable."))
    xc = sm.add_constant(x)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            res = sm.Logit(y, xc).fit(disp=0, maxiter=200)
        except Exception as exc:  # perfect separation raises in some versions
            out.append(item("separation / convergence", "FAIL", str(exc)[:80],
                            "A predictor separates the classes perfectly or the "
                            "fit did not converge. Remove it or use regularization."))
            return None, out
    bad = [str(w.message)[:80] for w in caught
           if "separation" in str(w.message).lower() or "converge" in str(w.message).lower()]
    out.append(item("separation / convergence", "FAIL" if bad else "OK", bad or None,
                    "Perfect separation makes coefficients meaningless."))

    cont = [c for c in x.columns if x[c].nunique() > 2 and (x[c] > 0).all()]
    if cont:
        xt = xc.copy()
        for c in cont:
            xt[f"{c}:ln"] = x[c] * np.log(x[c])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                rt = sm.Logit(y, xt).fit(disp=0, maxiter=200)
                a = alpha / len(cont)  # Bonferroni over the tested predictors
                ps = {c: float(rt.pvalues[f"{c}:ln"]) for c in cont}
                worst = min(ps, key=ps.get)
                out.append(item("linearity of the logit (Box-Tidwell)",
                                "OK" if ps[worst] >= a else "WARN",
                                {"smallest_p": round(ps[worst], 4), "column": worst,
                                 "threshold": round(a, 4)},
                                "Small p means the log-odds are not a straight "
                                "line in that predictor. Try a transform, bins or "
                                "a tree model."))
            except Exception as exc:
                out.append(item("linearity of the logit (Box-Tidwell)", "WARN",
                                str(exc)[:80], "Could not be fitted."))
    else:
        out.append(item("linearity of the logit (Box-Tidwell)", "OK", None,
                        "Skipped: no continuous predictor with all values > 0."))
    out.append(vif_check(x))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            glm = sm.GLM(y, xc, family=sm.families.Binomial()).fit()
            cooks = glm.get_influence().cooks_distance[0]
        out.append(influence_check(cooks, n))
    except Exception as exc:
        out.append(item("influential points (Cook's distance)", "WARN",
                        str(exc)[:80], "Could not be computed."))
    return res, out


def coefficients(res):
    ci = res.conf_int()
    names = [n for n in res.params.index if n != "const"]
    holm = multipletests([res.pvalues[n] for n in names], method="holm")[1] \
        if names else []
    rows = []
    for n, ph in zip(names, holm):
        rows.append({"term": n, "coef": round(float(res.params[n]), 4),
                     "ci_low": round(float(ci.loc[n, 0]), 4),
                     "ci_high": round(float(ci.loc[n, 1]), 4),
                     "p": round(float(res.pvalues[n]), 4),
                     "p_holm": round(float(ph), 4)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--target", required=True)
    ap.add_argument("--kind", choices=["linear", "logistic"], required=True)
    ap.add_argument("--features", default=None, help="comma separated; default all")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    feats = a.features.split(",") if a.features else None
    x, y = design(df, a.target, feats)
    fn = linear_checks if a.kind == "linear" else logistic_checks
    res, checks = fn(x, y, a.alpha)
    report = {"rows": int(len(y)), "predictors": int(x.shape[1]), "checks": checks,
              "coefficients": coefficients(res) if res is not None else []}
    if a.json:
        print(json.dumps(report, indent=2, default=str))
        return
    print(f"rows={report['rows']} predictors={report['predictors']}")
    for c in checks:
        print(f"[{c['status']:4}] {c['check']}: {c['value']}")
        if c["status"] != "OK":
            print(f"       {c['note']}")
    for r in report["coefficients"]:
        print(f"  {r['term']:<20} coef={r['coef']:>9} "
              f"CI=({r['ci_low']}, {r['ci_high']}) p_holm={r['p_holm']}")


if __name__ == "__main__":
    main()
