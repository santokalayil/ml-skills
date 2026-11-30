#!/usr/bin/env python3
"""Compare two classifiers on any metric, with a group-aware bootstrap interval.

Use this when the metric is not an average of per-row scores (AUC, recall,
precision, F-beta, precision in the top 10%). For per-row scores such as
accuracy or Brier use compare_programs.py instead.

Input: two CSV files with the same rows, columns
  id,group,y_true,p
where p is the predicted probability of class 1 and group is whatever must
stay together (customer, store, day). Rows are matched by id.

Metrics (--metric):
  auc, ap                      ranking quality (ap = average precision, PR AUC)
  accuracy, recall, precision, f1, fbeta:2     at --threshold
  precision_at:0.1, recall_at:0.1              in the top 10% by score
  logloss, brier                               (lower is better; sign flipped)

Usage:
  python compare_metric.py base.csv cand.csv --metric recall --threshold 0.3 \
      --threshold-cand 0.22 --min-gain 0.02 --n-candidates 2

Thresholded metrics (recall, precision, F-beta, accuracy): give each model the
threshold you chose for it on validation, because the same number means
different things for differently calibrated models.
"""
import argparse
import json
import math
import sys

import numpy as np
import pandas as pd
from sklearn import metrics as M


def make_metric(spec, thr):
    name, _, arg = spec.partition(":")
    if name == "auc":
        return lambda y, p: M.roc_auc_score(y, p)
    if name == "ap":
        return lambda y, p: M.average_precision_score(y, p)
    if name == "accuracy":
        return lambda y, p: M.accuracy_score(y, p >= thr)
    if name == "recall":
        return lambda y, p: M.recall_score(y, p >= thr, zero_division=0)
    if name == "precision":
        return lambda y, p: M.precision_score(y, p >= thr, zero_division=0)
    if name == "f1":
        return lambda y, p: M.f1_score(y, p >= thr, zero_division=0)
    if name == "fbeta":
        b = float(arg)
        return lambda y, p: M.fbeta_score(y, p >= thr, beta=b, zero_division=0)
    if name in ("precision_at", "recall_at"):
        frac = float(arg)

        def top(y, p):
            k = max(1, int(math.ceil(frac * len(y))))
            idx = np.argsort(-p, kind="stable")[:k]
            hit = y[idx].sum()
            return hit / k if name == "precision_at" else hit / max(1, y.sum())
        return top
    if name == "logloss":
        return lambda y, p: -M.log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])
    if name == "brier":
        return lambda y, p: -M.brier_score_loss(y, p)
    sys.exit(f"Unknown metric: {spec}")


def load(path):
    df = pd.read_csv(path).sort_values("id").reset_index(drop=True)
    return df


def compare(base, cand, metric, thr=0.5, min_gain=0.01, n_candidates=1,
            alpha=0.05, n_boot=2000, seed=0, thr_cand=None):
    if not (base["id"].values == cand["id"].values).all():
        sys.exit("The two files must contain the same ids.")
    y = base["y_true"].values.astype(int)
    if not (y == cand["y_true"].values.astype(int)).all():
        sys.exit("y_true differs between the files.")
    fn = make_metric(metric, thr)
    fc = make_metric(metric, thr if thr_cand is None else thr_cand)
    pb, pc = base["p"].values, cand["p"].values
    groups = base["group"].astype(str).values
    uniq = np.unique(groups)
    members = [np.where(groups == g)[0] for g in uniq]

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        if y[idx].min() == y[idx].max():
            continue  # a resample with one class only has no AUC
        diffs.append(fc(y[idx], pc[idx]) - fn(y[idx], pb[idx]))
    diffs = np.array(diffs)

    a = alpha / max(1, n_candidates)  # Bonferroni
    lo, hi = np.quantile(diffs, [a / 2, 1 - a / 2])
    out = {"metric": metric, "rows": int(len(y)), "groups": int(len(uniq)),
           "baseline": float(fn(y, pb)), "candidate": float(fc(y, pc)),
           "diff": float(fc(y, pc) - fn(y, pb)), "ci_level": 1 - a,
           "ci_low": float(lo), "ci_high": float(hi), "resamples_used": int(len(diffs))}
    if metric in ("logloss", "brier"):
        out["note_sign"] = "Values are negated so that higher is better."
    if lo > min_gain:
        out["decision"] = "ACCEPT"
        out["note"] = "The whole interval is above the minimum gain."
    elif hi < 0:
        out["decision"] = "REJECT"
        out["note"] = "The candidate is clearly worse."
    else:
        out["decision"] = "INCONCLUSIVE"
        out["note"] = ("Not shown to reach the minimum gain. This is not proof "
                       "of no difference.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    ap.add_argument("--metric", required=True)
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="threshold for the baseline (and the candidate unless "
                         "--threshold-cand is given)")
    ap.add_argument("--threshold-cand", type=float, default=None,
                    help="the candidate's own threshold, chosen on validation")
    ap.add_argument("--min-gain", type=float, default=0.01)
    ap.add_argument("--n-candidates", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    res = compare(load(a.baseline), load(a.candidate), a.metric, a.threshold,
                  a.min_gain, a.n_candidates, a.alpha, a.n_boot, a.seed,
                  a.threshold_cand)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
