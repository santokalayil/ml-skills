#!/usr/bin/env python3
"""Check whether a dataset has cluster structure and compare candidate k.

Reads a CSV of numeric features (no target). For each k in a range it reports
inertia (k-means only), silhouette, Calinski-Harabasz, Davies-Bouldin, the gap
statistic (uniform reference, 1-standard-error rule) and subsample stability (adjusted Rand index between clusterings of two random 80%
subsamples, compared on the shared rows; the stability pick is the largest k
with ARI of at least 0.9). It also compares the best silhouette
with a null built by shuffling every column independently, and, for
agglomerative clustering, reports the cophenetic correlation of each linkage.

It does NOT pick k for you and does NOT detect non-spherical shapes: look at
the plot (--plot), and use density or mixture methods if clusters are curved
or very different in size. The elbow is printed as percent inertia drop only;
an elbow alone is not a reliable choice.

Usage:
  python cluster_check.py data.csv --features a,b,c --algo kmeans \
      --k-min 2 --k-max 10 --scale standard --plot check.png
  python cluster_check.py data.csv --algo agglomerative --linkage ward
Requires: numpy, pandas, scikit-learn, scipy (matplotlib for --plot).
"""
import argparse
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler, StandardScaler


def make_model(algo, k, linkage, seed):
    if algo == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=seed)
    if algo == "agglomerative":
        return AgglomerativeClustering(n_clusters=k, linkage=linkage)
    if algo == "gmm":
        return GaussianMixture(n_components=k, n_init=5, random_state=seed)
    raise SystemExit("unknown algo")


def labels_of(algo, k, linkage, X, seed):
    m = make_model(algo, k, linkage, seed)
    return m.fit_predict(X)


def inertia_of(X, lab):
    s = 0.0
    for c in np.unique(lab):
        pts = X[lab == c]
        s += float(((pts - pts.mean(axis=0)) ** 2).sum())
    return s


def gap_statistic(X, ks, algo, linkage, B, seed):
    """Tibshirani gap with a reference drawn uniformly in the PCA-rotated box."""
    rng = np.random.default_rng(seed)
    pca = PCA(n_components=min(X.shape)).fit(X)
    Z = pca.transform(X)
    lo, hi = Z.min(axis=0), Z.max(axis=0)
    logw = {k: np.log(max(inertia_of(X, labels_of(algo, k, linkage, X, seed)), 1e-12))
            for k in ks}
    ref = {k: [] for k in ks}
    for _ in range(B):
        R = rng.uniform(lo, hi, size=Z.shape)
        for k in ks:
            lab = labels_of(algo, k, linkage, R, seed)
            ref[k].append(np.log(max(inertia_of(R, lab), 1e-12)))
    gap, sk = {}, {}
    for k in ks:
        r = np.array(ref[k])
        gap[k] = float(r.mean() - logw[k])
        sk[k] = float(r.std(ddof=0) * np.sqrt(1 + 1 / B))
    best = None
    for k in ks[:-1]:
        if gap[k] >= gap[k + 1] - sk[k + 1]:
            best = k
            break
    return gap, sk, best


def stability(X, k, algo, linkage, pairs, frac, seed):
    rng = np.random.default_rng(seed)
    n = len(X)
    m = int(frac * n)
    out = []
    for _ in range(pairs):
        a = rng.choice(n, m, replace=False)
        b = rng.choice(n, m, replace=False)
        common = np.intersect1d(a, b)
        if len(common) < 10:
            continue
        la = dict(zip(a, labels_of(algo, k, linkage, X[a], rng.integers(1e9))))
        lb = dict(zip(b, labels_of(algo, k, linkage, X[b], rng.integers(1e9))))
        out.append(adjusted_rand_score([la[i] for i in common],
                                       [lb[i] for i in common]))
    return float(np.mean(out)) if out else float("nan")


def null_silhouette(X, ks, algo, linkage, reps, seed):
    rng = np.random.default_rng(seed)
    best = []
    for _ in range(reps):
        Y = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
        sc = [silhouette_score(Y, labels_of(algo, k, linkage, Y, seed)) for k in ks]
        best.append(max(sc))
    return float(np.mean(best)), float(np.quantile(best, 0.95))


def cophenetic_report(X):
    from scipy.cluster.hierarchy import cophenet, linkage as sl
    from scipy.spatial.distance import pdist
    d = pdist(X)
    res = {}
    for method in ["single", "complete", "average", "ward"]:
        c, _ = cophenet(sl(X, method=method), d)
        res[method] = float(c)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--features", default=None, help="comma list; default all numeric")
    ap.add_argument("--algo", default="kmeans", choices=["kmeans", "agglomerative", "gmm"])
    ap.add_argument("--linkage", default="ward")
    ap.add_argument("--scale", default="standard", choices=["standard", "robust", "none"])
    ap.add_argument("--k-min", type=int, default=2)
    ap.add_argument("--k-max", type=int, default=10)
    ap.add_argument("--gap-refs", type=int, default=10)
    ap.add_argument("--stab-pairs", type=int, default=15)
    ap.add_argument("--null-reps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")

    df = pd.read_csv(a.csv)
    cols = a.features.split(",") if a.features else \
        list(df.select_dtypes("number").columns)
    X = df[cols].dropna().to_numpy(float)
    n, p = X.shape
    if n < 30:
        raise SystemExit("too few rows for a stable check (need about 30+)")
    if a.scale == "standard":
        X = StandardScaler().fit_transform(X)
    elif a.scale == "robust":
        X = RobustScaler().fit_transform(X)
    ks = list(range(a.k_min, a.k_max + 1))

    rows = []
    prev_in = None
    for k in ks:
        lab = labels_of(a.algo, k, a.linkage, X, a.seed)
        inert = inertia_of(X, lab)
        sizes = np.bincount(lab)
        rows.append({
            "k": k, "inertia": inert,
            "inertia_drop_pct": None if prev_in is None else 100 * (prev_in - inert) / prev_in,
            "silhouette": float(silhouette_score(X, lab)),
            "calinski_harabasz": float(calinski_harabasz_score(X, lab)),
            "davies_bouldin": float(davies_bouldin_score(X, lab)),
            "min_cluster_share": float(sizes.min() / n),
            "stability_ari": stability(X, k, a.algo, a.linkage, a.stab_pairs, 0.8, a.seed),
        })
        prev_in = inert
    gap, sk, gap_k = gap_statistic(X, ks, a.algo, a.linkage, a.gap_refs, a.seed)
    for r in rows:
        r["gap"] = gap[r["k"]]
    null_mean, null_95 = null_silhouette(X, ks, a.algo, a.linkage, a.null_reps, a.seed)

    by = lambda key, sign=1: max(rows, key=lambda r: sign * r[key])["k"]
    picks = {"silhouette": by("silhouette"), "calinski_harabasz": by("calinski_harabasz"),
             "davies_bouldin": by("davies_bouldin", -1), "gap_1se": gap_k,
             "stability": max([r["k"] for r in rows if r["stability_ari"] >= 0.9],
                              default=None)}
    best_sil = max(r["silhouette"] for r in rows)
    verdict = []
    if best_sil < null_95:
        verdict.append("NO CLEAR STRUCTURE: best silhouette is not above the shuffled-column null (95th pct).")
    elif best_sil < 0.25:
        verdict.append("WEAK STRUCTURE: best silhouette below 0.25.")
    else:
        verdict.append("Structure above the shuffled-column null.")
    if len(set(v for v in picks.values() if v)) > 2:
        verdict.append("Criteria disagree on k; choose by stability and usefulness, and say so.")
    out = {"n": n, "features": cols, "algo": a.algo, "scale": a.scale,
           "table": rows, "picks": picks,
           "null_silhouette": {"mean": null_mean, "p95": null_95, "real_best": best_sil},
           "verdict": verdict}
    if True:
        out["cophenetic_correlation"] = cophenetic_report(X) if n <= 3000 else None

    print(f"n={n} features={p} algo={a.algo} scale={a.scale}")
    print(" k  inertia  drop%  silh   CH     DB    gap    minshare stabARI")
    for r in rows:
        d = "  -  " if r["inertia_drop_pct"] is None else f"{r['inertia_drop_pct']:5.1f}"
        print(f"{r['k']:2d} {r['inertia']:8.1f} {d} {r['silhouette']:6.3f} "
              f"{r['calinski_harabasz']:6.1f} {r['davies_bouldin']:5.2f} {r['gap']:6.3f} "
              f"{r['min_cluster_share']:7.3f} {r['stability_ari']:7.3f}")
    print("picks by criterion:", picks)
    print(f"null silhouette (shuffled columns): mean {null_mean:.3f}, 95th pct {null_95:.3f}; real best {best_sil:.3f}")
    if out.get("cophenetic_correlation"):
        print("cophenetic correlation by linkage:", {k: round(v, 3) for k, v in out["cophenetic_correlation"].items()})
    for v in verdict:
        print(v)
    print("Reminder: this does not test cluster shape; inspect the plot. Elbow alone is unreliable.")

    if a.json:
        json.dump(out, open(a.json, "w"), indent=2)
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 3, figsize=(12, 7))
        kk = [r["k"] for r in rows]
        for axis, key, ttl in [(ax[0, 0], "inertia", "inertia (elbow view)"),
                               (ax[0, 1], "silhouette", "silhouette"),
                               (ax[0, 2], "calinski_harabasz", "Calinski-Harabasz"),
                               (ax[1, 0], "gap", "gap statistic"),
                               (ax[1, 1], "stability_ari", "stability (ARI)")]:
            axis.plot(kk, [r[key] for r in rows], "o-")
            axis.set_title(ttl)
            axis.set_xlabel("k")
        kshow = picks["stability"] or picks["silhouette"]
        lab = labels_of(a.algo, kshow, a.linkage, X, a.seed)
        Z = PCA(n_components=2).fit_transform(X)
        ax[1, 2].scatter(Z[:, 0], Z[:, 1], c=lab, s=8)
        ax[1, 2].set_title(f"PCA view, k={kshow}")
        fig.tight_layout()
        fig.savefig(a.plot, dpi=110)


if __name__ == "__main__":
    sys.exit(main())
