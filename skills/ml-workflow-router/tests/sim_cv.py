import json, subprocess, sys, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def out_of_fold_rows(model, X, y, groups, n_splits=5):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits).split(X, y, groups):
        m = clone(model).fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    score = 1 - (p - y) ** 2          # per-row score in [0, 1]
    return [{"id": int(i), "topic": str(g), "score": float(s)}
            for i, (g, s) in enumerate(zip(groups, score))]

models = {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
          "forest": RandomForestClassifier(200, random_state=0, n_jobs=-1),
          "boosting": HistGradientBoostingClassifier(random_state=0)}

def make(kind, seed=0, G=80, per=12):
    g = np.random.default_rng(seed); n = G*per
    groups = np.repeat(np.arange(G), per)
    X = g.normal(size=(n, 4)); shift = np.repeat(g.normal(0, .3, G), per)
    z = (1.5*X[:,0] - X[:,1] + shift) if kind == "linear" else (2*np.sin(2*X[:,0])*X[:,1] + 1.5*(X[:,2]**2 - 1) + shift)
    y = (g.random(n) < 1/(1+np.exp(-z))).astype(int)
    return X, y, groups

script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "compare_programs.py")
for kind in ["linear", "nonlinear"]:
    X, y, groups = make(kind)
    for name, m in models.items():
        json.dump(out_of_fold_rows(m, X, y, groups), open(f"/tmp/cv/{name}.json", "w"))
    for cand in ["forest", "boosting"]:
        r = subprocess.run([sys.executable, script, "/tmp/cv/logistic.json", f"/tmp/cv/{cand}.json",
                            "--min-gain", "0.01", "--n-candidates", "2"], capture_output=True, text=True)
        d = json.loads(r.stdout)
        print(kind, "logistic ->", cand, "| diff %.3f CI(%.3f, %.3f) %s" % (d["diff"], d["ci_low"], d["ci_high"], d["decision"]))
