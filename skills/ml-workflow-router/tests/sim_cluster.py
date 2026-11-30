"""Test cluster_check.py on blobs, uniform noise, moons, unscaled features."""
import os, subprocess, sys, tempfile, json
import numpy as np, pandas as pd
from sklearn.datasets import make_blobs, make_moons
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts")
d = tempfile.mkdtemp()
def run(name, X, extra=()):
    pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])]).to_csv(f"{d}/{name}.csv", index=False)
    r = subprocess.run([sys.executable, f"{S}/cluster_check.py", f"{d}/{name}.csv", "--json", f"{d}/{name}.json", "--plot", f"{d}/{name}.png", *extra], capture_output=True, text=True)
    print("=====", name, "rc", r.returncode); print(r.stdout[-1400:]); print(r.stderr[-300:])
Xb, _ = make_blobs(600, centers=4, cluster_std=0.8, n_features=4, random_state=1)
run("blobs4", Xb)
rng = np.random.default_rng(0)
run("uniform", rng.uniform(size=(600, 4)))
Xm, _ = make_moons(600, noise=0.05, random_state=0)
run("moons", Xm)
# scale trap: blob structure lives in small-scale feature, a huge-scale noise feature
Xs, _ = make_blobs(600, centers=3, cluster_std=0.6, n_features=2, random_state=2)
Xs = np.column_stack([Xs, rng.normal(0, 1000, 600)])
run("scale_trap_scaled", Xs)
run("scale_trap_raw", Xs, ["--scale", "none"])
