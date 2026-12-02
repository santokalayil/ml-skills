import os
import importlib.util, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("cm", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "compare_metric.py"))
cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)

def data(seed, G=60, per=15, strength_b=1.0, strength_a=1.0):
    g = np.random.default_rng(seed); n = G*per
    grp = np.repeat(np.arange(G), per); latent = g.normal(size=n) + np.repeat(g.normal(0,.4,G), per)
    y = (g.random(n) < 1/(1+np.exp(-(latent*1.5-2.2)))).astype(int)   # ~20% positives
    sig = lambda s, noise: 1/(1+np.exp(-(s*latent + g.normal(size=n)*noise)))
    base = pd.DataFrame({"id": range(n), "group": grp, "y_true": y, "p": sig(strength_a, 1.2)})
    cand = base.copy(); cand["p"] = sig(strength_b, 0.4 if strength_b != strength_a else 1.2)
    return base, cand

reps = 60
for label, kw in [("candidate truly better", dict(strength_b=2.0)), ("same quality (null)", dict())]:
    for metric, thr in [("auc", .5), ("ap", .5), ("recall", .25), ("precision_at:0.1", .5)]:
        dec = {}
        for r in range(reps):
            b, c = data(r, **kw)
            res = cm.compare(b, c, metric, thr, min_gain=0.01, n_boot=300, seed=r)
            dec[res["decision"]] = dec.get(res["decision"], 0) + 1
        print(f"{label:24} {metric:18}", {k: round(v/reps, 2) for k, v in sorted(dec.items())})
b, c = data(1, strength_b=2.0); b.to_csv("/tmp/m_base.csv", index=False); c.to_csv("/tmp/m_cand.csv", index=False)
