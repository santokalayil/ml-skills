import os
import importlib.util, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("ca", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "check_assumptions.py"))
ca = importlib.util.module_from_spec(spec); spec.loader.exec_module(ca)

def run(df, target, kind):
    x, y = ca.design(df, target, None)
    fn = ca.linear_checks if kind == "linear" else ca.logistic_checks
    res, checks = fn(x, y, 0.05)
    return {c["check"].split(" (")[0]: c["status"] for c in checks}, res, x

rng = np.random.default_rng(0); n = 400
x1, x2 = rng.uniform(1, 5, n), rng.normal(size=n)
cases = {
 "linear ok":      pd.DataFrame({"x1": x1, "x2": x2, "y": 2*x1 + x2 + rng.normal(size=n)}),
 "curved":         pd.DataFrame({"x1": x1, "x2": x2, "y": (x1-3)**2*2 + x2 + rng.normal(size=n)*.5}),
 "heteroscedastic":pd.DataFrame({"x1": x1, "x2": x2, "y": 2*x1 + x2 + rng.normal(size=n)*x1**2/2}),
 "collinear":      pd.DataFrame({"x1": x1, "x2": x1 + rng.normal(size=n)*.05, "y": 2*x1 + rng.normal(size=n)}),
}
for k, df in cases.items():
    st, _, _ = run(df, "y", "linear"); print("LINEAR", k, st)

lg = lambda z: 1/(1+np.exp(-z))
logi = {
 "logit linear":  pd.DataFrame({"x1": x1, "x2": x2, "y": (rng.random(n) < lg(1.2*(x1-3)+x2)).astype(float)}),
 "logit curved":  pd.DataFrame({"x1": x1, "x2": x2, "y": (rng.random(n) < lg(3*(x1-3)**2-3)).astype(float)}),
 "separation":    pd.DataFrame({"x1": x1, "x2": x2, "y": (x1 > 3).astype(float)}),
}
for k, df in logi.items():
    st, _, _ = run(df, "y", "logistic"); print("LOGISTIC", k, st)

# false-alarm rate when assumptions hold
reps, hit = 300, {"RESET":0, "BP":0, "JB":0, "INFL":0}
for r in range(reps):
    g = np.random.default_rng(100+r); a, b = g.uniform(1,5,300), g.normal(size=300)
    d = pd.DataFrame({"a": a, "b": b, "y": 2*a+b+g.normal(size=300)})
    st, _, _ = run(d, "y", "linear")
    hit["RESET"] += st["linearity"]=="WARN"; hit["BP"] += st["constant variance"]=="WARN"; hit["JB"] += st["residual normality"]=="WARN"; hit["INFL"] += st["influential points"]=="WARN"
print("false-alarm rate (assumptions true, alpha .05):", {k: round(v/reps,3) for k,v in hit.items()})

# coefficient table
st, res, xx = run(cases["linear ok"], "y", "linear"); print(ca.coefficients(res))
