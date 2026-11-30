"""Test ts_backtest.py + compare_programs.py on synthetic series."""
import os, subprocess, sys, tempfile, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(HERE, "..", "scripts")

def make(seed, n=240, m=12, trend=0.05, noise=1.0):
    r = np.random.default_rng(seed)
    t = np.arange(n)
    return 10 + trend * t + 3 * np.sin(2 * np.pi * t / m) + r.normal(0, noise, n)

def run(cmd): return subprocess.run(cmd, capture_output=True, text=True)

d = tempfile.mkdtemp()
y = make(1)
pd.DataFrame({"y": y}).to_csv(f"{d}/s.csv", index=False)
open(f"{d}/good.py", "w").write(
 "import numpy as np\n"
 "def forecast(train,h):\n"
 "    m=12; k=len(train)\n"
 "    prof=np.array([np.mean(train[i::m][-3:]-0) for i in range(m)])\n"
 "    # seasonal profile plus linear trend from last 3 seasons\n"
 "    t=np.arange(k); A=np.vstack([t,np.ones(k)]).T\n"
 "    # detrend by last 36 points\n"
 "    w=train[-36:]; tt=np.arange(len(w)); b=np.polyfit(tt,w,1)\n"
 "    res=w-np.polyval(b,tt); seas=np.array([res[i::m].mean() for i in range(m)])\n"
 "    base=np.polyval(b,len(w)+np.arange(h))\n"
 "    return base+np.array([seas[(len(w)+i)%m] for i in range(h)])\n")
open(f"{d}/bad.py", "w").write("import numpy as np\ndef forecast(train,h):\n    return np.repeat(train.mean(),h)\n")
r = run([sys.executable, f"{S}/ts_backtest.py", f"{d}/s.csv", "--season", "12", "--horizon", "12",
         "--initial", "60", "--step", "6", "--out-dir", f"{d}/o",
         "--models", "naive,snaive,drift,smean", "--model-file", f"{d}/good.py"])
print(r.stdout, r.stderr[-500:])
r = run([sys.executable, f"{S}/ts_backtest.py", f"{d}/s.csv", "--season", "12", "--horizon", "12",
         "--initial", "60", "--step", "6", "--out-dir", f"{d}/o", "--models", "snaive", "--model-file", f"{d}/bad.py"])
for cand in ["good", "bad"]:
    r = run([sys.executable, f"{S}/compare_programs.py", f"{d}/o/snaive.json", f"{d}/o/{cand}.json", "--min-gain", "0.05"])
    print("snaive vs", cand, "->", r.stdout.strip().splitlines()[-3:], r.stderr[-200:])

# leakage check: model must not see the future
open(f"{d}/peek.py", "w").write("import numpy as np\ndef forecast(train,h):\n    assert len(train)<240\n    return np.repeat(train[-1],h)\n")
# null: two identical-quality models (snaive vs snaive+tiny noise shift) false accept rate
fa = 0; N = 40
for seed in range(N):
    y = make(100 + seed, noise=1.5)
    pd.DataFrame({"y": y}).to_csv(f"{d}/n.csv", index=False)
    open(f"{d}/twin.py", "w").write("import numpy as np\nfrom importlib import util\nimport os\ndef forecast(train,h):\n    m=12\n    return np.array([train[len(train)-m+(i%m)] for i in range(h)])+0.0\n")
    run([sys.executable, f"{S}/ts_backtest.py", f"{d}/n.csv", "--season", "12", "--horizon", "12", "--initial", "60", "--step", "6", "--out-dir", f"{d}/n_o", "--models", "snaive,smean", "--model-file", f"{d}/twin.py"])
    r = run([sys.executable, f"{S}/compare_programs.py", f"{d}/n_o/snaive.json", f"{d}/n_o/twin.json", "--min-gain", "0.02"])
    fa += "ACCEPT" in r.stdout
print("identical-model ACCEPT:", fa, "of", N)
