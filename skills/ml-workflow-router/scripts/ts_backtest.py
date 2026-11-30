#!/usr/bin/env python3
"""Rolling-origin backtest for forecasting models, scored with MASE.

Input: a CSV with one numeric column (default name "y"), ordered by time.
Built-in models: naive (last value), snaive (same point last season),
drift (last value plus average trend), smean (mean of the last K seasons at
each seasonal position). Your own model: a Python file that defines
  forecast(train, h)  ->  sequence of h numbers
where train is a 1-D numpy array containing only the past.

For every forecast origin the model sees only data before the origin and
predicts the next h points. Score per origin = -MASE (higher is better), where
MASE divides the mean absolute error by the in-sample seasonal-naive error of
that origin's training data. Output JSON rows {id, topic, score} per model,
ready for compare_programs.py. Neighbouring origins share data, so origins are
grouped into blocks (topic) of --block consecutive origins and compare_programs
resamples whole blocks.

Usage:
  python ts_backtest.py series.csv --col y --season 12 --horizon 12 \
      --initial 60 --step 6 --out-dir results/ts \
      --models naive,snaive,smean --model-file my_model.py
  python compare_programs.py results/ts/snaive.json results/ts/my_model.json \
      --min-gain 0.02 --n-candidates 2
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np


def f_naive(train, h, m):
    return np.repeat(train[-1], h)


def f_snaive(train, h, m):
    if m <= 1 or len(train) < m:
        return f_naive(train, h, m)
    return np.array([train[len(train) - m + (i % m)] for i in range(h)])


def f_drift(train, h, m):
    if len(train) < 2:
        return f_naive(train, h, m)
    slope = (train[-1] - train[0]) / (len(train) - 1)
    return train[-1] + slope * np.arange(1, h + 1)


def f_smean(train, h, m, k=3):
    if m <= 1 or len(train) < m * 2:
        return f_snaive(train, h, m)
    n_seasons = min(k, len(train) // m)
    last = train[len(train) - n_seasons * m:].reshape(n_seasons, m)
    prof = last.mean(axis=0)
    return np.array([prof[i % m] for i in range(h)])


BUILTIN = {"naive": f_naive, "snaive": f_snaive, "drift": f_drift,
           "smean": f_smean}


def scale(train, m):
    lag = m if m > 1 and len(train) > m else 1
    d = np.abs(train[lag:] - train[:-lag])
    s = float(np.mean(d)) if len(d) else 0.0
    return s


def load_model_file(path):
    spec = importlib.util.spec_from_file_location("user_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return lambda train, h, m: np.asarray(mod.forecast(train, h), float)


def backtest(y, funcs, m, h, initial, step, block):
    y = np.asarray(y, float)
    origins = list(range(initial, len(y) - h + 1, step))
    if not origins:
        raise SystemExit("series too short for these settings")
    out = {name: [] for name in funcs}
    by_h = {name: [] for name in funcs}
    for j, o in enumerate(origins):
        train, actual = y[:o], y[o:o + h]
        sc = scale(train, m)
        if sc == 0:
            continue
        for name, fn in funcs.items():
            pred = np.asarray(fn(train.copy(), h, m), float)
            if pred.shape != (h,) or not np.all(np.isfinite(pred)):
                raise SystemExit(f"model {name} returned a bad forecast")
            err = np.abs(actual - pred)
            out[name].append({"id": f"origin-{o}", "topic": f"block-{j // block}",
                              "score": -float(err.mean() / sc)})
            by_h[name].append(err / sc)
    return out, {n: np.mean(v, axis=0).tolist() for n, v in by_h.items()}, \
        len(origins)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--col", default="y")
    ap.add_argument("--season", type=int, default=1)
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--initial", type=int, required=True)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--block", type=int, default=None,
                    help="origins per block (default: ceil(horizon/step))")
    ap.add_argument("--models", default="naive,snaive")
    ap.add_argument("--model-file", default=None)
    ap.add_argument("--out-dir", default="results/ts")
    a = ap.parse_args()

    import pandas as pd
    y = pd.read_csv(a.csv)[a.col].to_numpy(float)
    funcs = {n: BUILTIN[n] for n in a.models.split(",") if n}
    if a.model_file:
        funcs[os.path.splitext(os.path.basename(a.model_file))[0]] = \
            load_model_file(a.model_file)
    block = a.block or max(1, -(-a.horizon // a.step))
    out, by_h, n = backtest(y, funcs, a.season, a.horizon, a.initial,
                            a.step, block)
    os.makedirs(a.out_dir, exist_ok=True)
    for name, rows in out.items():
        with open(os.path.join(a.out_dir, name + ".json"), "w") as f:
            json.dump(rows, f)
    print(f"{n} origins, block size {block}, horizon {a.horizon}")
    print("model        mean MASE   MASE by horizon step (first, last)")
    for name, rows in out.items():
        mase = -np.mean([r["score"] for r in rows])
        print(f"{name:<12} {mase:9.3f}   {by_h[name][0]:.3f}, {by_h[name][-1]:.3f}")
    print("MASE below 1 means better than in-sample seasonal naive.")


if __name__ == "__main__":
    sys.exit(main())
