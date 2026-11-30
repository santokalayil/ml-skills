---
name: ml-workflow-router
description: Build and evaluate an ML model or clustering for tabular, time-series, text, image or audio data: choose metric from the problem, apply shared safeguards, then the data-type module.
---

# ML workflow router

## Step 0: route
Ask for, or state: what one example (row) is; the target; what the output is
used for; which error costs more; how rare the positive class is; whether
order in time matters; whether predictions are enough or explanations are
needed. Then pick the module:
- rows and columns, no time order -> TABULAR
- ordered by time, forecasting the future -> TIME SERIES
- documents, messages, reviews -> TEXT
- photos, scans, frames -> IMAGE
- sound clips, songs, speech -> AUDIO
- no target to predict, goal is groups or structure -> CLUSTERING
- graphs: say this is not covered and stop.
- decisions with a reward after each action (which offer to show, which price
  to set): reinforcement learning. Guidance only, no tested scripts. If the
  action does not change future situations, a contextual bandit is enough; if
  it does, it is full RL, which needs more data and care. Start with the
  bandit, and only with logged exploration data. Offline evaluation is hard (off-policy evaluation), so the
  usual frozen test and compare scripts do not apply directly. Log the
  probability of the action chosen each time; without it the evaluation is not
  possible. Estimates (inverse propensity or doubly robust) need the old policy
  to have tried the actions the new one would choose, and can still mislead
  when rewards arrive late or the world drifts; a small gain may be
  undetectable offline.
If an LLM prompt is the thing being tuned, use the prompt-tuning workflow.

## Common core (every module)
Scope: for CLUSTERING (no target) C1 becomes purpose + stability + usefulness,
and C2, the ACCEPT rule of C6 and a labelled frozen-test metric do not apply;
C3 (no row in two sets), C4, C8 and C9 still do. For TIME SERIES C3 and C7 use
time order.
C1 Metric: ONE primary metric, at most 2 guard metrics with limits, the
   smallest improvement that matters. Recall/F-beta if misses cost more,
   precision if false alarms cost more, precision/recall at top k for limited
   capacity, ROC AUC for balanced ranking, PR AUC for rare positives, log
   loss/Brier + calibration for probabilities, accuracy only for balanced
   classes with equal costs, macro-F1 for multiclass, MAE/RMSE/MASE for
   numeric targets. Write metric, reason, assumptions in decisions.md before
   any score.
C2 Threshold: per model, on validation, by cost or constraint. Never 0.5.
C3 Split so that nothing related sits on both sides: by group (customer,
   patient, song, speaker, author) or by time. Freeze about 20% as test in its
   own folder. Only scripts/eval_test.py reads it, once. The agent writes
   eval_test.py and make_report.py per project; they are not bundled.
C4 Leakage: list columns/features/segments that carry the answer or exist only
   after the outcome. Ask before keeping a suspected leak.
C5 Baselines first (constant or naive, then a simple model).
C6 Compare candidates with grouped or time-ordered cross-validation.
   Per-row-score metrics: scripts/compare_programs.py. AUC, PR AUC, recall,
   precision, F-beta, top-k: scripts/compare_metric.py. Use --min-gain and
   --n-candidates. Keep a model only on ACCEPT with no guard metric below its
   limit. INCONCLUSIVE is not "no difference".
   Tuning (use when no AutoML tool exists): tune only the finalists (at most
   2). One rule: 1-2 parameters, small grid; 3 or more, or slow fits, Optuna
   (TPE) with a fixed trial budget, e.g. 50 to 100 (our rule of thumb, fewer
   with small data); random search (log scale for rates and penalties) is the
   simple baseline, since it is usually more efficient than a grid when only a
   few parameters matter. Search inside the same grouped or time-ordered folds,
   on the training split only (rolling splits for time series). The best score
   after many configurations is optimistic: never use it as the ACCEPT
   evidence. Judge the tuned model on data the search never saw: nested CV
   (inner loop tunes, outer loop evaluates) or a validation block, meaning a
   group or time block carved from the training split, never from test. Inside
   the search prefer repeated CV to a single holdout split (it reduces
   overtuning, mostly on small data; for grouped data use shuffled GroupKFold).
   Flat CV (tune and pick on the same folds) is often enough for choosing
   between algorithms, but its score is optimistic: do not report it.
   Log the number of configurations tried in decisions.md for transparency.
   Set --n-candidates to the number of tuned models compared on the unseen
   data (at most 2), not to the number of trials: the correction is Bonferroni,
   so 100 would make every interval too wide to decide anything.
   Tune before switching model family: in one 176-dataset study 30 random
   search trials on CatBoost helped more than choosing neural net versus
   boosting on about a third of the datasets. With almost no budget, start from
   pre-tuned defaults (they beat library defaults but not full tuning). For
   tree boosting one study found TPE (Optuna's default) a better accuracy-time
   trade-off than random or grid search, and Hyperband weaker (one study, tree
   boosting only). Skip LLM-based tuning advisors: one study found their gain
   came from the default setting.
   Standard practice, not from the studies above: do all preprocessing
   (imputation, encoding, scaling, feature selection, target encoding) inside
   each fold with a pipeline; early stopping uses an inner split, never the
   evaluation fold, and Optuna pruning helps when fits are slow; tune on the C1
   primary metric (rare positives: PR AUC or log loss, not accuracy) and pick
   the C2 threshold inside the inner loop; fix seeds, save the Optuna study,
   record library versions; after tuning refit the chosen configuration on the
   whole training split before the frozen test, and calibrate if probabilities
   are used. Time series: tune inside the rolling origins of ts_backtest.py,
   with a gap between train and validation when features use lags. Re-run any
   TabPFN or MLP comparison against the tuned boosting finalist.
   Never touch the test split.
   Repeated checks: the compare scripts already give a group bootstrap
   interval; for stochastic models repeat with several seeds.
C7 Frozen test (for time series: the last period) once for baseline and chosen model: primary metric with
   interval, guard metrics, errors by subgroup (information only).
C8 decisions.md: every choice with alternatives, evidence, reason. Build
   report.html from result files with no hand-typed numbers. Include rejected
   and inconclusive results.
C9 Never change test rows or labels without telling the user.
C10 Newer methods (foundation models, tabular foundation models, conformal
   prediction) enter only through this gate: (a) documented in a paper or
   benchmark, (b) beats the baseline under the same split and the C6
   comparison, (c) license and data-privacy terms checked (cloud APIs send
   data out; use local packages for confidential data), (d) for pretrained
   models, checked that the evaluation data was not in their pretraining
   data. Otherwise leave it out and say why in decisions.md. Compare against a
   tuned gradient-boosting baseline, not library defaults (in one churn study
   tuning closed about a third of the gap to TabPFN).
C11 Deep learning (neural networks) is the last resort, never the default.
   Try it only when ALL hold: (a) the module's simple and strongest classical
   candidates, and a frozen-pretrained-feature baseline where one exists, were
   run under the same split and compared by C6, and the remaining gap matters
   for the C1 metric; (b) the data suit it: large data for the modality, many
   related series, or a pretrained model. With small data use frozen features
   or a linear probe, not full fine-tuning or training from scratch. No sourced
   size threshold exists, so check a learning curve (train on 25%, 50%, 100% of
   the training data) and go on only if it is still improving; (c) the user
   accepts the compute and time cost; (d) at least 5 seeds, report mean and
   spread, average per-row scores over seeds before compare_programs.py or
   compare_metric.py; one lucky seed is not evidence; (e) leakage,
   contamination, license and privacy checks as in C10; (f) frozen test used
   once. Otherwise write in decisions.md that deep learning was skipped and why.
   Frozen pretrained features with a linear probe or simple classifier belong
   to the baseline step, not to the deep-learning step; fine-tuning, training a
   network or a neural forecaster is the deep-learning step. TabPFN enters via C10.
   Transfer learning (reusing a model pretrained on other data) is the usual
   way to use deep learning with limited data, but it is a candidate, not an
   assumption: compare with and without it under C6. It helps most when target
   data are few and source and target are related, and it can hurt when they
   differ (negative transfer). Linear, logistic, tree and k-means models cannot
   be pretrained; they can take pretrained embeddings as inputs. One source
   says gradient boosting offers no pretrain-and-reuse route (training can still
   continue from an existing model).

If data change over time (drift): this is not reinforcement learning. Retrain
the supervised model on newer data, with the same split rules and the same C6
comparison against the current model, on the newest time block (time-ordered,
not random). A reasonable starting default is retraining on a schedule (plus
incremental updates if cheap) with drift detectors for monitoring: in one
simulated study scheduled retraining beat error- or ADWIN-triggered retraining
for frozen models, except under recurring drift; real data may differ.
Monitoring needs labels, so allow for label delay.

Process notes (with C3-C8): use separate roles if sub-agents exist: a data
auditor (inspects and splits, never fits final models), a modeler (never touches
the test split) and an independent reviewer (reads the final result and logs).
Tune at most 2 finalists, on the training split only (see C6 tuning). The final test also
reports calibration for classifiers and the train-to-test gap. With new data:
refit, run the whole suite again to catch regressions, log the scores.

## Module: TABULAR (scripts tested on synthetic data)
- Audit types, missing values, duplicates, ID-like columns.
- Linear/logistic candidate: run scripts/check_assumptions.py (linearity,
  heteroscedasticity, normality, autocorrelation, VIF, Cook's distance,
  events per predictor, separation). Explain every WARN/FAIL and try the fix.
  Matters mainly when explanations are needed.
- Candidates: linear/logistic, tree, random forest, gradient boosting.
- Explanations: coefficient + interval + Holm p-value (statistical) and
  permutation importance (predictive) reported separately; never causal.
- Thousands of one-hot columns: use scipy.sparse; skip the statsmodels checks
  and rely on regularization and held-out error.
- Optional candidate (C10 gate): TabPFN tabular foundation model for up to
  about 50,000 rows and 2,000 features, local package only for confidential
  data. Refit it on train + validation before the final test. Its published
  benchmarks use i.i.d. splits, so test it under the group/time split.
- Tuned boosting remains a strong contender; ensembling several configurations
  and a sound validation scheme matter (TabArena).
- Deep learning (C11): boosting usually wins on skewed or irregular features;
  try an MLP or ResNet-style net only with large data and ensembling. For small
  data the pretrained option is TabPFN (C10). Fine-tuning a deep tabular model
  on a related upstream dataset helped in one limited-data medical benchmark;
  test it, do not assume it.

## Module: TIME SERIES (scripts/ts_backtest.py tested on synthetic data)
- Split by time only (rolling-origin / expanding window); never random.
- Baselines: last value, seasonal naive. A model must beat both.
- Metric: MASE (scaled by in-sample seasonal naive) or MAE; avoid MAPE near
  zero. Report error by forecast horizon.
- Leakage: features using future values, scalers fit on the full series,
  future-known covariates that are not known at forecast time.
- Run scripts/ts_backtest.py (rolling origin, models see only the past,
  per-origin -MASE, origins grouped in blocks), then compare_programs.py on
  its JSON files. Neighbouring windows overlap, so intervals are optimistic;
  decide on the frozen test period.
- Statistical models: residuals should be uncorrelated with zero mean
  (Ljung-Box); constant variance and normality matter only for prediction
  intervals.
- Optional candidate (C10 gate): a pretrained forecasting foundation model
  (zero-shot). Check that the evaluation series were not in its pretraining
  data; prefer a period after its training cutoff or private data.
- Many series: if the model must serve new series, hold out whole series too.
- Deep learning (C11): a global neural forecaster (one model over many related
  series) only when there are many such series; always keep naive, seasonal
  naive and ETS/ARIMA as baselines. One short series: do not use it.

## Module: CLUSTERING (unsupervised; scripts/cluster_check.py tested on synthetic data)
- No ground truth, so C1 changes: write the purpose first (segmentation to act
  on, exploration, noise/anomaly finding, compression or features). Judge by
  usefulness (can each cluster be described and acted on?) and stability, not
  by one score. Record the purpose in decisions.md.
- Prepare: drop ID-like columns; scale features (standardize, or robust scaling
  with outliers); treat outliers and mixed numeric/categorical data
  deliberately; reduce dimension when there are many columns.
- Clusters appear even in random data. Run scripts/cluster_check.py first: it
  compares the best silhouette with a shuffled-column null.
- Method: k-means (round, similar-size clusters; needs k; sensitive to scale and
  outliers); Gaussian mixture (elliptical, soft membership, choose k by BIC);
  agglomerative (when a hierarchy is wanted; ward for compact clusters, single
  linkage chains; read the dendrogram and cophenetic correlation; the cut
  height is a choice); HDBSCAN/DBSCAN (curved shapes, noise points, no k).
- Choosing k: never the elbow alone (it is ambiguous and subjective). Use
  silhouette, Calinski-Harabasz, gap statistic or BIC together with stability
  (ARI of at least 0.9 between 80% subsamples; 0.9 is our own threshold, not
  from a source) and usefulness. If criteria
  disagree, say so in decisions.md.
- Look at: curves versus k, a 2-D PCA view colored by cluster (the script
  cannot detect curved or very unequal clusters), and the dendrogram.
- If clusters become features for a supervised model, fit the clustering inside
  training folds only. For held-out rows, assign them to clusters and check the
  profiles and stability there.
- Deep learning (C11): classic methods first. For text, images or audio, cluster
  on pretrained embeddings; deep clustering only if
  that fails the stability check (the ordering is our own guidance; clustering
  of pretrained embeddings is studied in the sources). The encoder choice changes what the clusters
  mean (self-supervised encoders favored shape over colour or texture in
  k-means), so record the encoder.

## Module: TEXT (guidance; scripts not yet built)
- Split by author, thread or source. Find exact and near-duplicates across
  train and test (they inflate scores) and keep each near-duplicate group on
  one side. Spot-check label errors and ambiguous labels.
- Baseline: TF-IDF (sparse) + logistic regression. Next: pretrained
  embeddings + simple classifier. Then fine-tuning or an LLM.
- Metrics follow C1. Check for shortcut words (names, templates, boilerplate).
- Deep learning (C11): a fine-tuned transformer or LLM only after the
  baselines above, and only if the gain justifies the cost (in one benchmark
  LLM fine-tuning was about 590x slower than traditional methods; on lexical
  tasks the gap can be small).

## Module: IMAGE (guidance; scripts not yet built)
- Split by patient, subject, scene or camera; check near-duplicate images.
- Baseline: frozen pretrained features (e.g. DINOv2) with a linear head;
  then compare fine-tuning a small pretrained network, chosen by grouped CV.
- If more than one site, scanner or hospital exists, hold out a whole site as
  an external check.
- Augment training data only. Check shortcuts (background, watermark,
  scanner or device). Report errors by subgroup.
- Deep learning (C11): after the frozen baseline, fine-tune a small pretrained
  network (low learning rate, freeze most layers when data are small); train
  from scratch only with large data.

## Module: AUDIO (guidance; scripts not yet built)
- Split by song, speaker or session; never cut one recording across splits.
  Also group by artist/album and uploader or recording setup, and find
  duplicate recordings (audio fingerprinting) before splitting.
- Baseline: handcrafted features (e.g. MFCC) + a simple classifier, then frozen
  pretrained audio embeddings (e.g. BEATs, CLAP) + linear probe; try at least
  two encoders because rankings differ by task. With limited data handcrafted
  features can beat learned representations on some tasks.
- Metrics follow C1; for events use per-class recall and false alarms per hour.
- Deep learning (C11): only after the baselines above, fine-tune the encoder.
  One few-shot study reached near state-of-the-art with about 20 examples per
  tag using pretrained features and a linear probe. Global pooling can make a
  linear probe understate embeddings for short, localized events, so for event
  detection also try per-class pooling or fine-tuning. For beats and onsets use
  existing pretrained tools (e.g. madmom) before training your own.

For modules marked guidance, say plainly to the user that no tested scripts
exist for them and keep the common core unchanged. C11 is guidance only: no
neural-network scripts were built or tested.