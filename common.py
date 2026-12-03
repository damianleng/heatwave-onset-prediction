"""Shared settings and tools for 01_data, 02_analysis, 03_models and 04_results.

All settings live here. After changing any of them, re-run 01_data.ipynb so the saved
windows match; load_data() warns if they don't.
"""
import json
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

# ── settings ─────────────────────────────────────────────────────────────────────
DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "cache"
DATA_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

STATIONS = {
    "dca": "USW00013743",  # Washington Reagan National Airport (primary)
    "iad": "USW00093738",  # Washington Dulles International Airport (transfer test)
}
PERIOD = {"dca": ("1960-01-01", "2025-12-31"),
          "iad": ("1962-01-01", "2025-12-31")}   # Dulles has no usable summers before 1962
BASE_PERIOD = {"dca": ("1961", "1990"),
               "iad": ("1962", "1991")}          # 1961 missing at Dulles
SEASON_MONTHS = [5, 6, 7, 8, 9]

HW_PCTL = 0.90      # heat-wave threshold percentile
HW_WINDOW = 15      # days, centred on each calendar day (±7)
HW_MIN_LEN = 3      # consecutive days above threshold
LEADS = [1, 2, 3]   # predict an onset 1–3 days ahead
WINDOW = 21         # days of history per sample (proposal: 14–30)

SPLITS = {"train": (1960, 2005), "val": (2006, 2014), "test": (2015, 2025)}
SEASON_GROUPS = {"early (May–Jun)": [5, 6], "peak (Jul–Aug)": [7, 8], "late (Sep)": [9]}

EVAL_SEEDS = [0, 1, 2, 3, 4]   # proposal: at least 5 seeds per configuration
N_BOOT = 1000                  # bootstrap resamples (by whole season)

# settings that change the saved windows (checked by load_data)
DATA_SETTINGS = {"HW_PCTL": HW_PCTL, "HW_WINDOW": HW_WINDOW, "HW_MIN_LEN": HW_MIN_LEN,
                 "LEADS": LEADS, "WINDOW": WINDOW, "SPLITS": SPLITS, "BASE_PERIOD": BASE_PERIOD}

# ── caching ──────────────────────────────────────────────────────────────────────
_RUN_SLOW = False


def set_run_slow(flag: bool):
    """False: slow cells load saved results from data/cache/. True: recompute everything."""
    global _RUN_SLOW
    _RUN_SLOW = bool(flag)


def cached(key: str, compute):
    """Load data/cache/{key}.pkl if it exists (and RUN_SLOW is off); otherwise compute, save and return."""
    path = CACHE_DIR / f"{key}.pkl"
    if not _RUN_SLOW and path.exists():
        print(f"loaded cached result: {path.name}   (set RUN_SLOW = True to recompute)")
        with open(path, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    result = compute()
    with open(path, "wb") as f:
        pickle.dump(result, f)
    print(f"computed in {time.time() - t0:.0f}s, saved to {path}")
    return result

# ── small helpers ────────────────────────────────────────────────────────────────
def noleap_doy(idx: pd.DatetimeIndex) -> np.ndarray:
    """Day of year 1..365, with Feb 29 sharing Feb 28's slot."""
    doy = idx.dayofyear.to_numpy().copy()
    doy[idx.is_leap_year & (idx.month > 2)] -= 1
    return doy


def circ_dist(doy: np.ndarray, d: int) -> np.ndarray:
    """Distance in days between day-of-year values, wrapping around the new year."""
    dist = np.abs(doy - d)
    return np.minimum(dist, 365 - dist)


def split_of(year: int) -> str:
    for k, (a, b) in SPLITS.items():
        if a <= year <= b:
            return k
    return "outside"


def season_group(months: np.ndarray) -> np.ndarray:
    out = np.empty(len(months), dtype=object)
    for g, ms in SEASON_GROUPS.items():
        out[np.isin(months, ms)] = g
    return out


def flat_names(feature_names, W: int = WINDOW) -> list[str]:
    return [f"{n}_t-{lag}" for lag in range(W - 1, -1, -1) for n in feature_names]

# ── saved data (written by 01_data) ──────────────────────────────────────────────
def save_windows(name, X_seq, y, dates, split, feature_names):
    np.savez_compressed(DATA_DIR / f"windows_{name}.npz",
                        X_seq=X_seq, y=y, dates=np.asarray(dates.strftime("%Y-%m-%d"), dtype=str),
                        split=np.asarray(split, dtype=str), feature_names=np.asarray(feature_names, dtype=str),
                        settings=json.dumps(DATA_SETTINGS))


_DATA, _EVENTS = {}, {}


def load_data(name: str) -> dict:
    """Windows saved by 01_data, as a dict (X_seq, X_flat, y, dates, split, feature_names, flat_names)."""
    if name not in _DATA:
        path = DATA_DIR / f"windows_{name}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run 01_data.ipynb first")
        z = np.load(path, allow_pickle=False)
        saved = json.loads(str(z["settings"])) if "settings" in z.files else None
        if saved != json.loads(json.dumps(DATA_SETTINGS)):
            print(f"⚠ {path.name} was built with different settings than common.py — re-run 01_data.ipynb")
        X = z["X_seq"]
        fn = [str(s) for s in z["feature_names"]]
        _DATA[name] = {"X_seq": X, "X_flat": X.reshape(len(X), -1), "y": z["y"],
                       "dates": pd.DatetimeIndex(pd.to_datetime(z["dates"])), "split": z["split"].astype(str),
                       "feature_names": fn, "flat_names": flat_names(fn)}
    return _DATA[name]


def load_events(name: str) -> pd.DataFrame:
    if name not in _EVENTS:
        _EVENTS[name] = pd.read_csv(DATA_DIR / f"events_{name}.csv", parse_dates=["start", "end"])
    return _EVENTS[name]

# ── evaluation ──────────────────────────────────────────────────────────────────
def get_split(name, split, kind="flat", years=None):
    """X, y, dates for one split. kind='flat' → (n, W*F), 'seq' → (n, W, F).
    `years=(a, b)` restricts the split to a year range (RQ4 training windows)."""
    d = load_data(name)
    m = d["split"] == split
    if years is not None:
        yr = d["dates"].year
        m &= (yr >= years[0]) & (yr <= years[1])
    X = d["X_flat"][m] if kind == "flat" else d["X_seq"][m]
    return {"X": X, "y": d["y"][m], "dates": d["dates"][m]}


def get_splits(name, kind="flat", train_years=None):
    return {"train": get_split(name, "train", kind, train_years),
            "val": get_split(name, "val", kind),
            "test": get_split(name, "test", kind)}


def event_recall(pred, dates, name):
    """Share of heat waves with at least one alarm in the 1–3 days before onset
    (only events with at least one eligible sample day before onset count)."""
    flagged, sample_days = set(dates[pred == 1]), set(dates)
    caught = n = 0
    for onset in pd.DatetimeIndex(load_events(name)["start"]):
        warn = [onset - pd.Timedelta(days=k) for k in LEADS]
        if any(w in sample_days for w in warn):
            n += 1
            caught += any(w in flagged for w in warn)
    return (caught / n if n else np.nan), n


def tune_threshold(y, p):
    """Threshold maximising F1 (used on validation)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.nanargmax(f1)])


def evaluate(y, p, dates, name, thr):
    """All metrics for one set of scores and a fixed threshold."""
    pred = (p >= thr).astype(int)
    ap, prev = average_precision_score(y, p), y.mean()
    er, n_ev = event_recall(pred, dates, name)
    out = {"pr_auc": ap, "prevalence": prev, "lift": ap / prev, "roc_auc": roc_auc_score(y, p),
           "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
           "f1": f1_score(y, pred, zero_division=0), "mcc": matthews_corrcoef(y, pred),
           "event_recall": er, "n_events": n_ev, "alarm_rate": pred.mean(), "threshold": thr}
    grp = season_group(dates.month.to_numpy())
    for g in SEASON_GROUPS:
        m = (grp == g) & (y == 1)
        out[f"recall_{g.split()[0]}"] = pred[m].mean() if m.any() else np.nan
    return out


def season_bootstrap(y, p, dates, metric=average_precision_score, p_other=None, n_boot=N_BOOT, seed=0):
    """95% percentile CI from resampling whole seasons. With `p_other`: paired difference + two-sided p.

    `p` (and `p_other`) may be 1-D scores or 2-D (seeds × samples); with 2-D input the metric is
    computed per seed and averaged, matching the mean ± sd reported by summary_table.
    """
    years = dates.year.to_numpy()
    by_year = {u: np.where(years == u)[0] for u in np.unique(years)}
    uy = np.array(list(by_year))
    rng = np.random.default_rng(seed)
    P = np.atleast_2d(p)
    Q = None if p_other is None else np.atleast_2d(p_other)

    def stat(idx):
        v = np.mean([metric(y[idx], row[idx]) for row in P])
        return v if Q is None else v - np.mean([metric(y[idx], row[idx]) for row in Q])

    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([by_year[u] for u in rng.choice(uy, len(uy), replace=True)])
        if y[idx].sum() > 0:
            vals.append(stat(idx))
    vals = np.array(vals)
    res = {"estimate": stat(np.arange(len(y))), "ci_low": np.quantile(vals, 0.025), "ci_high": np.quantile(vals, 0.975)}
    if p_other is not None:
        res["p_value"] = min(1.0, 2 * min((vals <= 0).mean(), (vals >= 0).mean()))
    return res


RESULTS = {}   # filled by run_experiment; key = "{station}_w{WINDOW}_{model}_{condition}"


def run_experiment(model, fit_predict, name="dca", condition="none", kind="flat",
                   seeds=EVAL_SEEDS, train_years=None, use_cache=True):
    """Train/evaluate one configuration over several seeds.

    fit_predict(train, val, test, seed) -> (p_val, p_test), higher = onset more likely.
    Threshold tuned on validation (max F1) per seed and applied unchanged to test.
    Change `condition` whenever you change a model's settings, or the cached result is loaded.
    """
    key = f"{name}_w{WINDOW}_{model}_{condition}"

    def _run():
        S = get_splits(name, kind, train_years)
        rows, pv, pt = [], [], []
        for seed in seeds:
            p_val, p_test = fit_predict(S["train"], S["val"], S["test"], seed)
            thr = tune_threshold(S["val"]["y"], p_val)
            for sp, p in [("val", p_val), ("test", p_test)]:
                rows.append({"seed": seed, "split": sp, **evaluate(S[sp]["y"], p, S[sp]["dates"], name, thr)})
            pv.append(p_val)
            pt.append(p_test)
        return {"metrics": pd.DataFrame(rows), "p_val": np.array(pv), "p_test": np.array(pt),
                "y_val": S["val"]["y"], "y_test": S["test"]["y"],
                "dates_val": S["val"]["dates"], "dates_test": S["test"]["dates"],
                "n_train": len(S["train"]["y"]), "n_train_pos": int(S["train"]["y"].sum())}

    res = cached(key, _run) if use_cache else _run()
    RESULTS[key] = {**res, "model": model, "condition": condition, "station": name}
    return RESULTS[key]


MAIN_METRICS = ["pr_auc", "lift", "roc_auc", "f1", "mcc", "precision", "recall", "event_recall"]


def summary_table(split="test", metrics=MAIN_METRICS, keys=None, as_text=True):
    """Mean ± sd over seeds for each recorded experiment."""
    rows = []
    for key in keys or RESULTS:
        r = RESULTS[key]
        m = r["metrics"][r["metrics"].split == split]
        row = {"station": r["station"].upper(), "model": r["model"], "condition": r["condition"]}
        for k in metrics:
            mu, sd = m[k].mean(), (m[k].std(ddof=1) if len(m) > 1 else 0.0)
            row[k] = f"{mu:.3f} ± {sd:.3f}" if as_text else mu
        rows.append(row)
    return pd.DataFrame(rows).set_index(["station", "model", "condition"])


def compare(key_a, key_b, split="test", metric=average_precision_score, ensemble=False):
    """Paired season bootstrap of metric(A) − metric(B).

    Default: metric per seed, averaged over seeds (matches summary_table).
    ensemble=True: metric of the seed-averaged scores instead (a 5-model ensemble).
    """
    a, b = RESULTS[key_a], RESULTS[key_b]
    pa, pb = a[f"p_{split}"], b[f"p_{split}"]
    if ensemble:
        pa, pb = pa.mean(0), pb.mean(0)
    return season_bootstrap(a[f"y_{split}"], pa, a[f"dates_{split}"], metric=metric, p_other=pb)


def plot_pr(keys, split="test", ax=None):
    ax = ax or plt.subplots(figsize=(6, 5))[1]
    for key in keys:
        r = RESULTS[key]
        y, p = r[f"y_{split}"], r[f"p_{split}"].mean(0)
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, label=f"{r['model']} / {r['condition']} (AP {average_precision_score(y, p):.3f})")
    ax.axhline(y.mean(), color="grey", ls=":", label=f"random ({y.mean():.3f})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title(f"Precision–recall, {split}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return ax


def plot_confusion(keys, split="test", seed=0, ax_size=3.6):
    """One confusion matrix per experiment, using that seed's scores and its validation-tuned threshold.
    Rows = what happened, columns = what the model said. Cells show count and % of the row."""
    fig, axes = plt.subplots(1, len(keys), figsize=(ax_size * len(keys), ax_size + 0.6))
    axes = np.atleast_1d(axes)
    labels = ["heat wave\nin 1–3 days", "no heat wave"]
    for ax, key in zip(axes, keys):
        r = RESULTS[key]
        row = r["metrics"].query("split == @split and seed == @seed").iloc[0]
        p = r[f"p_{split}"][r["metrics"].query("split == @split")["seed"].tolist().index(seed)]
        y = r[f"y_{split}"]
        cm = confusion_matrix(y, (p >= row["threshold"]).astype(int), labels=[1, 0])
        pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        names = [["hits", "misses"], ["false alarms", "correctly quiet"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{names[i][j]}\n{cm[i, j]}\n({100 * pct[i, j]:.0f}% of row)", ha="center", va="center",
                        fontsize=9, color="white" if pct[i, j] > 0.6 else "black")
        ax.set_xticks([0, 1], ["alarm", "no alarm"])
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel("model said")
        ax.set_title(f"{r['model']} / {r['condition']}\nprecision {row['precision']:.2f} · recall {row['recall']:.2f}\n"
                     f"heat waves warned {row['event_recall'] * row['n_events']:.0f}/{row['n_events']:.0f}", fontsize=9)
    axes[0].set_ylabel("what happened")
    fig.suptitle(f"Confusion matrices, {split} ({split} days: {len(y)}, seed {seed})", y=1.02)
    plt.tight_layout()
    plt.show()


# ═════════════════════════════════════════════════════════════════════════════════
# Models and experiments. Settings were tuned on validation in 03_models.
# Heavy libraries (xgboost, imblearn, torch) are imported only when a model is trained.
# ═════════════════════════════════════════════════════════════════════════════════
FEATURES = ["tmax", "tmin", "tmax_anom", "tmin_anom", "excess", "dtr", "prcp_log",
            "tmax_anom_3d", "tmax_anom_7d", "tmax_anom_14d", "tmax_trend_7d",
            "warm_streak", "dry_days_14d", "doy_sin", "doy_cos"]
CLASSICAL = ["logreg", "rf", "xgb"]
BEST = {"logreg": {"C": 0.0001},
        "rf": {"min_samples_leaf": 1, "max_features": 0.3},
        "xgb": {"max_depth": 2, "learning_rate": 0.03}}
BEST_TF = {"n_layers": 2, "dropout": 0.3, "lr": 1e-3}

IMBALANCE = ["none", "weighted", "under_1to1", "under_2to1", "under_4to1", "smote"]   # RQ3 (+ focal: transformer)
TRAIN_WINDOWS = {"full": (1960, 2005), "last30": (1976, 2005), "last20": (1986, 2005), "last10": (1996, 2005)}


def make_model(model, seed, **params):
    params = {**BEST[model], **params}
    if model == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(C=params["C"], max_iter=3000, random_state=seed))
    if model == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=params["min_samples_leaf"],
                                      max_features=params["max_features"], n_jobs=-1, random_state=seed)
    if model == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(max_depth=params["max_depth"], learning_rate=params["learning_rate"], n_estimators=300,
                             subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=seed)
    raise ValueError(model)


# ── resampling / augmentation (training data only) ───────────────────────────────
def undersample(tr, ratio, seed):
    """Keep all onsets and `ratio` non-onset days per onset."""
    from imblearn.under_sampling import RandomUnderSampler
    idx, _ = RandomUnderSampler(sampling_strategy=1 / ratio, random_state=seed).fit_resample(
        np.arange(len(tr["y"])).reshape(-1, 1), tr["y"])
    idx = np.sort(idx.ravel())
    return {"X": tr["X"][idx], "y": tr["y"][idx]}


def smote(tr, seed):
    """Synthetic onsets up to 1:1, interpolated in standardized space (works for flat or sequence X)."""
    from imblearn.over_sampling import SMOTE
    from sklearn.preprocessing import StandardScaler
    shape = tr["X"].shape
    Xf = tr["X"].reshape(len(tr["X"]), -1)
    sc = StandardScaler().fit(Xf)
    Xs, ys = SMOTE(random_state=seed).fit_resample(sc.transform(Xf), tr["y"])
    return {"X": sc.inverse_transform(Xs).reshape(-1, *shape[1:]).astype(np.float32), "y": ys}


def jitter(tr, seed, copies=3, noise=0.05, scale=0.1):
    """Time-series augmentation of onsets (sequence X): noise (5% of each feature's sd) and magnitude
    scaling (±10%) around the feature mean; doy_sin/cos unchanged."""
    rng = np.random.default_rng(seed)
    X = tr["X"]
    flat = X.reshape(-1, X.shape[-1])
    mu, sd = flat.mean(0), flat.std(0)
    mu[-2:], sd[-2:] = 0, 0
    pos = X[tr["y"] == 1]
    extra = []
    for _ in range(copies):
        a = pos + rng.normal(0, noise, pos.shape).astype(np.float32) * sd
        f = rng.normal(1, scale, (len(pos), 1, 1)).astype(np.float32)
        a[..., :-2] = mu[:-2] + (a[..., :-2] - mu[:-2]) * f
        extra.append(a)
    return {"X": np.concatenate([X] + extra).astype(np.float32),
            "y": np.r_[tr["y"], np.ones(copies * len(pos), int)]}


def resample(tr, strategy, seed):
    if strategy.startswith("under_"):
        return undersample(tr, int(strategy.split("_")[1].split("to")[0]), seed)
    if strategy == "smote":
        return smote(tr, seed)
    if strategy == "jitter":
        return jitter(tr, seed)
    return tr          # none / weighted / focal: data unchanged


# ── fit_predict functions for run_experiment ─────────────────────────────────────
def classical_fp(model, strategy="none"):
    def fp(tr, va, te, seed):
        clf = make_model(model, seed)
        if strategy == "weighted":
            w = (tr["y"] == 0).sum() / tr["y"].sum()
            clf.set_params(**{"logreg": {"logisticregression__class_weight": "balanced"},
                              "rf": {"class_weight": "balanced"},
                              "xgb": {"scale_pos_weight": w}}[model])
        t = resample(tr, strategy, seed)
        clf.fit(t["X"], t["y"])
        return clf.predict_proba(va["X"])[:, 1], clf.predict_proba(te["X"])[:, 1]
    return fp


def transformer_fp(strategy="none"):
    import transformer as tfm
    loss = {"weighted": "weighted", "focal": "focal"}.get(strategy, "bce")

    def fp(tr, va, te, seed):
        m, sc, _ = tfm.train_transformer(resample(tr, strategy, seed), va, seed=seed, loss=loss, **BEST_TF)
        return tfm.predict(m, sc.transform(va["X"])), tfm.predict(m, sc.transform(te["X"]))
    return fp


def climatology_fp(tr, va, te, seed):
    """Training-period onset rate for each calendar day (±7-day smoothing)."""
    days = np.arange(1, 366)
    rate = pd.Series(tr["y"]).groupby(noleap_doy(tr["dates"])).mean().reindex(days).fillna(0).to_numpy()
    smooth = np.array([rate[circ_dist(days, d) <= HW_WINDOW // 2].mean() for d in days])
    return smooth[noleap_doy(va["dates"]) - 1], smooth[noleap_doy(te["dates"]) - 1]


def persistence_fp(tr, va, te, seed):
    """Today's tmax minus the heat-wave threshold (last day of the flat window)."""
    col = (WINDOW - 1) * len(FEATURES) + FEATURES.index("excess")
    return va["X"][:, col], te["X"][:, col]


# ── one entry point: same cache keys as 03_models ────────────────────────────────
def condition(strategy="none", window="full"):
    return strategy if window == "full" else f"{strategy}_{window}"


def rkey(model, strategy="none", window="full", station="dca"):
    cond = "baseline" if model in ("climatology", "persistence") else condition(strategy, window)
    return f"{station}_w{WINDOW}_{model}_{cond}"


def run(model, strategy="none", window="full", station="dca"):
    """Load from data/cache/ if this configuration was run before; otherwise train it (5 seeds)."""
    if model in ("climatology", "persistence"):
        fp = climatology_fp if model == "climatology" else persistence_fp
        return run_experiment(model, fp, name=station, condition="baseline", seeds=[0])
    fp = transformer_fp(strategy) if model == "transformer" else classical_fp(model, strategy)
    return run_experiment(model, fp, name=station, condition=condition(strategy, window),
                          kind="seq" if model == "transformer" else "flat", train_years=TRAIN_WINDOWS[window])


def mean_metric(r, metric, split="test"):
    return r["metrics"][r["metrics"].split == split][metric].mean()


def alarms(r, split="test"):
    """(seeds × samples) alarms; each seed uses its own validation-tuned threshold."""
    thr = r["metrics"][r["metrics"].split == split].threshold.to_numpy()
    return r[f"p_{split}"] >= thr[:, None]


def from_cache(key):
    path = CACHE_DIR / f"{key}.pkl"
    if not path.exists():
        print(f"{path.name} not cached — run 02_analysis.ipynb")
        return None
    return pd.read_pickle(path)


# ═════════════════════════════════════════════════════════════════════════════════
# Research-question summaries (04_results)
# ═════════════════════════════════════════════════════════════════════════════════
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def split_summary(station="dca"):
    d = load_data(station)
    return pd.DataFrame({sp: {"years": f"{a}–{b}", "samples": int((d["split"] == sp).sum()),
                              "onsets": int(d["y"][d["split"] == sp].sum()),
                              "onset rate %": round(100 * d["y"][d["split"] == sp].mean(), 2)}
                         for sp, (a, b) in SPLITS.items()}).T


def drift_summary(station="dca"):
    """Per-decade onset rate and day-t anomalies, plus the Mann–Kendall trend in heat waves per season."""
    from scipy import stats
    d = load_data(station)
    years = d["dates"].year.to_numpy()
    dec = np.array(["2020–25" if yr >= 2020 else f"{yr // 10 * 10}s" for yr in years])
    fi = {n: i for i, n in enumerate(d["feature_names"])}
    by_dec = pd.DataFrame({"decade": dec, "onset rate %": 100 * d["y"],
                           "tmax anomaly °C": d["X_seq"][:, -1, fi["tmax_anom"]],
                           "tmin anomaly °C": d["X_seq"][:, -1, fi["tmin_anom"]]}).groupby("decade", sort=False).mean()
    ev = load_events(station)
    ev = ev[ev.in_season]
    per_year = ev.groupby(ev.start.dt.year).size().reindex(range(years.min(), years.max() + 1), fill_value=0)
    tau, p = stats.kendalltau(per_year.index, per_year.values)
    return by_dec, {"tau": tau, "p": p}


def plot_drift(by_dec, station="dca"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    axes[0].bar(by_dec.index, by_dec["onset rate %"], color="tab:red")
    axes[0].set_title("Onset rate by decade (%) → prior shift")
    by_dec[["tmax anomaly °C", "tmin anomaly °C"]].plot(ax=axes[1], marker="o")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_title(f"Mean anomaly vs {BASE_PERIOD[station][0]}–{BASE_PERIOD[station][1]} → covariate shift")
    for ax in axes:
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig1_drift.png", dpi=150, bbox_inches="tight")
    plt.show()


def rq1_table(runs, station="dca"):
    """Test PR-AUC with 95% season-bootstrap CI, other metrics, and the paired difference vs persistence."""
    ref = rkey("persistence", station=station)
    rows = []
    for model, strategy in runs:
        k = rkey(model, strategy, station=station)
        r = RESULTS[k]
        ci = season_bootstrap(r["y_test"], r["p_test"], r["dates_test"])
        vs = compare(k, ref) if k != ref else None
        rows.append({"model": model, "strategy": r["condition"], "PR-AUC": ci["estimate"],
                     "95% CI": f"[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]", "lift": mean_metric(r, "lift"),
                     "MCC": mean_metric(r, "mcc"), "event recall": mean_metric(r, "event_recall"),
                     "alarm rate": mean_metric(r, "alarm_rate"),
                     "Δ vs persistence": np.nan if vs is None else vs["estimate"],
                     "p": np.nan if vs is None else vs["p_value"]})
    t = pd.DataFrame(rows).set_index(["model", "strategy"])
    t.to_csv(RESULTS_DIR / "table1_rq1_models.csv")
    return t


def rq2_errors(runs, station="dca"):
    """For each run: kDN (overlap) of caught vs missed test onsets, recall by kDN, kDN of false alarms.
    Caught = alarm in at least half of the seeds."""
    from scipy.stats import mannwhitneyu
    r0 = RESULTS[rkey(*runs[0], station=station)]
    hard = pd.read_csv(DATA_DIR / f"hardness_{station}.csv", parse_dates=["date"]).set_index("date")
    ht = hard.loc[r0["dates_test"]]
    pos, neg, kdn = ht.y.to_numpy() == 1, ht.y.to_numpy() == 0, ht.kdn.to_numpy()
    rows = []
    for model, strategy in runs:
        a = alarms(RESULTS[rkey(model, strategy, station=station)]).mean(0)
        caught, fa = a[pos] >= 0.5, a[neg] >= 0.5
        rows.append({"run": f"{model}+{strategy}", "onsets caught": f"{caught.sum()}/{pos.sum()}",
                     "kDN caught": kdn[pos][caught].mean(), "kDN missed": kdn[pos][~caught].mean(),
                     "p (missed harder)": mannwhitneyu(kdn[pos][~caught], kdn[pos][caught], alternative="greater").pvalue
                     if caught.any() and (~caught).any() else np.nan,
                     "recall | kDN<1": caught[kdn[pos] < 1].mean(), "recall | kDN=1": caught[kdn[pos] == 1].mean(),
                     "kDN false alarms": kdn[neg][fa].mean(), "kDN quiet days": kdn[neg][~fa].mean(),
                     **{f"recall {g.split()[0]}": mean_metric(RESULTS[rkey(model, strategy, station=station)],
                                                              f"recall_{g.split()[0]}") for g in SEASON_GROUPS}})
    t = pd.DataFrame(rows).set_index("run")
    t.to_csv(RESULTS_DIR / "table2_rq2_errors.csv")
    print(f"test onset days whose 5 nearest training neighbours are all non-onsets (kDN = 1): "
          f"{(kdn[pos] == 1).sum()}/{pos.sum()}")
    return t


def plot_rq2(err):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    err[["recall | kDN<1", "recall | kDN=1"]].plot.bar(ax=axes[0], rot=0)
    axes[0].set_title("Recall of test onsets by overlap (kDN)")
    err[[c for c in err.columns if c.startswith("recall ") and "kDN" not in c]].plot.bar(ax=axes[1], rot=0)
    axes[1].set_title("Recall by part of the season")
    for ax in axes:
        ax.set_xticklabels([t.get_text().replace("+", "\n") for t in ax.get_xticklabels()], fontsize=8)
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig2_rq2_errors.png", dpi=150, bbox_inches="tight")
    plt.show()


def rq2_events(runs, station="dca"):
    """Every test heat wave: length, peak, season, mean kDN of its warning days, share of seeds that warned."""
    r0 = RESULTS[rkey(*runs[0], station=station)]
    hard = pd.read_csv(DATA_DIR / f"hardness_{station}.csv", parse_dates=["date"]).set_index("date")
    kdn = hard.loc[r0["dates_test"]].kdn.to_numpy()
    pos_of = {dd: i for i, dd in enumerate(r0["dates_test"])}
    ev = load_events(station)
    rows = []
    for _, e in ev[ev.year >= SPLITS["test"][0]].iterrows():
        idx = [pos_of[w] for w in (e.start - pd.Timedelta(days=k) for k in LEADS) if w in pos_of]
        if not idx:
            continue
        row = {"onset": e.start.date(), "length": e.length, "peak °C": e.peak_tmax,
               "season": (season_group(np.array([e.start.month]))[0] or "Oct").split()[0], "kDN": kdn[idx].mean()}
        for model, strategy in runs:
            row[f"{model}+{strategy}"] = alarms(RESULTS[rkey(model, strategy, station=station)])[:, idx].any(axis=1).mean()
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS_DIR / "test_events.csv", index=False)
    trained = [f"{m}+{s}" for m, s in runs if m not in ("climatology", "persistence")]
    never = t[(t[trained] < 0.5).all(axis=1)]
    print(f"{len(t)} test heat waves; missed by every trained model: {len(never)} "
          f"(mean kDN {never.kDN.mean():.2f} vs {t.drop(never.index).kDN.mean():.2f} for the rest; "
          f"seasons of the missed: {never.season.value_counts().to_dict()})")
    return t


def rq3_table(station="dca"):
    """Each imbalance strategy vs `none`, per model (validation and test PR-AUC, paired test difference)."""
    rows = []
    for model in CLASSICAL + ["transformer"]:
        for s in IMBALANCE[1:] + (["focal"] if model == "transformer" else []):
            r = RESULTS[rkey(model, s, station=station)]
            vs = compare(rkey(model, s, station=station), rkey(model, station=station))
            rows.append({"model": model, "strategy": s, "val PR-AUC": mean_metric(r, "pr_auc", "val"),
                         "test PR-AUC": mean_metric(r, "pr_auc"), "Δ test vs none": vs["estimate"],
                         "95% CI": f"[{vs['ci_low']:+.3f}, {vs['ci_high']:+.3f}]", "p": vs["p_value"]})
    t = pd.DataFrame(rows).set_index(["model", "strategy"])
    t.to_csv(RESULTS_DIR / "table3_rq3_imbalance.csv")
    return t


def rq3_best(station="dca"):
    """Each model's strategy chosen on VALIDATION, with its test result."""
    rows = []
    for model in CLASSICAL + ["transformer"]:
        for s in IMBALANCE + (["focal"] if model == "transformer" else []):
            r = RESULTS[rkey(model, s, station=station)]
            rows.append({"model": model, "strategy": s, "val PR-AUC": mean_metric(r, "pr_auc", "val"),
                         "test PR-AUC": mean_metric(r, "pr_auc")})
    t = pd.DataFrame(rows)
    return t.loc[t.groupby("model", sort=False)["val PR-AUC"].idxmax()].set_index("model")


def plot_rq3(t3, station="dca"):
    none = {m: mean_metric(RESULTS[rkey(m, station=station)], "pr_auc") for m in CLASSICAL + ["transformer"]}
    piv = t3["test PR-AUC"].unstack("strategy")
    piv.insert(0, "none", pd.Series(none))
    piv = piv.reindex(index=CLASSICAL + ["transformer"], columns=IMBALANCE + ["focal"])
    fig, ax = plt.subplots(figsize=(10, 3.4))
    im = ax.imshow(piv.values, cmap="viridis", aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            if not np.isnan(piv.values[i, j]):
                ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center",
                        color="white" if piv.values[i, j] < np.nanmean(piv.values) else "black")
    ax.set_xticks(range(piv.shape[1]), piv.columns)
    ax.set_yticks(range(piv.shape[0]), piv.index)
    fig.colorbar(im, ax=ax, label="test PR-AUC (mean of 5 seeds)")
    ax.set_title("RQ3: test PR-AUC by imbalance strategy")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig3_rq3_imbalance.png", dpi=150, bbox_inches="tight")
    plt.show()


def rq4_table(runs, station="dca"):
    """Validation/test PR-AUC per training window, and the paired test difference vs the full record."""
    rows = []
    for model, strategy in runs:
        for w in TRAIN_WINDOWS:
            k = rkey(model, strategy, w, station)
            r = RESULTS[k]
            vs = compare(k, rkey(model, strategy, "full", station)) if w != "full" else None
            rows.append({"run": f"{model}+{strategy}", "window": w, "train onsets": r["n_train_pos"],
                         "val PR-AUC": mean_metric(r, "pr_auc", "val"), "test PR-AUC": mean_metric(r, "pr_auc"),
                         "test sd": r["metrics"][r["metrics"].split == "test"].pr_auc.std(),
                         "Δ test vs full": np.nan if vs is None else vs["estimate"],
                         "p": np.nan if vs is None else vs["p_value"]})
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS_DIR / "table4_rq4_windows.csv", index=False)
    return t


def plot_rq4(t4, station="dca"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for ax, col in zip(axes, ["val PR-AUC", "test PR-AUC"]):
        for run_name, g in t4.groupby("run", sort=False):
            ax.plot(g.window, g[col], marker="o", label=run_name)
        ax.set_title(f"RQ4: {col} by training window (all end in 2005)")
        ax.set_xlabel("training window")
        ax.grid(alpha=0.3)
    axes[1].axhline(mean_metric(RESULTS[rkey("persistence", station=station)], "pr_auc"),
                    color="grey", ls=":", label="persistence")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig4_rq4_windows.png", dpi=150, bbox_inches="tight")
    plt.show()
