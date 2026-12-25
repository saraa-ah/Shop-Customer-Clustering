"""Shared, label-free data preparation and gradient K-means experiments."""
from pathlib import Path
from time import perf_counter
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data" / "Customers.csv"
RESULTS = ROOT / "Results"
TRIALS = RESULTS / "Trials.json"
INCOME = "Annual Income ($)"
SCORE = "Spending Score (1-100)"
FEATURES = [INCOME, SCORE]
SEEDS = [42, 7, 21, 73, 101]
EPOCHS = 60
BETA = 0.90
METHODS = ["GD", "SGD", "MiniBatch", "RMSProp", "Adam"]


def load_data():
    """Keep exact row indices so every assignment can be linked to its raw ID."""
    raw = pd.read_csv(DATA)
    if raw.CustomerID.isna().any() or not raw.CustomerID.is_unique:
        raise ValueError("Each customer must have one unique ID.")
    valid = raw[SCORE].between(1, 100) & raw[INCOME].ge(0)
    clean = raw.loc[valid].copy()
    scaler = StandardScaler().fit(clean[FEATURES])
    x = np.ascontiguousarray(scaler.transform(clean[FEATURES]))
    assert np.isfinite(x).all()
    return raw, clean, scaler, x


def choose_k(x):
    """Find k by average silhouette. Lloyd's algorithm is a separate reference."""
    models, rows = {}, []
    with threadpool_limits(limits=1):
        for k in range(2, 11):
            model = KMeans(n_clusters=k, init="k-means++", n_init=20,
                           algorithm="lloyd", random_state=42, tol=1e-6).fit(x)
            models[k] = model
            rows.append(dict(k=k, silhouette=silhouette_score(x, model.labels_),
                             inertia=model.inertia_, loss=model.inertia_ / len(x)))
    table = pd.DataFrame(rows)
    best_k = int(table.loc[table.silhouette.idxmax(), "k"])
    return table, models[best_k]


def assign(x, centers):
    """Assign each observation to the closest center using squared distance."""
    distances = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1)


def loss(x, centers):
    """Mean squared distance to the nearest center. Inertia is n times this."""
    labels = assign(x, centers)
    diff = x - centers[labels]
    return float(np.sum(diff * diff) / len(x))


def gradient(batch, centers):
    """Gradient of the batch mean while the nearest-center assignments are fixed."""
    if len(batch) == 1:
        # The one-sample formula avoids constructing a membership matrix for SGD.
        diff = centers - batch[0]
        j = np.argmin(np.einsum("ij,ij->i", diff, diff))
        g = np.zeros_like(centers)
        g[j] = 2.0 * diff[j]
        return g
    labels = assign(batch, centers)
    g = np.zeros_like(centers)
    np.add.at(g, labels, centers[labels] - batch)
    return (2.0 / len(batch)) * g


def initial_centers(x, k, seed):
    with threadpool_limits(limits=1):
        centers, _ = kmeans_plusplus(x, n_clusters=k, random_state=seed)
    return centers.copy()


def train(x, k, seed, batch_size, lr0, update):
    """One paired trial. Each update rule is defined in its own notebook."""
    rng = np.random.default_rng(seed)
    centers = initial_centers(x, k, seed)
    start = centers.copy()
    history = [loss(x, centers)]
    state = {}  # fresh velocity and moments for every trial
    step = 0
    t0 = perf_counter()
    for epoch in range(EPOCHS):
        # Same cosine multiplier for all methods, with a 1% floor.
        phase = np.pi * epoch / (EPOCHS - 1)
        lr = lr0 * (0.01 + 0.99 * (1 + np.cos(phase)) / 2)
        shuffled = x if batch_size == len(x) else x[rng.permutation(len(x))]
        for i in range(0, len(x), batch_size):
            batch = shuffled[i:i + batch_size]  # includes the last short batch
            g = gradient(batch, centers)
            step += 1
            centers -= lr * update(g, state, step)
        history.append(loss(x, centers))
    seconds = perf_counter() - t0
    labels = assign(x, centers)
    counts = np.bincount(labels, minlength=k)
    if not np.isfinite(history).all() or counts.min() == 0:
        raise ValueError(f"Non-finite loss or an empty final cluster for seed {seed}")
    with threadpool_limits(limits=1):
        score = silhouette_score(x, labels)
    return dict(seed=seed, steps=step, seconds=seconds, loss=history[-1],
                inertia=history[-1] * len(x), silhouette=float(score),
                counts=counts.tolist(), initial=start.tolist(),
                centers=centers.tolist(), history=history)


def settings(x, k):
    return dict(n=len(x), features=FEATURES, k=k, seeds=SEEDS, epochs=EPOCHS,
                beta=BETA, data_sha256=hashlib.sha256(DATA.read_text(encoding="utf-8-sig").encode("utf-8")).hexdigest())


def run_method(x, k, method, batch_size, lr0, update, **params):
    """Update the current method in a shared record, including epoch zero."""
    trials = [train(x, k, seed, batch_size, lr0, update) for seed in SEEDS]
    record = dict(method=method, settings=settings(x, k), batch_size=batch_size,
                  initial_lr=lr0, parameters=params, trials=trials)
    RESULTS.mkdir(parents=True, exist_ok=True)
    records = json.loads(TRIALS.read_text(encoding="utf-8")) if TRIALS.exists() else {}
    records[method] = record
    temporary = TRIALS.with_suffix(".tmp")
    temporary.write_text(json.dumps(records, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(TRIALS)
    return record


def metrics(record):
    keys = ["seed", "steps", "silhouette", "inertia", "loss", "seconds"]
    df = pd.DataFrame(record["trials"])[keys].copy()
    df.insert(0, "method", record["method"])
    return df


def align(centers, reference):
    """Match center IDs for display only. No observations or assignments change."""
    order = np.lexsort((reference[:, 1], reference[:, 0]))
    old, new = linear_sum_assignment(cdist(centers, reference[order]))
    return centers[old[np.argsort(new)]]


def read_and_verify(x, k):
    """Rebuild the final metrics from saved centers before combining notebooks."""
    if not TRIALS.exists():
        raise FileNotFoundError("Run notebooks 01 through 05 first to create Results/Trials.json.")
    saved = json.loads(TRIALS.read_text(encoding="utf-8"))
    records = {}
    config = settings(x, k)
    starts = {s: initial_centers(x, k, s) for s in SEEDS}
    with threadpool_limits(limits=1):
        for name in METHODS:
            if name not in saved:
                raise ValueError(f"Missing trials for {name}. Run its notebook first.")
            rec = saved[name]
            if rec["settings"] != config or rec["method"] != name:
                raise ValueError(f"Settings changed. Rerun the {name} notebook.")
            expected_batch = {"GD": len(x), "SGD": 1}.get(name, 32)
            assert rec["batch_size"] == expected_batch
            assert [r["seed"] for r in rec["trials"]] == SEEDS
            for trial in rec["trials"]:
                c = np.array(trial["centers"])
                y = assign(x, c)
                u = starts[trial["seed"]]
                np.testing.assert_allclose(trial["initial"], u, atol=1e-10)
                assert len(trial["history"]) == EPOCHS + 1
                assert np.isfinite(trial["history"]).all() and min(trial["history"]) >= 0
                assert c.shape == (k, x.shape[1]) and np.isfinite(c).all()
                assert trial["steps"] == EPOCHS * int(np.ceil(len(x) / rec["batch_size"]))
                assert np.bincount(y, minlength=k).tolist() == trial["counts"]
                assert min(trial["counts"]) > 0
                np.testing.assert_allclose(
                    [trial["history"][0], trial["history"][-1], trial["loss"],
                     trial["inertia"], trial["silhouette"]],
                    [loss(x, u), loss(x, c), loss(x, c), np.sum((x-c[y])**2),
                     silhouette_score(x, y)], rtol=1e-8, atol=1e-10)
            records[name] = rec
    return records


def summarize(records):
    """The sample standard deviation reflects variation across initializations."""
    runs = pd.concat([metrics(r) for r in records.values()], ignore_index=True)
    summary = runs.groupby("method", sort=False).agg(
        mean_silhouette=("silhouette", "mean"), sd_silhouette=("silhouette", "std"),
        mean_loss=("loss", "mean"), sd_loss=("loss", "std"),
        mean_inertia=("inertia", "mean"), mean_seconds=("seconds", "mean"),
        updates=("steps", "first")).reset_index()
    summary["batch_size"] = [r["batch_size"] for r in records.values()]
    summary["initial_lr"] = [r["initial_lr"] for r in records.values()]
    rows = [(name, run["seed"], e, value)
            for name, rec in records.items() for run in rec["trials"]
            for e, value in enumerate(run["history"])]
    hist = pd.DataFrame(rows, columns=["method", "seed", "epoch", "loss"])
    return runs, summary, hist
