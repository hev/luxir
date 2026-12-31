"""Exact top-k by inner product on unit vectors, and recall against it."""
import numpy as np

K = 10


def topk(rows, queries, block=50_000):
    scores = np.full((len(queries), K), -np.inf, np.float32)
    ids = np.zeros((len(queries), K), np.int64)
    for start in range(0, len(rows), block):
        s = queries @ rows[start : start + block].T
        best = np.argpartition(-s, K - 1, axis=1)[:, :K]
        cand_s = np.concatenate([scores, np.take_along_axis(s, best, 1)], 1)
        cand_i = np.concatenate([ids, best + start], 1)
        keep = np.argsort(-cand_s, axis=1, kind="stable")[:, :K]
        scores = np.take_along_axis(cand_s, keep, 1)
        ids = np.take_along_axis(cand_i, keep, 1)
    return ids


def recall(found, truth, rows=None, queries=None):
    """Share of the true top-k returned. With rows and queries, a returned row
    that scores within 1e-6 of the k-th true row counts too."""
    total = 0
    for i, (f, t) in enumerate(zip(found, truth)):
        if rows is None:
            total += len(set(f.tolist()) & set(t.tolist()))
        else:
            floor = (rows[t] @ queries[i]).min() - 1e-6
            total += int((rows[np.unique(f)] @ queries[i] >= floor).sum())
    return total / truth.size
