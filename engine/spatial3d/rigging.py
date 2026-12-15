"""Skin weights for binding a mesh to a skeleton (numpy only)."""
from __future__ import annotations

import numpy as np


def auto_weights(v, bones, mode: str = 'auto', limit: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Weights that bind every vertex to the nearest bones.

    ``mode='auto'`` blends each vertex between nearby bones (up to ``limit`` of them, the most a
    glTF skin can carry); ``mode='rigid'`` gives each vertex to its nearest bone alone.
    Returns ``(indices, weights)``: int32 and float32 arrays of shape (vertices, limit), each
    row summing to 1; unused slots hold index 0 and weight 0.
    """
    points = np.asarray(v, dtype=np.float64).reshape(-1, 3)
    heads = np.array([b['head'] for b in bones], dtype=np.float64).reshape(-1, 3)
    tails = np.array([b['tail'] for b in bones], dtype=np.float64).reshape(-1, 3)
    count = len(points)
    if count == 0 or len(bones) == 0:
        return np.zeros((count, limit), dtype=np.int32), np.zeros((count, limit), dtype=np.float32)
    segments = tails - heads
    length2 = np.maximum(np.einsum('bi,bi->b', segments, segments), 1e-18)
    offsets = points[:, None, :] - heads[None, :, :]
    t = np.clip(np.einsum('nbi,bi->nb', offsets, segments) / length2[None, :], 0.0, 1.0)
    closest = heads[None, :, :] + t[:, :, None] * segments[None, :, :]
    distance = np.linalg.norm(points[:, None, :] - closest, axis=2)
    if mode == 'rigid':
        nearest = np.argmin(distance, axis=1)
        indices = np.zeros((count, limit), dtype=np.int32)
        weights = np.zeros((count, limit), dtype=np.float32)
        indices[:, 0] = nearest
        weights[:, 0] = 1.0
        return indices, weights
    mean_length = float(np.sqrt(length2).mean())
    soft = 0.03 * mean_length
    raw = 1.0 / (distance ** 2 + soft ** 2) ** 2
    order = np.argsort(-raw, axis=1)[:, :limit]
    chosen = np.take_along_axis(raw, order, axis=1)
    total = chosen.sum(axis=1, keepdims=True)
    chosen = np.where(total > 0, chosen / np.maximum(total, 1e-300), 0.0)
    indices = np.zeros((count, limit), dtype=np.int32)
    weights = np.zeros((count, limit), dtype=np.float32)
    slots = min(limit, len(bones))
    indices[:, :slots] = order[:, :slots]
    weights[:, :slots] = chosen[:, :slots]
    return indices, weights


def fixed_weights(count: int, bones, given: dict, limit: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """The same weights for every vertex: ``given`` maps bone names to weights."""
    names = [b['name'] for b in bones]
    pairs = sorted(((names.index(name), float(weight)) for name, weight in given.items() if weight > 0),
                   key=lambda item: -item[1])[:limit]
    total = sum(weight for _, weight in pairs)
    if total <= 0:
        raise ValueError('the weights add up to zero')
    indices = np.zeros((count, limit), dtype=np.int32)
    weights = np.zeros((count, limit), dtype=np.float32)
    for slot, (index, weight) in enumerate(pairs):
        indices[:, slot] = index
        weights[:, slot] = weight / total
    return indices, weights
