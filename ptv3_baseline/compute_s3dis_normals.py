#!/usr/bin/env python3
"""Compute Pointcept-style S3DIS normals from coord.npy files.

This script fixes the common placeholder-normal problem. PTv3 S3DIS configs use
`feat_keys=("color", "normal")`, so zero normals damage both the official
baseline and any geometry-guided extension.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np


def _normal_from_neighbors(points: np.ndarray) -> Tuple[np.ndarray, float]:
    centered = points - points.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / max(points.shape[0], 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    normal = eigvecs[:, 0]
    norm = np.linalg.norm(normal)
    if norm < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.0
    curvature = float(eigvals[0] / (eigvals.sum() + 1e-12))
    return (normal / norm).astype(np.float32), curvature


def _query_knn_scipy(coord: np.ndarray, k: int) -> np.ndarray | None:
    try:
        from scipy.spatial import cKDTree
    except Exception:
        return None
    tree = cKDTree(coord)
    _, idx = tree.query(coord, k=min(k, coord.shape[0]), workers=-1)
    if idx.ndim == 1:
        idx = idx[:, None]
    return idx


def _query_knn_sklearn(coord: np.ndarray, k: int) -> np.ndarray | None:
    try:
        from sklearn.neighbors import NearestNeighbors
    except Exception:
        return None
    nn = NearestNeighbors(n_neighbors=min(k, coord.shape[0]), algorithm="auto")
    nn.fit(coord)
    return nn.kneighbors(coord, return_distance=False)


def _query_knn_chunked_numpy(coord: np.ndarray, k: int, chunk_size: int) -> np.ndarray:
    k = min(k, coord.shape[0])
    parts = []
    coord64 = coord.astype(np.float64, copy=False)
    for start in range(0, coord.shape[0], chunk_size):
        chunk = coord64[start : start + chunk_size]
        dist2 = ((chunk[:, None, :] - coord64[None, :, :]) ** 2).sum(axis=2)
        idx = np.argpartition(dist2, kth=k - 1, axis=1)[:, :k]
        parts.append(idx.astype(np.int64, copy=False))
    return np.concatenate(parts, axis=0)


def query_knn(coord: np.ndarray, k: int, chunk_size: int) -> np.ndarray:
    idx = _query_knn_scipy(coord, k)
    if idx is not None:
        return idx
    idx = _query_knn_sklearn(coord, k)
    if idx is not None:
        return idx
    return _query_knn_chunked_numpy(coord, k, chunk_size)


def orient_normals_up(normals: np.ndarray) -> np.ndarray:
    flip = normals[:, 2] < 0
    normals[flip] *= -1.0
    return normals


def compute_room(room_dir: Path, k: int, chunk_size: int, overwrite: bool) -> str:
    coord_path = room_dir / "coord.npy"
    normal_path = room_dir / "normal.npy"
    curvature_path = room_dir / "curvature.npy"
    if not coord_path.exists():
        return "skip:no_coord"
    if normal_path.exists() and not overwrite:
        normal = np.load(normal_path)
        if normal.size and np.isfinite(normal).all() and float(np.linalg.norm(normal, axis=1).mean()) > 0.5:
            return "skip:normal_exists"

    coord = np.load(coord_path).astype(np.float32, copy=False)
    if coord.ndim != 2 or coord.shape[1] != 3:
        raise ValueError(f"{coord_path} must have shape (N, 3), got {coord.shape}")

    idx = query_knn(coord, k=k, chunk_size=chunk_size)
    normals = np.empty_like(coord, dtype=np.float32)
    curvature = np.empty((coord.shape[0], 1), dtype=np.float32)
    for i in range(coord.shape[0]):
        normals[i], curvature[i, 0] = _normal_from_neighbors(coord[idx[i]])
    normals = orient_normals_up(normals)

    np.save(normal_path, normals.astype(np.float32))
    np.save(curvature_path, curvature.astype(np.float32))
    return "write"


def iter_room_dirs(root: Path) -> Iterable[Path]:
    for area in sorted(root.glob("Area_*")):
        if area.is_dir():
            for room in sorted(area.iterdir()):
                if room.is_dir():
                    yield room


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute S3DIS normal.npy files.")
    parser.add_argument("--data-root", type=Path, required=True, help="Pointcept S3DIS root")
    parser.add_argument("--k", type=int, default=30, help="Neighbors used for PCA normals")
    parser.add_argument("--chunk-size", type=int, default=2048, help="Fallback NumPy KNN chunk size")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing normals")
    parser.add_argument("--limit", type=int, default=0, help="Debug limit for number of rooms")
    args = parser.parse_args()

    if not args.data_root.exists():
        raise FileNotFoundError(args.data_root)

    counts = {}
    for n, room_dir in enumerate(iter_room_dirs(args.data_root), start=1):
        if args.limit and n > args.limit:
            break
        status = compute_room(room_dir, args.k, args.chunk_size, args.overwrite)
        counts[status] = counts.get(status, 0) + 1
        print(f"{status}: {room_dir}")
    print(f"summary: {counts}")


if __name__ == "__main__":
    main()

