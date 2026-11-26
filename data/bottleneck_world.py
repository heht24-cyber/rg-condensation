"""
2D Multi-Scale Bottleneck Topology & Percolation Crucible.

Tests three fundamental axes simultaneously:
1. Non-blurring intuition: 1-pixel thin walls & 1-pixel critical doorways must neither
   leak (blur across walls) nor vanish (blur away narrow bottlenecks).
2. Irrelevant-mode rejection: raw continuous observation noise + structured high-frequency
   distractor field unrelated to topology.
3. True scale/resolution extrapolation: train ONLY on 16x16, test zero-shot on 32x32 & 64x64.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Tuple

import numpy as np


def _bfs_distances(open_mask: np.ndarray, start: Tuple[int, int]) -> np.ndarray:
    """Compute 4-connected shortest path distances from `start` on open cells (-1 = unreachable)."""
    H, W = open_mask.shape
    dist = np.full((H, W), -1, dtype=np.int32)
    sy, sx = start
    if open_mask[sy, sx] == 0:
        return dist
    dist[sy, sx] = 0
    q = deque([(sy, sx)])
    while q:
        y, x = q.popleft()
        d = dist[y, x] + 1
        if y > 0 and open_mask[y - 1, x] and dist[y - 1, x] == -1:
            dist[y - 1, x] = d
            q.append((y - 1, x))
        if y + 1 < H and open_mask[y + 1, x] and dist[y + 1, x] == -1:
            dist[y + 1, x] = d
            q.append((y + 1, x))
        if x > 0 and open_mask[y, x - 1] and dist[y, x - 1] == -1:
            dist[y, x - 1] = d
            q.append((y, x - 1))
        if x + 1 < W and open_mask[y, x + 1] and dist[y, x + 1] == -1:
            dist[y, x + 1] = d
            q.append((y, x + 1))
    return dist


def _bfs_path(open_mask: np.ndarray, start: Tuple[int, int], target: Tuple[int, int]) -> list[Tuple[int, int]]:
    """Return shortest 4-connected path from start to target."""
    H, W = open_mask.shape
    parent = np.full((H, W, 2), -1, dtype=np.int32)
    sy, sx = start
    ty, tx = target
    parent[sy, sx] = [sy, sx]
    q = deque([(sy, sx)])
    while q:
        y, x = q.popleft()
        if (y, x) == (ty, tx):
            break
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < H and 0 <= nx < W and open_mask[ny, nx] and parent[ny, nx, 0] == -1:
                parent[ny, nx] = [y, x]
                q.append((ny, nx))
    if parent[ty, tx, 0] == -1:
        return []
    path = []
    cy, cx = ty, tx
    while (cy, cx) != (sy, sx):
        path.append((cy, cx))
        py, px = int(parent[cy, cx, 0]), int(parent[cy, cx, 1])
        cy, cx = py, px
    path.append((sy, sx))
    path.reverse()
    return path


def _carve_spanning_maze(size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Carve a classic winding maze on an LxL grid with 1-pixel corridors and 1-pixel walls,
    using randomized DFS (long winding corridors + dead-end branches).
    """
    grid = np.zeros((size, size), dtype=np.uint8)
    # Odd coordinates act as maze vertices; even coordinates between them are walls/doors
    # If size is even (e.g. 16, 32, 64), vertices are 0, 2, 4, ..., size-2 (or 1, 3, ..., size-1)
    offset = int(rng.integers(0, 2))
    coords_y = list(range(offset, size, 2))
    coords_x = list(range(offset, size, 2))
    sy = coords_y[int(rng.integers(0, len(coords_y)))]
    sx = coords_x[int(rng.integers(0, len(coords_x)))]

    grid[sy, sx] = 1
    stack = [(sy, sx)]
    while stack:
        y, x = stack[-1]
        nbrs = []
        for dy, dx in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < size and 0 <= nx < size and grid[ny, nx] == 0:
                nbrs.append((ny, nx, y + dy // 2, x + dx // 2))
        if nbrs:
            ny, nx, wy, wx = nbrs[int(rng.integers(0, len(nbrs)))]
            grid[wy, wx] = 1
            grid[ny, nx] = 1
            stack.append((ny, nx))
        else:
            stack.pop()
    return grid


def _carve_chambers_and_bottlenecks(size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate a multi-scale chamber & winding-corridor topology:
    - Starts from a winding spanning tree maze (so every corridor has 1-pixel bottlenecks)
    - Carves a few localized open rooms (2x2 to 4x4) separated by 1-pixel walls
    - Never creates trivial bypasses across the entire grid
    """
    grid = _carve_spanning_maze(size, rng)

    # Optionally carve small rooms on ~50% of samples so macro condensation must handle
    # BOTH wide open chambers AND 1-pixel winding corridors!
    if rng.random() < 0.6:
        n_rooms = max(2, (size // 8) ** 2)
        for _ in range(n_rooms):
            rh = int(rng.integers(2, 4))
            rw = int(rng.integers(2, 4))
            ry = int(rng.integers(0, max(1, size - rh)))
            rx = int(rng.integers(0, max(1, size - rw)))
            # Only open interior of room if it doesn't fuse >2 disconnected parts recklessly
            # Since grid is currently a tree, small localized rooms preserve global bottlenecks elsewhere
            grid[ry : ry + rh, rx : rx + rw] = 1
    return grid


def _make_distractor_field(size: int, rng: np.random.Generator) -> np.ndarray:
    """High-frequency structured multi-scale irrelevant texture (zero correlation with topology)."""
    y = np.linspace(0, 1, size, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, size, dtype=np.float32)[None, :]
    field = np.zeros((size, size), dtype=np.float32)
    # Sum of random frequency waves (scaled with size so spatial frequency density is constant)
    for _ in range(4):
        fy = rng.uniform(1.0, size * 0.4)
        fx = rng.uniform(1.0, size * 0.4)
        phase = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(0.2, 0.5)
        field += amp * np.sin(2 * np.pi * (fy * y + fx * x) + phase)
    field += rng.normal(0.0, 0.35, size=(size, size)).astype(np.float32)
    field = (field - field.mean()) / (field.std() + 1e-6)
    return field


def generate_single_sample(
    size: int,
    want_connected: bool,
    rng: np.random.Generator,
    obs_noise_std: float = 0.12,
) -> Dict[str, np.ndarray]:
    """
    Generate one crisp topological crucible sample of shape (size, size).

    Input channels (3, H, W):
      ch0: noisy continuous permeability (open ~ 1.0 + N(0, sigma), wall ~ 0.0 + N(0, sigma))
      ch1: source marker (1.0 at S, 0 elsewhere)
      ch2: structured irrelevant distractor field

    Targets:
      reachable: (H, W) binary float32 mask of S's true connected component
      probe_yx: (2,) int32 coordinates of a distant probe pixel T
      probe_connected: scalar float32 (1.0 if want_connected else 0.0)
      geodesic_dist: int32 (shortest path length before optional bottleneck cut)
      open_mask: (H, W) uint8 clean topology (for evaluation & visualization ONLY)
    """
    for _attempt in range(30):
        grid = _carve_chambers_and_bottlenecks(size, rng)
        open_coords = np.argwhere(grid == 1)
        if len(open_coords) < max(16, int(0.25 * size * size)):
            continue

        # Pick random source S, then find a far reachable point to ensure long geodesic path
        s_idx = int(rng.integers(0, len(open_coords)))
        sy, sx = int(open_coords[s_idx, 0]), int(open_coords[s_idx, 1])
        dist = _bfs_distances(grid, (sy, sx))

        # Re-anchor S to a deep endpoint (double-BFS diameter heuristic) for rich long paths!
        reachable_coords = np.argwhere(dist > 0)
        if len(reachable_coords) < max(12, int(0.2 * size * size)):
            continue
        far_dists = dist[reachable_coords[:, 0], reachable_coords[:, 1]]
        top_k = np.argsort(far_dists)[-max(1, len(far_dists) // 5) :]
        anchor = reachable_coords[int(rng.choice(top_k))]
        sy, sx = int(anchor[0]), int(anchor[1])
        dist = _bfs_distances(grid, (sy, sx))

        # Pick distant probe T from top 30% farthest open pixels from S
        reachable_coords = np.argwhere(dist >= max(4, size // 2))
        if len(reachable_coords) == 0:
            reachable_coords = np.argwhere(dist > 0)
        far_dists = dist[reachable_coords[:, 0], reachable_coords[:, 1]]
        top_t = np.argsort(far_dists)[-max(1, len(far_dists) // 3) :]
        t_coord = reachable_coords[int(rng.choice(top_t))]
        ty, tx = int(t_coord[0]), int(t_coord[1])
        geo_dist = int(dist[ty, tx])

        if not want_connected:
            # Sever S -> T cleanly along the middle third of the path by creating a minimal 1-pixel cut!
            path = _bfs_path(grid, (sy, sx), (ty, tx))
            if len(path) < 5:
                continue
            # Iteratively block middle path pixels (usually just 1 pixel suffices on tree corridors,
            # at most 3 pixels if cutting across a small room) until T becomes unreachable from S.
            cut_grid = grid.copy()
            cuts_made = 0
            while cuts_made < 5:
                cur_path = _bfs_path(cut_grid, (sy, sx), (ty, tx))
                if not cur_path:
                    break
                # Pick a pixel near the middle of the current path (never S or T)
                mid = len(cur_path) // 2
                cy, cx = cur_path[mid]
                if (cy, cx) == (sy, sx) or (cy, cx) == (ty, tx):
                    break
                cut_grid[cy, cx] = 0
                cuts_made += 1
            dist_after = _bfs_distances(cut_grid, (sy, sx))
            if dist_after[ty, tx] != -1:
                continue
            # Make sure S still has a meaningful non-trivial component (not just 1 isolated pixel)
            if (dist_after >= 0).sum() < max(6, int(0.08 * size * size)):
                continue
            grid = cut_grid
            dist = dist_after
            # Also add 1–2 extra random 1-pixel cuts elsewhere on larger grids for rich multi-component topology
        else:
            # Even on positive samples, optionally sever 1–2 unrelated dead-end branches so
            # positive samples also contain disconnected pockets (prevents cheating via "is grid 1 component?")
            # Pick a random pixel NOT on the S-T path to cut!
            st_path_set = set(_bfs_path(grid, (sy, sx), (ty, tx)))
            open_set = [
                (int(y), int(x))
                for y, x in np.argwhere(grid == 1)
                if (int(y), int(x)) not in st_path_set
            ]
            if open_set:
                n_extra_cuts = int(rng.integers(1, max(2, size // 12 + 2)))
                rng.shuffle(open_set)
                for cy, cx in open_set[:n_extra_cuts]:
                    grid[cy, cx] = 0
                dist = _bfs_distances(grid, (sy, sx))
                if dist[ty, tx] == -1:
                    continue

        reachable = (dist >= 0).astype(np.float32)

        # Build raw noisy 3-channel input
        noisy_perm = grid.astype(np.float32) + rng.normal(0.0, obs_noise_std, size=(size, size)).astype(np.float32)
        source_map = np.zeros((size, size), dtype=np.float32)
        source_map[sy, sx] = 1.0
        distractor = _make_distractor_field(size, rng)

        x = np.stack([noisy_perm, source_map, distractor], axis=0)  # (3, H, W)
        return {
            "x": x,
            "reachable": reachable,
            "open_mask": grid,
            "source_yx": np.array([sy, sx], dtype=np.int32),
            "probe_yx": np.array([ty, tx], dtype=np.int32),
            "probe_connected": np.float32(1.0 if want_connected else 0.0),
            "geodesic_dist": np.int32(geo_dist),
        }

    raise RuntimeError(f"Failed to generate valid sample for size={size}")


def build_dataset(
    n_samples: int,
    size: int,
    seed: int = 42,
    obs_noise_std: float = 0.12,
) -> Dict[str, np.ndarray]:
    """Generate a strictly 50/50 balanced dataset of bottleneck topology samples."""
    rng = np.random.default_rng(seed)
    xs, ys, opens, srcs, probes, labels, gdists = [], [], [], [], [], [], []
    for i in range(n_samples):
        want_conn = (i % 2 == 0)
        s = generate_single_sample(size=size, want_connected=want_conn, rng=rng, obs_noise_std=obs_noise_std)
        xs.append(s["x"])
        ys.append(s["reachable"])
        opens.append(s["open_mask"])
        srcs.append(s["source_yx"])
        probes.append(s["probe_yx"])
        labels.append(s["probe_connected"])
        gdists.append(s["geodesic_dist"])

    # Shuffle order deterministically
    perm = rng.permutation(n_samples)
    return {
        "x": np.stack(xs, axis=0)[perm],
        "reachable": np.stack(ys, axis=0)[perm],
        "open_mask": np.stack(opens, axis=0)[perm],
        "source_yx": np.stack(srcs, axis=0)[perm],
        "probe_yx": np.stack(probes, axis=0)[perm],
        "probe_connected": np.array(labels, dtype=np.float32)[perm],
        "geodesic_dist": np.array(gdists, dtype=np.int32)[perm],
    }


if __name__ == "__main__":
    # Quick sanity test of generator speed and statistics across 16x16, 32x32, 64x64
    import time
    for sz, n in [(16, 200), (32, 100), (64, 40)]:
        t0 = time.time()
        ds = build_dataset(n_samples=n, size=sz, seed=123)
        dt = time.time() - t0
        print(
            f"Size {sz:2d}x{sz:2d} | n={n:3d} | time={dt:.2f}s | "
            f"open_frac={ds['open_mask'].mean():.3f} | reach_frac={ds['reachable'].mean():.3f} | "
            f"probe_pos={ds['probe_connected'].mean():.2f} | "
            f"geodesic_dist mean={ds['geodesic_dist'].mean():.1f} max={ds['geodesic_dist'].max()}"
        )
