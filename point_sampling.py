import numpy as np
from plyfile import PlyData, PlyElement
import os

# -------------------------
# PLY I/O helpers (from your code)
# -------------------------
def load_ply(filepath):
    """Load PLY file and extract points, colors, normals (if present)."""
    plydata = PlyData.read(filepath)
    vertex = plydata['vertex']
    points = np.vstack([vertex['x'], vertex['y'], vertex['z']]).T

    colors = None
    if 'red' in vertex and 'green' in vertex and 'blue' in vertex:
        colors = np.vstack([vertex['red'], vertex['green'], vertex['blue']]).T

    normals = None
    if 'nx' in vertex and 'ny' in vertex and 'nz' in vertex:
        normals = np.vstack([vertex['nx'], vertex['ny'], vertex['nz']]).T

    return points, colors, normals

def save_ply(filepath, points, colors=None, normals=None):
    """Save points (and optional colors/normals) to PLY file."""
    vertex_data = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]

    if colors is not None:
        vertex_data.extend([('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])

    if normals is not None:
        vertex_data.extend([('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4')])

    vertex_array = np.empty(len(points), dtype=vertex_data)
    vertex_array['x'] = points[:, 0]
    vertex_array['y'] = points[:, 1]
    vertex_array['z'] = points[:, 2]

    if colors is not None:
        # ensure colors are in uint8 range
        colors_uint8 = colors.astype(np.uint8)
        vertex_array['red'] = colors_uint8[:, 0]
        vertex_array['green'] = colors_uint8[:, 1]
        vertex_array['blue'] = colors_uint8[:, 2]

    if normals is not None:
        vertex_array['nx'] = normals[:, 0]
        vertex_array['ny'] = normals[:, 1]
        vertex_array['nz'] = normals[:, 2]

    el = PlyElement.describe(vertex_array, 'vertex')
    PlyData([el]).write(filepath)
    print(f"Saved: {filepath}")

# -------------------------
# Sampling implementations
# -------------------------
def farthest_point_sampling(points, n_samples, colors=None, normals=None, seed=None):
    """
    Farthest point sampling (FPS). O(n_points * n_samples) naive implementation.
    For typical n_samples=2048 and n_points up to ~100k this is acceptable.
    """
    if seed is not None:
        np.random.seed(seed)

    n_points = len(points)
    if n_samples >= n_points:
        return points.copy(), (colors.copy() if colors is not None else None), (normals.copy() if normals is not None else None)

    sampled_indices = np.zeros(n_samples, dtype=np.int64)
    distances = np.full(n_points, np.inf)

    sampled_indices[0] = np.random.randint(0, n_points)

    for i in range(1, n_samples):
        last = points[sampled_indices[i - 1]]
        dist = np.linalg.norm(points - last, axis=1)
        distances = np.minimum(distances, dist)
        sampled_indices[i] = np.argmax(distances)

    sampled_pts = points[sampled_indices]
    sampled_cols = colors[sampled_indices] if colors is not None else None
    sampled_norms = normals[sampled_indices] if normals is not None else None
    return sampled_pts, sampled_cols, sampled_norms

def random_sampling(points, n_samples, colors=None, normals=None, seed=None):
    if seed is not None:
        np.random.seed(seed)
    n_points = len(points)
    if n_samples >= n_points:
        return points.copy(), (colors.copy() if colors is not None else None), (normals.copy() if normals is not None else None)
    idx = np.random.choice(n_points, size=n_samples, replace=False)
    return points[idx], (colors[idx] if colors is not None else None), (normals[idx] if normals is not None else None)

def stratified_voxel_sampling(points, n_samples, colors=None, normals=None, seed=None):
    """
    Stratified sampling by voxelizing the bounding box and sampling at most one point
    per voxel (or a small number). Procedure:
      1. Estimate voxel size from bounding box volume and target sample count.
      2. Group points into voxels, then sample from each voxel (1 or >1 if needed).
      3. If too few points after single-per-voxel, randomly upsample from remaining points.
    This tends to preserve spatial coverage.
    """
    if seed is not None:
        np.random.seed(seed)

    n_points = len(points)
    if n_samples >= n_points:
        return points.copy(), (colors.copy() if colors is not None else None), (normals.copy() if normals is not None else None)

    # bounding box and volume
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    bbox_size = maxs - mins
    # avoid degenerate dimensions
    bbox_size[bbox_size == 0] = 1e-6
    bbox_volume = bbox_size[0] * bbox_size[1] * bbox_size[2]

    # approximate voxel volume => want ~n_samples voxels:
    voxel_volume = bbox_volume / float(n_samples)
    voxel_size = np.cbrt(voxel_volume)  # cube root to get linear voxel size

    # voxel indices
    voxel_coords = np.floor((points - mins) / voxel_size).astype(np.int64)
    # linearize voxel index
    keys = voxel_coords[:, 0].astype(np.int64)
    keys = keys * 73856093 ^ (voxel_coords[:, 1].astype(np.int64) * 19349663) ^ (voxel_coords[:, 2].astype(np.int64) * 83492791)
    # group indices per key
    from collections import defaultdict
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)

    # sample one from each non-empty voxel (or more if needed)
    sampled_idx = []
    for grp in groups.values():
        # pick representative: centroid-nearest in voxel gives nicer coverage
        if len(grp) == 1:
            sampled_idx.append(grp[0])
        else:
            # choose point closest to voxel center
            grp_pts = points[grp]
            # center approximation = mean of group
            center = grp_pts.mean(axis=0)
            dists = np.linalg.norm(grp_pts - center, axis=1)
            chosen = grp[np.argmin(dists)]
            sampled_idx.append(chosen)

    sampled_idx = np.array(sampled_idx, dtype=np.int64)

    # If we have more than needed, pick subset by FPS on voxel representatives to keep coverage
    if len(sampled_idx) > n_samples:
        rep_pts = points[sampled_idx]
        rep_sampled_pts, rep_sampled_cols, rep_sampled_norms = farthest_point_sampling(rep_pts, n_samples, 
                                                                                         colors[ sampled_idx ] if colors is not None else None,
                                                                                         normals[ sampled_idx ] if normals is not None else None,
                                                                                         seed=seed)
        return rep_sampled_pts, rep_sampled_cols, rep_sampled_norms

    # If fewer than needed, add random from remaining to reach n_samples
    if len(sampled_idx) < n_samples:
        needed = n_samples - len(sampled_idx)
        remaining = np.setdiff1d(np.arange(n_points), sampled_idx, assume_unique=True)
        if len(remaining) <= needed:
            extra = remaining
        else:
            extra = np.random.choice(remaining, size=needed, replace=False)
        final_idx = np.concatenate([sampled_idx, extra])
    else:
        final_idx = sampled_idx

    final_pts = points[final_idx]
    final_cols = colors[final_idx] if colors is not None else None
    final_norms = normals[final_idx] if normals is not None else None

    # if final bigger than n_samples (edge cases), truncate with FPS for coverage
    if len(final_pts) > n_samples:
        final_pts, final_cols, final_norms = farthest_point_sampling(final_pts, n_samples, final_cols, final_norms, seed=seed)

    return final_pts, final_cols, final_norms

# -------------------------
# Main wrapper function
# -------------------------
def sample_groundtruth_ply(input_ply_or_points, n_samples=2048, method='stratified', save_path=None, seed=None):
    """
    Sample a groundtruth PLY (or points array) into n_samples points.

    Parameters
    ----------
    input_ply_or_points : str or np.ndarray
        If str: path to PLY file. If np.ndarray: Nx3 point array. If tuple: (points, colors, normals)
    n_samples : int
        Number of points to sample (default 2048).
    method : {'fps', 'random', 'stratified'}
        Sampling method. 'stratified' recommended for good coverage.
    save_path : str or None
        If given, save the result PLY to this path.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    sampled_points, sampled_colors, sampled_normals
    """
    # load inputs
    if isinstance(input_ply_or_points, str):
        if not os.path.exists(input_ply_or_points):
            raise FileNotFoundError(f"PLY not found: {input_ply_or_points}")
        points, colors, normals = load_ply(input_ply_or_points)
    elif isinstance(input_ply_or_points, tuple) or isinstance(input_ply_or_points, list):
        # (points, colors, normals)
        points, colors, normals = input_ply_or_points
    elif isinstance(input_ply_or_points, np.ndarray):
        points = input_ply_or_points
        colors = None
        normals = None
    else:
        raise ValueError("input_ply_or_points must be a filepath, ndarray, or (points, colors, normals) tuple")

    if seed is not None:
        np.random.seed(seed)

    if len(points) <= n_samples:
        # return as-is (or pad/duplicate if you prefer)
        print("Input has fewer points than requested; returning original points.")
        sampled_pts = points.copy()
        sampled_cols = colors.copy() if colors is not None else None
        sampled_norms = normals.copy() if normals is not None else None
    else:
        if method == 'fps':
            sampled_pts, sampled_cols, sampled_norms = farthest_point_sampling(points, n_samples, colors, normals, seed)
        elif method == 'random':
            sampled_pts, sampled_cols, sampled_norms = random_sampling(points, n_samples, colors, normals, seed)
        elif method == 'stratified':
            sampled_pts, sampled_cols, sampled_norms = stratified_voxel_sampling(points, n_samples, colors, normals, seed)
        else:
            raise ValueError("Unknown method. Choose from 'fps', 'random', 'stratified'.")

    # optional save
    if save_path is not None:
        # ensure directory exists
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        save_ply(save_path, sampled_pts, sampled_cols, sampled_norms)

    return sampled_pts, sampled_cols, sampled_norms

# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    # Example 1: from file, stratified sampling, save result
    in_path = "dataset/train/plys/00226.ply"
    out_path = "dataset/train/plys/02046_sampled_2048_stratified.ply"
    pts, cols, norms = sample_groundtruth_ply(in_path, n_samples=2048, method='stratified', save_path=out_path, seed=42)
    print(f"Sampled points shape: {pts.shape}")

    # Example 2: using FPS without saving
    # pts2, _, _ = sample_groundtruth_ply(in_path, n_samples=2048, method='fps', seed=0)
