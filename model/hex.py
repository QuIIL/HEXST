from typing import Optional, Dict, Tuple

import math
import numpy as np
import torch


def slot_dqdr_to_dxdy(
        slot_dqdr: np.ndarray | torch.Tensor,
        side_len_spot: float,
        *,
        as_tensor: Optional[bool] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
) -> np.ndarray | torch.Tensor:
    is_torch_in = torch.is_tensor(slot_dqdr)

    if as_tensor is None:
        as_tensor = is_torch_in

    if is_torch_in:
        inp = slot_dqdr
        orig_device = inp.device
        inp_np = inp.detach().cpu().numpy().astype(np.float32)
    else:
        inp_np = np.asarray(slot_dqdr, dtype=np.float32)
        orig_device = None

    orig_shape = inp_np.shape
    assert orig_shape[-1] == 2, f"expected last dim=2, got {orig_shape}"

    flat_qr = inp_np.reshape(-1, 2)
    flat_xy = axial_to_xy(flat_qr, side_len=float(side_len_spot))  # [M,2]
    out_np = flat_xy.reshape(orig_shape).astype(np.float32)

    if as_tensor:
        if device is None:
            device = orig_device if orig_device is not None else torch.device("cpu")
        if dtype is None:
            dtype = torch.float32
        return torch.from_numpy(out_np).to(device=device, dtype=dtype)

    return out_np


def compute_median_neighbor_distance_xy(coords_xy: np.ndarray, k: int = 6) -> float:
    coords_xy = np.asarray(coords_xy, dtype=np.float32)
    N = coords_xy.shape[0]
    if N < 2:
        return 1.0
    k = min(k, N - 1)

    chunk = 512
    kth = []
    for i0 in range(0, N, chunk):
        x = coords_xy[i0:i0 + chunk]  # [c,2]
        d2 = ((x[:, None, :] - coords_xy[None, :, :]) ** 2).sum(axis=2)  # [c,N]
        for ii in range(x.shape[0]):
            j = i0 + ii
            d2[ii, j] = np.inf
        part = np.partition(d2, kth=k - 1, axis=1)[:, k - 1]
        kth.append(np.sqrt(part))
    kth = np.concatenate(kth, axis=0)
    med = float(np.median(kth))
    return med if np.isfinite(med) and med > 1e-8 else 1.0


# pointy-top axial <-> xy
def xy_to_axial(coords_xy: np.ndarray, side_len: float) -> np.ndarray:
    x = coords_xy[:, 0] / side_len
    y = coords_xy[:, 1] / side_len
    q = (math.sqrt(3) / 3.0) * x - (1.0 / 3.0) * y
    r = (2.0 / 3.0) * y
    return np.stack([q, r], axis=1).astype(np.float32)


def axial_round(qr_frac: np.ndarray) -> np.ndarray:
    q = qr_frac[:, 0]
    r = qr_frac[:, 1]
    x = q
    z = r
    y = -x - z

    rx = np.round(x)
    ry = np.round(y)
    rz = np.round(z)

    x_diff = np.abs(rx - x)
    y_diff = np.abs(ry - y)
    z_diff = np.abs(rz - z)

    mask_x = (x_diff > y_diff) & (x_diff > z_diff)
    mask_y = (~mask_x) & (y_diff > z_diff)
    mask_z = (~mask_x) & (~mask_y)

    rx[mask_x] = -ry[mask_x] - rz[mask_x]
    ry[mask_y] = -rx[mask_y] - rz[mask_y]
    rz[mask_z] = -rx[mask_z] - ry[mask_z]

    return np.stack([rx, rz], axis=1).astype(np.int64)  # (q,r)


def axial_to_xy(qr: np.ndarray, side_len: float) -> np.ndarray:
    qr = np.asarray(qr, dtype=np.float32)
    q = qr[:, 0]
    r = qr[:, 1]
    x = side_len * (math.sqrt(3) * q + (math.sqrt(3) / 2.0) * r)
    y = side_len * (1.5 * r)
    return np.stack([x, y], axis=1).astype(np.float32)


def generate_hex_slots(R: int) -> np.ndarray:
    R = int(R)
    slots = []
    for dq in range(-R, R + 1):
        r1 = max(-R, -dq - R)
        r2 = min(R, -dq + R)
        for dr in range(r1, r2 + 1):
            slots.append((dq, dr))
    return np.asarray(slots, dtype=np.int64)  # [T,2]


def build_slot_map(slots: np.ndarray) -> Dict[Tuple[int, int], int]:
    return {(int(dq), int(dr)): i for i, (dq, dr) in enumerate(slots.tolist())}


# center lattice vectors (90° and 30° as you used)
def _center_lattice_vectors(center_side_len: float) -> Tuple[np.ndarray, np.ndarray]:
    side = float(center_side_len)
    L = math.sqrt(3) * side
    e1 = np.array([0.0, L], dtype=np.float32)  # 90°
    e2 = np.array([1.5 * side, (math.sqrt(3) / 2.0) * side], dtype=np.float32)  # 30°
    return e1, e2


def generate_centers_xy_hexgrid(anchor_xy, bbox_min, bbox_max, center_side_len, margin=0.0) -> np.ndarray:
    anchor_xy = np.asarray(anchor_xy, dtype=np.float32).reshape(2)
    bbox_min = np.asarray(bbox_min, dtype=np.float32).reshape(2) - margin
    bbox_max = np.asarray(bbox_max, dtype=np.float32).reshape(2) + margin

    e1, e2 = _center_lattice_vectors(center_side_len)

    diag = float(np.linalg.norm(bbox_max - bbox_min) + 1e-6)
    step = float(min(np.linalg.norm(e1), np.linalg.norm(e2)) + 1e-6)
    Rng = int(math.ceil(diag / step)) + 6

    centers = []
    for a in range(-Rng, Rng + 1):
        for b in range(-Rng, Rng + 1):
            p = anchor_xy + a * e1 + b * e2
            if (bbox_min[0] <= p[0] <= bbox_max[0]) and (bbox_min[1] <= p[1] <= bbox_max[1]):
                centers.append(p)

    if len(centers) == 0:
        centers = [anchor_xy.copy()]

    centers = np.asarray(centers, dtype=np.float32)
    centers = np.unique(np.round(centers, 4), axis=0).astype(np.float32)
    return centers


def assign_nearest_center_ul_tie(spot_xy, centers_xy, eps: float = 1e-6) -> np.ndarray:
    spot_xy = np.asarray(spot_xy, dtype=np.float32)
    centers_xy = np.asarray(centers_xy, dtype=np.float32)
    N = spot_xy.shape[0]
    B = centers_xy.shape[0]

    yx = centers_xy[:, [1, 0]]
    order = np.lexsort((yx[:, 1], yx[:, 0]))
    rank = np.empty((B,), dtype=np.int64)
    rank[order] = np.arange(B, dtype=np.int64)

    out = np.empty((N,), dtype=np.int64)

    chunk = 1024
    for i0 in range(0, N, chunk):
        x = spot_xy[i0:i0 + chunk]  # [c,2]
        d2 = ((x[:, None, :] - centers_xy[None, :, :]) ** 2).sum(axis=2)  # [c,B]
        best = np.min(d2, axis=1, keepdims=True)
        tie = np.abs(d2 - best) <= eps
        idx0 = np.argmin(d2, axis=1)

        for ii in range(x.shape[0]):
            if tie[ii].sum() <= 1:
                out[i0 + ii] = idx0[ii]
            else:
                cand = np.where(tie[ii])[0]
                out[i0 + ii] = cand[np.argmin(rank[cand])]
    return out


def get_center_shift_xy(shift_id: int, center_side_len: float) -> np.ndarray:
    e1, e2 = _center_lattice_vectors(center_side_len)
    if shift_id == 0:
        return np.array([0.0, 0.0], dtype=np.float32)
    elif shift_id == 1:
        return e1 / 2
    elif shift_id == 2:
        return e2 / 2
    elif shift_id == 3:
        return (e1 + e2) / 2
    else:
        raise ValueError("invalid shift_id")


def _hex_dist(dq1: int, dr1: int, dq2: int, dr2: int) -> int:
    # cube: (x=q, z=r, y=-x-z)
    x1, z1 = dq1, dr1
    y1 = -x1 - z1
    x2, z2 = dq2, dr2
    y2 = -x2 - z2
    return max(abs(x1 - x2), abs(y1 - y2), abs(z1 - z2))


def resolve_slot_collisions_nearest_empty(
        slot_id: np.ndarray,  # [N] int64, -1 allowed
        b_id: np.ndarray,  # [N] int64 in [0,B)
        local_dqdr: np.ndarray,  # [N,2] int64 (desired dq,dr)
        slots_dqdr: np.ndarray,  # [T,2] int64 (all slots dq,dr)
        B: int,
        *,
        mark_unresolved_as_outside: bool = True,
        debug: bool = False,
) -> Tuple[np.ndarray, Dict[str, int]]:
    slot_id = np.asarray(slot_id, dtype=np.int64).copy()
    b_id = np.asarray(b_id, dtype=np.int64)
    local_dqdr = np.asarray(local_dqdr, dtype=np.int64)
    slots_dqdr = np.asarray(slots_dqdr, dtype=np.int64)

    assert slot_id.ndim == 1
    assert b_id.ndim == 1 and b_id.shape[0] == slot_id.shape[0]
    assert local_dqdr.shape == (slot_id.shape[0], 2)
    assert slots_dqdr.ndim == 2 and slots_dqdr.shape[1] == 2

    N = slot_id.shape[0]
    T = slots_dqdr.shape[0]

    occ = -np.ones((B, T), dtype=np.int64)  # occ[b, sid] = spot index i, -1 empty

    n_valid_in = int((slot_id >= 0).sum())
    n_collisions = 0
    n_reassigned = 0
    n_unresolved = 0

    # Pre-split slots dq/dr for speed
    dq_all = slots_dqdr[:, 0].astype(np.int64)
    dr_all = slots_dqdr[:, 1].astype(np.int64)

    for i in range(N):
        sid = int(slot_id[i])
        if sid < 0:
            continue
        b = int(b_id[i])

        if occ[b, sid] == -1:
            occ[b, sid] = i
            continue

        # collision: find nearest empty slot in this window
        n_collisions += 1
        tdq, tdr = int(local_dqdr[i, 0]), int(local_dqdr[i, 1])

        best_sid = -1
        best_d = 10 ** 9

        # brute-force scan over T slots; T is O(R^2) and collisions should be rare
        for cand_sid in range(T):
            if occ[b, cand_sid] != -1:
                continue
            d = _hex_dist(tdq, tdr, int(dq_all[cand_sid]), int(dr_all[cand_sid]))
            if d < best_d:
                best_d = d
                best_sid = cand_sid
                if best_d == 0:
                    break

        if best_sid == -1:
            n_unresolved += 1
            if mark_unresolved_as_outside:
                slot_id[i] = -1
            # else: keep original sid (will collide later) — not recommended
        else:
            if best_sid != sid:
                n_reassigned += 1
            slot_id[i] = best_sid
            occ[b, best_sid] = i

    stats = {
        "n_valid_in": n_valid_in,
        "n_collisions": n_collisions,
        "n_reassigned": n_reassigned,
        "n_unresolved": n_unresolved,
    }

    if debug and n_collisions > 0:
        print(f"[resolve_slot_collisions] {stats}")

    return slot_id, stats


def flat_to_hex(
        flat_feat: torch.Tensor,  # [N,D]
        coords_xy: np.ndarray,  # [N,2]
        k: int,  # center_dist = k * median_spot_dist
        shift_id: int = 0,
        side_len_spot: Optional[float] = None,
        R: Optional[int] = None,  # slot radius
        keep_empty_windows: bool = False,
        strict_unique_slot: bool = True,
):
    assert flat_feat.dim() == 2
    N, D = flat_feat.shape
    coords_xy = np.asarray(coords_xy, dtype=np.float32)
    assert coords_xy.shape == (N, 2)
    k = int(k)
    assert k >= 1

    # spot lattice scale
    d_med = compute_median_neighbor_distance_xy(coords_xy, k=6)
    if side_len_spot is None:
        side_len_spot = d_med / math.sqrt(3)
    side_len_spot = float(side_len_spot)

    # center lattice scale
    center_dist = float(k) * float(d_med)
    center_side = center_dist / math.sqrt(3)

    # anchor (no shift to spots)
    anchor = coords_xy[0].copy().astype(np.float32)
    bb_min = coords_xy.min(axis=0)
    bb_max = coords_xy.max(axis=0)

    # centers
    margin = center_dist * 2.0
    centers_xy0 = generate_centers_xy_hexgrid(anchor, bb_min, bb_max, center_side, margin=margin)
    shift_xy = get_center_shift_xy(shift_id, center_side)
    centers_xy0 = centers_xy0 + shift_xy[None, :]

    # assign
    cid0 = assign_nearest_center_ul_tie(coords_xy, centers_xy0)

    if keep_empty_windows:
        centers_xy = centers_xy0
        b_id = cid0
    else:
        used = np.unique(cid0)
        old2new = {int(old): j for j, old in enumerate(used.tolist())}
        b_id = np.array([old2new[int(x)] for x in cid0], dtype=np.int64)
        centers_xy = centers_xy0[used]

    B = int(centers_xy.shape[0])

    # slots
    if R is None:
        R = int(k)
    R = int(R)

    slots = generate_hex_slots(R)  # [T,2]
    slot_map = build_slot_map(slots)
    T = int(slots.shape[0])

    coords_rel = coords_xy - anchor[None, :]
    centers_rel = centers_xy - anchor[None, :]
    spot_qr = axial_round(xy_to_axial(coords_rel, side_len_spot))  # [N,2]
    center_qr = axial_round(xy_to_axial(centers_rel, side_len_spot))  # [B,2]
    local = (spot_qr - center_qr[b_id]).astype(np.int64)  # [N,2]

    slot_id = np.full((N,), -1, dtype=np.int64)
    for i in range(N):
        slot_id[i] = slot_map.get((int(local[i, 0]), int(local[i, 1])), -1)

    slot_id, stats = resolve_slot_collisions_nearest_empty(
        slot_id=slot_id,
        b_id=b_id,
        local_dqdr=local,
        slots_dqdr=slots,
        B=B,
        mark_unresolved_as_outside=True,  # unresolved -> -1 (outside)
        debug=False,
    )

    n_outside = int((slot_id < 0).sum())

    # allocate outputs
    device = flat_feat.device
    hex_feat = torch.zeros((B, T, D), dtype=flat_feat.dtype, device=device)
    hex_mask = torch.zeros((B, T), dtype=torch.bool, device=device)
    hex_index = torch.full((B, T), -1, dtype=torch.long, device=device)

    # hex_xy: [B,T,2]
    slot_xy_rel = axial_to_xy(slots.astype(np.float32), side_len_spot)  # [T,2]
    slot_xy_rel_t = torch.from_numpy(slot_xy_rel).to(device=device, dtype=torch.float32)
    centers_t = torch.from_numpy(centers_xy).to(device=device, dtype=torch.float32)
    hex_xy = centers_t[:, None, :] + slot_xy_rel_t[None, :, :]  # [B,T,2]

    # slot_dqdr shared
    slot_dqdr = torch.from_numpy(slots).to(device=device, dtype=torch.long)

    # fill
    if strict_unique_slot:
        for i in range(N):
            sid = int(slot_id[i])
            if sid < 0:
                continue
            b = int(b_id[i])
            if hex_index[b, sid].item() != -1:
                raise RuntimeError(f"Collision: two spots -> same window/slot: b={b}, t={sid}")
            hex_feat[b, sid] = flat_feat[i]
            hex_mask[b, sid] = True
            hex_index[b, sid] = i
    else:
        for i in range(N):
            sid = int(slot_id[i])
            if sid < 0:
                continue
            b = int(b_id[i])
            if hex_index[b, sid].item() != -1:
                continue
            hex_feat[b, sid] = flat_feat[i]
            hex_mask[b, sid] = True
            hex_index[b, sid] = i

    info = {
        "k": int(k),
        "R": int(R),
        "d_med": float(d_med),
        "center_dist": float(center_dist),
        "side_len_spot": float(side_len_spot),
        "side_len_center": float(center_side),
        "shift_id": int(shift_id),
        "shift_xy": shift_xy.astype(float).tolist(),
        "B": int(B),
        "T": int(T),
        "n_outside": int(n_outside),
    }
    return hex_feat, hex_mask, hex_index, hex_xy, centers_xy, spot_qr, slot_dqdr, info


def hex_to_flat(hex_feat: torch.Tensor, hex_index: torch.Tensor, N: Optional[int] = None) -> torch.Tensor:
    """
    hex_feat : [B,T,D]
    hex_index: [B,T] spot index
    out      : [N,D]
    """
    assert hex_feat.dim() == 3
    assert hex_index.dim() == 2
    B, T, D = hex_feat.shape
    device = hex_feat.device

    idx = hex_index
    valid = idx >= 0
    if N is None:
        max_i = int(idx[valid].max().item()) if valid.any() else -1
        N = max_i + 1

    out = torch.zeros((N, D), dtype=hex_feat.dtype, device=device)
    if valid.any():
        out[idx[valid]] = hex_feat[valid]
    return out
