"""Equivariant partial-OT and scaffold-constrained alignment for Morph."""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from MolecularDiffusion.modules.models.morph.vocab import ChemAtomicData
from MolecularDiffusion.utils.geom_metrics import kabsch_align


def _rigid_transform(
    x_0: torch.Tensor, x_1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Kabsch rotation and translation mapping ``x_0`` onto ``x_1``."""
    x_0_np = x_0.detach().cpu().numpy().astype(np.float64, copy=False)
    x_1_np = x_1.detach().cpu().numpy().astype(np.float64, copy=False)
    if x_0_np.shape[0] <= 1:
        rot = torch.eye(x_0.shape[1], dtype=x_0.dtype, device=x_0.device)
        trans = x_1.mean(dim=0, keepdim=True) - x_0.mean(dim=0, keepdim=True)
        return rot, trans
    aligned_np = kabsch_align(x_0_np, x_1_np)
    c_0 = x_0_np.mean(axis=0, keepdims=True)
    c_1 = aligned_np.mean(axis=0, keepdims=True)
    cov = (x_0_np - c_0).T @ (x_1_np - x_1_np.mean(axis=0, keepdims=True))
    u_mat, _, vt_mat = np.linalg.svd(cov)
    det = float(np.linalg.det(vt_mat.T @ u_mat.T))
    rot_np = vt_mat.T @ np.diag([1.0, 1.0, det]) @ u_mat.T
    trans_np = c_1 - (c_0 @ rot_np.T)
    rot = torch.as_tensor(rot_np, dtype=x_0.dtype, device=x_0.device)
    trans = torch.as_tensor(trans_np, dtype=x_0.dtype, device=x_0.device)
    return rot, trans


def _pairwise_cost(
    x0: np.ndarray, x1: np.ndarray, squared: bool = True
) -> np.ndarray:
    diff = x0[:, np.newaxis] - x1[np.newaxis, :]
    if squared:
        return np.einsum("ijd,ijd->ij", diff, diff)
    return np.linalg.norm(diff, axis=2)


def distance_based_assignment(
    x0: np.ndarray, x1: np.ndarray, squared: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Assign points between ``x0`` and ``x1`` via the Hungarian algorithm."""
    cost_matrix = _pairwise_cost(x0, x1, squared=squared)
    return linear_sum_assignment(cost_matrix)


def pre_align_positions(
    x0: np.ndarray,
    x1: np.ndarray,
    num_iterations: int = 2,
    squared: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Alternate Hungarian assignment and Kabsch rigid alignment."""
    for _ in range(num_iterations):
        row_ind, col_ind = distance_based_assignment(x0, x1, squared=squared)
        if len(row_ind) == 0:
            break
        x0_t = torch.from_numpy(x0)
        x1_t = torch.from_numpy(x1)
        rot, trans = _rigid_transform(x0_t[row_ind], x1_t[col_ind])
        x0 = (x0_t @ rot.T + trans).numpy()
    return x0, x1


def distance_and_class_based_assignment(
    x0: np.ndarray,
    x1: np.ndarray,
    a0: np.ndarray,
    a1: np.ndarray,
    c_move: float = 1.0,
    c_sub: float = 0.0,
    c_ins: float = 6.125,
    c_del: float = 6.125,
    squared: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve augmented partial OT over move/sub/ins/del actions."""
    n_src = x0.shape[0]
    n_tgt = x1.shape[0]
    if n_src == 0 or n_tgt == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    dist_matrix = _pairwise_cost(x0, x1, squared=squared)
    cost_real = c_move * dist_matrix
    if c_sub:
        class_diff = (a0[:, np.newaxis] != a1[np.newaxis, :]).astype(float)
        cost_real = cost_real + c_sub * class_diff

    total_size = n_src + n_tgt
    aug_cost = np.zeros((total_size, total_size), dtype=np.float64)
    aug_cost[:n_src, :n_tgt] = cost_real
    aug_cost[:n_src, n_tgt:] = 1e8
    np.fill_diagonal(aug_cost[:n_src, n_tgt:], c_del)
    aug_cost[n_src:, :n_tgt] = 1e8
    np.fill_diagonal(aug_cost[n_src:, :n_tgt], c_ins)
    return linear_sum_assignment(aug_cost)


def mcs_constrained_assignment(
    x0: np.ndarray,
    x1: np.ndarray,
    a0: np.ndarray,
    a1: np.ndarray,
    mcs_pairs: list[tuple[int, int]],
    c_move: float = 1.0,
    c_sub: float = 0.0,
    c_ins: float = 6.125,
    c_del: float = 6.125,
    squared: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run partial OT on non-MCS atoms while locking ``mcs_pairs``."""
    n_src = x0.shape[0]
    n_tgt = x1.shape[0]

    valid_pairs: list[tuple[int, int]] = []
    used_src: set[int] = set()
    used_tgt: set[int] = set()
    for i_s, i_t in mcs_pairs:
        if not (0 <= i_s < n_src and 0 <= i_t < n_tgt):
            continue
        if i_s in used_src or i_t in used_tgt:
            continue
        valid_pairs.append((i_s, i_t))
        used_src.add(i_s)
        used_tgt.add(i_t)

    unmatched_src = [i for i in range(n_src) if i not in used_src]
    unmatched_tgt = [j for j in range(n_tgt) if j not in used_tgt]
    n_u = len(unmatched_src)
    m_u = len(unmatched_tgt)

    global_pairs: list[tuple[int, int]] = []
    for i_s, i_t in valid_pairs:
        global_pairs.append((i_s, i_t))
    for i_s, i_t in valid_pairs:
        global_pairs.append((n_src + i_t, n_tgt + i_s))

    if n_u > 0 and m_u > 0:
        row_u, col_u = distance_and_class_based_assignment(
            x0[np.array(unmatched_src)],
            x1[np.array(unmatched_tgt)],
            a0[np.array(unmatched_src)],
            a1[np.array(unmatched_tgt)],
            c_move=c_move,
            c_sub=c_sub,
            c_ins=c_ins,
            c_del=c_del,
            squared=squared,
        )
        for r_loc, c_loc in zip(row_u.tolist(), col_u.tolist(), strict=True):
            r_glob = (
                unmatched_src[r_loc]
                if r_loc < n_u
                else n_src + unmatched_tgt[r_loc - n_u]
            )
            c_glob = (
                unmatched_tgt[c_loc]
                if c_loc < m_u
                else n_tgt + unmatched_src[c_loc - m_u]
            )
            global_pairs.append((r_glob, c_glob))
    elif n_u == 0 and m_u > 0:
        global_pairs.extend((n_src + j, j) for j in unmatched_tgt)
    elif n_u > 0 and m_u == 0:
        global_pairs.extend((i, n_tgt + i) for i in unmatched_src)

    row_ind = np.array([p[0] for p in global_pairs], dtype=int)
    col_ind = np.array([p[1] for p in global_pairs], dtype=int)
    return row_ind, col_ind


def _align_graph(
    data: ChemAtomicData,
    permutation: torch.Tensor,
    *,
    positions: torch.Tensor | None = None,
) -> ChemAtomicData:
    num_nodes = data.num_nodes
    is_real = permutation < num_nodes
    source_idx = permutation[is_real]
    output_idx = is_real.nonzero(as_tuple=True)[0]

    def _align(value: torch.Tensor | None) -> torch.Tensor | None:
        if value is None:
            return None
        aligned = value.new_zeros((permutation.numel(), *value.shape[1:]))
        aligned[output_idx] = value[source_idx]
        return aligned

    node_map = torch.full(
        (num_nodes,), -1, dtype=torch.long, device=data.device
    )
    node_map[source_idx] = output_idx
    neighbor_list = (
        None if data.neighbor_list is None else node_map[data.neighbor_list]
    )

    extra = dict(data.extra)
    for key in data.node_extra_keys:
        val = extra.get(key)
        if isinstance(val, torch.Tensor):
            extra[key] = _align(val)
    if neighbor_list is not None and neighbor_list.numel() > 0:
        for key in data.edge_extra_keys:
            val = extra.get(key)
            if isinstance(val, torch.Tensor):
                extra[key] = val.clone()

    is_auxiliary = _align(data.is_auxiliary)
    if is_auxiliary is None:
        is_auxiliary = torch.zeros(
            (permutation.numel(), 1), dtype=torch.bool, device=data.device
        )
    is_auxiliary[~is_real] = True

    aligned_pos = _align(data.positions) if positions is None else positions
    aligned_atoms = _align(data.atom_types)
    assert aligned_pos is not None
    assert aligned_atoms is not None

    return ChemAtomicData(
        positions=aligned_pos,
        atom_types=aligned_atoms,
        charge_types=_align(data.charge_types),
        edge_types=(
            data.edge_types.clone()
            if data.edge_types is not None and neighbor_list is not None
            else data.edge_types
        ),
        neighbor_list=neighbor_list,
        is_auxiliary=is_auxiliary,
        extra=extra,
        node_extra_keys=data.node_extra_keys,
        edge_extra_keys=data.edge_extra_keys,
        system_extra_keys=data.system_extra_keys,
        smiles=data.smiles,
    )


def _align_and_filter(
    sample: ChemAtomicData,
    target: ChemAtomicData,
    row_ind: np.ndarray,
    col_ind: np.ndarray,
    optimal_transport: str,
) -> tuple[ChemAtomicData, ChemAtomicData]:
    n_src, n_tgt = sample.num_nodes, target.num_nodes
    row_t = torch.as_tensor(row_ind, dtype=torch.long, device=sample.device)
    col_t = torch.as_tensor(col_ind, dtype=torch.long, device=target.device)

    sample_is_real = row_t < n_src
    target_is_real = col_t < n_tgt
    sample_is_aux = torch.ones(
        row_t.numel(), dtype=torch.bool, device=sample.device
    )
    target_is_aux = torch.ones(
        col_t.numel(), dtype=torch.bool, device=target.device
    )
    if sample.is_auxiliary is None:
        sample_is_aux[sample_is_real] = False
    else:
        sample_is_aux[sample_is_real] = sample.is_auxiliary[
            row_t[sample_is_real]
        ].squeeze(-1)
    if target.is_auxiliary is None:
        target_is_aux[target_is_real] = False
    else:
        target_is_aux[target_is_real] = target.is_auxiliary[
            col_t[target_is_real]
        ].squeeze(-1)

    valid = ~(sample_is_aux & target_is_aux)
    sample_positions = sample.positions.new_zeros(
        (row_t.numel(), *sample.positions.shape[1:])
    )
    sample_positions[sample_is_real] = sample.positions[row_t[sample_is_real]]

    if optimal_transport == "equivariant":
        match_mask = ~sample_is_aux & ~target_is_aux
        if int(match_mask.sum().item()) > 0:
            target_matches = target.positions[col_t[match_mask]]
            rot, trans = _rigid_transform(
                sample_positions[match_mask], target_matches
            )
            sample_positions = sample_positions @ rot.T + trans

    sample_out = _align_graph(
        sample, row_t[valid], positions=sample_positions[valid]
    )
    target_out = _align_graph(target, col_t[valid])
    return sample_out, target_out


def partial_optimal_transport_single(
    sample_data: ChemAtomicData,
    target_data: ChemAtomicData,
    c_move: float = 1.0,
    c_sub: float = 0.0,
    c_ins: float = 6.125,
    c_del: float = 6.125,
    optimal_transport: str = "equivariant",
    pre_align: bool = False,
    squared: bool = True,
    pre_align_iters: int = 2,
) -> tuple[ChemAtomicData, ChemAtomicData]:
    """Align a single source/target pair via equivariant partial OT."""
    x0 = sample_data.positions.detach().cpu().numpy()
    x1 = target_data.positions.detach().cpu().numpy()
    a0 = sample_data.atom_types.detach().cpu().numpy()
    a1 = target_data.atom_types.detach().cpu().numpy()

    iters = pre_align_iters if pre_align_iters > 0 else (3 if pre_align else 0)
    if iters > 0:
        x0, x1 = pre_align_positions(
            x0, x1, num_iterations=iters, squared=squared
        )

    row_ind, col_ind = distance_and_class_based_assignment(
        x0, x1, a0, a1, c_move, c_sub, c_ins, c_del, squared=squared
    )
    return _align_and_filter(
        sample_data, target_data, row_ind, col_ind, optimal_transport
    )


def scaffold_based_assignment_single(
    sample_data: ChemAtomicData,
    target_data: ChemAtomicData,
    scaffold_pairs: list[tuple[int, int]],
    c_move: float = 1.0,
    c_sub: float = 0.0,
    c_ins: float = 6.125,
    c_del: float = 6.125,
    optimal_transport: str = "equivariant",
    squared: bool = True,
) -> tuple[ChemAtomicData, ChemAtomicData]:
    """Align scaffold source and target molecule locking ``scaffold_pairs``."""
    x0 = sample_data.positions.detach().cpu().numpy()
    x1 = target_data.positions.detach().cpu().numpy()
    a0 = sample_data.atom_types.detach().cpu().numpy()
    a1 = target_data.atom_types.detach().cpu().numpy()

    if len(scaffold_pairs) >= 3:
        s_idxs = [p[0] for p in scaffold_pairs]
        t_idxs = [p[1] for p in scaffold_pairs]
        rot, trans = _rigid_transform(
            torch.tensor(x0[s_idxs], dtype=torch.float32),
            torch.tensor(x1[t_idxs], dtype=torch.float32),
        )
        x0 = (torch.tensor(x0, dtype=torch.float32) @ rot.T + trans).numpy()
        sample_data = sample_data.clone()
        sample_data.positions = torch.tensor(
            x0,
            dtype=sample_data.positions.dtype,
            device=sample_data.positions.device,
        )

    row_ind, col_ind = mcs_constrained_assignment(
        x0,
        x1,
        a0,
        a1,
        scaffold_pairs,
        c_move=c_move,
        c_sub=c_sub,
        c_ins=c_ins,
        c_del=c_del,
        squared=squared,
    )
    return _align_and_filter(
        sample_data, target_data, row_ind, col_ind, optimal_transport
    )


def scaffold_insertion_candidates(
    target: ChemAtomicData,
    n_scaffold: int,
    future_indices: torch.Tensor,
    orig_to_interp: torch.Tensor,
) -> torch.Tensor:
    """Return eligible existing spawn parents per future atom for scaffolds."""
    n = target.num_nodes
    if not 0 < n_scaffold <= n:
        msg = "A nonempty scaffold within the target is required"
        raise ValueError(msg)
    adjacency: list[set[int]] = [set() for _ in range(n)]
    if target.neighbor_list is not None and target.edge_types is not None:
        bonds = target.neighbor_list[target.edge_types != 0].tolist()
        for left, right in bonds:
            adjacency[left].add(right)
            adjacency[right].add(left)

    allowed = torch.zeros((n, n), dtype=torch.bool, device=target.device)
    unseen = set(range(n_scaffold, n))
    while unseen:
        seed = min(unseen)
        unseen.remove(seed)
        branch, stack, attachments = [seed], [seed], set()
        while stack:
            atom = stack.pop()
            for neighbor in adjacency[atom]:
                if neighbor < n_scaffold:
                    attachments.add(neighbor)
                elif neighbor in unseen:
                    unseen.remove(neighbor)
                    branch.append(neighbor)
                    stack.append(neighbor)
        rows = torch.tensor(branch, device=target.device)
        if attachments:
            parents = torch.tensor(
                branch + sorted(attachments), device=target.device
            )
            allowed[rows[:, None], parents[None, :]] = True
        else:
            allowed[rows] = True

    existing = (orig_to_interp >= 0).nonzero(as_tuple=True)[0]
    existing = existing[orig_to_interp[existing].argsort()]
    candidates = allowed[future_indices][:, existing]
    if not bool(candidates.any(dim=1).all()):
        allowed[future_indices] = True
        candidates = allowed[future_indices][:, existing]
    return candidates
