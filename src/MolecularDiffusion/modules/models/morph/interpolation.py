"""Flow-matching bridge interpolation and insertion targets for Morph."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from MolecularDiffusion.modules.models.morph.assignment import (
    partial_optimal_transport_single,
    scaffold_based_assignment_single,
    scaffold_insertion_candidates,
)
from MolecularDiffusion.modules.models.morph.schedules import (
    KappaSchedule,
    SmoothstepSchedule,
)
from MolecularDiffusion.modules.models.morph.vocab import (
    BondsBetweenInserted,
    BondsToExisting,
    ChemAtomicData,
    InsertionTargets,
    complete_graph_layout,
)

if TYPE_CHECKING:
    from MolecularDiffusion.modules.models.morph.vocab import Distributions


def existing_graph_layout(
    mask_exists: torch.Tensor, full_edge_index: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return node map, retained complete edges, and source-edge mask."""
    keep = mask_exists.nonzero(as_tuple=True)[0]
    node_map = torch.full(
        (mask_exists.numel(),), -1, dtype=torch.long, device=mask_exists.device
    )
    node_map[keep] = torch.arange(keep.numel(), device=mask_exists.device)
    remapped = node_map[full_edge_index]
    selected = (remapped[0] >= 0) & (remapped[1] >= 0)
    return node_map, remapped[:, selected].t().contiguous(), selected


def _nearest_insertion_per_node(
    spawn_node_idx: torch.Tensor, spawn_dist: torch.Tensor, num_nodes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert ``insertion -> nearest`` into ``node -> nearest insertion``."""
    if spawn_node_idx.numel() == 0:
        empty = spawn_node_idx.new_empty((0,))
        return empty, empty.clone()

    order = torch.argsort(spawn_dist, stable=True)
    nodes_in_order = spawn_node_idx[order]
    ranks = torch.arange(nodes_in_order.numel(), device=spawn_node_idx.device)

    sentinel = nodes_in_order.numel()
    earliest = torch.full(
        (num_nodes,), sentinel, dtype=torch.long, device=spawn_node_idx.device
    )
    earliest.scatter_reduce_(
        0, nodes_in_order, ranks, reduce="amin", include_self=True
    )

    has_ins = earliest < sentinel
    nearest_node_idx = torch.nonzero(has_ins, as_tuple=False).squeeze(1)
    nearest_ins_idx = order[earliest[nearest_node_idx]]
    return nearest_node_idx, nearest_ins_idx


class Interpolator:
    """Flow-matching bridge interpolator operating on ``ChemAtomicData``."""

    def __init__(
        self,
        distributions: Distributions,
        optimal_transport: str = "equivariant",
        move_noise_scale: float = 0.5,
        ins_noise_scale: float = 0.65,
        ins_schedule: KappaSchedule | None = None,
        del_schedule: KappaSchedule | None = None,
        sub_schedule: KappaSchedule | None = None,
        sub_e_schedule: KappaSchedule | None = None,
        c_move: float = 1.0,
        c_sub: float = 0.0,
        c_ins: float = 6.125,
        c_del: float = 6.125,
        pre_align_iters: int = 2,
        atom_type_noise_prob: float = 0.0,
        noise_distributions: Distributions | None = None,
        jitter_scale: float = 0.1,
        insertion_assignment: str = "nearest",
        include_prior_context: bool = False,
    ) -> None:
        """Initialize bridge interpolator schedules, noise scales, and OT."""
        if insertion_assignment not in {"nearest", "substituent"}:
            msg = "insertion_assignment must be 'nearest' or 'substituent'"
            raise ValueError(msg)
        self.insertion_assignment = insertion_assignment
        self.include_prior_context = include_prior_context
        self.optimal_transport = optimal_transport
        self.atom_type_noise_prob = float(atom_type_noise_prob)
        if not 0.0 <= self.atom_type_noise_prob <= 1.0:
            msg = "atom_type_noise_prob must be between zero and one"
            raise ValueError(msg)

        noise_distributions = noise_distributions or distributions
        self._noise_atom_probs = noise_distributions.atom_type_distribution
        self._noise_edge_probs = noise_distributions.edge_type_distribution
        self._noise_has_edges = bool(
            distributions.edge_type_distribution[1:].any()
        )
        self.del_schedule = del_schedule or SmoothstepSchedule(shift=0.8)
        self.ins_schedule = ins_schedule or SmoothstepSchedule(shift=0.8)
        self.sub_schedule = sub_schedule or SmoothstepSchedule(shift=1.5)
        self.sub_e_schedule = sub_e_schedule or self.sub_schedule

        self.pre_align_iters = int(pre_align_iters)
        cstd = getattr(distributions, "coordinate_std", None)
        cstd_f = float(cstd) if cstd is not None else 1.0
        self.move_noise_scale = float(move_noise_scale) / cstd_f
        self.ins_noise_scale = float(ins_noise_scale) / cstd_f
        self.jitter_scale = float(jitter_scale) / cstd_f
        self.c_move = float(c_move) * cstd_f * cstd_f
        self.c_sub = float(c_sub)
        self.c_ins = float(c_ins)
        self.c_del = float(c_del)

        self._cat_atom = torch.distributions.Categorical(
            probs=distributions.atom_type_distribution, validate_args=False
        )
        self._cat_charge = torch.distributions.Categorical(
            probs=distributions.charge_type_distribution, validate_args=False
        )
        self._cat_edge = torch.distributions.Categorical(
            probs=distributions.edge_type_distribution, validate_args=False
        )

    @staticmethod
    def interpolate_continuous(
        x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Linearly interpolate continuous tensors at time ``t``."""
        return x0 * (1.0 - t) + x1 * t

    @staticmethod
    def interpolate_discrete(
        y0_idx: torch.Tensor, y1_idx: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Bernoulli interpolate class indices keeping ``y0_idx``."""
        keep_source = torch.rand(y0_idx.shape[0], device=t.device) > t
        return torch.where(keep_source, y0_idx, y1_idx)

    @staticmethod
    def _corrupt_categorical(
        values: torch.Tensor,
        eligible: torch.Tensor,
        probability: float,
        base_probs: torch.Tensor,
    ) -> torch.Tensor:
        if (
            probability <= 0.0
            or values.numel() == 0
            or base_probs.numel() <= 1
        ):
            return values
        changed = eligible & (
            torch.rand(values.shape, device=values.device) < probability
        )
        current = values[changed].long()
        if current.numel() == 0:
            return values
        probs = base_probs.to(device=values.device, dtype=torch.float32)
        probs = probs.expand(current.shape[0], -1).clone()
        probs.scatter_(1, current.unsqueeze(-1), 0.0)
        no_alternative = probs.sum(dim=-1) <= 0.0
        probs[no_alternative] = 1.0
        probs.scatter_(1, current.unsqueeze(-1), 0.0)
        corrupted = values.clone()
        corrupted[changed] = (
            torch.multinomial(probs, 1).squeeze(-1).to(values.dtype)
        )
        return corrupted

    def _balanced_edge_noise_probability(
        self, num_atoms: int, num_pairs: int
    ) -> float:
        if num_pairs == 0 or not self._noise_has_edges:
            return 0.0
        return min(self.atom_type_noise_prob * num_atoms / num_pairs, 1.0)

    @staticmethod
    def _extract_triu_feats(
        edge_index: torch.Tensor | None,
        e: torch.Tensor | None,
        n: int,
        triu_rows: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index is None or e is None or e.numel() == 0:
            return triu_rows.new_zeros(triu_rows.shape)
        out = e.new_zeros((triu_rows.shape[0],))
        row, col = edge_index[0], edge_index[1]
        upper = row < col
        i, j = row[upper], col[upper]
        pos = (i * (2 * n - i - 1)) // 2 + (j - i - 1)
        out[pos] = e[upper]
        return out

    def interpolate_single(
        self,
        sample_data: ChemAtomicData,
        target_data: ChemAtomicData,
        t_scalar: float,
        scaffold_pairs: list[tuple[int, int]] | None = None,
        existing_noise: str = "move",
    ) -> tuple[ChemAtomicData, ChemAtomicData, InsertionTargets]:
        """Interpolate a single training pair into ``(mol_t, mol_1, ins)``."""
        if existing_noise not in {"move", "jitter"}:
            msg = "existing_noise must be 'move' or 'jitter'"
            raise ValueError(msg)
        device = sample_data.positions.device
        t_i = torch.tensor(float(t_scalar), device=device)

        if scaffold_pairs:
            sample, target = scaffold_based_assignment_single(
                sample_data,
                target_data,
                scaffold_pairs=scaffold_pairs,
                c_move=self.c_move,
                c_sub=self.c_sub,
                c_ins=self.c_ins,
                c_del=self.c_del,
                optimal_transport=self.optimal_transport,
                squared=True,
            )
        else:
            sample, target = partial_optimal_transport_single(
                sample_data,
                target_data,
                c_move=self.c_move,
                c_sub=self.c_sub,
                c_ins=self.c_ins,
                c_del=self.c_del,
                optimal_transport=self.optimal_transport,
                squared=True,
                pre_align_iters=self.pre_align_iters,
            )

        assert sample.is_auxiliary is not None
        assert target.is_auxiliary is not None
        assert sample.charge_types is not None
        assert target.charge_types is not None

        prior_context = (
            sample.filter_nodes(~sample.is_auxiliary.squeeze(-1))
            if self.include_prior_context
            else None
        )

        n = sample.num_nodes
        xs, as_, cs = sample.positions, sample.atom_types, sample.charge_types
        xt, at, ct = target.positions, target.atom_types, target.charge_types
        is_aux_s = sample.is_auxiliary
        is_aux_t = target.is_auxiliary
        s_edge_index = (
            sample.neighbor_list.t()
            if sample.neighbor_list is not None
            else None
        )
        t_edge_index = (
            target.neighbor_list.t()
            if target.neighbor_list is not None
            else None
        )

        is_sub = ((~is_aux_s) & (~is_aux_t)).squeeze(-1)
        is_del = ((~is_aux_s) & is_aux_t).squeeze(-1)
        is_ins = (is_aux_s & (~is_aux_t)).squeeze(-1)

        t_kappa, inst_rate_sub = self.sub_schedule.kappa_and_rate(t_i)
        if self.sub_e_schedule is self.sub_schedule:
            t_kappa_e, inst_rate_sub_e = t_kappa, inst_rate_sub
        else:
            t_kappa_e, inst_rate_sub_e = self.sub_e_schedule.kappa_and_rate(
                t_i
            )

        tau_del = torch.rand(n, 1, device=device)
        t_del, inst_rate_del = self.del_schedule.kappa_and_rate(t_i)

        tau_ins = torch.rand(n, 1, device=device)
        t_ins, inst_rate_ins = self.ins_schedule.kappa_and_rate(t_i)

        mask_keep_sub = is_sub
        mask_keep_del = is_del & (t_del < tau_del).squeeze(-1)
        mask_keep_ins = is_ins & (t_ins > tau_ins).squeeze(-1)
        mask_future_ins = is_ins & (t_ins <= tau_ins).squeeze(-1)
        mask_exists = mask_keep_sub | mask_keep_del | mask_keep_ins

        if not bool(mask_exists.any()):
            mask_exists = mask_exists.clone()
            mask_exists[0] = True
            if bool(mask_future_ins[0]):
                mask_future_ins = mask_future_ins.clone()
                mask_future_ins[0] = False
                mask_keep_ins = mask_keep_ins.clone()
                mask_keep_ins[0] = True
            else:
                mask_keep_del = mask_keep_del.clone()
                mask_keep_del[0] = True

        if bool(mask_keep_del.any()):
            xt[mask_keep_del] = xs[mask_keep_del]
            at[mask_keep_del] = as_[mask_keep_del]
            ct[mask_keep_del] = cs[mask_keep_del]

        if bool(mask_keep_ins.any()):
            n_ins = int(mask_keep_ins.sum().item())
            xs[mask_keep_ins] = (
                xt[mask_keep_ins]
                + torch.randn(n_ins, xs.shape[-1], device=device)
                * self.ins_noise_scale
            )
            as_[mask_keep_ins] = self._cat_atom.sample((n_ins,)).to(device)
            cs[mask_keep_ins] = self._cat_charge.sample((n_ins,)).to(device)

        full_edge_index, triu_rows, triu_cols, full_to_triu = (
            complete_graph_layout(n, device)
        )
        e0_triu = self._extract_triu_feats(
            s_edge_index, sample.edge_types, n, triu_rows
        )
        e1_triu = self._extract_triu_feats(
            t_edge_index, target.edge_types, n, triu_rows
        )

        edge_has_del = mask_keep_del[triu_rows] | mask_keep_del[triu_cols]
        edge_has_ins = mask_keep_ins[triu_rows] | mask_keep_ins[triu_cols]
        edge_mask_del = edge_has_del & ~edge_has_ins
        edge_mask_ins = edge_has_ins & ~edge_has_del

        if bool(edge_mask_del.any()):
            e1_triu[edge_mask_del] = e0_triu[edge_mask_del]
        if bool(edge_mask_ins.any()):
            n_edges_ins = int(edge_mask_ins.sum().item())
            rand_edges = self._cat_edge.sample((n_edges_ins,)).to(device)
            e0_triu[edge_mask_ins] = rand_edges.to(dtype=e0_triu.dtype)

        x_t = self.interpolate_continuous(xs, xt, t_i)
        if existing_noise == "jitter":
            noise_scale, noise_mask = self.jitter_scale, is_sub
        else:
            noise_scale, noise_mask = (
                self.move_noise_scale,
                is_sub | mask_keep_ins,
            )

        position_noise = torch.randn_like(x_t) * noise_scale
        position_noise[~noise_mask] = 0.0
        x_t = x_t + position_noise
        a_t = self.interpolate_discrete(as_, at, t_kappa)
        c_t = cs
        e_t = self.interpolate_discrete(e0_triu, e1_triu, t_kappa_e)

        if self.atom_type_noise_prob > 0.0:
            eligible_atoms = mask_keep_sub | mask_keep_ins
            if scaffold_pairs is not None:
                editable_atoms = eligible_atoms.clone()
                editable_atoms[: len(scaffold_pairs)] = False
            else:
                editable_atoms = eligible_atoms
            a_t = self._corrupt_categorical(
                a_t,
                editable_atoms,
                self.atom_type_noise_prob,
                self._noise_atom_probs,
            )
            eligible_pairs = (
                eligible_atoms[triu_rows] & eligible_atoms[triu_cols]
            )
            eligible_pairs &= (
                editable_atoms[triu_rows] | editable_atoms[triu_cols]
            )
            edge_noise_prob = self._balanced_edge_noise_probability(
                int(editable_atoms.sum().item()),
                int(eligible_pairs.sum().item()),
            )
            e_t = self._corrupt_categorical(
                e_t,
                eligible_pairs,
                edge_noise_prob,
                self._noise_edge_probs,
            )

        interp_e = e_t[full_to_triu]
        target_e = e1_triu[full_to_triu]
        target_full = ChemAtomicData(
            positions=xt,
            atom_types=at,
            charge_types=ct,
            neighbor_list=full_edge_index.t().contiguous(),
            edge_types=target_e,
        )

        node_map_exists, neighbor_list, edge_exists = existing_graph_layout(
            mask_exists, full_edge_index
        )
        interp_state = ChemAtomicData(
            positions=x_t[mask_exists],
            atom_types=a_t[mask_exists],
            charge_types=c_t[mask_exists],
            neighbor_list=neighbor_list,
            edge_types=interp_e[edge_exists],
            is_auxiliary=(is_aux_s | is_aux_t)[mask_exists],
        )
        target_state = ChemAtomicData(
            positions=xt[mask_exists],
            atom_types=at[mask_exists],
            charge_types=ct[mask_exists],
            neighbor_list=neighbor_list.clone(),
            edge_types=target_e[edge_exists],
        )

        ins_targets = self._build_insertion_targets(
            interp_state,
            target_full,
            mask_future_ins.nonzero(as_tuple=True)[0],
            node_map_exists,
            n_scaffold=len(scaffold_pairs) if scaffold_pairs else 0,
        )

        ins_counts = torch.bincount(
            ins_targets.spawn_node_idx, minlength=interp_state.num_nodes
        ).to(dtype=interp_state.positions.dtype)

        node_del_rate_target = torch.zeros((n,), device=device)
        node_del_rate_target[mask_keep_del] = inst_rate_del

        interp_state.add_node_property(
            "lambda_ins", ins_counts * inst_rate_ins
        )
        interp_state.add_node_property("n_ins", ins_counts)
        interp_state.add_node_property(
            "lambda_del", node_del_rate_target[mask_exists]
        )
        interp_state.add_node_property(
            "lambda_a_sub",
            (interp_state.atom_types != target_state.atom_types).int()
            * inst_rate_sub,
        )
        assert interp_state.edge_types is not None
        assert target_state.edge_types is not None
        interp_state.add_edge_property(
            "lambda_e_sub",
            (interp_state.edge_types != target_state.edge_types).int()
            * inst_rate_sub_e,
        )
        interp_state.add_system_property(
            "n_ins_missing", mask_future_ins.sum().float().reshape(1)
        )
        interp_state.add_system_property(
            "n_del_missing", mask_keep_del.sum().float().reshape(1)
        )

        x_mean = interp_state.positions.mean(dim=0)
        interp_state.frame_shift = x_mean
        interp_state.positions = interp_state.positions - x_mean
        if prior_context is not None:
            prior_context.positions = prior_context.positions - x_mean
            interp_state.contexts["prior"] = prior_context
        if ins_targets.num_nodes > 0:
            ins_targets.positions = ins_targets.positions - x_mean
        target_state.positions = (
            target_state.positions - target_state.positions.mean(dim=0)
        )
        return interp_state, target_state, ins_targets

    def _build_insertion_targets(
        self,
        interp_state: ChemAtomicData,
        target_full: ChemAtomicData,
        future_indices: torch.Tensor,
        orig_to_interp: torch.Tensor,
        *,
        n_scaffold: int = 0,
    ) -> InsertionTargets:
        num_interp = interp_state.num_nodes
        num_inserted = future_indices.numel()
        assert target_full.charge_types is not None
        assert target_full.neighbor_list is not None
        assert target_full.edge_types is not None

        pos = target_full.positions[future_indices]
        atoms = target_full.atom_types[future_indices]
        charges = target_full.charge_types[future_indices]
        if num_inserted == 0 or num_interp == 0:
            return InsertionTargets.empty(
                pos, atoms, charges, target_full.device
            )

        dist_to_interp = torch.cdist(pos, interp_state.positions)
        if self.insertion_assignment == "substituent" and n_scaffold:
            candidates = scaffold_insertion_candidates(
                target_full, n_scaffold, future_indices, orig_to_interp
            )
            dist_to_interp = dist_to_interp.masked_fill(
                ~candidates, float("inf")
            )
        spawn_node_idx = dist_to_interp.argmin(dim=1)
        spawn_dist = dist_to_interp.gather(
            1, spawn_node_idx.unsqueeze(1)
        ).squeeze(1)
        nearest_node_idx, nearest_ins_idx = _nearest_insertion_per_node(
            spawn_node_idx, spawn_dist, num_interp
        )

        orig_to_ins = torch.full_like(orig_to_interp, -1)
        orig_to_ins[future_indices] = torch.arange(
            num_inserted, device=target_full.device
        )

        src, dst = target_full.neighbor_list.t()
        src_is_inserted = orig_to_ins[src] >= 0
        dst_is_existing = orig_to_interp[dst] >= 0
        dst_is_inserted = orig_to_ins[dst] >= 0

        to_exist = src_is_inserted & dst_is_existing
        inserted_idx = orig_to_ins[src[to_exist]]
        bonds_to_existing = BondsToExisting(
            spawn_idx=spawn_node_idx[inserted_idx],
            existing_idx=orig_to_interp[dst[to_exist]],
            inserted_idx=inserted_idx,
            bond_type=target_full.edge_types[to_exist],
        )

        between = src_is_inserted & dst_is_inserted
        src_idx = orig_to_ins[src[between]]
        dst_idx = orig_to_ins[dst[between]]
        upper = src_idx < dst_idx
        src_idx, dst_idx = src_idx[upper], dst_idx[upper]
        bonds_between_inserted = BondsBetweenInserted(
            spawn_src_idx=spawn_node_idx[src_idx],
            spawn_dst_idx=spawn_node_idx[dst_idx],
            src_idx=src_idx,
            dst_idx=dst_idx,
            bond_type=target_full.edge_types[between][upper],
        )

        return InsertionTargets(
            positions=pos,
            atom_types=atoms,
            charge_types=charges,
            spawn_node_idx=spawn_node_idx,
            bonds_to_existing=bonds_to_existing,
            bonds_between_inserted=bonds_between_inserted,
            nearest_node_idx=nearest_node_idx,
            nearest_ins_idx=nearest_ins_idx,
        )
