"""Molecular jump-flow training objective and loss accumulator for Morph."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from MolecularDiffusion.modules.models.morph.heads import (
    get_typed_gmm_components,
)
from MolecularDiffusion.modules.models.morph.vocab import (
    ChemBatch,
    InsertedAtoms,
    InsertionTargets,
    Representation,
    unsorted_segment_mean,
    unsorted_segment_mean_and_count,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


def zero_dependency(value: torch.Tensor) -> torch.Tensor:
    """Return scalar zero while retaining ``value`` in the autograd graph."""
    if value.numel() == 0:
        return value.sum() * 0.0
    return value.reshape(-1)[0] * 0.0


def _zero_module_dependency(module: nn.Module) -> torch.Tensor:
    params = list(module.parameters())
    if not params:
        return torch.tensor(0.0)
    total = zero_dependency(params[0])
    for param in params[1:]:
        total = total + zero_dependency(param)
    return total


def reduce_loss(loss: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Reduce ``loss`` according to ``mean``, ``sum``, or ``none``."""
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    msg = f"Invalid reduction: {reduction}"
    raise ValueError(msg)


def _ce_per_node(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor | None,
) -> torch.Tensor:
    if target.dim() == 1:
        return F.cross_entropy(
            logits, target.long(), weight=class_weights, reduction="none"
        )
    if target.dim() == 2:
        probs = target.to(dtype=logits.dtype)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return F.cross_entropy(
            logits, probs, weight=class_weights, reduction="none"
        )
    msg = f"Targets must have rank 1 or 2, got rank {target.dim()}"
    raise ValueError(msg)


def typed_gmm_loss(
    gmm_output: Mapping[str, torch.Tensor],
    target_x: torch.Tensor,
    target_a: torch.Tensor,
    target_c: torch.Tensor,
    class_weights_a: torch.Tensor | None,
    class_weights_c: torch.Tensor | None,
    reduction: str = "mean",
    include_c: bool = True,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Compute mixture NLL loss over inserted positions, atoms, and charges."""
    mix_dist, x_dist, a_dist, c_dist = get_typed_gmm_components(gmm_output)
    n_items = mix_dist.logits.shape[0]
    dim = target_x.shape[-1]
    k_comp = mix_dist.logits.shape[2]

    log_prob_x = x_dist.log_prob(target_x.view(n_items, 1, 1, -1)) / dim

    def _comp_log_prob(
        tgt: torch.Tensor, logits: torch.Tensor, weights: torch.Tensor | None
    ) -> torch.Tensor:
        num_cls = logits.shape[-1]
        flat_logits = logits.reshape(-1, num_cls)
        tgt_flat = (
            tgt.long()
            .view(n_items, 1, 1)
            .expand(n_items, 1, k_comp)
            .reshape(-1)
        )
        ce = F.cross_entropy(
            flat_logits, tgt_flat, weight=weights, reduction="none"
        )
        return -ce.view(n_items, 1, k_comp)

    log_joint = (
        mix_dist.logits
        + log_prob_x
        + _comp_log_prob(target_a, a_dist.logits, class_weights_a)
    )
    if include_c:
        log_joint = log_joint + _comp_log_prob(
            target_c, c_dist.logits, class_weights_c
        )

    log_lik = torch.logsumexp(log_joint, dim=-1)
    nll = reduce_loss(-log_lik, reduction)
    ones = torch.ones((n_items, 1, 1), device=target_x.device)
    return nll, (ones, ones)


def unimodal_insertion_loss(
    uni_output: Mapping[str, torch.Tensor],
    target_x: torch.Tensor,
    target_a: torch.Tensor,
    target_c: torch.Tensor,
    class_weights_a: torch.Tensor | None,
    class_weights_c: torch.Tensor | None,
    reduction: str = "mean",
    include_c: bool = True,
    return_components: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute unimodal nearest-insertion MSE + weighted CE loss."""
    mu = uni_output["mu"]
    a_logits = uni_output["a_logits"]
    c_logits = uni_output["c_logits"]
    dim = target_x.shape[-1]

    loss_x = F.mse_loss(mu, target_x, reduction="none").sum(dim=-1) / dim
    loss_a = _ce_per_node(a_logits, target_a, class_weights_a)

    loss = loss_x + loss_a
    components: dict[str, torch.Tensor] = {"pos": loss_x, "type": loss_a}
    if include_c:
        loss_c = _ce_per_node(c_logits, target_c, class_weights_c)
        loss = loss + loss_c
        components["charge"] = loss_c

    reduced = reduce_loss(loss, reduction)
    if return_components:
        return reduced, components
    return reduced


def do_action_loss(
    do_action_pred: torch.Tensor,
    num_actions: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: int,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute BCE loss for substitution and deletion decisions."""
    do_action = num_actions > 0.0
    bce = F.binary_cross_entropy_with_logits(
        do_action_pred.view(-1),
        do_action.float().view(-1),
        reduction="none",
    )
    per_graph = unsorted_segment_mean(bce.view(-1, 1), batch, num_graphs)
    return reduce_loss(per_graph, reduction)


def rate_loss(
    rate_pred: torch.Tensor,
    num_actions: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: int,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute full Poisson NLL loss for insertion count predictions."""
    nll = F.poisson_nll_loss(
        rate_pred.view(-1),
        num_actions.view(-1),
        log_input=False,
        reduction="none",
        full=True,
    )
    per_graph = unsorted_segment_mean(nll.view(-1, 1), batch, num_graphs)
    return reduce_loss(per_graph, reduction)


def class_loss(
    class_pred: torch.Tensor,
    class_target: torch.Tensor,
    class_weights: torch.Tensor | None,
    do_action_mask: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: int,
    reduction: str = "mean",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked cross-entropy loss pooled per graph."""
    idx = do_action_mask.nonzero(as_tuple=True)[0]
    masked_loss = F.cross_entropy(
        class_pred[idx],
        class_target[idx].long(),
        weight=class_weights,
        reduction="none",
    )
    cls_loss, supervised_count = unsorted_segment_mean_and_count(
        masked_loss.view(-1, 1), batch[idx], num_graphs
    )
    cls_loss = cls_loss + zero_dependency(class_pred)
    return reduce_loss(cls_loss, reduction), supervised_count > 0


@dataclass(frozen=True)
class LossTerm:
    """Per-graph loss values and optional boolean inclusion mask."""

    values: torch.Tensor
    graph_mask: torch.Tensor | None = None


class InverseSquaredTimeLossWeighting:
    """Clipped inverse-square time weighting ``1 / (1 - t + 1e-6)^2``."""

    def __init__(self, clamp_max: float = 100.0) -> None:
        """Initialize maximum clamp threshold."""
        self.clamp_max = float(clamp_max)

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        """Evaluate clipped inverse-square weights for graph times ``t``."""
        w = 1.0 / ((1.0 - t + 1e-6) ** 2)
        return torch.clamp(w, max=self.clamp_max)


class LearnableWeightedLoss(nn.Module):
    """Kendall-Gal log-variance learnable component weighting."""

    def __init__(
        self, initial_weights: Mapping[str, float], component_keys: list[str]
    ) -> None:
        """Initialize log-variance parameters ``s``."""
        super().__init__()
        self.component_keys = list(component_keys)
        s_vals = [-math.log(float(initial_weights[k])) for k in component_keys]
        self.s = nn.Parameter(torch.tensor(s_vals, dtype=torch.float32))

    def forward(self, losses_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Combine available losses with learned uncertainty weights."""
        weights = torch.exp(-self.s)
        total = torch.zeros((), device=self.s.device)
        for i, key in enumerate(self.component_keys):
            if key in losses_dict:
                total = total + weights[i] * losses_dict[key] + 0.5 * self.s[i]
        return total


class UnifiedWeightedLoss(nn.Module):
    """Fixed or learnable component loss combiner."""

    manual_weights: torch.Tensor

    def __init__(
        self,
        manual_weights: Mapping[str, float],
        component_keys: list[str],
        use_learnable: bool = False,
    ) -> None:
        """Initialize fixed buffer or ``LearnableWeightedLoss``."""
        super().__init__()
        self.use_learnable = bool(use_learnable)
        self.component_keys = list(component_keys)
        if self.use_learnable:
            eps = 1e-6
            init_w = {
                k: max(float(manual_weights[k]), eps) for k in component_keys
            }
            self.learnable_wrapper: LearnableWeightedLoss | None = (
                LearnableWeightedLoss(init_w, self.component_keys)
            )
        else:
            self.register_buffer(
                "manual_weights",
                torch.tensor(
                    [float(manual_weights[k]) for k in self.component_keys],
                    dtype=torch.float32,
                ),
            )
            self.learnable_wrapper = None

    def forward(self, losses_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Return weighted sum of loss components."""
        if self.use_learnable and self.learnable_wrapper is not None:
            return self.learnable_wrapper(losses_dict)
        first = next(iter(losses_dict.values()))
        total = first.new_zeros(())
        weights = self.manual_weights.to(
            device=first.device, dtype=first.dtype
        )
        for i, key in enumerate(self.component_keys):
            if key in losses_dict:
                total = total + weights[i] * losses_dict[key]
        return total

    def get_weight_tensors(self) -> dict[str, torch.Tensor]:
        """Return detached component weights keyed by name."""
        with torch.no_grad():
            vec = (
                torch.exp(-self.learnable_wrapper.s)
                if self.use_learnable and self.learnable_wrapper is not None
                else self.manual_weights
            )
        return dict(zip(self.component_keys, vec, strict=True))


class LossAccumulator:
    """Collect raw losses, apply time/component weights, and build metrics."""

    def __init__(
        self,
        weight_module: UnifiedWeightedLoss,
        groups: dict[str, list[str]],
        time_weight_modules: dict[str, Callable[[torch.Tensor], torch.Tensor]]
        | None = None,
    ) -> None:
        """Initialize loss accumulator."""
        self._weight_module = weight_module
        self._groups = groups
        self._time_weight_modules = time_weight_modules or {}
        self._key_to_group = {
            k: grp for grp, keys in groups.items() for k in keys
        }
        self._raw_losses: dict[str, torch.Tensor] = {}
        self._tw_losses: dict[str, torch.Tensor] = {}
        self._stats: dict[str, torch.Tensor | float] = {}
        self._current_time_weights: dict[str, torch.Tensor | float] = {}

    def begin_batch(self) -> None:
        """Clear per-batch statistics."""
        self._stats.clear()

    def set_batch_losses(
        self,
        batch_losses: Mapping[str, LossTerm],
        t: torch.Tensor | None = None,
    ) -> None:
        """Apply per-graph time weights and masks, reducing each component."""
        self._raw_losses.clear()
        self._tw_losses.clear()
        self._current_time_weights.clear()

        group_tw: dict[str, torch.Tensor] = {}
        if t is not None:
            for grp, tw_fn in self._time_weight_modules.items():
                tw = tw_fn(t)
                group_tw[grp] = tw
                self._current_time_weights[grp] = tw.mean().detach()

        for key, term in batch_losses.items():
            loss_b = term.values
            if t is not None:
                grp = self._key_to_group.get(key)
                if grp is not None and grp in group_tw:
                    tw = group_tw[grp]
                    shape = [-1] + [1] * (loss_b.ndim - 1)
                    loss_tw_b = loss_b * tw.view(*shape)
                else:
                    loss_tw_b = loss_b
            else:
                loss_tw_b = loss_b

            mask = term.graph_mask
            if mask is not None:
                mask_f = mask.reshape(-1, *([1] * (loss_b.ndim - 1))).to(
                    loss_b.dtype
                )
                per_row = loss_b.numel() // max(loss_b.shape[0], 1)
                denom = (mask.sum() * per_row).clamp(min=1)
                self._raw_losses[key] = (loss_b * mask_f).sum() / denom
                self._tw_losses[key] = (loss_tw_b * mask_f).sum() / denom
            else:
                self._raw_losses[key] = loss_b.mean()
                self._tw_losses[key] = loss_tw_b.mean()

    def add_stat(self, key: str, value: torch.Tensor | float) -> None:
        """Record a diagnostic scalar."""
        self._stats[key] = value

    def add_stats(self, stats: Mapping[str, torch.Tensor | float]) -> None:
        """Record multiple diagnostic scalars."""
        self._stats.update(stats)

    def total_loss(self) -> torch.Tensor:
        """Return total weighted training loss."""
        return self._weight_module(self._tw_losses)

    def log_dict(self) -> dict[str, torch.Tensor | float]:
        """Return flat dictionary of pure and weighted loss terms."""
        entries: dict[str, torch.Tensor | float] = {}
        current_weights = self._weight_module.get_weight_tensors()
        total_pure: torch.Tensor | float = 0.0
        total_weighted: torch.Tensor | float = 0.0

        for key, raw_val in self._raw_losses.items():
            pure_val = raw_val.detach()
            w_k = current_weights.get(key, torch.tensor(1.0)).to(
                device=raw_val.device, dtype=raw_val.dtype
            )
            weighted_val = (w_k * self._tw_losses[key]).detach()
            entries[f"loss/{key}"] = pure_val
            entries[f"loss_weighted/{key}"] = weighted_val
            total_pure = total_pure + pure_val
            total_weighted = total_weighted + weighted_val

        for grp, keys in self._groups.items():
            pure_terms = [
                self._raw_losses[k].detach()
                for k in keys
                if k in self._raw_losses
            ]
            weighted_terms = [
                (
                    current_weights.get(k, torch.tensor(1.0)).to(
                        device=self._tw_losses[k].device
                    )
                    * self._tw_losses[k]
                ).detach()
                for k in keys
                if k in self._tw_losses
            ]
            if pure_terms:
                entries[f"loss/{grp}"] = sum(pure_terms)
            if weighted_terms:
                entries[f"loss_weighted/{grp}"] = sum(weighted_terms)

        entries["loss/total"] = total_pure
        entries["loss_weighted/total"] = total_weighted
        for key, val in self._stats.items():
            entries[f"stats/{key}"] = val
        for grp, tw_val in self._current_time_weights.items():
            entries[f"time_weight/{grp}"] = tw_val
        return entries


LOSS_GROUPS: dict[str, list[str]] = {
    "sub": ["do_sub_a", "sub_a_class", "do_sub_e", "sub_e_class"],
    "del": ["do_del"],
    "ins": ["ins_rate", "ins_state", "ins_e", "ins_e_ii"],
    "x": ["x"],
    "c": ["c"],
}

DEFAULT_LOSS_WEIGHTS: dict[str, float] = {
    "do_sub_a": 0.2,
    "sub_a_class": 0.03,
    "do_sub_e": 0.25,
    "sub_e_class": 0.5,
    "do_del": 0.4,
    "ins_rate": 0.15,
    "ins_state": 0.01,
    "ins_e": 0.4,
    "x": 2.0,
    "c": 0.5,
    "ins_e_ii": 0.03,
}


class MorphFlowLoss:
    """Compute Morph's 11-term jump-flow objective from head predictions."""

    def __init__(
        self,
        *,
        representation: Representation = Representation.MOLECULE,
        insertion_head_mode: str = "unimodal",
        exclude_scaffold_from_sub_loss: bool = False,
        exclude_scaffold_from_x_loss: bool = False,
        freeze_keep_charges: bool = False,
    ) -> None:
        """Initialize representation and scaffold loss-exclusion flags."""
        self.representation = representation
        self.insertion_head_mode = insertion_head_mode
        self.exclude_scaffold_from_sub_loss = exclude_scaffold_from_sub_loss
        self.exclude_scaffold_from_x_loss = exclude_scaffold_from_x_loss
        self.freeze_keep_charges = freeze_keep_charges

    def _node_exclusion(self, mols_t: ChemBatch) -> torch.Tensor | None:
        if not self.exclude_scaffold_from_sub_loss:
            return None
        return getattr(mols_t, "keep_mask", None)

    def _pos_exclusion(self, mols_t: ChemBatch) -> torch.Tensor | None:
        if not self.exclude_scaffold_from_x_loss:
            return None
        return getattr(mols_t, "keep_mask", None)

    def _charge_exclusion(self, mols_t: ChemBatch) -> torch.Tensor | None:
        if not self.freeze_keep_charges:
            return None
        return getattr(mols_t, "keep_mask", None)

    def compute(
        self,
        *,
        model: Any,
        preds: Mapping[str, Any],
        mols_t: ChemBatch,
        mols_1: ChemBatch,
        ins_targets: InsertionTargets,
        t: torch.Tensor,
        atom_type_weights: torch.Tensor,
        edge_token_weights: torch.Tensor,
        charge_token_weights: torch.Tensor,
        loss_accumulator: LossAccumulator,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Evaluate weighted flow loss and return ``(loss, log_dict)``."""
        loss_accumulator.begin_batch()
        device = mols_t.device
        to_delete_mask = mols_t.lambda_del > 0.0
        position_mask = ~to_delete_mask
        non_del_mask = position_mask

        excl = self._node_exclusion(mols_t)
        excl_bool: torch.Tensor | None = None
        if excl is not None:
            excl_bool = excl.bool()
            non_del_mask = non_del_mask & ~excl_bool

        pos_excl = self._pos_exclusion(mols_t)
        if pos_excl is not None:
            position_mask = position_mask & ~pos_excl.bool()

        charge_mask = ~to_delete_mask
        chg_excl = self._charge_exclusion(mols_t)
        if chg_excl is not None:
            charge_mask = charge_mask & ~chg_excl.bool()

        atom_w = atom_type_weights.to(device)
        edge_w = edge_token_weights.to(device)
        charge_w = charge_token_weights.to(device)

        # 1. Charge loss
        if self.representation.requires_charges:
            assert mols_1.c is not None
            c_loss, c_bmask = class_loss(
                preds["charge_head"],
                mols_1.c,
                charge_w,
                charge_mask,
                mols_t.batch,
                mols_t.num_graphs,
                reduction="none",
            )
        else:
            c_loss = torch.zeros(
                mols_t.num_graphs, 1, device=device
            ) + zero_dependency(preds["charge_head"])
            c_bmask = torch.zeros(
                mols_t.num_graphs, dtype=torch.bool, device=device
            )

        # 2. Substitution losses
        do_sub_a_loss = do_action_loss(
            preds["do_sub_a_head"],
            mols_t.lambda_a_sub,
            mols_t.batch,
            mols_t.num_graphs,
            reduction="none",
        )
        to_sub_mask = non_del_mask & (mols_t.lambda_a_sub > 0.0)
        sub_a_cls, sub_a_bmask = class_loss(
            preds["atom_type_head"],
            mols_1.a,
            atom_w,
            to_sub_mask,
            mols_t.batch,
            mols_t.num_graphs,
            reduction="none",
        )

        if self.representation.requires_topology:
            assert mols_1.e is not None
            edge_index = mols_t.edge_index
            upper = (edge_index[0] < edge_index[1]).nonzero(as_tuple=True)[0]
            edge_index_triu = edge_index[:, upper]
            e_batch_triu = mols_t.batch[edge_index_triu[0]]
            e_pred_triu = preds["edge_type_head"][upper]
            do_sub_e_triu = preds["do_sub_e_head"][upper]
            e_tgt_triu = mols_1.e[upper]
            do_sub_e_tgt = mols_t.lambda_e_sub[upper]

            s_idx, d_idx = edge_index_triu
            non_del_edge = ~to_delete_mask[s_idx] & ~to_delete_mask[d_idx]
            if excl_bool is not None:
                non_del_edge = non_del_edge & ~(
                    excl_bool[s_idx] & excl_bool[d_idx]
                )

            do_sub_e_loss = do_action_loss(
                do_sub_e_triu,
                do_sub_e_tgt,
                e_batch_triu,
                mols_t.num_graphs,
                reduction="none",
            )
            to_sub_edge = non_del_edge & (do_sub_e_tgt > 0.0)
            sub_e_cls, sub_e_bmask = class_loss(
                e_pred_triu,
                e_tgt_triu,
                edge_w,
                to_sub_edge,
                e_batch_triu,
                mols_t.num_graphs,
                reduction="none",
            )
        else:
            do_sub_e_loss = torch.zeros(
                mols_t.num_graphs, 1, device=device
            ) + zero_dependency(preds["do_sub_e_head"])
            sub_e_cls = torch.zeros(
                mols_t.num_graphs, 1, device=device
            ) + zero_dependency(preds["edge_type_head"])
            sub_e_bmask = torch.zeros(
                mols_t.num_graphs, dtype=torch.bool, device=device
            )

        # 3. Deletion + Insertion rate/state/edge losses
        do_del_l = do_action_loss(
            preds["do_del_head"],
            mols_t.lambda_del,
            mols_t.batch,
            mols_t.num_graphs,
            reduction="none",
        )
        ins_rate_l = rate_loss(
            preds["ins_rate_head"],
            mols_t.n_ins,
            mols_t.batch,
            mols_t.num_graphs,
            reduction="none",
        )

        if ins_targets.spawn_node_idx.numel() > 0:
            ins_state_term = self._insertion_content_loss(
                preds["insertion_head"],
                ins_targets,
                mols_t,
                atom_w,
                charge_w,
                loss_accumulator,
            )
            ins_e_terms = self._insertion_edge_losses(
                model,
                preds,
                ins_targets,
                mols_t,
                ~to_delete_mask,
                edge_w,
            )
        else:
            empty = torch.zeros(mols_t.num_graphs, 1, device=device)
            bmask = torch.zeros(
                mols_t.num_graphs, dtype=torch.bool, device=device
            )
            ins_state_term = LossTerm(
                empty + _zero_module_dependency(model.insertion_head), bmask
            )
            ins_e_terms = {
                "ins_e": LossTerm(empty, bmask),
                "ins_e_ii": LossTerm(empty, bmask),
            }

        # 4. Coordinate MSE loss
        x_pred = preds["pos_head"]
        x_mse = F.mse_loss(
            x_pred[position_mask], mols_1.x[position_mask], reduction="none"
        )
        x_loss, sup_cnt = unsorted_segment_mean_and_count(
            x_mse, mols_t.batch[position_mask], mols_t.num_graphs
        )
        x_loss = x_loss + zero_dependency(x_pred)

        losses: dict[str, LossTerm] = {
            "do_sub_a": LossTerm(do_sub_a_loss),
            "sub_a_class": LossTerm(sub_a_cls, sub_a_bmask),
            "do_sub_e": LossTerm(do_sub_e_loss),
            "sub_e_class": LossTerm(sub_e_cls, sub_e_bmask),
            "do_del": LossTerm(do_del_l),
            "ins_rate": LossTerm(ins_rate_l),
            "ins_state": ins_state_term,
            **ins_e_terms,
            "x": LossTerm(x_loss, sup_cnt > 0),
            "c": LossTerm(c_loss, c_bmask),
        }
        loss_accumulator.set_batch_losses(losses, t=t)
        loss_accumulator.add_stats(
            {
                "n_ins": (mols_t.lambda_ins > 0.0).sum().detach().float(),
                "n_del": (mols_t.lambda_del > 0.0).sum().detach().float(),
            }
        )
        total = loss_accumulator.total_loss() + _zero_module_dependency(
            model.ins_edge_head
        )
        return total, loss_accumulator.log_dict()

    def _insertion_content_loss(
        self,
        insertion_pred: Mapping[str, torch.Tensor],
        ins_targets: InsertionTargets,
        mols_t: ChemBatch,
        atom_w: torch.Tensor,
        charge_w: torch.Tensor,
        loss_accumulator: LossAccumulator,
    ) -> LossTerm:
        if self.insertion_head_mode == "unimodal":
            node_idx = ins_targets.nearest_node_idx
            ins_idx = ins_targets.nearest_ins_idx
            uni_pred = {
                "mu": insertion_pred["mu"][node_idx],
                "a_logits": insertion_pred["a_logits"][node_idx],
                "c_logits": insertion_pred["c_logits"][node_idx],
            }
            uni_res = unimodal_insertion_loss(
                uni_pred,
                ins_targets.positions[ins_idx],
                ins_targets.atom_types[ins_idx],
                ins_targets.charge_types[ins_idx],
                atom_w,
                charge_w,
                reduction="none",
                include_c=self.representation.requires_charges,
                return_components=True,
            )
            assert isinstance(uni_res, tuple)
            uni_loss, uni_comp = uni_res
            ins_state = uni_loss.view(-1)
            loss_accumulator.add_stat(
                "ins_pos", uni_comp["pos"].mean().detach()
            )
            loss_accumulator.add_stat(
                "ins_type", uni_comp["type"].mean().detach()
            )
            if "charge" in uni_comp:
                loss_accumulator.add_stat(
                    "ins_charge", uni_comp["charge"].mean().detach()
                )
            if not self.representation.requires_charges:
                ins_state = ins_state + zero_dependency(uni_pred["c_logits"])
            pooled, sup_cnt = unsorted_segment_mean_and_count(
                ins_state.view(-1, 1),
                mols_t.batch[node_idx],
                mols_t.num_graphs,
            )
            return LossTerm(pooled, sup_cnt > 0)

        spawn_idx = ins_targets.spawn_node_idx
        gmm_pred = {
            k: insertion_pred[k][spawn_idx]
            for k in ("mu", "sigma", "pi", "a_probs", "c_probs")
        }
        gmm_loss, _ = typed_gmm_loss(
            gmm_pred,
            ins_targets.positions,
            ins_targets.atom_types,
            ins_targets.charge_types,
            atom_w,
            charge_w,
            reduction="none",
            include_c=self.representation.requires_charges,
        )
        ins_state = gmm_loss.view(-1)
        if not self.representation.requires_charges:
            ins_state = ins_state + zero_dependency(gmm_pred["c_probs"])
        pooled, sup_cnt = unsorted_segment_mean_and_count(
            ins_state.view(-1, 1),
            mols_t.batch[spawn_idx],
            mols_t.num_graphs,
        )
        return LossTerm(pooled, sup_cnt > 0)

    def _insertion_edge_losses(
        self,
        model: Any,
        preds: Mapping[str, Any],
        ins_targets: InsertionTargets,
        mols_t: ChemBatch,
        existing_endpoint_mask: torch.Tensor,
        edge_w: torch.Tensor,
    ) -> dict[str, LossTerm]:
        device = mols_t.device
        dtype = preds["ins_rate_head"].dtype
        ins_loss_e = torch.zeros(
            mols_t.num_graphs, 1, device=device, dtype=dtype
        )
        ins_loss_ii = torch.zeros_like(ins_loss_e)
        ins_e_mask = torch.zeros(
            mols_t.num_graphs, dtype=torch.bool, device=device
        )
        ins_ii_mask = torch.zeros_like(ins_e_mask)

        spawn_idx = ins_targets.bonds_to_existing.spawn_idx
        existing_idx = ins_targets.bonds_to_existing.existing_idx
        ins_feats = InsertedAtoms(
            ins_targets.positions,
            ins_targets.atom_types,
            ins_targets.charge_types,
        )

        if (
            self.representation.requires_topology
            and spawn_idx.numel() > 0
            and existing_idx.numel() > 0
        ):
            edge_mask = existing_endpoint_mask[existing_idx]
            logits = model.predict_inserted_to_existing_edges(
                mols_t=mols_t,
                out_dict=preds,
                spawn_node_idx=spawn_idx,
                existing_node_idx=existing_idx,
                ins=ins_feats[ins_targets.bonds_to_existing.inserted_idx],
            )
            if logits is not None and logits.numel() > 0:
                ins_loss_e, ins_e_mask = class_loss(
                    logits,
                    ins_targets.bonds_to_existing.bond_type,
                    edge_w,
                    edge_mask,
                    mols_t.batch[spawn_idx],
                    mols_t.num_graphs,
                    reduction="none",
                )

        spawn_src_ii = ins_targets.bonds_between_inserted.spawn_src_idx
        spawn_dst_ii = ins_targets.bonds_between_inserted.spawn_dst_idx
        if (
            self.representation.requires_topology
            and spawn_src_ii.numel() > 0
        ):
            ii_src = ins_targets.bonds_between_inserted.src_idx
            ii_dst = ins_targets.bonds_between_inserted.dst_idx
            ii_logits = model.predict_inserted_to_inserted_edges(
                mols_t=mols_t,
                out_dict=preds,
                spawn_src_idx=spawn_src_ii,
                spawn_dst_idx=spawn_dst_ii,
                src=ins_feats[ii_src],
                dst=ins_feats[ii_dst],
            )
            if ii_logits is not None and ii_logits.numel() > 0:
                ins_loss_ii, ins_ii_mask = class_loss(
                    ii_logits,
                    ins_targets.bonds_between_inserted.bond_type,
                    edge_w,
                    torch.ones_like(spawn_src_ii, dtype=torch.bool),
                    mols_t.batch[spawn_src_ii],
                    mols_t.num_graphs,
                    reduction="none",
                )

        return {
            "ins_e": LossTerm(ins_loss_e, ins_e_mask),
            "ins_e_ii": LossTerm(ins_loss_ii, ins_ii_mask),
        }
