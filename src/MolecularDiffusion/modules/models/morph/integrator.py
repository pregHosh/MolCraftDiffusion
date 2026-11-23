"""Variable-atom CTMC + Euler ODE rate integrator and sampling loop."""

from __future__ import annotations

import itertools
import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from scipy.stats import beta as scipy_beta

from MolecularDiffusion.modules.models.morph.heads import (
    InsertionEdgeHead,
    sample_from_typed_gmm,
)
from MolecularDiffusion.modules.models.morph.schedules import (
    KappaSchedule,
    SmoothstepSchedule,
)
from MolecularDiffusion.modules.models.morph.vocab import (
    BondsBetweenInserted,
    BondsToExisting,
    ChemBatch,
    Distributions,
    InsertedAtoms,
    Representation,
    Vocab,
    batch_from_flat,
    batch_translate,
    batch_unpack,
    batched_triu_edge_layout,
    count_new_atom_edges,
    filter_nodes,
    insertion_pair_indices,
    iter_geometry,
    join_with_atoms,
    join_with_predicted_edges,
    neutral_charge_index,
    sample_edge_types,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


@dataclass(frozen=True)
class ScheduleStepMasses:
    """Integrated categorical jump masses for one graph-level time interval."""

    substitution: torch.Tensor
    edge_substitution: torch.Tensor
    insertion: torch.Tensor
    deletion: torch.Tensor

    def as_dict(self) -> dict[str, torch.Tensor]:
        """Return named schedule step masses."""
        return {
            "substitution": self.substitution,
            "edge_substitution": self.edge_substitution,
            "insertion": self.insertion,
            "deletion": self.deletion,
        }


@dataclass(frozen=True)
class NodeEditProbabilities:
    """Mutually exclusive numerical-step edit probabilities."""

    any_edit: torch.Tensor
    deletion_given_edit: torch.Tensor


def node_edit_probabilities(
    substitution: torch.Tensor,
    deletion: torch.Tensor,
    eps: float = 1e-8,
) -> NodeEditProbabilities:
    """Combine mutually exclusive substitution and deletion probabilities."""
    raw_any = substitution + deletion
    return NodeEditProbabilities(
        any_edit=raw_any.clamp(0.0, 1.0),
        deletion_given_edit=(deletion / raw_any.clamp_min(eps)).clamp(
            0.0, 1.0
        ),
    )


@dataclass(frozen=True)
class InsertionStepTrace:
    """Realized insertion edits in the pre-edit node index space."""

    spawn_node_idx: torch.Tensor
    clean_atoms: InsertedAtoms
    bonds_to_existing: BondsToExisting | None
    bonds_between_inserted: BondsBetweenInserted | None


@dataclass(frozen=True)
class IntegrationStepTrace:
    """Edits realized by one integration step."""

    positions: torch.Tensor
    atom_type_targets: torch.Tensor
    charge_targets: torch.Tensor
    node_substitutions: torch.Tensor
    node_deletions: torch.Tensor
    edge_index: torch.Tensor
    edge_type_targets: torch.Tensor
    edge_substitutions: torch.Tensor
    insertions: torch.Tensor
    insertion: InsertionStepTrace | None

    def edit_counts(self) -> dict[str, int]:
        """Return integer counts of realized discrete edits in this step."""
        return {
            "node_sub": int(self.node_substitutions.long().sum().item()),
            "node_del": int(self.node_deletions.long().sum().item()),
            "edge_sub": int(self.edge_substitutions.long().sum().item()),
            "node_ins": int(self.insertions.long().sum().item()),
        }


@dataclass(frozen=True)
class SamplingStepTrace:
    """Observable model outputs, edits, and states for one sampling step."""

    mol_t: ChemBatch
    mol_t_next: ChemBatch
    t: torch.Tensor
    dt: float | torch.Tensor
    preds: dict[str, Any]
    integration: IntegrationStepTrace | None
    is_final: bool


@dataclass(frozen=True)
class IntegrationPredictions:
    """Clean endpoint and edit predictions aligned with the current batch."""

    mol_1_pred: ChemBatch
    do_sub_a_probs: torch.Tensor
    do_sub_e_probs: torch.Tensor
    do_del_probs: torch.Tensor
    num_ins_pred: torch.Tensor
    insertion_preds: Mapping[str, torch.Tensor]
    h_latent: torch.Tensor | None = None


@dataclass(frozen=True)
class _InsertionContext:
    mol_t: ChemBatch
    atom_types: torch.Tensor
    spawn_indices: torch.Tensor
    time_next: torch.Tensor
    predictions: IntegrationPredictions
    edge_head: InsertionEdgeHead | None
    original_to_postdel: torch.Tensor | None


@dataclass(frozen=True)
class _PredictedBondsToExisting:
    bonds: BondsToExisting
    postdel_existing_idx: torch.Tensor


@dataclass(frozen=True)
class _EdgeSubstitution:
    edge_types: torch.Tensor
    edge_index: torch.Tensor
    targets: torch.Tensor
    selected: torch.Tensor


class RateIntegrator:
    """Rate integrator for jump-flow matching on ``ChemBatch`` states."""

    def __init__(
        self,
        vocab: Vocab,
        distributions: Distributions,
        insertion_head_mode: str = "unimodal",
        insertion_dimension: int = 3,
        insertion_num_components: int = 1,
        num_integration_steps: int = 100,
        time_strategy: str = "log",
        time_beta_alpha: float = 2.0,
        time_beta_beta: float = 1.0,
        ins_noise_scale: float = 0.65,
        renoise_insertions: bool = True,
        exact_schedule_integration: bool = True,
        del_schedule: KappaSchedule | None = None,
        ins_schedule: KappaSchedule | None = None,
        sub_schedule: KappaSchedule | None = None,
        sub_e_schedule: KappaSchedule | None = None,
        max_atoms: int | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        """Initialize schedules, time grid, and insertion renoising."""
        self.vocab = vocab
        self.distributions = distributions
        if insertion_head_mode not in {"unimodal", "gmm"}:
            msg = f"Invalid insertion_head_mode: {insertion_head_mode!r}"
            raise ValueError(msg)
        self.insertion_head_mode = insertion_head_mode
        self.insertion_dimension = int(insertion_dimension)
        self.insertion_num_components = int(insertion_num_components)

        cstd = getattr(distributions, "coordinate_std", None)
        self.coordinate_std = float(cstd) if cstd is not None else 1.0
        self.ins_noise_scale_angstrom = float(ins_noise_scale)
        self.ins_noise_scale = (
            self.ins_noise_scale_angstrom / self.coordinate_std
        )
        self.renoise_insertions = bool(renoise_insertions)
        self.exact_schedule_integration = bool(exact_schedule_integration)
        self.time_strategy = str(time_strategy)
        self.time_beta_alpha = float(time_beta_alpha)
        self.time_beta_beta = float(time_beta_beta)
        self.num_integration_steps = int(num_integration_steps)

        self.del_schedule = del_schedule or SmoothstepSchedule(shift=0.8)
        self.ins_schedule = ins_schedule or SmoothstepSchedule(shift=0.8)
        self.sub_schedule = sub_schedule or SmoothstepSchedule(shift=1.5)
        self.sub_e_schedule = sub_e_schedule or self.sub_schedule

        self.max_atoms = (
            int(max_atoms)
            if max_atoms is not None
            else len(self.distributions.n_atoms_distribution) + 10
        )

        dev = torch.device(device)
        self._cat_atom = torch.distributions.Categorical(
            probs=distributions.atom_type_distribution.to(dev),
            validate_args=False,
        )
        self._cat_edge = torch.distributions.Categorical(
            probs=distributions.edge_type_distribution.to(dev),
            validate_args=False,
        )
        self._cat_device = dev

    def set_ins_noise_scale_angstrom(self, scale_angstrom: float) -> None:
        """Update physical insertion noise scale (Å) and normalized scale."""
        self.ins_noise_scale_angstrom = float(scale_angstrom)
        self.ins_noise_scale = (
            self.ins_noise_scale_angstrom / self.coordinate_std
        )

    def _distr_to_device(self, device: torch.device) -> None:
        dev = torch.device(device)
        if self._cat_device == dev:
            return
        self._cat_atom = torch.distributions.Categorical(
            probs=self._cat_atom.probs.to(dev), validate_args=False
        )
        self._cat_edge = torch.distributions.Categorical(
            probs=self._cat_edge.probs.to(dev), validate_args=False
        )
        self._cat_device = dev

    def schedule_step_masses(
        self,
        t: torch.Tensor,
        dt: float | torch.Tensor,
        *,
        is_final: bool = False,
    ) -> ScheduleStepMasses:
        """Compute categorical transition masses for ``[t, t + dt]``."""
        if is_final:
            mass = torch.ones_like(t)
            return ScheduleStepMasses(mass, mass, mass, mass)

        def _step(schedule: KappaSchedule) -> torch.Tensor:
            if self.exact_schedule_integration:
                return -torch.expm1(-schedule.integrated_rate(t, dt))
            return schedule.rate(t) * dt

        return ScheduleStepMasses(
            substitution=_step(self.sub_schedule),
            edge_substitution=_step(self.sub_e_schedule),
            insertion=_step(self.ins_schedule),
            deletion=_step(self.del_schedule),
        )

    def get_time_steps(self, num_steps: int | None = None) -> list[float]:
        """Return list of ``dt`` step sizes for ``num_steps`` intervals."""
        steps = (
            self.num_integration_steps
            if num_steps is None
            else operator.index(num_steps)
        )
        if steps < 1:
            msg = "num_steps must be a positive integer"
            raise ValueError(msg)

        if self.time_strategy == "linear":
            time_points = torch.linspace(0.0, 1.0, steps + 1).tolist()
        elif self.time_strategy == "log":
            time_points = (
                1.0 - torch.logspace(0.0, -3.0, steps + 1)
            ).tolist()
        elif self.time_strategy == "beta":
            u = torch.linspace(0.0, 1.0, steps + 1).numpy()
            ppf = scipy_beta.ppf(u, self.time_beta_alpha, self.time_beta_beta)
            time_points = torch.from_numpy(ppf).clamp(0.0, 1.0).tolist()
        else:
            msg = f"Invalid time strategy: {self.time_strategy!r}"
            raise ValueError(msg)

        return [t1 - t0 for t0, t1 in itertools.pairwise(time_points)]

    def sample_insertions(
        self, insertion_pred: Mapping[str, torch.Tensor]
    ) -> InsertedAtoms:
        """Sample clean inserted atoms from unimodal or GMM head outputs."""
        dim = self.insertion_dimension
        if self.insertion_head_mode == "unimodal":
            mu = insertion_pred["mu"]
            sampled_a = torch.multinomial(
                torch.softmax(insertion_pred["a_logits"].float(), dim=-1), 1
            ).squeeze(1)
            sampled_c = torch.multinomial(
                torch.softmax(insertion_pred["c_logits"].float(), dim=-1), 1
            ).squeeze(1)
            return InsertedAtoms(
                x=mu.view(-1, dim),
                a=sampled_a.view(-1),
                c=sampled_c.view(-1),
            )

        sampled_x, sampled_a, sampled_c = sample_from_typed_gmm(
            insertion_pred,
            1,
            self.insertion_num_components,
            dim,
            len(self.vocab.atom_tokens),
            len(self.vocab.charge_tokens),
        )
        return InsertedAtoms(
            x=sampled_x.view(-1, dim),
            a=sampled_a.view(-1),
            c=sampled_c.view(-1),
        )

    @staticmethod
    def _kappa_mix_sample(
        clean_idx: torch.Tensor,
        prior_cat: torch.distributions.Categorical,
        kappa: torch.Tensor | float,
    ) -> torch.Tensor:
        num_classes = prior_cat.probs.shape[-1]
        prior = prior_cat.probs.unsqueeze(0).expand(clean_idx.shape[0], -1)
        one_hot = F.one_hot(clean_idx, num_classes=num_classes).to(prior.dtype)
        k_clamped = (
            kappa.clamp(0.0, 1.0)
            if torch.is_tensor(kappa)
            else min(max(float(kappa), 0.0), 1.0)
        )
        mix = (prior * (1.0 - k_clamped) + one_hot * k_clamped).float()
        mix = mix / mix.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.multinomial(mix, 1).squeeze(1)

    def _renoise_insertions(
        self, new_atoms: InsertedAtoms, t_ins: torch.Tensor
    ) -> InsertedAtoms:
        if t_ins.numel() == 0:
            return new_atoms
        t_clamped = t_ins.to(new_atoms.x.device).clamp(0.0, 1.0)
        scale_x = ((1.0 - t_clamped) * self.ins_noise_scale).unsqueeze(-1)
        new_atoms.x = new_atoms.x + scale_x * torch.randn_like(new_atoms.x)
        kappa = self.sub_schedule.kappa_t(t_clamped).clamp(0.0, 1.0)
        new_atoms.a = self._kappa_mix_sample(
            new_atoms.a, self._cat_atom, kappa.unsqueeze(-1)
        )
        return new_atoms

    def _renoise_edge_types(
        self, clean_idx: torch.Tensor, t_per_edge: torch.Tensor
    ) -> torch.Tensor:
        if not self.renoise_insertions:
            return clean_idx
        kappa = self.sub_e_schedule.kappa_t(t_per_edge).unsqueeze(1)
        return self._kappa_mix_sample(clean_idx, self._cat_edge, kappa)

    def _select_spawning_nodes(
        self,
        mol_t: ChemBatch,
        num_ins_pred: torch.Tensor,
        ins_step_node: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_id = mol_t.batch
        p_ins = (num_ins_pred * ins_step_node).clamp(0.0, 1.0)
        do_ins = torch.rand_like(p_ins) < p_ins
        spawn_indices = torch.where(do_ins)[0]
        if spawn_indices.numel() > 0:
            n_atoms = mol_t.num_nodes_per_graph
            n_ins = torch.zeros_like(n_atoms).scatter_add_(
                0, batch_id, do_ins.long()
            )
            overflow = (n_atoms + n_ins - self.max_atoms).clamp(min=0)
            overflow_graphs = (
                torch.nonzero(overflow, as_tuple=False).flatten().tolist()
            )
            for g in overflow_graphs:
                n_rem = int(overflow[g].item())
                cand = torch.where((batch_id == g) & do_ins)[0]
                perm = torch.randperm(cand.shape[0], device=do_ins.device)
                cand = cand[perm]
                do_ins[cand[:n_rem]] = False
            if overflow_graphs:
                spawn_indices = torch.where(do_ins)[0]
        return do_ins, spawn_indices

    @staticmethod
    def _sample_node_edits(
        predictions: IntegrationPredictions,
        sub_step_node: torch.Tensor,
        del_step_node: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sub_mass = predictions.do_sub_a_probs.view(-1) * sub_step_node
        del_mass = predictions.do_del_probs.view(-1) * del_step_node
        edit_probs = node_edit_probabilities(sub_mass, del_mass)
        do_edit = torch.rand_like(edit_probs.any_edit) < edit_probs.any_edit
        is_del = (
            torch.rand_like(edit_probs.deletion_given_edit)
            < edit_probs.deletion_given_edit
        )
        return do_edit & (~is_del), do_edit & is_del

    @staticmethod
    def _substitute_edges(
        mol_t: ChemBatch,
        predictions: IntegrationPredictions,
        step_masses: ScheduleStepMasses,
    ) -> _EdgeSubstitution:
        edge_index, batch_id = mol_t.edge_index, mol_t.batch
        e_t = mol_t.e
        e_1 = predictions.mol_1_pred.e
        assert e_t is not None
        assert e_1 is not None
        triu_positions, full_to_triu = batched_triu_edge_layout(
            edge_index, batch_id, mol_t.num_nodes_per_graph
        )
        edge_index_triu = edge_index[:, triu_positions]
        e_triu = e_t[triu_positions]
        q_sub_e = predictions.do_sub_e_probs[triu_positions].view(-1)
        e_1_triu = e_1[triu_positions]
        batch_edge = batch_id[edge_index_triu[0]]
        p_mod_e = (
            q_sub_e * step_masses.edge_substitution[batch_edge]
        ).view(-1)
        do_sub_e = torch.rand_like(p_mod_e) < p_mod_e
        e_triu = torch.where(do_sub_e, e_1_triu, e_triu)
        return _EdgeSubstitution(
            e_triu[full_to_triu], edge_index_triu, e_1_triu, do_sub_e
        )

    @staticmethod
    def _constrain_deletions(
        mol_t: ChemBatch, do_del: torch.Tensor
    ) -> torch.Tensor:
        batch_id = mol_t.batch
        node_keep = ~do_del
        n_kept = torch.zeros_like(mol_t.num_nodes_per_graph).scatter_add_(
            0, batch_id, node_keep.long()
        )
        under = (2 - n_kept).clamp(min=0)
        for g in torch.nonzero(under, as_tuple=False).flatten().tolist():
            n_to_restore = int(under[g].item())
            deleted_idx = torch.where((batch_id == g) & do_del)[0]
            n_restore = min(n_to_restore, deleted_idx.shape[0])
            if n_restore > 0:
                restored = deleted_idx[:n_restore]
                node_keep[restored] = True
                do_del[restored] = False
        return node_keep

    def integrate_step_gnn(
        self,
        mol_t: ChemBatch,
        predictions: IntegrationPredictions,
        t: torch.Tensor,
        dt: float | torch.Tensor,
        *,
        eps: float = 1e-6,
        ins_edge_head: InsertionEdgeHead | None = None,
        force_charge_idx: int | None = None,
        return_step_trace: bool = False,
        position_update: Callable[..., torch.Tensor] | None = None,
        is_final: bool = False,
    ) -> ChemBatch | tuple[ChemBatch, IntegrationStepTrace]:
        """Advance ``mol_t`` across ``[t, t + dt]``."""
        active_device = mol_t["positions"].device
        self._distr_to_device(active_device)

        x_t, a_t, _, _, edge_index, batch_id = batch_unpack(mol_t)
        x_1, a_1, c_1, _, _, _ = batch_unpack(predictions.mol_1_pred)
        num_graphs = t.shape[0]

        if torch.is_tensor(dt):
            dt_graph: float | torch.Tensor = dt.to(
                device=active_device, dtype=t.dtype
            ).reshape(-1)
            dt_position: float | torch.Tensor = dt_graph[batch_id].unsqueeze(
                -1
            )
        else:
            dt_graph = dt
            dt_position = dt

        keep_mask = mol_t["keep_mask"] if "keep_mask" in mol_t else None
        move_rate = 1.0 / (1.0 - t).clamp(min=eps, max=1.0 - eps)
        move_rate_node = move_rate[batch_id]

        step_masses = self.schedule_step_masses(t, dt_graph, is_final=is_final)
        sub_step_node = step_masses.substitution[batch_id]
        ins_step_node = step_masses.insertion[batch_id]
        del_step_node = step_masses.deletion[batch_id]

        if position_update is None:
            velocity = (x_1 - x_t) * move_rate_node.view(-1, 1)
            x_t = x_t + velocity * dt_position
        else:
            x_t = position_update(x_t, x_1, t[batch_id], dt_position)

        do_ins, spawn_orig_indices = self._select_spawning_nodes(
            mol_t, predictions.num_ins_pred, ins_step_node
        )
        has_insertions = spawn_orig_indices.numel() > 0

        do_sub_a, do_del = self._sample_node_edits(
            predictions, sub_step_node, del_step_node
        )
        a_t = torch.where(do_sub_a, a_1, a_t)
        edge_edit = self._substitute_edges(mol_t, predictions, step_masses)

        mol = batch_from_flat(
            x_t,
            a_t,
            c_1,
            edge_edit.edge_types,
            edge_index,
            batch_id,
            num_graphs=num_graphs,
            node_extras=(
                {"keep_mask": keep_mask} if keep_mask is not None else None
            ),
            system_extras={k: mol_t[k] for k in mol_t.keys["system"]},
            _already_sorted=True,
            _node_counts=mol_t.num_nodes_per_graph,
            _edge_counts=mol_t.num_edges_per_graph,
        )

        node_keep = self._constrain_deletions(mol_t, do_del)
        num_original = mol.num_nodes
        has_deletions = bool(do_del.any())
        if has_deletions:
            filtered = filter_nodes(mol, node_keep)
            assert isinstance(filtered, ChemBatch)
            mol = filtered

        insertion_trace = None
        if has_insertions:
            original_to_postdel = None
            if ins_edge_head is not None and predictions.h_latent is not None:
                if has_deletions:
                    original_to_postdel = torch.full(
                        (num_original,),
                        -1,
                        dtype=torch.long,
                        device=active_device,
                    )
                    kept_indices = torch.where(node_keep)[0]
                    original_to_postdel[kept_indices] = torch.arange(
                        kept_indices.numel(), device=active_device
                    )
                else:
                    original_to_postdel = torch.arange(
                        num_original, device=active_device
                    )
            mol, insertion_trace = self._apply_insertions(
                mol=mol,
                context=_InsertionContext(
                    mol_t=mol_t,
                    atom_types=a_t,
                    spawn_indices=spawn_orig_indices,
                    time_next=t + dt_graph,
                    predictions=predictions,
                    edge_head=ins_edge_head,
                    original_to_postdel=original_to_postdel,
                ),
                force_charge_idx=force_charge_idx,
                return_step_trace=return_step_trace,
            )

        mol.contexts.update(mol_t.contexts)
        if not return_step_trace:
            return mol
        return mol, IntegrationStepTrace(
            positions=x_t,
            atom_type_targets=a_1,
            charge_targets=c_1,
            node_substitutions=do_sub_a,
            node_deletions=do_del,
            edge_index=edge_edit.edge_index,
            edge_type_targets=edge_edit.targets,
            edge_substitutions=edge_edit.selected,
            insertions=do_ins,
            insertion=insertion_trace,
        )

    def _apply_insertions(
        self,
        mol: ChemBatch,
        context: _InsertionContext,
        *,
        force_charge_idx: int | None = None,
        return_step_trace: bool = False,
    ) -> tuple[ChemBatch, InsertionStepTrace | None]:
        ins_keys = (
            ("mu", "a_logits", "c_logits")
            if self.insertion_head_mode == "unimodal"
            else ("mu", "sigma", "pi", "a_probs", "c_probs")
        )
        active_pred = {
            k: context.predictions.insertion_preds[k][context.spawn_indices]
            for k in ins_keys
        }
        ins_batch_id = context.mol_t.batch[context.spawn_indices]
        t_ins = context.time_next[ins_batch_id]
        clean_atoms = self.sample_insertions(active_pred)
        if force_charge_idx is not None:
            clean_atoms.c = torch.full_like(clean_atoms.c, force_charge_idx)
        clean_atoms.batch = ins_batch_id

        new_atoms = InsertedAtoms(
            clean_atoms.x.clone(),
            clean_atoms.a.clone(),
            clean_atoms.c.clone(),
            clean_atoms.batch,
        )
        if self.renoise_insertions:
            new_atoms = self._renoise_insertions(new_atoms, t_ins)

        edge_dist = self._cat_edge.probs
        new_atoms_batch = batch_from_flat(
            new_atoms.x,
            new_atoms.a,
            new_atoms.c,
            None,
            None,
            new_atoms.batch,  # type: ignore[arg-type]
            num_graphs=context.mol_t.num_graphs,
            _already_sorted=True,
        )

        bonds_to_existing = None
        bonds_between_inserted = None
        if (
            context.edge_head is not None
            and context.predictions.h_latent is not None
        ):
            bonds_to_existing = self._predict_inserted_to_existing_edges(
                context, clean_atoms
            )
            bonds_between_inserted = self._predict_inserted_to_inserted_edges(
                context, clean_atoms
            )

        if bonds_to_existing is not None:
            result = join_with_predicted_edges(
                mol,
                new_atoms_batch,
                e_ins=bonds_to_existing.bonds.bond_type,
                spawn_node_idx=bonds_to_existing.bonds.inserted_idx,
                target_node_idx=bonds_to_existing.postdel_existing_idx,
                e_ins_to_ins=(
                    bonds_between_inserted.bond_type
                    if bonds_between_inserted is not None
                    else None
                ),
                ins_to_ins_src_idx=(
                    bonds_between_inserted.src_idx
                    if bonds_between_inserted is not None
                    else None
                ),
                ins_to_ins_dst_idx=(
                    bonds_between_inserted.dst_idx
                    if bonds_between_inserted is not None
                    else None
                ),
                sample_fallback_edge_types=lambda n: sample_edge_types(
                    edge_dist, n
                ),
            )
        else:
            n_edges = count_new_atom_edges(mol, new_atoms_batch)
            result = join_with_atoms(
                mol, new_atoms_batch, sample_edge_types(edge_dist, n_edges)
            )

        if not return_step_trace:
            return result, None
        return result, InsertionStepTrace(
            spawn_node_idx=context.spawn_indices,
            clean_atoms=clean_atoms,
            bonds_to_existing=(
                bonds_to_existing.bonds
                if bonds_to_existing is not None
                else None
            ),
            bonds_between_inserted=(
                bonds_between_inserted
                if bonds_to_existing is not None
                else None
            ),
        )

    def _predict_inserted_to_existing_edges(
        self, context: _InsertionContext, new_atoms: InsertedAtoms
    ) -> _PredictedBondsToExisting | None:
        assert context.edge_head is not None
        assert context.predictions.h_latent is not None
        assert context.original_to_postdel is not None
        mol_t = context.mol_t
        orig_spawn_idx, orig_existing_idx, ins_edge_logits = (
            context.edge_head.predict_inserted_to_existing(
                h=context.predictions.h_latent,
                x=mol_t.x,
                node_atom_types=context.atom_types,
                batch=mol_t.batch,
                insertion_indices=context.spawn_indices,
                node_counts=mol_t.num_nodes_per_graph,
                ins=InsertedAtoms(new_atoms.x, new_atoms.a, new_atoms.c),
            )
        )
        if ins_edge_logits.numel() == 0:
            return None
        probs = F.softmax(ins_edge_logits.float(), dim=-1)
        e1_idx = torch.multinomial(probs, 1).squeeze(1)
        spawn_batch = mol_t.batch[orig_spawn_idx]
        e_t_ins = self._renoise_edge_types(
            e1_idx, context.time_next[spawn_batch]
        )

        orig_to_new = torch.full(
            (mol_t.num_nodes,), -1, dtype=torch.long, device=mol_t.x.device
        )
        orig_to_new[context.spawn_indices] = torch.arange(
            context.spawn_indices.numel(), device=mol_t.x.device
        )
        new_atom_idx = orig_to_new[orig_spawn_idx]
        target_idx = context.original_to_postdel[orig_existing_idx]
        valid = torch.where(target_idx >= 0)[0]
        return _PredictedBondsToExisting(
            bonds=BondsToExisting(
                spawn_idx=orig_spawn_idx[valid],
                existing_idx=orig_existing_idx[valid],
                inserted_idx=new_atom_idx[valid],
                bond_type=e_t_ins[valid],
            ),
            postdel_existing_idx=target_idx[valid],
        )

    def _predict_inserted_to_inserted_edges(
        self, context: _InsertionContext, new_atoms: InsertedAtoms
    ) -> BondsBetweenInserted | None:
        assert context.edge_head is not None
        assert context.predictions.h_latent is not None
        assert new_atoms.batch is not None
        ii_src, ii_dst, ii_spawn_src, ii_spawn_dst = insertion_pair_indices(
            new_atoms.batch, context.spawn_indices
        )
        if ii_src.numel() == 0:
            return None
        new_feats = InsertedAtoms(new_atoms.x, new_atoms.a, new_atoms.c)
        ii_logits = context.edge_head.forward_inserted_to_inserted(
            h=context.predictions.h_latent,
            x=context.mol_t.x,
            spawn_src_idx=ii_spawn_src,
            spawn_dst_idx=ii_spawn_dst,
            src=new_feats[ii_src],
            dst=new_feats[ii_dst],
        )
        e1_ii = torch.multinomial(
            torch.softmax(ii_logits.float(), dim=-1), 1
        ).squeeze(1)
        ii_batch = context.mol_t.batch[ii_spawn_src]
        e_t_ii = self._renoise_edge_types(e1_ii, context.time_next[ii_batch])
        return BondsBetweenInserted(
            spawn_src_idx=ii_spawn_src,
            spawn_dst_idx=ii_spawn_dst,
            src_idx=ii_src,
            dst_idx=ii_dst,
            bond_type=e_t_ii,
        )


def _sample_logits(logits: torch.Tensor) -> torch.Tensor:
    return torch.multinomial(torch.softmax(logits.float(), dim=-1), 1).squeeze(
        1
    )


@dataclass
class _OutputFrame:
    coordinate_std: float
    translation: torch.Tensor | None

    @classmethod
    def from_batch(
        cls,
        mol: ChemBatch,
        coordinate_std: float,
        *,
        restore_input_frame: bool,
    ) -> _OutputFrame:
        mean = mol.remove_com()
        return cls(
            float(coordinate_std),
            mean.detach().clone() if restore_input_frame else None,
        )

    def step_shift(self, mol: ChemBatch) -> None:
        mean = mol.remove_com()
        if self.translation is not None:
            self.translation.add_(mean.detach())

    def restore(self, mol: ChemBatch) -> ChemBatch:
        if self.translation is not None:
            batch_translate(mol, self.translation)
        for graph in iter_geometry(mol):
            if graph.positions.numel() > 0:
                graph.positions.mul_(self.coordinate_std)
        return mol


def decode_morph_predictions(
    mol_t: ChemBatch,
    preds: Mapping[str, Any],
    *,
    requires_topology: bool = True,
    force_charge_idx: int | None = None,
    freeze_keep_charges: bool = False,
    freeze_keep_positions: bool = False,
) -> IntegrationPredictions:
    """Sample clean endpoint tokens and apply scaffold/keep edit masks."""
    x1_pred = preds["pos_head"]
    a_pred = _sample_logits(preds["atom_type_head"])
    c_pred = _sample_logits(preds["charge_head"])
    e_pred = _sample_logits(preds["edge_type_head"])

    do_sub_a_probs = torch.sigmoid(preds["do_sub_a_head"].view(-1))
    do_sub_e_probs = torch.sigmoid(preds["do_sub_e_head"].view(-1))
    do_del_probs = torch.sigmoid(preds["do_del_head"].view(-1))
    num_ins_pred = preds["ins_rate_head"].view(-1)

    if not requires_topology:
        e_pred.fill_(0)
        do_sub_e_probs.zero_()
    if force_charge_idx is not None:
        c_pred.fill_(force_charge_idx)
    elif freeze_keep_charges and getattr(mol_t, "keep_mask", None) is not None:
        assert mol_t.c is not None
        c_pred = torch.where(mol_t.keep_mask.bool(), mol_t.c, c_pred)

    keep_mask = getattr(mol_t, "keep_mask", None)
    if keep_mask is not None:
        keep_node = keep_mask.bool()
        do_sub_a_probs = do_sub_a_probs.clone()
        do_del_probs = do_del_probs.clone()
        do_sub_a_probs[keep_node] = 0.0
        do_del_probs[keep_node] = 0.0
        keep_edge = (
            keep_node[mol_t.edge_index[0]] & keep_node[mol_t.edge_index[1]]
        )
        do_sub_e_probs = do_sub_e_probs.clone()
        do_sub_e_probs[keep_edge] = 0.0
        if freeze_keep_positions:
            x1_pred = torch.where(keep_node[:, None], mol_t.positions, x1_pred)

    mol_1_pred = batch_from_flat(
        positions=x1_pred,
        atom_types=a_pred,
        charge_types=c_pred,
        edge_types=e_pred,
        edge_index=mol_t.edge_index,
        batch_idx=mol_t.batch,
        num_graphs=mol_t.num_graphs,
        _already_sorted=True,
        _node_counts=mol_t.num_nodes_per_graph,
        _edge_counts=mol_t.num_edges_per_graph,
    )
    return IntegrationPredictions(
        mol_1_pred=mol_1_pred,
        do_sub_a_probs=do_sub_a_probs,
        do_sub_e_probs=do_sub_e_probs,
        do_del_probs=do_del_probs,
        num_ins_pred=num_ins_pred,
        insertion_preds=preds["insertion_head"],
        h_latent=preds["h_latent"],
    )


def run_morph_sampling(
    *,
    model: Any,
    integrator: RateIntegrator,
    mol_t: ChemBatch,
    vocab: Vocab,
    representation: Representation = Representation.MOLECULE,
    coordinate_std: float = 1.0,
    freeze_keep_positions: bool = False,
    freeze_keep_charges: bool = False,
    t_start: float = 0.0,
) -> ChemBatch:
    """Integrate ``mol_t`` from ``t_start`` to ``1`` and restore physical Å."""
    device = mol_t.device
    restore_frame = bool(
        (
            freeze_keep_positions
            or "pocket" in mol_t.contexts
        )
        and (
            getattr(mol_t, "keep_mask", None) is not None
            or "pocket" in mol_t.contexts
        )
    )
    output_frame = _OutputFrame.from_batch(
        mol_t, coordinate_std, restore_input_frame=restore_frame
    )

    step_sizes = integrator.get_time_steps()
    if t_start > 0.0:
        cum = torch.cumsum(
            torch.tensor([0.0] + [float(s) for s in step_sizes]), dim=0
        )
        start = int((cum >= float(t_start)).nonzero()[0].item())
        t0 = float(cum[start].item())
        step_sizes = step_sizes[start:]
    else:
        t0 = 0.0

    t = torch.full((mol_t.batch_size,), t0, device=device)
    requires_topology = representation.requires_topology
    requires_charges = representation.requires_charges
    ins_edge_head = (
        getattr(model, "ins_edge_head", None) if requires_topology else None
    )
    force_charge_idx = (
        None if requires_charges else neutral_charge_index(vocab)
    )

    cond_kwargs: dict[str, Any] = {}
    precompute = getattr(model, "precompute_conditioning", None)
    if callable(precompute):
        cond_kwargs = dict(precompute(mol_t))

    for step_idx, step_size in enumerate(step_sizes):
        is_final = step_idx == len(step_sizes) - 1
        preds = model(mol_t, t.view(-1, 1), **cond_kwargs)
        decoded = decode_morph_predictions(
            mol_t,
            preds,
            requires_topology=requires_topology,
            force_charge_idx=force_charge_idx,
            freeze_keep_charges=freeze_keep_charges,
            freeze_keep_positions=freeze_keep_positions,
        )
        step_out = integrator.integrate_step_gnn(
            mol_t=mol_t,
            predictions=decoded,
            t=t,
            dt=step_size,
            is_final=is_final,
            ins_edge_head=ins_edge_head,
            force_charge_idx=force_charge_idx,
        )
        assert isinstance(step_out, ChemBatch)
        mol_t = step_out
        output_frame.step_shift(mol_t)
        t = t + step_size

    return output_frame.restore(mol_t)
