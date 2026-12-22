"""Compositional autoregressive geometric interpolant for CGFlow.

Ported from ``tsa87/cgflow`` (commit ``89fe0213``):
``src/cgflow/data/interpolate.py``, ``prior_dist.py``, ``time_dist.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from rdkit import Chem

from .reaction import (
    get_decompose_assignment,
    mol_from_tensor,
    sample_connected_trajectory_bfs,
)
from .vocab import LigandTensor


@dataclass
class ARInterpSample:
    """Output of :class:`ARGeometricInterpolant` for one complex."""

    x0: torch.Tensor  # [L_masked, 3]
    xt: torch.Tensor  # [L_masked, 3]
    x1: torch.Tensor  # [L_full, 3]
    time: float
    ligand: LigandTensor
    masked_ligand: LigandTensor
    gen_times: torch.Tensor  # [L_masked]
    rel_times: torch.Tensor  # [L_masked]


class ARGeometricInterpolant:
    """Fragment-level autoregressive linear flow-matching interpolant."""

    def __init__(
        self,
        prior_std: float = 3.0,
        noise_std: float = 0.2,
        time_alpha: float = 1.0,
        time_beta: float = 1.0,
        decomposition_strategy: str = "reaction",
        ordering_strategy: str = "connected",
        max_num_cuts: int = 2,
        min_group_size: int = 5,
        t_per_ar_action: float = 0.3,
        max_interp_time: float = 1.0,
    ) -> None:
        self.prior_std = float(prior_std)
        self.noise_std = float(noise_std)
        self.time_alpha = float(time_alpha)
        self.time_beta = float(time_beta)
        self.decomposition_strategy = decomposition_strategy
        self.ordering_strategy = ordering_strategy
        self.max_num_cuts = int(max_num_cuts)
        self.min_group_size = int(min_group_size)
        self.t_per_ar_action = float(t_per_ar_action)
        self.max_interp_time = float(max_interp_time)
        self._beta_dist = torch.distributions.Beta(
            self.time_alpha, self.time_beta
        )

    def sample_time(self) -> float:
        return float(self._beta_dist.sample().item())

    def sample_prior(self, coords: torch.Tensor) -> torch.Tensor:
        return torch.randn_like(coords) * self.prior_std

    def compute_rel_time(
        self, t: float | torch.Tensor, gen_times: torch.Tensor
    ) -> torch.Tensor:
        total_time = 1.0 - gen_times
        if self.max_interp_time:
            total_time = torch.clamp(total_time, max=self.max_interp_time)
        rel_time = (t - gen_times) / total_time.clamp(min=1e-6)
        return torch.clamp(rel_time, max=1.0)

    def compute_end_time(self, gen_times: torch.Tensor) -> torch.Tensor:
        return torch.clamp(gen_times + self.max_interp_time, max=1.0)

    def break_ligand(
        self, ligand: LigandTensor, rdmol: Chem.Mol | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decompose a ligand into fragment generation orders and attachments."""
        n = ligand.length
        mol = rdmol if rdmol is not None else mol_from_tensor(ligand, sanitise=True)
        if mol is None or mol.GetNumAtoms() != n:
            return (
                torch.zeros(n, dtype=torch.bool),
                torch.zeros(n, dtype=torch.int64),
            )
        try:
            attachments, group, group_conn = get_decompose_assignment(
                mol,
                rule=self.decomposition_strategy,
                max_num_cuts=self.max_num_cuts,
                min_group_size=self.min_group_size,
            )
        except Chem.MolSanitizeException:
            return (
                torch.zeros(n, dtype=torch.bool),
                torch.zeros(n, dtype=torch.int64),
            )

        n_groups = max(group.values()) + 1 if group else 1
        if self.ordering_strategy == "random":
            group_order = torch.randperm(n_groups).tolist()
        else:
            group_order = sample_connected_trajectory_bfs(group_conn)

        rank_of_group = {g: rank for rank, g in enumerate(group_order)}
        gen_order = torch.zeros(n, dtype=torch.int64)
        for atom_idx, gidx in group.items():
            if 0 <= atom_idx < n:
                gen_order[atom_idx] = rank_of_group.get(gidx, 0)

        is_attach = torch.zeros(n, dtype=torch.bool)
        for idx in attachments:
            if 0 <= idx < n:
                is_attach[idx] = True
        return is_attach, gen_order

    def interpolate(
        self,
        ligand: LigandTensor,
        time: float | None = None,
        rdmol: Chem.Mol | None = None,
    ) -> ARInterpSample:
        """Interpolate ligand coordinates at time ``t`` with AR fragment mask."""
        t = self.sample_time() if time is None else float(time)
        is_attach, gen_orders = self.break_ligand(ligand, rdmol=rdmol)
        lig_with_att = LigandTensor(
            atoms=ligand.atoms,
            charges=ligand.charges,
            attachments=is_attach,
            adjacency=ligand.adjacency,
            coords=ligand.coords,
        )
        gen_times = gen_orders.float() * self.t_per_ar_action
        rel_times = self.compute_rel_time(t, gen_times)
        is_gen = rel_times >= 0
        if not is_gen.any():
            is_gen = torch.ones_like(is_gen, dtype=torch.bool)
            gen_times = torch.zeros_like(gen_times)
            rel_times = torch.full_like(rel_times, t)

        masked_lig = LigandTensor(
            atoms=lig_with_att.atoms[is_gen],
            charges=lig_with_att.charges[is_gen],
            attachments=lig_with_att.attachments[is_gen],
            adjacency=lig_with_att.adjacency[is_gen][:, is_gen],
            coords=lig_with_att.coords[is_gen],
        )
        gen_times_m = gen_times[is_gen]
        rel_times_m = rel_times[is_gen]

        prior = self.sample_prior(masked_lig.coords)
        w = rel_times_m.unsqueeze(-1)
        coords_mean = prior * (1.0 - w) + masked_lig.coords * w
        interp = coords_mean + torch.randn_like(coords_mean) * self.noise_std

        return ARInterpSample(
            x0=prior,
            xt=interp,
            x1=ligand.coords,
            time=t,
            ligand=lig_with_att,
            masked_ligand=masked_lig,
            gen_times=gen_times_m,
            rel_times=rel_times_m,
        )
