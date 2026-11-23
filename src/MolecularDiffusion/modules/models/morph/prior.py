"""Prior-graph sampling for Morph geometric graphs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.distributions import Categorical

from MolecularDiffusion.modules.models.morph.vocab import (
    ChemAtomicData,
    complete_graph_layout,
)

if TYPE_CHECKING:
    from MolecularDiffusion.modules.models.morph.vocab import Distributions


def _prior_categoricals(
    distributions: Distributions,
) -> tuple[Categorical, Categorical, Categorical, Categorical]:
    return (
        Categorical(
            probs=distributions.atom_type_distribution, validate_args=False
        ),
        Categorical(
            probs=distributions.edge_type_distribution, validate_args=False
        ),
        Categorical(
            probs=distributions.charge_type_distribution, validate_args=False
        ),
        Categorical(
            probs=distributions.n_atoms_distribution, validate_args=False
        ),
    )


def sample_prior_graph(
    distributions: Distributions,
    n_atoms: int | None = None,
) -> ChemAtomicData:
    """Sample a centered complete prior graph matching upstream RNG order."""
    p_atom_types, p_edge_types, p_charge_types, p_n_atoms = (
        _prior_categoricals(distributions)
    )
    device = distributions.atom_type_distribution.device

    num_atoms = (
        int(n_atoms) if n_atoms is not None else int(p_n_atoms.sample())
    )
    atom_types = p_atom_types.sample((num_atoms,))
    charge_types = p_charge_types.sample((num_atoms,))

    coord = torch.randn(num_atoms, 3, device=device)
    coord = coord - coord.mean(dim=0)

    edge_index, _, _, triu_index = complete_graph_layout(num_atoms, device)
    num_triu_edges = (num_atoms * (num_atoms - 1)) // 2
    edge_types = p_edge_types.sample((num_triu_edges,))[triu_index]

    return ChemAtomicData(
        positions=coord,
        atom_types=atom_types,
        charge_types=charge_types,
        edge_types=edge_types,
        neighbor_list=edge_index.t().contiguous(),
    )
