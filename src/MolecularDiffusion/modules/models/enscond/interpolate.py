"""Prior sampler and Hungarian OT flow-matching interpolant for EnsCond.

Ported from upstream ``enscondflow/data/interpolate.py`` and
``enscondflow/data/datamodules.py`` (MIT, commit
``5d557afd61875182d30e4cdfb121951ad7c0fd1c``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from MolecularDiffusion.modules.models.enscond.builder import pad_arrays
from MolecularDiffusion.modules.models.enscond.features import (
    EnsCondComplex,
    EnsCondMol,
    EnsCondProtein,
    profile_batch_to_dict,
)
from MolecularDiffusion.modules.models.enscond.vocab import (
    AtomVocab,
    BondVocab,
)
from MolecularDiffusion.utils.geometry.geom_utils import (  # noqa: F401
    remove_mean_with_mask,
)


def graph_batch_to_dict(mols: list[EnsCondMol]) -> dict[str, torch.Tensor]:
    """Collate padded ``list[EnsCondMol]`` into a PyTorch tensor dict."""
    max_len = max(len(m) for m in mols)
    coords_list = [
        (
            m.coords
            if m.coords is not None
            else np.zeros((1, len(m), 3), dtype=np.float32)
        ).transpose((1, 0, 2))
        for m in mols
    ]
    padded_coords = pad_arrays(coords_list).transpose((0, 2, 1, 3))
    coords = torch.from_numpy(padded_coords).float().squeeze(1)
    atomics = torch.from_numpy(
        pad_arrays([m.atomics.astype(np.int64) for m in mols])
    ).long()
    bonds_adjs = []
    for m in mols:
        adj = np.zeros((max_len, max_len), dtype=np.int64)
        m_adj = m.adjacency
        adj[: len(m), : len(m)] = m_adj
        bonds_adjs.append(adj)
    bonds = torch.from_numpy(np.stack(bonds_adjs, axis=0)).long()
    mask = torch.from_numpy(
        pad_arrays([np.ones(len(m), dtype=np.int64) for m in mols])
    ).long()
    return {
        "coords": coords,
        "atomics": atomics,
        "bonds": bonds,
        "mask": mask,
    }


def protein_batch_to_dict(
    proteins: list[EnsCondProtein | None],
) -> dict[str, torch.Tensor]:
    """Collate ``list[EnsCondProtein | None]`` into pocket tensor dict.

    ``None`` entries (for molecule-only items in a mixed batch) collate with
    ``mask = 0`` across all pocket positions so cross-attention gives exact
    ``-inf`` logits and zero gradient.
    """
    real_lens = [len(p) for p in proteins if p is not None and len(p) > 0]
    max_len = max(real_lens) if real_lens else 1
    bs = len(proteins)
    coords = np.zeros((bs, max_len, 3), dtype=np.float32)
    atomics = np.zeros((bs, max_len), dtype=np.int64)
    mask = np.zeros((bs, max_len), dtype=np.int64)
    for i, prot in enumerate(proteins):
        if prot is None or len(prot) == 0:
            continue
        n = len(prot)
        coords[i, :n] = prot.coords
        atomics[i, :n] = prot.atomics
        mask[i, :n] = 1
    return {
        "coords": torch.from_numpy(coords).float(),
        "atomics": torch.from_numpy(atomics).long(),
        "mask": torch.from_numpy(mask).long(),
    }


class GraphNoise:
    """Zero-CoM Gaussian + discrete prior (`interpolate.py:16`)."""

    def __init__(
        self,
        coord_noise: str = "gaussian",
        cat_noise: str = "uniform",
        zero_com: bool = True,
    ) -> None:
        if coord_noise != "gaussian":
            msg = f"Coord noise {coord_noise!r} is not supported."
            raise NotImplementedError(msg)
        if cat_noise not in ("uniform", "mask"):
            msg = f"cat_noise must be 'uniform' or 'mask', got {cat_noise!r}"
            raise ValueError(msg)
        self.coord_noise = coord_noise
        self.cat_noise = cat_noise
        self.n_atom_types = len(AtomVocab)
        self.n_bond_types = len(BondVocab)
        self.atom_mask_idx = AtomVocab.get_index("MASK")
        self.bond_mask_idx = BondVocab.get_index("MASK")
        self.zero_com = zero_com

    @property
    def hparams(self) -> dict[str, Any]:
        """Upstream hyperparameter dict."""
        return {
            "coord-noise": self.coord_noise,
            "cat-noise": self.cat_noise,
            "zero-com": self.zero_com,
        }

    def sample_molecule(
        self, n_atoms: int, n_conformers: int = 1
    ) -> EnsCondMol:
        """Draw a random prior molecule with ``n_atoms`` slots."""
        coords: np.ndarray | None = None
        if n_conformers not in (None, 0):
            coords = np.random.standard_normal(
                (n_conformers, n_atoms, 3)
            ).astype(np.float32)
        atomics, bonds = self._sample_discrete(n_atoms)
        mol = EnsCondMol(atomics=atomics, bonds=bonds, coords=coords)
        return (
            mol.center_com()
            if (self.zero_com and coords is not None)
            else mol
        )

    def _sample_discrete(
        self, n_atoms: int
    ) -> tuple[np.ndarray, np.ndarray]:
        bond_indices = np.stack(np.triu_indices(n_atoms), axis=1)
        n_bonds = bond_indices.shape[0]
        if self.cat_noise == "uniform":
            atomics = np.random.randint(
                0, self.n_atom_types - 1, size=(n_atoms,)
            )
            bond_types = np.random.randint(
                0, self.n_bond_types - 1, size=(n_bonds,)
            )
        elif self.cat_noise == "mask":
            atomics = np.full((n_atoms,), self.atom_mask_idx, dtype=np.int64)
            bond_types = np.full(
                (n_bonds,), self.bond_mask_idx, dtype=np.int64
            )
        else:
            msg = f"Unsupported cat_noise {self.cat_noise!r}"
            raise ValueError(msg)

        bond_arr = np.concatenate(
            (bond_indices, bond_types[:, None]), axis=1
        ).astype(np.int32)
        return atomics.astype(np.int16), bond_arr


class GraphInterpolant:
    """CoM-padded continuous/discrete interpolant (`interpolate.py:88`)."""

    def __init__(
        self,
        prior_sampler: GraphNoise,
        coord_noise_std: float = 0.0,
        perm_ot: bool = False,
        time_alpha: float = 1.0,
        time_beta: float = 1.0,
        pad_to: int | None = None,
        pad_coord_mode: str = "com",
    ) -> None:
        self.prior_sampler = prior_sampler
        self.coord_noise_std = coord_noise_std
        self.perm_ot = perm_ot
        self.time_alpha = time_alpha
        self.time_beta = time_beta
        self.pad_to = pad_to
        self.pad_coord_mode = pad_coord_mode

    @property
    def hparams(self) -> dict[str, Any]:
        """Upstream hyperparameter dict."""
        prior_hparams = {
            f"prior-{k}": v for k, v in self.prior_sampler.hparams.items()
        }
        return {
            "coord-noise-std": self.coord_noise_std,
            "perm-ot": self.perm_ot,
            "time-alpha": self.time_alpha,
            "time-beta": self.time_beta,
            "pad-to": self.pad_to,
            "pad-coord-mode": self.pad_coord_mode,
            **prior_hparams,
        }

    def interpolate_to_tensors(
        self, items: list[EnsCondMol | EnsCondComplex]
    ) -> dict[str, Any]:
        """Interpolate a homogeneous or mixed batch into PyTorch dicts."""
        has_any_pocket = any(isinstance(it, EnsCondComplex) for it in items)
        pockets_raw: list[EnsCondProtein | None] = []
        to_mols: list[EnsCondMol] = []
        for it in items:
            if isinstance(it, EnsCondComplex):
                cp = it.copy()
                pockets_raw.append(cp.protein)
                to_mols.append(cp.ligand)
            else:
                pockets_raw.append(None)
                to_mols.append(it.copy())

        converted = [self.convert_mol_atoms(m) for m in to_mols]
        padded = self._possibly_pad_mols(converted)

        from_mols = [
            self.prior_sampler.sample_molecule(len(m), max(1, m.n_conformers))
            for m in padded
        ]
        from_mols = [
            self._match_mols(fm, tm)
            for fm, tm in zip(from_mols, padded, strict=True)
        ]

        times_list = np.random.beta(
            self.time_alpha, self.time_beta, size=(len(padded),)
        ).tolist()
        interp_mols = [
            self._interpolate_mol(fm, tm, float(t))
            for fm, tm, t in zip(from_mols, padded, times_list, strict=True)
        ]

        out: dict[str, Any] = {
            "prior_mols": graph_batch_to_dict(from_mols),
            "interp_mols": graph_batch_to_dict(interp_mols),
            "data_mols": graph_batch_to_dict(padded),
            "times": torch.tensor(times_list, dtype=torch.float32),
        }

        if to_mols and "features" in to_mols[0].meta:
            profiles = [m.meta["features"]["profile"] for m in to_mols]
            prof_dict = profile_batch_to_dict(profiles)
            out["features"] = {
                "profile": prof_dict,
                "standardised-mean-pairwise-rmsd": torch.tensor(
                    [
                        float(
                            m.meta["features"][
                                "standardised-mean-pairwise-rmsd"
                            ]
                        )
                        for m in to_mols
                    ],
                    dtype=torch.float32,
                ),
                "standardised-psa3d": torch.tensor(
                    [
                        float(m.meta["features"]["standardised-psa3d"])
                        for m in to_mols
                    ],
                    dtype=torch.float32,
                ),
                "standardised-mean-pairwise-rmsd-mask": torch.tensor(
                    [
                        int(
                            m.meta["features"][
                                "standardised-mean-pairwise-rmsd-mask"
                            ]
                        )
                        for m in to_mols
                    ],
                    dtype=torch.long,
                ),
                "standardised-psa3d-mask": torch.tensor(
                    [
                        int(m.meta["features"]["standardised-psa3d-mask"])
                        for m in to_mols
                    ],
                    dtype=torch.long,
                ),
            }

        if has_any_pocket:
            conv_pockets = [
                self.convert_pocket_atoms(p) if p is not None else None
                for p in pockets_raw
            ]
            rot_flags = torch.tensor(
                [
                    int(p.meta.get("rotated", 0)) if p is not None else 0
                    for p in pockets_raw
                ],
                dtype=torch.long,
            )
            out["pocket"] = {
                "proteins": protein_batch_to_dict(conv_pockets),
                "rotated": rot_flags,
            }
        return out

    def _match_mols(
        self, from_mol: EnsCondMol, to_mol: EnsCondMol
    ) -> EnsCondMol:
        """Hungarian permutation OT over all padded atom slots."""
        if len(to_mol) > len(from_mol):
            msg = "from_mol must have at least as many atoms as to_mol."
            raise RuntimeError(msg)
        from_mol.permute(list(range(len(to_mol))), in_place=True)
        if not self.perm_ot:
            return from_mol

        to_coords = to_mol.get_conformer(0)
        from_coords = from_mol.get_conformer(0)
        to_centered = to_coords - to_coords.mean(axis=0)
        from_centered = from_coords - from_coords.mean(axis=0)
        diffs = to_centered[:, None, :] - from_centered[None, :, :]
        cost_matrix = np.sum(diffs * diffs, axis=2)
        _, from_mol_indices = linear_sum_assignment(cost_matrix)
        from_mol.permute(from_mol_indices.tolist(), in_place=True)
        return from_mol

    def _interpolate_mol(
        self, from_mol: EnsCondMol, to_mol: EnsCondMol, t: float
    ) -> EnsCondMol:
        if from_mol.seq_length != to_mol.seq_length:
            msg = "Both molecules to be interpolated must have same length."
            raise RuntimeError(msg)
        assert from_mol.coords is not None
        assert to_mol.coords is not None

        coords_mean = (from_mol.coords * (1.0 - t)) + (to_mol.coords * t)
        coord_noise = (
            np.random.randn(*coords_mean.shape).astype(np.float32)
            * self.coord_noise_std
        )
        coords = (coords_mean + coord_noise).astype(np.float32)

        atomics = self._interp_discrete(t, from_mol.atomics, to_mol.atomics)
        adj = self._interp_discrete(t, from_mol.adjacency, to_mol.adjacency)

        bond_indices = np.triu_indices(len(from_mol))
        bond_types = adj[bond_indices[0], bond_indices[1]]
        bond_arr = np.stack((*bond_indices, bond_types), axis=1).astype(
            np.int32
        )
        return EnsCondMol(
            atomics=atomics.astype(np.int16), bonds=bond_arr, coords=coords
        )

    @staticmethod
    def _interp_discrete(
        t: float,
        from_idxs: np.ndarray,
        to_idxs: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        if mask is None:
            mask = np.random.rand(*from_idxs.shape) > t
        interp_idxs = to_idxs.copy()
        interp_idxs[mask] = from_idxs[mask]
        return interp_idxs

    def _possibly_pad_mols(self, mols: list[EnsCondMol]) -> list[EnsCondMol]:
        if self.pad_to is None:
            return mols
        return [
            mol.pad(
                self.pad_to,
                pad_coord_mode=self.pad_coord_mode,
                in_place=True,
            )
            for mol in mols
        ]

    @staticmethod
    def convert_mol_atoms(mol: EnsCondMol) -> EnsCondMol:
        """Map ``mol.charged_symbols`` to integer ``AtomVocab`` indices."""
        atomic_indices = np.array(
            AtomVocab.indices_from_tokens(mol.charged_symbols),
            dtype=np.int16,
        )
        return mol.copy_with(atomics=atomic_indices)

    @staticmethod
    def convert_pocket_atoms(pocket: EnsCondProtein) -> EnsCondProtein:
        """Map ``pocket.charged_symbols`` to integer ``AtomVocab`` indices."""
        atomic_indices = np.array(
            AtomVocab.indices_from_tokens(pocket.charged_symbols),
            dtype=np.int16,
        )
        return pocket.copy_with(atomics=atomic_indices)
