"""Ligand / pocket containers, batching and the LDDM training transforms.

Ported from ``lddm/data/data_utils.py`` and ``lddm/data/transforms.py``
(b561661d). A *ligand* is a dict of scatter-indexed tensors (``x``,
``one_hot``, ``mask`` = molecule of each atom, ``bonds`` = upper-triangular
all-pairs ``(2, E)``, ``bond_one_hot``, ``bond_mask``, ``size`` ...) plus the
masked-modelling bookkeeping ``known_x/h/e`` and, once registered,
``true_x/h/e``. A *pocket* carries the ``CA+`` residue nodes (``x``,
``one_hot``, ``v`` side-chain vectors ``(nR, 14, 3)``, ``atom_mask``) and the
CA-CA bonds.

The featurisers (PDB / SDF -> these dicts) live in
``data/integrations/lddm_prep.py``; this module only needs tensors, so the
model package stays importable without RDKit/Biopython.
"""

from __future__ import annotations

import random
from copy import deepcopy
from itertools import accumulate
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch_scatter import scatter_mean

from .lddm_constants import ATOM_ENCODER, BOND_ENCODER, INT_TYPE

NODE_MASK = "mask"
EDGE_MASK = "bond_mask"
GLOBAL_KEYS = {"name", "size", "n_bonds", "smiles", "affinity"}
EDGE_KEYS = {"bond_one_hot", "e", "known_e", "true_e", EDGE_MASK}
INDEX_KEYS = {"bonds"}
MASKABLE = ("x", "h", "e")


def batch_to_list(
    data: torch.Tensor,
    batch_mask: torch.Tensor,
    batch_size: int | None = None,
) -> list[torch.Tensor]:
    """Split flat per-node data into one tensor per sample (empties kept)."""
    existing = torch.unique(batch_mask, sorted=True).tolist()
    batch_size = batch_size or len(existing)
    assert (batch_mask >= 0).all()
    assert (batch_mask < batch_size).all()
    empty = data.new_empty([0, *data.size()[1:]])
    return [
        data[batch_mask == i] if i in existing else empty
        for i in range(batch_size)
    ]


def batch_to_list_for_indices(
    indices: torch.Tensor,
    batch_mask: torch.Tensor,
    offsets: list[int],
    batch_size: int | None = None,
) -> list[torch.Tensor]:
    """Split ``(2, E)`` edge indices per sample and rebase them at zero."""
    split = batch_to_list(indices.T, batch_mask, batch_size=batch_size)
    assert len(offsets) == len(split) or indices.numel() == 0
    return [x.T - off for x, off in zip(split, offsets)]


class TensorDict(dict):
    """``dict`` with tensor-wise ``to`` / ``detach`` and a real ``deepcopy``."""

    def _apply(self, func: str, *args: Any) -> TensorDict:
        for k, v in self.items():
            if torch.is_tensor(v):
                self[k] = getattr(v, func)(*args)
        return self

    def to(self, device: Any) -> TensorDict:
        return self._apply("to", device)

    def detach(self) -> TensorDict:
        return self._apply("detach")

    def cpu(self) -> TensorDict:
        return self.to("cpu")

    def copy(self) -> TensorDict:  # type: ignore[override]
        msg = "use shallow_copy() or deepcopy()"
        raise NotImplementedError(msg)

    def shallow_copy(self) -> TensorDict:
        return type(self)(**dict.copy(self))

    def deepcopy(self) -> TensorDict:
        return type(self)(
            **{
                k: v.clone() if torch.is_tensor(v) else deepcopy(v)
                for k, v in self.items()
            }
        )


class Ligand(TensorDict):
    """Ligand batch with registered known (conditioning) values."""

    def register_known_variables(
        self,
        known_x: torch.Tensor,
        true_x: torch.Tensor,
        known_h: torch.Tensor,
        true_h: torch.Tensor,
        known_e: torch.Tensor,
        true_e: torch.Tensor,
    ) -> None:
        """Remember the masks and the values they pin."""
        for name, mask, val in (
            ("x", known_x, true_x),
            ("h", known_h, true_h),
            ("e", known_e, true_e),
        ):
            self[f"known_{name}"] = mask
            self[f"true_{name}"] = val

    def insert_known_variables(self) -> Ligand:
        """Overwrite every known entry of ``x``/``h``/``e`` with its truth."""
        for k in MASKABLE:
            if f"known_{k}" in self:
                known, true = self[f"known_{k}"], self[f"true_{k}"]
                self[k][known] = true[known]
        return self


class Residues(TensorDict):
    """Pocket residue batch."""

    @property
    def batch_size(self) -> int:
        return len(self["size"])

    def get_com(self) -> torch.Tensor:
        """Centre of mass of each pocket's CA atoms, ``(batch, 3)``."""
        return scatter_mean(
            self["x"], self["mask"], dim=0, dim_size=self.batch_size
        )

    def center(self) -> torch.Tensor:
        """Remove the pocket CoM in place and return it."""
        com = self.get_com()
        self["x"] = self["x"] - com[self["mask"]]
        return com


def edge_mask_by_node_mask(
    node_mask: torch.Tensor, edges: torch.Tensor
) -> torch.Tensor:
    """Edges whose two endpoints are both masked."""
    return node_mask[edges[0]] * node_mask[edges[1]]


# --------------------------------------------------------------------------- #
# Batching
# --------------------------------------------------------------------------- #


def collate_entity(batch: list[dict]) -> dict:
    """Concatenate items and write scatter indices ``mask``/``bond_mask``."""
    out: dict[str, Any] = {}
    sizes = [int(x["size"]) for x in batch]
    offset = list(accumulate(sizes, initial=0))
    for prop in batch[0]:
        if prop in {"name", "smiles"}:
            out[prop] = [x[prop] for x in batch if prop in x]
        elif prop in GLOBAL_KEYS:
            out[prop] = torch.tensor([int(x[prop]) for x in batch])
        elif prop in INDEX_KEYS:
            out[prop] = torch.cat(
                [x[prop] + offset[i] for i, x in enumerate(batch)], dim=1
            )
        elif prop in {NODE_MASK, EDGE_MASK}:
            continue
        else:
            out[prop] = torch.cat([x[prop] for x in batch], dim=0)
        if prop == "x":
            out[NODE_MASK] = torch.cat(
                [
                    torch.full((len(x[prop]),), i, dtype=INT_TYPE)
                    for i, x in enumerate(batch)
                ]
            ).to(batch[0][prop].device)
        if prop == "bond_one_hot":
            out[EDGE_MASK] = torch.cat(
                [
                    torch.full((len(x[prop]),), i, dtype=INT_TYPE)
                    for i, x in enumerate(batch)
                ]
            ).to(batch[0][prop].device)
    return out


def split_entity(batch: dict) -> list[dict]:
    """Inverse of :func:`collate_entity`: one dict per sample."""
    node_mask, edge_mask = batch[NODE_MASK], batch[EDGE_MASK]
    sizes = batch["size"].tolist()
    bs = len(sizes)
    out: dict[str, Any] = {}
    for prop in batch:
        if prop in GLOBAL_KEYS:
            out[prop] = batch[prop]
        elif prop in INDEX_KEYS:
            offsets = list(accumulate(sizes[:-1], initial=0))
            out[prop] = batch_to_list_for_indices(
                batch[prop], edge_mask, offsets, batch_size=bs
            )
        elif prop in EDGE_KEYS:
            out[prop] = batch_to_list(batch[prop], edge_mask, batch_size=bs)
        else:
            out[prop] = batch_to_list(batch[prop], node_mask, batch_size=bs)
    for prop in (NODE_MASK, EDGE_MASK):
        out[prop] = [v * 0 for v in out[prop]]
    return [{k: v[i] for k, v in out.items()} for i in range(bs)]


def extract_substructure(ligand: dict, atoms_to_keep: torch.Tensor) -> dict:
    """Keep only the atoms flagged in ``atoms_to_keep`` (one molecule)."""
    row, col = ligand["bonds"]
    bonds_to_keep = atoms_to_keep[row] & atoms_to_keep[col]
    new_size = int(atoms_to_keep.long().sum())
    old_to_new = -torch.ones(
        atoms_to_keep.size(0), dtype=torch.long, device=row.device
    )
    old_to_new[atoms_to_keep] = torch.arange(new_size, device=row.device)
    node_keys = {
        "x", "one_hot", "h", "mask", "known_x", "known_h",
        "true_x", "true_h", "virtual_mask", "fragments",
    }  # fmt: skip
    out: dict[str, Any] = {}
    for prop, val in ligand.items():
        if prop == "bonds":
            out[prop] = old_to_new[ligand["bonds"][:, bonds_to_keep]]
        elif prop == "size":
            out[prop] = new_size
        elif prop == "n_bonds":
            out[prop] = int(bonds_to_keep.long().sum())
        elif prop in {"name", "smiles", "affinity"}:
            out[prop] = val
        elif prop in node_keys:
            out[prop] = val[atoms_to_keep]
        elif prop in EDGE_KEYS:
            out[prop] = val[bonds_to_keep]
    return out


# --------------------------------------------------------------------------- #
# Transforms (applied per item, stochastic; ``random``/``torch.rand``)
# --------------------------------------------------------------------------- #

REGIMES = ("design", "docking", "context")


class Mask:
    """Randomly assign each BRICS fragment to a regime (``transforms.py``).

    ``design``: nothing known; ``docking``: atom/bond types known, positions
    generated; ``context``: types and positions known. ``mask_shares`` gives
    the (relative) share of fragments per regime.
    """

    def __init__(self, mask_shares: dict[str, float]) -> None:
        self.intervals: dict[str, tuple[float, float]] = {}
        self.enabled: list[str] = []
        left, total = 0.0, sum(mask_shares.values())
        for k, v in mask_shares.items():
            assert k in REGIMES
            if v > 0:
                self.enabled.append(k)
            step = v / total
            self.intervals[k] = (left, left + step)
            left += step

    def __call__(self, ligand: dict) -> dict:
        assert torch.all(~ligand["known_h"])
        assert torch.all(~ligand["known_e"])
        fragments = ligand["fragments"]
        n_frag = len(fragments.unique())
        n = len(ligand["x"])
        dev = ligand["x"].device
        regime = {r: torch.zeros(n, device=dev).bool() for r in REGIMES}
        for fid, u in enumerate(torch.rand(n_frag)):
            for r, mask in regime.items():
                left, right = self.intervals.get(r, (-1, -1))
                if left <= u < right:
                    mask |= fragments == fid
                    break
        if torch.all(regime["context"]):  # everything known: nothing to learn
            regime["context"] = torch.zeros(n, device=dev).bool()
            key = "design" if "design" in self.enabled else "docking"
            regime[key] = torch.ones(n, device=dev).bool()
        ligand["known_x"] = regime["context"]
        ligand["known_h"] = regime["context"] | regime["docking"]
        if "virtual_mask" in ligand:
            ligand["known_x"] &= ~ligand["virtual_mask"]
            ligand["known_h"] &= ~ligand["virtual_mask"]
        ligand["known_e"] = edge_mask_by_node_mask(
            ligand["known_h"], ligand["bonds"]
        )
        return ligand


def center_item(ligand: dict, pocket: dict) -> None:
    """Move the pocket CoM (else the ligand CoM) to the origin, in place."""
    if pocket["x"].numel() > 0:
        com = pocket["x"].mean(0)
    else:
        com = ligand["x"].mean(0)
    pocket["x"] = pocket["x"] - com
    ligand["x"] = ligand["x"] - com


class AppendVirtualNodesInCoM:
    """Append ``U[add_min, add_max]`` ``NOATOM`` nodes at the ligand CoM.

    They let the network learn molecule size: a node generated as ``NOATOM``
    is deleted. Bonds are re-materialised all-pairs (virtual pairs ``NOBOND``).
    """

    def __init__(self, add_min: int = 0, add_max: int = 10) -> None:
        self.add_min, self.add_max = add_min, add_max
        self.vidx = ATOM_ENCODER["NOATOM"]
        self.bidx = BOND_ENCODER["NOBOND"]

    def __call__(self, ligand: dict) -> dict:
        dev = ligand["x"].device
        n_virt = random.randint(self.add_min, self.add_max)  # noqa: S311
        n_old = int(ligand["size"])
        com = (
            ligand["x"].mean(0, keepdim=True)
            if n_old > 0
            else ligand["x"].new_zeros(1, 3)  # empty (de novo) ligand
        )
        virt_x = com.repeat(n_virt, 1)
        virt_oh = F.one_hot(
            torch.full((n_virt,), self.vidx, dtype=INT_TYPE, device=dev),
            num_classes=ligand["one_hot"].size(1),
        )
        virt_mask = torch.cat(
            [
                torch.zeros(n_old, dtype=torch.bool),
                torch.ones(n_virt, dtype=torch.bool),
            ]
        ).to(dev)

        ligand["x"] = torch.cat([ligand["x"], virt_x])
        ligand["one_hot"] = torch.cat(
            [ligand["one_hot"], virt_oh.to(ligand["one_hot"].dtype)]
        )
        ligand["virtual_mask"] = virt_mask
        size = len(ligand["x"])
        ligand["size"] = size
        ligand["mask"] = torch.zeros(size, dtype=INT_TYPE, device=dev)

        new_bonds = torch.triu_indices(size, size, offset=1, device=dev)
        types = torch.full((size, size), self.bidx, dtype=INT_TYPE, device=dev)
        row, col = ligand["bonds"]
        types[row, col] = ligand["bond_one_hot"].argmax(dim=1)
        types = types[new_bonds[0], new_bonds[1]]
        ligand["bonds"] = new_bonds
        ligand["bond_one_hot"] = F.one_hot(
            types, num_classes=len(BOND_ENCODER)
        ).to(ligand["bond_one_hot"].dtype)
        ligand["n_bonds"] = len(types)
        ligand["bond_mask"] = torch.zeros(
            len(types), dtype=INT_TYPE, device=dev
        )

        frag = ligand["fragments"]
        virt_id = (int(frag.max()) if frag.numel() > 0 else -1) + 1
        ligand["fragments"] = torch.cat(
            [frag, torch.full((n_virt,), virt_id, dtype=INT_TYPE, device=dev)]
        )
        ligand["known_x"] = torch.cat(
            [
                ligand["known_x"],
                torch.zeros(n_virt, dtype=torch.bool, device=dev),
            ]
        )
        ligand["known_h"] = torch.cat(
            [
                ligand["known_h"],
                torch.zeros(n_virt, dtype=torch.bool, device=dev),
            ]
        )
        ligand["known_e"] = edge_mask_by_node_mask(
            ligand["known_h"], new_bonds
        )
        return ligand


def empty_ligand(name: str = "ligand") -> dict[str, Any]:
    """A ligand with no atoms: the start of de novo design."""
    n_atom = len(ATOM_ENCODER)
    return {
        "x": torch.zeros(0, 3),
        "one_hot": torch.zeros(0, n_atom),
        "mask": torch.zeros(0, dtype=INT_TYPE),
        "bonds": torch.zeros(2, 0, dtype=INT_TYPE),
        "bond_one_hot": torch.zeros(0, len(BOND_ENCODER)),
        "bond_mask": torch.zeros(0, dtype=INT_TYPE),
        "size": 0,
        "n_bonds": 0,
        "fragments": torch.zeros(0, dtype=INT_TYPE),
        "known_x": torch.zeros(0, dtype=torch.bool),
        "known_h": torch.zeros(0, dtype=torch.bool),
        "known_e": torch.zeros(0, dtype=torch.bool),
        "name": name,
        "smiles": "",
    }
