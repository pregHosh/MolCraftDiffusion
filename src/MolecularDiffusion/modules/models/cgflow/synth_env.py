"""Self-contained 3DSynthFlow synthesis environment and action subsampling.

Ported from ``tsa87/cgflow`` (commit ``89fe0213``):
``src/rxnflow/envs/{action,reaction,workflow,env,env_context}.py``,
``src/rxnflow/policy/action_space_subsampling.py``,
``src/synthflow/base/{env,env_ctx_cgflow}.py``,
``src/synthflow/api/utils.py``, and ``src/gflownet/utils/transforms.py``.
"""

from __future__ import annotations

import enum
import math
import re
from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric.data as gd
from omegaconf import OmegaConf
from rdkit import Chem, RDLogger
from rdkit.Chem import BondType, ChiralType, Crippen, rdMolDescriptors
from rdkit.Chem.rdChemReactions import ChemicalReaction, ReactionFromSmarts

RDLogger.DisableLog("rdApp.*")

DEFAULT_ATOMS: list[str] = [
    "*",
    "B",
    "C",
    "N",
    "O",
    "F",
    "P",
    "S",
    "Cl",
    "Br",
    "I",
]
DEFAULT_ATOM_CHARGE_RANGE: list[int] = [-1, 0, 1]
DEFAULT_ATOM_CHIRAL_TYPES: list[Any] = [
    ChiralType.CHI_UNSPECIFIED,
    ChiralType.CHI_TETRAHEDRAL_CW,
    ChiralType.CHI_TETRAHEDRAL_CCW,
]
DEFAULT_ATOM_EXPL_H_RANGE: list[int] = [0, 1]
DEFAULT_BOND_TYPES: list[Any] = [
    BondType.SINGLE,
    BondType.DOUBLE,
    BondType.TRIPLE,
    BondType.AROMATIC,
]

DISTANCE_DIM: int = 16
BLOCK_FP_DIM: int = 1190
BLOCK_PROPERTY_DIM: int = 8


def thermometer(
    v: torch.Tensor,
    n_bins: int = 32,
    vmin: float = 0.0,
    vmax: float = 64.0,
) -> torch.Tensor:
    """Thermometer encoding of a scalar tensor ``v`` into ``n_bins`` dims."""
    bins = torch.linspace(vmin, vmax, n_bins, device=v.device, dtype=v.dtype)
    gap = float((bins[1] - bins[0]).item())
    shape = (1,) * v.ndim + (-1,)
    return (v[..., None] - bins.reshape(shape)).clamp(0.0, gap) / gap


def distance_rbf(
    d: torch.Tensor,
    d_min: float = 0.0,
    d_max: float = 10.0,
    d_count: int = DISTANCE_DIM,
) -> torch.Tensor:
    """Gaussian radial basis expansion for pocket-ligand edge distances."""
    d_mu = torch.linspace(
        d_min, d_max, d_count, device=d.device, dtype=d.dtype
    ).view(1, -1)
    d_sigma = (d_max - d_min) / d_count
    return torch.exp(-(((d.unsqueeze(-1) - d_mu) / d_sigma) ** 2))


def remove_dummy(mol: Chem.Mol) -> tuple[Chem.RWMol, list[bool]]:
    """Return an RWMol with dummy ``*`` atoms removed and a validity mask."""
    is_valid = [atom.GetSymbol() != "*" for atom in mol.GetAtoms()]
    mol_wo = Chem.RWMol(mol)
    for idx in reversed(range(mol.GetNumAtoms())):
        if not is_valid[idx]:
            mol_wo.RemoveAtom(idx)
    return mol_wo, is_valid


def extend_tensor(
    x: torch.Tensor, is_valid: list[bool], is_batched: bool = False
) -> torch.Tensor:
    """Re-insert zero rows at dummy-atom positions."""
    n_atoms = len(is_valid)
    if is_batched:
        if x.shape[1] == n_atoms:
            return x
        out = torch.zeros(
            (x.shape[0], n_atoms, *x.shape[2:]), dtype=x.dtype, device=x.device
        )
        out[:, is_valid] = x
        return out
    if x.shape[0] == n_atoms:
        return x
    out = torch.zeros((n_atoms, *x.shape[1:]), dtype=x.dtype, device=x.device)
    out[is_valid] = x
    return out


class RxnActionType(enum.Enum):
    """RxnFlow discrete synthesis action types."""

    FirstBlock = enum.auto()
    UniRxn = enum.auto()
    BiRxn = enum.auto()
    Stop = enum.auto()
    BckFirstBlock = enum.auto()
    BckUniRxn = enum.auto()
    BckBiRxn = enum.auto()

    @cached_property
    def cname(self) -> str:
        return re.sub(r"(?<!^)(?=[A-Z])", "_", self.name).lower()


class Reaction:
    """RDKit SMARTS chemical reaction wrapper."""

    def __init__(self, template: str) -> None:
        self.template = template
        self._rxn: ChemicalReaction = ReactionFromSmarts(template)
        ChemicalReaction.Initialize(self._rxn)
        self.num_reactants: int = self._rxn.GetNumReactantTemplates()
        self.num_products: int = self._rxn.GetNumProductTemplates()

    def forward(
        self, *reactants: Chem.Mol, strict: bool = False
    ) -> list[tuple[Chem.Mol, ...]]:
        ps = self._rxn.RunReactants(reactants, 5)
        refined: list[tuple[Chem.Mol, ...]] = []
        for prod_tuple in ps:
            if len(prod_tuple) != self.num_products:
                continue
            cleaned: list[Chem.Mol] = []
            ok = True
            for mol in prod_tuple:
                try:
                    m = Chem.RemoveHs(mol)
                    m.UpdatePropertyCache()
                except Exception:  # noqa: BLE001
                    ok = False
                    break
                cleaned.append(m)
            if ok and len(cleaned) == self.num_products:
                refined.append(tuple(cleaned))
        if strict and not refined:
            raise AssertionError("Reaction did not yield any products.")
        unique: list[tuple[Chem.Mol, ...]] = []
        seen: set[tuple[str, ...]] = set()
        for tup in refined:
            key = tuple(Chem.MolToSmiles(m) for m in tup)
            if key not in seen:
                seen.add(key)
                unique.append(tup)
        return unique


class BiRxnReaction(Reaction):
    """Bimolecular reaction with configurable block reactant order."""

    def __init__(self, template: str, is_block_first: bool) -> None:
        super().__init__(template)
        self.block_order = 0 if is_block_first else 1

    def forward(
        self, *reactants: Chem.Mol, strict: bool = False
    ) -> list[tuple[Chem.Mol, ...]]:
        if self.block_order == 0:
            reactants = tuple(reversed(reactants))
        return super().forward(*reactants, strict=strict)


class Protocol:
    """Single synthesis protocol (``FirstBlock`` or ``BiRxn``)."""

    def __init__(
        self,
        name: str,
        action: RxnActionType,
        block_types: list[str] | None = None,
        state_type: int | None = None,
        forward: Reaction | None = None,
    ) -> None:
        self.name = name
        self.action = action
        self._block_types = list(block_types) if block_types else []
        self._state_type = state_type
        self._rxn_forward = forward

    @property
    def rxn_forward(self) -> Reaction:
        if self._rxn_forward is None:
            raise ValueError(f"Protocol {self.name} has no forward reaction")
        return self._rxn_forward

    @property
    def state_type(self) -> int:
        if self._state_type is None:
            raise ValueError(f"Protocol {self.name} has no state_type")
        return self._state_type

    @property
    def block_types(self) -> list[str]:
        return self._block_types


@dataclass
class RxnAction:
    """Discrete synthesis action sampled by :class:`RxnFlowPolicy`."""

    action: RxnActionType
    protocol: str | None = None
    block: str | None = None
    block_type: str | None = None
    block_idx: int | None = None


class Workflow:
    """Loads synthesis protocols from ``<env_dir>/workflow.yaml``."""

    def __init__(self, protocol_config_path: str | Path) -> None:
        cfg = OmegaConf.load(protocol_config_path)
        self.protocols: list[Protocol] = []
        for action_type_raw, cfg_dict in cfg.items():
            action_type = str(action_type_raw)
            if action_type == "FirstBlock":
                for name, pcfg in cfg_dict.items():
                    self.protocols.append(
                        Protocol(
                            str(name),
                            RxnActionType.FirstBlock,
                            block_types=list(pcfg.block_types),
                        )
                    )
            elif action_type == "BiRxn":
                for name, pcfg in cfg_dict.items():
                    fwd = BiRxnReaction(
                        str(pcfg.forward), bool(pcfg.is_block_first)
                    )
                    self.protocols.append(
                        Protocol(
                            str(name),
                            RxnActionType.BiRxn,
                            block_types=list(pcfg.block_types),
                            state_type=int(pcfg.state_pattern),
                            forward=fwd,
                        )
                    )


class MolGraph(nx.Graph):
    """NetworkX molecular graph carrying its RDKit mol and 3D cache."""

    def __init__(self, mol: str | Chem.Mol, smi: str | None = None, **attr: Any) -> None:
        super().__init__(**attr)
        if isinstance(mol, str):
            self._smi: str | None = mol
            self._mol: Chem.Mol | None = None
        else:
            self._smi = smi
            self._mol = mol
        self.is_setup: bool = False
        self._data_cache: dict[str, torch.Tensor] | None = None

    @property
    def smi(self) -> str:
        if self._smi is None:
            assert self._mol is not None
            self._smi = Chem.MolToSmiles(self._mol)
        return self._smi

    @property
    def mol(self) -> Chem.Mol:
        if self._mol is None:
            assert self._smi is not None
            self._mol = Chem.MolFromSmiles(self._smi)
        return self._mol


class SynthesisEnv3D:
    """3D synthesis environment retaining atom coordinates across reactions."""

    def __init__(self, env_dir: str | Path) -> None:
        self.env_dir = Path(env_dir)
        self.workflow = Workflow(self.env_dir / "workflow.yaml")
        self.protocols: list[Protocol] = self.workflow.protocols
        self.protocol_dict: dict[str, Protocol] = {
            p.name: p for p in self.protocols
        }

        self.blocks: dict[str, list[str]] = {}
        self.block_codes: dict[str, list[str]] = {}
        for fpath in sorted((self.env_dir / "blocks").iterdir()):
            if not fpath.is_file():
                continue
            key = fpath.stem
            lines = fpath.read_text().splitlines()
            smis: list[str] = []
            codes: list[str] = []
            for ln in lines:
                parts = ln.strip().split()
                if len(parts) >= 2:
                    smis.append(parts[0])
                    codes.append(parts[1])
                elif len(parts) == 1:
                    smis.append(parts[0])
                    codes.append(parts[0])
            self.blocks[key] = smis
            self.block_codes[key] = codes
        self.block_types = sorted(self.blocks.keys())
        self.num_block_types = len(self.block_types)

    def new(self) -> MolGraph:
        return MolGraph("")

    def step(self, g: MolGraph, action: RxnAction) -> MolGraph:
        state_info = dict(g.graph)
        state_info["updated"] = True
        if action.action is RxnActionType.FirstBlock:
            assert action.block is not None
            gp = MolGraph(action.block, **state_info)
            gp.mol.AddConformer(Chem.Conformer(gp.mol.GetNumAtoms()))
        elif action.action is RxnActionType.BiRxn:
            assert action.protocol is not None and action.block is not None
            protocol = self.protocol_dict[action.protocol]
            ps = protocol.rxn_forward.forward(
                g.mol, Chem.MolFromSmiles(action.block), strict=True
            )
            if len(ps) != 1:
                raise AssertionError("BiRxn did not yield a unique product")
            refined = self.get_refined_obj(ps[0][0])
            gp = MolGraph(refined, **state_info)
        else:
            raise ValueError(f"Unsupported action: {action.action}")
        return gp

    @staticmethod
    def get_refined_obj(obj: Chem.Mol) -> Chem.Mol:
        """Canonicalize product while transferring prior 3D coords and props."""
        new_obj = Chem.MolFromSmiles(Chem.MolToSmiles(obj))
        if new_obj is None:
            raise AssertionError("Product SMILES could not be sanitized")
        org_conf = obj.GetConformer()
        new_conf = Chem.Conformer(new_obj.GetNumAtoms())
        is_added = (org_conf.GetPositions() == 0.0).all(-1).tolist()
        atom_order = [
            int(x)
            for x in obj.GetProp("_smilesAtomOutputOrder")
            .strip()[1:-1]
            .split(",")
            if x.strip()
        ]
        for new_aidx, org_aidx in enumerate(atom_order):
            if not is_added[org_aidx]:
                org_atom = obj.GetAtomWithIdx(org_aidx)
                new_atom = new_obj.GetAtomWithIdx(new_aidx)
                info = org_atom.GetPropsAsDict()
                for k in ("gen_order", "react_atom_idx"):
                    if k in info:
                        new_atom.SetIntProp(k, int(info[k]))
                new_conf.SetAtomPosition(
                    new_aidx, org_conf.GetAtomPosition(org_aidx)
                )
        new_obj.AddConformer(new_conf)
        return new_obj


class ActionSpace:
    """Uniform action subsampling over a single building-block type."""

    def __init__(
        self,
        num_actions: int,
        sampling_ratio: float,
        min_sampling: int,
        rng: np.random.RandomState,
    ) -> None:
        self.num_actions = max(1, int(num_actions))
        min_s = min(self.num_actions, int(min_sampling))
        self.num_sampling = max(int(self.num_actions * sampling_ratio), min_s)
        self.num_sampling = min(self.num_sampling, self.num_actions)
        self.sampling_ratio = self.num_sampling / self.num_actions
        self.rng = rng

    def sample(self) -> torch.Tensor:
        if self.sampling_ratio < 1.0:
            indices = self.rng.choice(
                self.num_actions, self.num_sampling, replace=False
            )
            indices.sort()
            return torch.from_numpy(indices).to(torch.long)
        return torch.arange(self.num_actions, dtype=torch.long)


@dataclass(frozen=True)
class ActionSubspaceForProtocol:
    """Subsampled block indices and importance weights for one protocol."""

    protocol: str
    subsamples: OrderedDict[str, torch.Tensor]
    weights: torch.Tensor

    @property
    def num_actions(self) -> int:
        return int(self.weights.shape[0])


@dataclass(frozen=True)
class ActionSubspace:
    """Ordered mapping of protocol name -> :class:`ActionSubspaceForProtocol`."""

    subspaces: OrderedDict[str, ActionSubspaceForProtocol]

    def __getitem__(self, protocol: str | int) -> ActionSubspaceForProtocol:
        if isinstance(protocol, int):
            protocol = list(self.subspaces.keys())[protocol]
        return self.subspaces[protocol]


class SubsamplingPolicy:
    """Action-space subsampling across all protocols in :class:`SynthesisEnv3D`."""

    def __init__(
        self,
        env: SynthesisEnv3D,
        sampling_ratio: float = 0.1,
        min_sampling: int = 100,
        device: torch.device | str = "cpu",
        seed: int = 42,
    ) -> None:
        self.protocols = env.protocols
        self.rng = np.random.RandomState(seed)
        self.block_spaces: dict[str, ActionSpace] = {}

        def _is_linker(t: str) -> bool:
            return "-" in t

        n_brick = max(1, sum(not _is_linker(t) for t in env.blocks))
        n_linker = sum(_is_linker(t) for t in env.blocks)
        linker_coeff = max(1.0, n_linker / n_brick) if n_linker > 0 else 1.0

        for btype, blocks in env.blocks.items():
            sr = sampling_ratio / linker_coeff if _is_linker(btype) else sampling_ratio
            self.block_spaces[btype] = ActionSpace(
                len(blocks), sr, min_sampling, self.rng
            )

        dev = torch.device(device)
        self.protocol_weights: dict[str, torch.Tensor] = {}
        for proto in env.protocols:
            w_list: list[float] = []
            for btype in proto.block_types:
                if btype not in self.block_spaces:
                    continue
                sp = self.block_spaces[btype]
                w = math.log(1.0 / max(sp.sampling_ratio, 1e-12))
                w_list.extend([w] * sp.num_sampling)
            self.protocol_weights[proto.name] = torch.tensor(
                w_list, dtype=torch.float32, device=dev
            )

    def sample(self) -> ActionSubspace:
        sub: OrderedDict[str, ActionSubspaceForProtocol] = OrderedDict()
        for proto in self.protocols:
            if proto.action not in (
                RxnActionType.FirstBlock,
                RxnActionType.BiRxn,
            ):
                continue
            s_dict: OrderedDict[str, torch.Tensor] = OrderedDict()
            for btype in proto.block_types:
                if btype in self.block_spaces:
                    s_dict[btype] = self.block_spaces[btype].sample()
            sub[proto.name] = ActionSubspaceForProtocol(
                proto.name, s_dict, self.protocol_weights[proto.name]
            )
        return ActionSubspace(sub)


class SynthesisEnvContext3D:
    """Featurizer bridging :class:`SynthesisEnv3D`, CGFlow embeddings, and RxnFlow."""

    def __init__(
        self,
        env: SynthesisEnv3D,
        num_cond_dim: int = 32,
        ligand_fm_dim: int = 384,
        pocket_fm_dim: int = 384,
        target_ligand_atom_feat: int | None = None,
    ) -> None:
        self.env = env
        self.protocols = env.protocols
        self.protocol_to_idx = {p.name: i for i, p in enumerate(self.protocols)}
        self.num_protocols = len(self.protocols)
        self.firstblock_list = [
            p for p in self.protocols if p.action is RxnActionType.FirstBlock
        ]
        self.birxn_list = [
            p for p in self.protocols if p.action is RxnActionType.BiRxn
        ]

        self.blocks = env.blocks
        self.block_types = env.block_types
        self.num_block_types = env.num_block_types
        self.block_type_to_idx = {
            bt: i for i, bt in enumerate(self.block_types)
        }

        bb_path = env.env_dir / "bb_feature.pt"
        self.block_features: dict[str, tuple[torch.Tensor, torch.Tensor]] = (
            torch.load(bb_path, map_location="cpu", weights_only=False)
        )
        self.block_fp_dim = BLOCK_FP_DIM
        self.block_prop_dim = BLOCK_PROPERTY_DIM

        self.state_types = [p.state_type for p in self.birxn_list]
        self.atom_attr_values: dict[str, list[Any]] = {
            "v": DEFAULT_ATOMS,
            "chi": DEFAULT_ATOM_CHIRAL_TYPES,
            "charge": DEFAULT_ATOM_CHARGE_RANGE,
            "expl_H": DEFAULT_ATOM_EXPL_H_RANGE,
            "aromatic": [True, False],
            "isotope": self.state_types,
        }
        self.atom_attrs = sorted(self.atom_attr_values.keys())
        self.atom_attr_slice = [0] + list(
            np.cumsum([len(self.atom_attr_values[k]) for k in self.atom_attrs])
        )
        self.bond_attr_values = {"type": DEFAULT_BOND_TYPES}
        self.bond_attrs = sorted(self.bond_attr_values.keys())
        self.bond_attr_slice = [0] + list(
            np.cumsum([len(self.bond_attr_values[k]) for k in self.bond_attrs])
        )

        raw_atom_feat = sum(len(v) for v in self.atom_attr_values.values())
        self.ligand_atom_feat = (
            max(raw_atom_feat, target_ligand_atom_feat)
            if target_ligand_atom_feat is not None
            else raw_atom_feat
        )
        self.ligand_fm_dim = ligand_fm_dim
        self.pocket_fm_dim = pocket_fm_dim
        self.num_node_dim = (
            self.ligand_atom_feat + self.ligand_fm_dim + self.pocket_fm_dim
        )
        self.distance_dim = DISTANCE_DIM
        self.num_edge_dim = (
            sum(len(v) for v in self.bond_attr_values.values())
            + self.distance_dim
        )
        self.num_graph_dim = 9
        self.num_cond_dim = num_cond_dim

        self._tmp_pocket_data: dict[str, torch.Tensor] | None = None
        self._tmp_center: torch.Tensor = torch.zeros(3, dtype=torch.float32)

    def set_pocket_embedding(
        self,
        pocket_inv: torch.Tensor,
        pocket_coords: torch.Tensor,
        center: torch.Tensor,
    ) -> None:
        """Cache normalized pocket node embeddings for the current target."""
        x = F.layer_norm(pocket_inv.float().cpu(), (pocket_inv.shape[-1],))
        pos = pocket_coords.float().cpu()
        pad_x = torch.zeros((x.shape[0], self.num_node_dim), dtype=torch.float32)
        pad_x[:, -self.pocket_fm_dim :] = x
        self._tmp_pocket_data = {"x": pad_x, "pos": pos}
        self._tmp_center = center.float().cpu()

    def get_block_data(
        self, block_type: str, block_indices: torch.Tensor | int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        desc, fp = self.block_features[block_type]
        desc, fp = desc[block_indices], fp[block_indices]
        if fp.dim() == 1:
            desc, fp = desc.view(1, -1), fp.view(1, -1)
        type_idx = self.block_type_to_idx[block_type]
        typ = torch.full((fp.shape[0],), type_idx, dtype=torch.long)
        return typ, desc, fp

    def action_index_to_rxn_action(
        self, aidx: tuple[int, int, int]
    ) -> RxnAction:
        protocol_idx, block_type_idx, block_idx = aidx
        proto = self.protocols[protocol_idx]
        btype = proto.block_types[block_type_idx]
        block = self.blocks[btype][block_idx]
        return RxnAction(proto.action, proto.name, block, btype, block_idx)

    @staticmethod
    def get_obj_features(obj: Chem.Mol) -> torch.Tensor:
        if obj.GetNumAtoms() == 0:
            return torch.zeros((9,), dtype=torch.float32)
        descs = [
            rdMolDescriptors.CalcExactMolWt(obj) / 100.0,
            rdMolDescriptors.CalcNumHeavyAtoms(obj) / 10.0,
            rdMolDescriptors.CalcNumHBA(obj) / 10.0,
            rdMolDescriptors.CalcNumHBD(obj) / 10.0,
            rdMolDescriptors.CalcNumRotatableBonds(obj) / 10.0,
            rdMolDescriptors.CalcNumAromaticRings(obj) / 10.0,
            rdMolDescriptors.CalcNumAliphaticRings(obj) / 10.0,
            rdMolDescriptors.CalcTPSA(obj) / 100.0,
            Crippen.MolLogP(obj) / 10.0,
        ]
        return torch.tensor(descs, dtype=torch.float32)

    def create_masks(self, g: MolGraph) -> torch.Tensor:
        mol = g.mol
        is_last = bool(g.graph.get("is_last_step", False))
        mask_dict = {p.name: False for p in self.protocols}
        if mol.GetNumAtoms() == 0:
            for p in self.firstblock_list:
                if any(b in self.blocks and len(self.blocks[b]) > 0 for b in p.block_types):
                    mask_dict[p.name] = True
        else:
            conn = [
                int(a.GetIsotope())
                for a in mol.GetAtoms()
                if a.GetSymbol() == "*"
            ]
            if len(conn) == 1:
                pat = conn[0]
                for p in self.birxn_list:
                    if is_last and "linker" in p.name:
                        continue
                    if pat == p.state_type and any(
                        b in self.blocks and len(self.blocks[b]) > 0
                        for b in p.block_types
                    ):
                        mask_dict[p.name] = True
        return torch.tensor(
            [mask_dict[p.name] for p in self.protocols], dtype=torch.bool
        )

    @staticmethod
    def setup_graph(g: MolGraph) -> None:
        if g.is_setup:
            return
        obj = g.mol
        if obj.GetNumAtoms() > 0 and obj.GetNumConformers() > 0:
            pose = np.asarray(obj.GetConformer().GetPositions(), dtype=np.float32)
        else:
            pose = np.zeros((obj.GetNumAtoms(), 3), dtype=np.float32)
        for a in obj.GetAtoms():
            aid = a.GetIdx()
            g.add_node(
                aid,
                v=a.GetSymbol(),
                pos=pose[aid],
                atomic_number=a.GetAtomicNum(),
                chi=a.GetChiralTag(),
                charge=a.GetFormalCharge(),
                aromatic=a.GetIsAromatic(),
                expl_H=a.GetNumExplicitHs(),
                isotope=int(a.GetIsotope()),
            )
        for b in obj.GetBonds():
            g.add_edge(
                b.GetBeginAtomIdx(), b.GetEndAtomIdx(), type=b.GetBondType()
            )
        g.is_setup = True

    def graph_to_data(self, g: MolGraph) -> gd.Data:
        self.setup_graph(g)
        if self._tmp_pocket_data is None:
            raise RuntimeError("Call set_pocket_embedding() before graph_to_data().")

        if len(g.nodes) == 0:
            lig_x = torch.zeros((1, self.num_node_dim), dtype=torch.float32)
            lig_x[0, 0] = 1.0
            lig_pos = torch.zeros((1, 3), dtype=torch.float32)
            l2l_ei = torch.zeros((2, 0), dtype=torch.long)
            l2l_ea = torch.zeros((0, self.num_edge_dim), dtype=torch.float32)
            graph_attr = torch.zeros((self.num_graph_dim,), dtype=torch.float32)
        else:
            lig_x = torch.zeros(
                (len(g.nodes), self.num_node_dim), dtype=torch.float32
            )
            lig_pos = torch.zeros((len(g.nodes), 3), dtype=torch.float32)
            for i, n in enumerate(g.nodes):
                ad = g.nodes[n]
                for k, sl in zip(
                    self.atom_attrs, self.atom_attr_slice, strict=False
                ):
                    vals = self.atom_attr_values[k]
                    idx = vals.index(ad[k]) if (k in ad and ad[k] in vals) else 0
                    lig_x[i, sl + idx] = 1.0
                if ad["v"] != "*":
                    lig_pos[i] = (
                        torch.from_numpy(ad["pos"]).float()
                        - self._tmp_center.view(1, 3)
                    )
            if "x_inv" in g.graph:
                x_fm = torch.from_numpy(g.graph["x_inv"]).float()
                x_fm = F.layer_norm(x_fm, (x_fm.shape[-1],))
                s = self.ligand_atom_feat
                lig_x[:, s : s + self.ligand_fm_dim] = x_fm

            if len(g.edges) > 0:
                l2l_ei = (
                    torch.tensor(
                        [e for i, j in g.edges for e in [(i, j), (j, i)]],
                        dtype=torch.long,
                    )
                    .view(-1, 2)
                    .T
                )
                l2l_ea = torch.zeros(
                    (len(g.edges) * 2, self.num_edge_dim), dtype=torch.float32
                )
                for i, e in enumerate(g.edges):
                    ad = g.edges[e]
                    for k, sl in zip(
                        self.bond_attrs, self.bond_attr_slice, strict=False
                    ):
                        vals = self.bond_attr_values[k]
                        idx = vals.index(ad[k]) if ad[k] in vals else 0
                        l2l_ea[i * 2, sl + idx] = 1.0
                        l2l_ea[i * 2 + 1, sl + idx] = 1.0
            else:
                l2l_ei = torch.zeros((2, 0), dtype=torch.long)
                l2l_ea = torch.zeros(
                    (0, self.num_edge_dim), dtype=torch.float32
                )
            graph_attr = self.get_obj_features(g.mol)

        poc_x = self._tmp_pocket_data["x"]
        poc_pos = self._tmp_pocket_data["pos"]
        n_lig = lig_pos.size(0)
        n_poc = poc_pos.size(0)
        u = torch.arange(n_lig).repeat_interleave(n_poc)
        v = torch.arange(n_lig, n_lig + n_poc).repeat(n_lig)
        p2l_ei = torch.stack([v, u])
        p2l_ea = torch.zeros((u.shape[0], self.num_edge_dim), dtype=torch.float32)

        x = torch.cat([lig_x, poc_x], dim=0)
        pos = torch.cat([lig_pos, poc_pos], dim=0)
        edge_index = torch.cat([l2l_ei, p2l_ei], dim=1)
        edge_attr = torch.cat([l2l_ea, p2l_ea], dim=0)

        src, dst = edge_index
        dist = torch.norm(pos[dst] - pos[src], dim=-1)
        edge_attr[:, -self.distance_dim :] = distance_rbf(
            dist, d_count=self.distance_dim
        )

        return gd.Data(
            x=x,
            pos=pos,
            edge_index=edge_index,
            edge_attr=edge_attr,
            graph_attr=graph_attr.reshape(1, -1),
            protocol_mask=self.create_masks(g).reshape(1, -1),
        )
