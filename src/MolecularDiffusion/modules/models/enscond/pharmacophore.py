"""SMARTS pharmacophore extraction and directional features for EnsCond.

Ported from upstream ``enscondflow/util/rdkit/pharmacophore.py`` and
``defs/pharmacophore.fdef`` (MIT, commit ``5d557afd6187``).
The SMARTS definitions are inlined via ``BuildFeatureFactoryFromString`` so no
external ``.fdef`` file lookup is required at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import ChemicalFeatures

# Verbatim SMARTS feature definitions from `defs/pharmacophore.fdef`
# (6 families in order: Aromatic, Donor, Acceptor, Cation, Anion, Hydrophobe).
PHARMACOPHORE_FDEF = "\n".join(
    [
        "# SMARTS definitions for pharmacophore features",
        "# Modified from https://github.com/coleygroup/shepherd-score/blob/main/shepherd_score/pharm_utils/smarts_features.fdef",
        "",
        "# *** Aromatic -- from SHEPHERD ***",
        "",
        "AtomType AromR4 [a;r4,!R1&r3]",
        "DefineFeature Arom4 [{AromR4}]1:[{AromR4}]:[{AromR4}]:[{AromR4}]:1",
        " Family Aromatic",
        " Weights 1,1,1,1",
        "EndFeature",
        "AtomType AromR5 [a;r5,!R1&r4,!R1&r3]",
        "DefineFeature Arom5 "
        "[{AromR5}]1:[{AromR5}]:[{AromR5}]:[{AromR5}]:[{AromR5}]:1",
        " Family Aromatic",
        " Weights 1,1,1,1,1",
        "EndFeature",
        "AtomType AromR6 [a;r6,!R1&r5,!R1&r4,!R1&r3]",
        "DefineFeature Arom6 "
        "[{AromR6}]1:[{AromR6}]:[{AromR6}]:[{AromR6}]:[{AromR6}]:[{AromR6}]:1",
        " Family Aromatic",
        " Weights 1,1,1,1,1,1",
        "EndFeature",
        "AtomType AromR7 [a;r7,!R1&r6,!R1&r5,!R1&r4,!R1&r3]",
        "DefineFeature Arom7 "
        "[{AromR7}]1:[{AromR7}]:[{AromR7}]:[{AromR7}]:"
        "[{AromR7}]:[{AromR7}]:[{AromR7}]:1",
        " Family Aromatic",
        " Weights 1,1,1,1,1,1,1",
        "EndFeature",
        "AtomType AromR8 [a;r8,!R1&r7,!R1&r6,!R1&r5,!R1&r4,!R1&r3]",
        "DefineFeature Arom8 "
        "[{AromR8}]1:[{AromR8}]:[{AromR8}]:[{AromR8}]:"
        "[{AromR8}]:[{AromR8}]:[{AromR8}]:[{AromR8}]:1",
        " Family Aromatic",
        " Weights 1,1,1,1,1,1,1,1",
        "EndFeature",
        "",
        "",
        "# *** HBD ***",
        "",
        "DefineFeature N_HBD [#7!H0&!$(N-[SX4](=O)(=O)[CX4](F)(F)F)]",
        "  Family Donor",
        "  Weights 1",
        "EndFeature",
        "DefineFeature O_HBD [#8!H0&!$([OH][C,S,P]=O)]",
        "  Family Donor",
        "  Weights 1",
        "EndFeature",
        "DefineFeature S_HBD [#16!H0]",
        "  Family Donor",
        "  Weights 1",
        "EndFeature",
        "# from rdkit",
        "DefineFeature ChalcDonor [O,S;H1;+0]",
        "  Family Donor",
        "  Weights 1",
        "EndFeature",
        "",
        "",
        "# *** HBA ***",
        "",
        "AtomType N_HBA "
        "[#7&!$([nX3])&!$([NX3]-*=[!#6])&!$([NX3]-[a])&!$([NX4])"
        "&!$(N=C([C,N])N)]",
        "AtomType O_HBA [$([O])&!$([OX2](C)C=O)&!$(*(~a)~a)]",
        "AtomType ChalcAcceptor [O;H0;v2;!$(O=N-*)]",
        "Atomtype ChalcAcceptor [O;-;!$(*-N=O)]",
        "Atomtype ChalcAcceptor [o;+0]",
        "AtomType Hydroxyl [O;H1;v2]",
        "DefineFeature HBA [{Hydroxyl},{ChalcAcceptor},{O_HBA},{N_HBA}]",
        "  Family Acceptor",
        "  Weights 1",
        "EndFeature",
        "",
        "",
        "# *** Cations // Positive Ionizable ***",
        "",
        "DefineFeature N_positive "
        "[$([NX3+]([CX4])([CX4,#1])[CX4,#1])&!$([NX3]-*=[!#6])]",
        "  Family Cation",
        "  Weights 1",
        "EndFeature",
        "DefineFeature amidino_positive1 [CX3](=[N+])(-N)[!N]",
        "  Family Cation",
        "  Weights 1,1,1,1",
        "EndFeature",
        "DefineFeature amidino_positive2 [CX3](=N)(-[N+])[!N]",
        "  Family Cation",
        "  Weights 1,1,1,1",
        "EndFeature",
        "DefineFeature guanidino_positive1 [N+]=[CX3](N)-N",
        "  Family Cation",
        "  Weights 1,1,1,1",
        "EndFeature",
        "DefineFeature guanidino_positive2 N=[CX3+](N)-N",
        "  Family Cation",
        "  Weights 1,1,1,1",
        "EndFeature",
        "DefineFeature guanidino_positive3 N=[CX3]([N+])-N",
        "  Family Cation",
        "  Weights 1,1,1,1",
        "EndFeature",
        "DefineFeature charged_positive [$([+,+2,+3])&!$(*[-,-2,-3])]",
        "  Family Cation",
        "  Weights 1",
        "EndFeature",
        "",
        "",
        "# *** Anion // Negative ionizable ***",
        "",
        "DefineFeature tetrazole_negative c1nn[nH1]n1",
        "  Family Anion",
        "  Weights 1,1,1,1,1",
        "EndFeature",
        "DefineFeature SP_v4_negative [$([SX4,PX4](=O)(=O)[O-])](=O)(=O)[O-]",
        "  Family Anion",
        "  Weights 1,1,1,1",
        "EndFeature",
        "DefineFeature CSP_v3_negative [$([CX3,SX3,PX3](=O)[O-])](=O)[O-]",
        "  Family Anion",
        "  Weights 1,1,1",
        "EndFeature",
        "DefineFeature charged_negative [$([-,-2,-3])&!$(*[+,+2,+3])]",
        "  Family Anion",
        "  Weights 1",
        "EndFeature",
        "",
        "",
        "# *** Hydrophobic ***",
        "",
        "DefineFeature hyd_1 "
        "[$([CH3X4,CH2X3,CH1X2])&!$(**[CH3X4,CH2X3,CH1X2])"
        "&!$([#6]~[#7,#8,#9])]",
        "  Family Hydrophobe",
        "  Weights 1",
        "EndFeature",
        "DefineFeature hyd_2a "
        "[$(*([CH3X4,CH2X3,CH1X2])[CH3X4,CH2X3,CH1X2])"
        "&!$(*([CH3X4,CH2X3,CH1X2])([CH3X4,CH2X3,CH1X2])"
        "[CH3X4,CH2X3,CH1X2])]([CH3X4,CH2X3,CH1X2])[CH3X4,CH2X3,CH1X2]",
        "  Family Hydrophobe",
        "  Weights 1,1,1",
        "EndFeature",
        "DefineFeature hyd_2b "
        "*([CH3X4,CH2X3,CH1X2])([CH3X4,CH2X3,CH1X2])[CH3X4,CH2X3,CH1X2]",
        "  Family Hydrophobe",
        "  Weights 1,1,1,1",
        "EndFeature",
        "DefineFeature hyd_3 "
        "[CH2X4,CH1X3,CH0X2;!$([#6]~[#7,#8,#9])]~"
        "[CH3X4,CH2X3,CH1X2;!$([#6]~[#7,#8,#9])]",
        "  Family Hydrophobe",
        "  Weights 1,1",
        "EndFeature",
        "DefineFeature hyd_4 "
        "[$([CH2X4,CH1X3,CH0X2]~[$([!#1]);!$([CH2X4,CH1X3,CH0X2])])]~"
        "[CH2X4,CH1X3,CH0X2]~[CH2X4,CH1X3,CH0X2]",
        "  Family Hydrophobe",
        "  Weights 1,1,1",
        "EndFeature",
        "DefineFeature hyd_5 "
        "[$([CH2X4,CH1X3,CH0X2]~[CH2X4,CH1X3,CH0X2]~"
        "[$([CH2X4,CH1X3,CH0X2]~[$([!#1]);!$([CH2X4,CH1X3,CH0X2])])])]~"
        "[CH2X4,CH1X3,CH0X2]~[CH2X4,CH1X3,CH0X2]~[CH2X4,CH1X3,CH0X2]",
        "  Family Hydrophobe",
        "  Weights 1,1,1,1",
        "EndFeature",
        "DefineFeature S_hyd [$([S]~[#6])&!$(S~[!#6])]",
        "  Family Hydrophobe",
        "  Weights 1",
        "EndFeature",
        "DefineFeature halogen_hyd [Br,I;$(*-[#6])]",
        "  Family Hydrophobe",
        "  Weights 1",
        "EndFeature",
        "",
    ]
)


@dataclass
class PharmacophoreFeature:
    """Single detected SMARTS pharmacophore point with optional direction."""

    type: int
    position: np.ndarray
    atom_ids: tuple[int, ...]
    direction: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.direction is None:
            self.direction = np.zeros(3, dtype=np.float64)


class _PharmacophoreFinder:
    """SMARTS pharmacophore feature detector (`rdkit/pharmacophore.py`)."""

    _feature_factory = ChemicalFeatures.BuildFeatureFactoryFromString(
        PHARMACOPHORE_FDEF
    )

    @staticmethod
    def get_vocab_size() -> int:
        """Return number of pharmacophore families (6 in default fdef)."""
        return len(_PharmacophoreFinder.get_feature_vocab())

    @staticmethod
    def get_feature_vocab() -> list[str]:
        """Return ordered pharmacophore family names."""
        return list(_PharmacophoreFinder._feature_factory.GetFeatureFamilies())

    @staticmethod
    def get_feature_index(feature: str) -> int:
        """Return 0-based family index for ``feature``."""
        feat_idx_map = {
            feat: idx
            for idx, feat in enumerate(
                _PharmacophoreFinder.get_feature_vocab()
            )
        }
        return feat_idx_map[feature]

    @staticmethod
    def get_feature_name(feat_idx: int) -> str:
        """Return family name for ``feat_idx``."""
        features = _PharmacophoreFinder.get_feature_vocab()
        if feat_idx >= len(features):
            msg = (
                f"Tried to access feature index {feat_idx} with only "
                f"{len(features)} features."
            )
            raise RuntimeError(msg)
        return features[feat_idx]

    @staticmethod
    def run_mol(
        mol: Chem.rdchem.Mol, conf_idx: int | None = None
    ) -> list[PharmacophoreFeature]:
        """Extract centroid pharmacophore features on ``mol``."""
        cid = -1 if conf_idx is None else conf_idx
        feats = _PharmacophoreFinder._feature_factory.GetFeaturesForMol(
            mol, confId=cid
        )
        results: list[PharmacophoreFeature] = []
        for feature in feats:
            pos = feature.GetPos()
            results.append(
                PharmacophoreFeature(
                    type=_PharmacophoreFinder.get_feature_index(
                        feature.GetFamily()
                    ),
                    position=np.array([pos.x, pos.y, pos.z], dtype=np.float64),
                    atom_ids=tuple(int(a) for a in feature.GetAtomIds()),
                )
            )
        return results

    @staticmethod
    def build_heavy_to_full_map(
        mol_with_hs: Chem.rdchem.Mol,
    ) -> dict[int, int]:
        """Map heavy-atom indices (after H removal) to full-mol indices."""
        mapping: dict[int, int] = {}
        heavy_idx = 0
        for i in range(mol_with_hs.GetNumAtoms()):
            if mol_with_hs.GetAtomWithIdx(i).GetAtomicNum() != 1:
                mapping[heavy_idx] = i
                heavy_idx += 1
        return mapping

    @staticmethod
    def expand_donor_directions(
        mol_with_hs: Chem.rdchem.Mol,
        heavy_to_full: dict[int, int],
        features: list[PharmacophoreFeature],
        conf_idx: int = -1,
    ) -> list[PharmacophoreFeature]:
        """Expand each donor into one feature per bonded H with unit vector."""
        donor_type_idx = _PharmacophoreFinder.get_feature_index("Donor")
        has_explicit_hs = (
            mol_with_hs.GetNumAtoms() > mol_with_hs.GetNumHeavyAtoms()
        )
        if not has_explicit_hs:
            if any(a.GetTotalNumHs() > 0 for a in mol_with_hs.GetAtoms()):
                msg = (
                    "expand_donor_directions requires a mol with explicit Hs. "
                    "Pass the original embedded mol before removing Hs."
                )
                raise ValueError(msg)
            return list(features)

        conf = mol_with_hs.GetConformer(conf_idx)
        expanded: list[PharmacophoreFeature] = []
        for feat in features:
            if feat.type != donor_type_idx:
                expanded.append(feat)
                continue

            h_atoms: list[tuple[int, int]] = []
            for heavy_idx in feat.atom_ids:
                full_idx = heavy_to_full.get(heavy_idx)
                if full_idx is None:
                    continue
                atom = mol_with_hs.GetAtomWithIdx(full_idx)
                for neighbor in atom.GetNeighbors():
                    if neighbor.GetAtomicNum() == 1:
                        h_atoms.append((full_idx, neighbor.GetIdx()))

            if not h_atoms:
                expanded.append(feat)
                continue

            for heavy_full_idx, h_full_idx in h_atoms:
                heavy_pos = np.array(
                    conf.GetAtomPosition(heavy_full_idx), dtype=np.float64
                )
                h_pos = np.array(
                    conf.GetAtomPosition(h_full_idx), dtype=np.float64
                )
                direction = h_pos - heavy_pos
                norm = float(np.linalg.norm(direction))
                if norm > 1e-8:  # noqa: PLR2004
                    direction = direction / norm
                expanded.append(
                    PharmacophoreFeature(
                        type=feat.type,
                        position=feat.position.copy(),
                        atom_ids=feat.atom_ids,
                        direction=direction,
                    )
                )
        return expanded

    @staticmethod
    def expand_aromatic_directions(
        mol: Chem.rdchem.Mol,
        features: list[PharmacophoreFeature],
        conf_idx: int = -1,
    ) -> list[PharmacophoreFeature]:
        """Set direction vectors for aromatic features to the ring normal."""
        aromatic_type_idx = _PharmacophoreFinder.get_feature_index("Aromatic")
        conf = mol.GetConformer(conf_idx)
        expanded: list[PharmacophoreFeature] = []
        for feat in features:
            if feat.type != aromatic_type_idx or len(feat.atom_ids) < 3:  # noqa: PLR2004
                expanded.append(feat)
                continue
            positions = np.array(
                [list(conf.GetAtomPosition(idx)) for idx in feat.atom_ids],
                dtype=np.float64,
            )
            v1 = positions[1] - positions[0]
            v2 = positions[2] - positions[0]
            normal = np.cross(v1, v2)
            norm = float(np.linalg.norm(normal))
            if norm > 1e-8:  # noqa: PLR2004
                normal = normal / norm
            expanded.append(
                PharmacophoreFeature(
                    type=feat.type,
                    position=feat.position.copy(),
                    atom_ids=feat.atom_ids,
                    direction=normal,
                )
            )
        return expanded


PharmacophoreFinder = _PharmacophoreFinder()
