"""``hetero_v2`` dynamics (``lddm_CDBB.ckpt``).

Ported from ``lddm/model/dynamics.py`` (``DynamicsHetero``), b561661d. It
differs from :mod:`.dynamics_v1` in how features reach the edges: bond and
no-bond embeddings are ``(s, V)`` pairs (``ligand_nobond_s``/``_v``), node
features are appended to the edges only when ``add_node_features_to_edges``,
and the self-conditioning input can hide the logits behind one-hot argmaxes
(``hide_uncertainty_sc``). The GNN itself is v1's.
"""

from __future__ import annotations

import random
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from .dynamics_v1 import (
    Pred,
    hetero_adjacency,
    not_ported,
    symmetrize_edge_features,
)
from .gvp import (
    GVPModel,
    ensure_tuple,
    normalize,
    scalar_cat,
    tuple_cat,
    tuple_index,
    tuple_sum,
    vector_cat,
)
from .utils import RBFEmbedding, cycle_counts, edge_lookup


class DynamicsHeteroV2(nn.Module):
    """Ligand-pocket network of ``lddm_CDBB.ckpt``."""

    def __init__(  # noqa: PLR0913, PLR0912, PLR0915
        self,
        atom_nf: int,
        residue_nf: tuple[int, int],
        bond_nf: int,
        pocket_bond_nf: int,
        no_bond_idx: int = 0,
        *,
        num_rbf_time: int | None = 16,
        model_params: dict[str, Any],
        edge_cutoff_ligand: float | None = None,
        edge_cutoff_pocket: float | None = 10.0,
        edge_cutoff_interaction: float | None = 10.0,
        add_cycle_counts: bool = True,
        reflection_equiv: bool = False,
        d_max: float | None = None,
        num_rbf_dist: int | None = None,
        self_conditioning: bool = True,
        hide_uncertainty_sc: bool = False,
        predict_confidence: bool = True,
        enable_masked_modeling: bool = True,
        add_node_features_to_edges: bool = True,
        uncertainty_act: Any = torch.exp,
        augment_ligand_sc: bool = False,
        add_all_atom_diff: bool = False,
        add_spectral_feat: bool = False,
        **_unused: Any,
    ) -> None:
        super().__init__()
        if augment_ligand_sc:
            raise not_ported("augment_ligand_sc")
        if add_all_atom_diff:
            raise not_ported("add_all_atom_diff")
        if add_spectral_feat:
            raise not_ported("spectral_feat")
        self.cutoffs = (
            edge_cutoff_ligand,
            edge_cutoff_pocket,
            edge_cutoff_interaction,
        )
        self.bond_nf = bond_nf
        self.no_bond_idx = no_bond_idx
        self.predict_confidence = predict_confidence
        self.add_cycle_counts = add_cycle_counts
        self.self_conditioning = self_conditioning
        self.hide_uncertainty_sc = hide_uncertainty_sc
        self.reflection_equiv = reflection_equiv
        self.enable_masked_modeling = enable_masked_modeling
        self.add_node_features_to_edges = add_node_features_to_edges
        self.uncertainty_act = uncertainty_act

        node_h = tuple(model_params["node_h_dim"])
        edge_h = tuple(model_params["edge_h_dim"])
        self.atom_out_dim = (atom_nf, 1)
        if predict_confidence:
            self.atom_out_dim = tuple_sum(self.atom_out_dim, (1, 0))
        self.residue_out_dim = (0, 0)
        self.edge_out_dim = (bond_nf, 0)
        edge_lig_pre_sym = (edge_h[0], 0)

        atom_in = (atom_nf, 0)
        residue_in = tuple(residue_nf)
        if add_cycle_counts:
            atom_in = tuple_sum(atom_in, (3, 0))
        if enable_masked_modeling:
            atom_in = tuple_sum(atom_in, (2, 0))

        self.time_dim = num_rbf_time if num_rbf_time is not None else 1
        if num_rbf_time is None:
            self.time_embedder: Any = lambda t: t.view(t.size(0), 1)
        else:
            self.time_embedder = RBFEmbedding(0.0, 1.0, self.time_dim)
        atom_in = tuple_sum(atom_in, (self.time_dim, 0))
        residue_in = tuple_sum(residue_in, (self.time_dim, 0))

        edge_lig_data = (bond_nf, 0)
        if enable_masked_modeling:
            edge_lig_data = tuple_sum(edge_lig_data, (1, 0))
        edge_pocket_data = (pocket_bond_nf, 0)

        if self_conditioning:
            self.atom_sc_dims = (
                self.atom_out_dim[0]
                - int(predict_confidence and hide_uncertainty_sc),
                self.atom_out_dim[1],
            )
            atom_in = tuple_sum(atom_in, self.atom_sc_dims)
            self.residue_sc_dims = self.residue_out_dim
            residue_in = tuple_sum(residue_in, self.residue_sc_dims)
            self.edge_sc_dims = self.edge_out_dim
            edge_lig_data = tuple_sum(edge_lig_data, self.edge_sc_dims)
            self.prev_ligand: Pred | None = None

        self.num_rbf = num_rbf_dist
        dist_dim = 1 if num_rbf_dist is None else num_rbf_dist
        if num_rbf_dist is None:
            self.distance_embedder: Any = lambda d: d.view(d.size(0), 1)
        else:
            self.distance_embedder = RBFEmbedding(0.0, d_max, num_rbf_dist)

        edge_lig_in = tuple_sum(
            edge_lig_data, (dist_dim, 1 if reflection_equiv else 2)
        )
        edge_pocket_in = tuple_sum(edge_pocket_data, (dist_dim, 1))
        edge_inter_in = (dist_dim, 1)
        if add_node_features_to_edges:
            edge_lig_in = tuple_sum(edge_lig_in, atom_in, atom_in)
            edge_pocket_in = tuple_sum(edge_pocket_in, residue_in, residue_in)
            edge_inter_in = tuple_sum(edge_inter_in, atom_in, residue_in)

        self.ligand_nobond_s = nn.Parameter(torch.zeros(edge_lig_data[0]))
        # frozen: a trainable vector would break equivariance
        self.ligand_nobond_v = nn.Parameter(
            torch.zeros(edge_lig_data[1], 3), requires_grad=False
        )
        self.pocket_nobond_s = nn.Parameter(torch.zeros(edge_pocket_data[0]))
        self.pocket_nobond_v = nn.Parameter(
            torch.zeros(edge_pocket_data[1], 3), requires_grad=False
        )

        self.net = GVPModel(
            node_in_dim_ligand=atom_in,
            node_in_dim_pocket=residue_in,
            edge_in_dim_ligand=edge_lig_in,
            edge_in_dim_pocket=edge_pocket_in,
            edge_in_dim_interaction=edge_inter_in,
            node_h_dim_ligand=node_h,
            node_h_dim_pocket=node_h,
            edge_h_dim_ligand=edge_h,
            edge_h_dim_pocket=edge_h,
            edge_h_dim_interaction=edge_h,
            node_out_dim_ligand=self.atom_out_dim,
            node_out_dim_pocket=self.residue_out_dim,
            edge_out_dim_ligand=edge_lig_pre_sym,
            edge_out_dim_pocket=None,
            edge_out_dim_interaction=None,
            num_layers=model_params["n_layers"],
            drop_rate=model_params["dropout"],
            vector_gate=model_params["vector_gate"],
            update_edge_attr=True,
        )
        self.edge_decoder = nn.Sequential(
            nn.Linear(edge_lig_pre_sym[0], edge_lig_pre_sym[0]),
            nn.SiLU(),
            nn.Linear(edge_lig_pre_sym[0], self.edge_out_dim[0]),
        )

    # -- self-conditioning ------------------------------------------------ #
    def make_sc_input(
        self,
        h_atoms: torch.Tensor,
        e_atoms: torch.Tensor,
        h_residues: torch.Tensor,
        e_residues: torch.Tensor,
        pred_ligand: Pred | None = None,
    ) -> tuple:
        """Concatenate the previous prediction (or zeros) onto the inputs."""
        if pred_ligand is None:
            h_sc = (
                h_atoms.new_zeros(len(h_atoms), self.atom_sc_dims[0]),
                h_atoms.new_zeros(len(h_atoms), self.atom_sc_dims[1], 3),
            )
            e_sc: Any = (
                e_atoms.new_zeros(len(e_atoms), self.edge_sc_dims[0]),
                e_atoms.new_zeros(len(e_atoms), self.edge_sc_dims[1], 3),
            )
        else:
            scal = pred_ligand["logits_h"]
            if self.hide_uncertainty_sc:
                scal = F.one_hot(
                    scal.argmax(-1), num_classes=scal.size(-1)
                ).to(scal.dtype)
            if self.predict_confidence and not self.hide_uncertainty_sc:
                scal = torch.cat(
                    [scal, pred_ligand["uncertainty_vel"].unsqueeze(1)], dim=-1
                )
            h_sc = (scal, pred_ligand["vel"].unsqueeze(1))
            e_sc = pred_ligand["logits_e"]
            if self.hide_uncertainty_sc:
                e_sc = F.one_hot(
                    e_sc.argmax(-1), num_classes=e_sc.size(-1)
                ).to(e_sc.dtype)

        h_atoms_out = (torch.cat([h_atoms, h_sc[0]], dim=-1), h_sc[1])
        if isinstance(e_sc, tuple):
            e_out: Any = (torch.cat([e_atoms, e_sc[0]], dim=-1), e_sc[1])
        else:
            e_out = torch.cat([e_atoms, e_sc], dim=-1)
        return h_atoms_out, e_out, h_residues, e_residues

    def forward(  # noqa: PLR0913
        self,
        x_atoms: torch.Tensor,
        h_atoms: torch.Tensor,
        mask_atoms: torch.Tensor,
        pocket: dict[str, torch.Tensor],
        t: torch.Tensor,
        bonds_ligand: tuple[torch.Tensor, torch.Tensor],
        sc_transform: Any = None,  # noqa: ARG002
        known_x: torch.Tensor | None = None,
        known_h: torch.Tensor | None = None,
        known_e: torch.Tensor | None = None,
    ) -> tuple[Pred, dict]:
        """Self-conditioning as in Chen & Hinton (arXiv:2208.04202)."""
        e_atoms = bonds_ligand[1]
        h_residues = pocket["one_hot"]
        e_residues = pocket["bond_one_hot"]

        if self.self_conditioning:
            if not self.training and t.min() > 0.0:
                assert t.min() == t.max(), "sampling needs one time per call"
                assert self.prev_ligand is not None
            elif self.training and random.random() > 0.5:  # noqa: S311, PLR2004
                with torch.no_grad():
                    h_t, e_t, hr_t, er_t = self.make_sc_input(
                        h_atoms, e_atoms, h_residues, e_residues, None
                    )
                    self.prev_ligand, _ = self._forward(
                        x_atoms, h_t, mask_atoms, bonds_ligand[0], e_t,
                        pocket["x"], hr_t, pocket["mask"], pocket["bonds"],
                        er_t, pocket, t, known_x, known_h, known_e,
                    )  # fmt: skip
            else:
                self.prev_ligand = None
            h_atoms, e_atoms, h_residues, e_residues = self.make_sc_input(
                h_atoms, e_atoms, h_residues, e_residues, self.prev_ligand
            )

        pred_ligand, pred_residues = self._forward(
            x_atoms, h_atoms, mask_atoms, bonds_ligand[0], e_atoms,
            pocket["x"], h_residues, pocket["mask"], pocket["bonds"],
            e_residues, pocket, t, known_x, known_h, known_e,
        )  # fmt: skip

        if self.self_conditioning and not self.training:
            self.prev_ligand = {k: v.clone() for k, v in pred_ligand.items()}
        return pred_ligand, pred_residues

    def _compute_extra_features(
        self, batch_mask: torch.Tensor, edge_indices: torch.Tensor
    ) -> torch.Tensor:
        feat = torch.zeros(len(batch_mask), 0, device=batch_mask.device)
        if not self.add_cycle_counts:
            return feat
        n = len(batch_mask)
        adj = torch.zeros(n, n, dtype=torch.bool, device=batch_mask.device)
        adj[edge_indices[0], edge_indices[1]] = True
        adj = adj | adj.T
        cyc = cycle_counts(adj.float())
        cyc[cyc > 10] = 10  # noqa: PLR2004
        return torch.cat([feat, cyc], dim=-1)

    def _forward(  # noqa: PLR0913
        self,
        x_atoms: torch.Tensor,
        h_atoms: Any,
        mask_atoms: torch.Tensor,
        lig_bond_idx: torch.Tensor,
        lig_bond_feat: Any,
        x_res: torch.Tensor,
        h_res: Any,
        mask_res: torch.Tensor,
        pocket_bond_idx: torch.Tensor,
        pocket_bond_feat: Any,
        pocket: dict[str, torch.Tensor],
        t: torch.Tensor,
        known_x: torch.Tensor | None,
        known_h: torch.Tensor | None,
        known_e: torch.Tensor | None,
    ) -> tuple[Pred, dict]:
        h_atoms = ensure_tuple(h_atoms)
        h_res = ensure_tuple(h_res)
        lig_bond_feat = ensure_tuple(lig_bond_feat)
        pocket_bond_feat = ensure_tuple(pocket_bond_feat)
        h_res = vector_cat(h_res, pocket["v"])

        if self.enable_masked_modeling:
            h_atoms = scalar_cat(
                h_atoms,
                known_x.float().unsqueeze(-1),
                known_h.float().unsqueeze(-1),
            )
            lig_bond_feat = scalar_cat(
                lig_bond_feat, known_e.float().unsqueeze(-1)
            )

        t_emb = self.time_embedder(t.squeeze(-1))
        h_atoms = (
            torch.cat([h_atoms[0], t_emb[mask_atoms]], dim=1),
            h_atoms[1],
        )
        h_res = (torch.cat([h_res[0], t_emb[mask_res]], dim=1), h_res[1])

        # NB: assumes the bond type is encoded first in the scalar feature
        exists = (
            lig_bond_feat[0][:, : self.bond_nf].argmax(-1) != self.no_bond_idx
        )
        extra = self._compute_extra_features(
            mask_atoms, lig_bond_idx[:, exists]
        )
        h_atoms = scalar_cat(h_atoms, extra)

        lig_edge_idx, lig_edge_types = self.expand_bonds(
            lig_bond_idx, lig_bond_feat
        )
        pocket_edge_idx, pocket_edge_types = self.expand_bonds(
            pocket_bond_idx, pocket_bond_feat
        )
        edge_index, edge_attr = self.get_edges(
            x_atoms, h_atoms, mask_atoms, lig_edge_idx, lig_edge_types,
            x_res, h_res, mask_res, pocket["v"], pocket_edge_idx,
            pocket_edge_types,
        )  # fmt: skip

        out_node, out_edge = self.net(
            {"ligand": h_atoms, "pocket": h_res},
            {"ligand": mask_atoms, "pocket": mask_res},
            edge_index,
            edge_attr,
        )
        h_final = out_node["ligand"][0]
        vel = out_node["ligand"][1].squeeze(-2)
        if torch.isnan(vel).any() or torch.isnan(h_final).any():
            if not self.training:
                msg = "NaN detected in network output"
                raise ValueError(msg)
            vel[torch.isnan(vel)] = 0.0
            h_final[torch.isnan(h_final)] = 0.0

        edge_logits = symmetrize_edge_features(
            out_edge[("ligand", "", "ligand")],
            edge_index[("ligand", "", "ligand")],
            len(mask_atoms),
            lig_bond_idx,
        )
        pred = {"vel": vel, "logits_e": self.edge_decoder(edge_logits)}
        if self.predict_confidence:
            pred["logits_h"] = h_final[:, :-1]
            pred["uncertainty_vel"] = self.uncertainty_act(h_final[:, -1])
        else:
            pred["logits_h"] = h_final
        return pred, {}

    @staticmethod
    def expand_bonds(
        bond_indices: torch.Tensor, bond_features: tuple
    ) -> tuple[torch.Tensor, tuple]:
        """One-directional bonds -> both directions (``[upper || lower]``)."""
        edge_indices = torch.cat(
            [bond_indices, bond_indices.flip(dims=[0])], dim=1
        )
        return edge_indices, tuple_cat(bond_features, bond_features, dim=0)

    # -- graph and edge features ------------------------------------------ #
    def _scatter_feat(
        self,
        nobond_s: torch.Tensor,
        nobond_v: torch.Tensor,
        edges_updated: torch.Tensor,
        num_nodes: int,
        bonds: torch.Tensor,
        bond_feat: tuple,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_e = edges_updated.size(1)
        feat_s = nobond_s.repeat(n_e, 1)
        feat_v = nobond_v.repeat(n_e, 1, 1)
        keys = edges_updated[0] * num_nodes + edges_updated[1]
        pos, found = edge_lookup(keys, bonds[0] * num_nodes + bonds[1])
        feat_s[pos[found]] = bond_feat[0][found]
        feat_v[pos[found]] = bond_feat[1][found]
        return feat_s, feat_v

    def get_edges(  # noqa: PLR0913
        self,
        x_l: torch.Tensor,
        h_l: tuple,
        mask_l: torch.Tensor,
        edges_l: torch.Tensor,
        feat_l: tuple,
        x_p: torch.Tensor,
        h_p: tuple,
        mask_p: torch.Tensor,
        v_p: torch.Tensor,  # noqa: ARG002
        edges_p: torch.Tensor,
        feat_p: tuple,
    ) -> tuple[dict, dict]:
        e_l, e_p, e_c = hetero_adjacency(
            x_l, mask_l, edges_l, x_p, mask_p, edges_p, self.cutoffs
        )
        fl = self._scatter_feat(
            self.ligand_nobond_s, self.ligand_nobond_v, e_l, len(x_l),
            edges_l, feat_l,
        )  # fmt: skip
        fl = self.ligand_edge_features(x_l, e_l, mask_l, fl)
        fp = self._scatter_feat(
            self.pocket_nobond_s, self.pocket_nobond_v, e_p, len(x_p),
            edges_p, feat_p,
        )  # fmt: skip
        fp = self.pocket_edge_features(x_p, e_p, fp)
        fc = self.cross_edge_features(x_l, x_p, e_c)

        if self.add_node_features_to_edges:
            fl = tuple_cat(
                fl, tuple_index(h_l, e_l[0]), tuple_index(h_l, e_l[1])
            )
            fp = tuple_cat(
                fp, tuple_index(h_p, e_p[0]), tuple_index(h_p, e_p[1])
            )
            fc = tuple_cat(
                fc, tuple_index(h_l, e_c[0]), tuple_index(h_p, e_c[1])
            )
        edge_index = {
            ("ligand", "", "ligand"): e_l,
            ("pocket", "", "pocket"): e_p,
            ("ligand", "", "pocket"): e_c,
            ("pocket", "", "ligand"): e_c.flip(dims=[0]),
        }
        edge_attr = {
            ("ligand", "", "ligand"): fl,
            ("pocket", "", "pocket"): fp,
            ("ligand", "", "pocket"): fc,
            ("pocket", "", "ligand"): fc,
        }
        return edge_index, edge_attr

    def ligand_edge_features(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch_mask: torch.Tensor,
        edge_attr: tuple,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        row, col = edge_index
        diff = x[row] - x[col]
        edge_s = self.distance_embedder(diff.norm(dim=-1))
        edge_v = normalize(diff).unsqueeze(-2)
        edge_s = torch.cat([edge_s, edge_attr[0]], dim=1)
        edge_v = torch.cat([edge_v, edge_attr[1]], dim=1)
        if not self.reflection_equiv:
            from torch_scatter import scatter_mean  # noqa: PLC0415

            mean = scatter_mean(
                x, batch_mask, dim=0, dim_size=batch_mask.max() + 1
            )
            cross = torch.cross(
                x[row] - mean[batch_mask[row]],
                x[col] - mean[batch_mask[col]],
                dim=1,
            )
            edge_v = torch.cat(
                [edge_v, normalize(cross).unsqueeze(-2)], dim=-2
            )
        return torch.nan_to_num(edge_s), torch.nan_to_num(edge_v)

    def pocket_edge_features(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: tuple
    ) -> tuple[torch.Tensor, torch.Tensor]:
        row, col = edge_index
        diff = x[row] - x[col]
        edge_s = self.distance_embedder(diff.norm(dim=-1))
        edge_v = normalize(diff).unsqueeze(-2)
        edge_s = torch.cat([edge_s, edge_attr[0]], dim=1)
        edge_v = torch.cat([edge_v, edge_attr[1]], dim=1)
        return torch.nan_to_num(edge_s), torch.nan_to_num(edge_v)

    def cross_edge_features(
        self, x_l: torch.Tensor, x_p: torch.Tensor, edge_index: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        li, pi = edge_index
        diff = x_l[li] - x_p[pi]
        edge_s = self.distance_embedder(diff.norm(dim=-1))
        edge_v = normalize(diff).unsqueeze(-2)
        return torch.nan_to_num(edge_s), torch.nan_to_num(edge_v)
