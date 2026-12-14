"""``hetero_v1`` dynamics (``lddm.ckpt``): the heterogeneous GVP-GNN wrapped
with LDDM's edge construction, self-conditioning and prediction heads.

Ported from ``lddm/model/legacy/dynamics_hetero.py`` + ``legacy/dynamics.py``
(``DynamicsBase``), b561661d. Parameter names equal upstream's.

Two deliberate differences, both exact:

* upstream builds dense ``(N, N, F)`` scratch tensors to scatter bond
  features onto the computational graph and to symmetrise the edge logits;
  here the same assignments are done by ``searchsorted`` lookups
  (:func:`lddm.utils.edge_lookup`), so a 48-pocket batch needs O(E) rather
  than O(N^2 F) memory. Values are unchanged.
* knn edge definitions, spectral features, ``add_all_atom_diff`` and the
  ``augment_ligand_sc`` transform are not ported (``ponytail``: no released
  checkpoint uses them; each raises ``NotImplementedError``).
"""

from __future__ import annotations

import random
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from MolecularDiffusion.data.integrations.lddm_constants import INT_TYPE

from .gvp import GVPModel, normalize, tuple_sum
from .utils import cycle_counts, edge_lookup, rbf_expand

Pred = dict[str, torch.Tensor]


def hetero_adjacency(
    x_l: torch.Tensor,
    mask_l: torch.Tensor,
    bonds_l: torch.Tensor,
    x_p: torch.Tensor,
    mask_p: torch.Tensor,
    bonds_p: torch.Tensor,
    cutoffs: tuple[float | None, float | None, float | None],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Edge index of the ligand, pocket and ligand->pocket relations.

    Same-molecule pairs, cut at ``cutoffs`` = (ligand, pocket, interaction)
    when given; every bond is forced into its graph; the ligand graph keeps
    self edges, the pocket graph does not (``dynamics_hetero.py:get_edges``).
    """
    cut_l, cut_p, cut_i = cutoffs
    adj_l = mask_l[:, None] == mask_l[None, :]
    adj_p = mask_p[:, None] == mask_p[None, :]
    adj_c = mask_l[:, None] == mask_p[None, :]

    if cut_l is not None:
        adj_l = adj_l & (torch.cdist(x_l, x_l) <= cut_l)
    adj_l[bonds_l[0], bonds_l[1]] = True

    if cut_p is not None and len(x_p) > 0:
        adj_p = adj_p & (torch.cdist(x_p, x_p) <= cut_p)
    adj_p[bonds_p[0], bonds_p[1]] = True
    adj_p = adj_p ^ torch.eye(len(x_p), dtype=torch.bool, device=x_p.device)

    if cut_i is not None and len(x_p) > 0:
        adj_c = adj_c & (torch.cdist(x_l, x_p) <= cut_i)

    return (
        torch.stack(torch.where(adj_l), dim=0),
        torch.stack(torch.where(adj_p), dim=0),
        torch.stack(torch.where(adj_c), dim=0),
    )


def scatter_edge_features(
    nobond_emb: torch.Tensor,
    edges_updated: torch.Tensor,
    num_nodes: int,
    bonds: torch.Tensor,
    bond_feat: torch.Tensor,
) -> torch.Tensor:
    """Per-edge scalar features: the learned no-bond embedding everywhere,
    replaced by ``bond_feat`` on the edges that are data bonds.
    """
    feat = nobond_emb.repeat(edges_updated.size(1), 1)
    keys = edges_updated[0] * num_nodes + edges_updated[1]
    pos, found = edge_lookup(keys, bonds[0] * num_nodes + bonds[1])
    assert bool(found.all()), "bond missing from the computational graph"
    feat[pos] = bond_feat
    return feat


def symmetrize_edge_features(
    edge_feat: torch.Tensor,
    edges: torch.Tensor,
    num_nodes: int,
    out_edges: torch.Tensor,
) -> torch.Tensor:
    """``0.5 * (F[i, j] + F[j, i])`` at ``out_edges``, absent edges = 0.

    Exactly upstream's ``out = zeros(N, N, F); out[edges] = feat;
    (out + out.T) / 2; out[out_edges]`` without the dense tensor.
    """
    keys = edges[0] * num_nodes + edges[1]
    p1, f1 = edge_lookup(keys, out_edges[0] * num_nodes + out_edges[1])
    p2, f2 = edge_lookup(keys, out_edges[1] * num_nodes + out_edges[0])
    a = edge_feat[p1] * f1.unsqueeze(-1).to(edge_feat.dtype)
    b = edge_feat[p2] * f2.unsqueeze(-1).to(edge_feat.dtype)
    return (a + b) * 0.5


def not_ported(name: str) -> NotImplementedError:
    """Error for an upstream option no released checkpoint uses."""
    return NotImplementedError(
        f"{name} is not ported (no released LDDM checkpoint uses it)"
    )


class DynamicsHeteroV1(nn.Module):
    """Ligand-pocket network of ``lddm.ckpt``."""

    def __init__(  # noqa: PLR0913
        self,
        atom_nf: int,
        residue_nf: tuple[int, int],
        bond_nf: int,
        pocket_bond_nf: int,
        *,
        num_rbf_time: int | None = 16,
        model_params: dict[str, Any],
        edge_cutoff_ligand: float | None = None,
        edge_cutoff_pocket: float | None = 10.0,
        edge_cutoff_interaction: float | None = 10.0,
        add_cycle_counts: bool = True,
        reflection_equiv: bool = False,
        d_max: float | None = 15.0,
        num_rbf_dist: int | None = 16,
        self_conditioning: bool = True,
        predict_confidence: bool = True,
        enable_masked_modeling: bool = True,
        uncertainty_act: Any = F.softplus,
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
        if not self_conditioning:
            raise not_ported("self_conditioning=False for hetero_v1")
        self.cutoffs = (
            edge_cutoff_ligand,
            edge_cutoff_pocket,
            edge_cutoff_interaction,
        )
        self.bond_nf = bond_nf
        self.pocket_bond_nf = pocket_bond_nf
        self.predict_confidence = predict_confidence
        self.add_cycle_counts = add_cycle_counts
        self.self_conditioning = self_conditioning
        self.reflection_equiv = reflection_equiv
        self.enable_masked_modeling = enable_masked_modeling
        self.d_max = d_max
        self.num_rbf = num_rbf_dist
        self.uncertainty_act = uncertainty_act

        node_h = tuple(model_params["node_h_dim"])
        edge_h = tuple(model_params["edge_h_dim"])
        atom_out = (atom_nf, 1)
        if predict_confidence:
            atom_out = tuple_sum(atom_out, (1, 0))
        residue_out = (0, 0)

        atom_in = (atom_nf, 0)
        residue_in = tuple(residue_nf)
        if add_cycle_counts:
            atom_in = tuple_sum(atom_in, (3, 0))
        if enable_masked_modeling:
            atom_in = tuple_sum(atom_in, (2, 0))
        self.embed_time = num_rbf_time is not None
        self.time_dim = num_rbf_time if self.embed_time else 1
        atom_in = tuple_sum(atom_in, (self.time_dim, 0))
        residue_in = tuple_sum(residue_in, (self.time_dim, 0))
        atom_in = tuple_sum(atom_in, atom_out)  # self-conditioning
        residue_in = tuple_sum(residue_in, residue_out)

        edge_lig_out = (bond_nf, 0)
        edge_lig_pre_sym = (edge_h[0], 0)

        dist_dim = 1 if num_rbf_dist is None else num_rbf_dist
        edge_lig_in = (bond_nf + dist_dim, 1 if reflection_equiv else 2)
        edge_lig_in = tuple_sum(edge_lig_in, atom_in, atom_in)
        edge_lig_in = tuple_sum(edge_lig_in, edge_lig_out)  # sc
        if enable_masked_modeling:
            edge_lig_in = tuple_sum(edge_lig_in, (1, 0))
        edge_pocket_in = (dist_dim + pocket_bond_nf, 1)
        edge_pocket_in = tuple_sum(edge_pocket_in, residue_in, residue_in)
        edge_inter_in = (dist_dim, 1)
        edge_inter_in = tuple_sum(edge_inter_in, atom_in, residue_in)

        lig_nobond_nf = bond_nf + int(enable_masked_modeling) + edge_lig_out[0]
        self.ligand_nobond_emb = nn.Parameter(torch.zeros(lig_nobond_nf))
        self.pocket_nobond_emb = nn.Parameter(torch.zeros(pocket_bond_nf))

        self.atom_out_dim = atom_out
        self.residue_out_dim = residue_out
        self.edge_out_dim = edge_lig_out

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
            node_out_dim_ligand=atom_out,
            node_out_dim_pocket=residue_out,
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
            nn.Linear(edge_lig_pre_sym[0], edge_lig_out[0]),
        )
        self.prev_ligand: Pred | None = None

    # -- self-conditioning ------------------------------------------------ #
    def make_sc_input(
        self, pred_ligand: Pred
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Previous prediction -> ((scalars, vectors), edge logits)."""
        scal = pred_ligand["logits_h"]
        if self.predict_confidence:
            scal = torch.cat(
                [scal, pred_ligand["uncertainty_vel"].unsqueeze(1)], dim=-1
            )
        return (scal, pred_ligand["vel"].unsqueeze(1)), pred_ligand["logits_e"]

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
        h_sc = e_sc = None
        if not self.training and t.min() > 0.0:
            assert t.min() == t.max(), "sampling needs one time per call"
            assert self.prev_ligand is not None
        else:
            zeros = {
                "logits_h": torch.zeros_like(h_atoms),
                "vel": torch.zeros_like(x_atoms),
                "logits_e": torch.zeros_like(bonds_ligand[1]),
            }
            if self.predict_confidence:
                zeros["uncertainty_vel"] = torch.zeros(
                    len(x_atoms), dtype=x_atoms.dtype, device=x_atoms.device
                )
            # Training: 50% zeros, 50% detached predictions.
            if self.training and random.random() > 0.5:  # noqa: S311, PLR2004
                with torch.no_grad():
                    h_sc, e_sc = self.make_sc_input(zeros)
                    self.prev_ligand, _ = self._forward(
                        x_atoms, h_atoms, mask_atoms, pocket, t,
                        bonds_ligand, h_sc, e_sc, known_x, known_h, known_e,
                    )  # fmt: skip
            else:
                self.prev_ligand = zeros
        h_sc, e_sc = self.make_sc_input(self.prev_ligand)

        pred_ligand, pred_residues = self._forward(
            x_atoms, h_atoms, mask_atoms, pocket, t, bonds_ligand,
            h_sc, e_sc, known_x, known_h, known_e,
        )  # fmt: skip

        if not self.training:
            self.prev_ligand = {k: v.clone() for k, v in pred_ligand.items()}
        return pred_ligand, pred_residues

    def compute_extra_features(
        self,
        batch_mask: torch.Tensor,
        edge_indices: torch.Tensor,
        edge_types: torch.Tensor,
    ) -> torch.Tensor:
        """Cycle counts from the (kept) bond graph."""
        feat = torch.zeros(len(batch_mask), 0, device=batch_mask.device)
        if not self.add_cycle_counts:
            return feat
        adj = batch_mask[:, None] == batch_mask[None, :]
        e = torch.zeros_like(adj, dtype=INT_TYPE)
        e[edge_indices[0], edge_indices[1]] = edge_types
        cyc = cycle_counts((e > 0).float())
        cyc[cyc > 10] = 10  # noqa: PLR2004 - avoid large values
        return torch.cat([feat, cyc], dim=-1)

    def _forward(  # noqa: PLR0913
        self,
        x_atoms: torch.Tensor,
        h_atoms: torch.Tensor,
        mask_atoms: torch.Tensor,
        pocket: dict[str, torch.Tensor],
        t: torch.Tensor,
        bonds_ligand: tuple[torch.Tensor, torch.Tensor],
        h_atoms_sc: tuple[torch.Tensor, torch.Tensor],
        e_atoms_sc: torch.Tensor,
        known_x: torch.Tensor,
        known_h: torch.Tensor,
        known_e: torch.Tensor,
    ) -> tuple[Pred, dict]:
        x_res, mask_res = pocket["x"], pocket["mask"]
        h_res = (pocket["one_hot"], pocket["v"])
        bond_idx, bond_types = bonds_ligand

        if self.enable_masked_modeling:
            bond_types = torch.cat(
                [bond_types, known_e.float().unsqueeze(-1)], dim=-1
            )
        # messages must flow both ways
        lig_edge_idx = torch.cat([bond_idx, bond_idx.flip(dims=[0])], dim=1)
        lig_edge_types = torch.cat([bond_types, bond_types], dim=0)
        e_atoms_sc = torch.cat([e_atoms_sc, e_atoms_sc], dim=0)

        extra = self.compute_extra_features(
            mask_atoms, lig_edge_idx, lig_edge_types.argmax(-1)
        )
        h_atoms = torch.cat([h_atoms, extra], dim=-1)

        pocket_edge_idx = torch.cat(
            [pocket["bonds"], pocket["bonds"].flip(dims=[0])], dim=1
        )
        pocket_edge_types = torch.cat(
            [pocket["bond_one_hot"], pocket["bond_one_hot"]], dim=0
        )

        h_atoms = (torch.cat([h_atoms, h_atoms_sc[0]], dim=-1), h_atoms_sc[1])
        lig_edge_types = torch.cat([lig_edge_types, e_atoms_sc], dim=-1)

        t_emb = (
            rbf_expand(t.squeeze(-1), 0.0, 1.0, self.time_dim)
            if self.embed_time
            else t
        )
        h_atoms = (
            torch.cat([h_atoms[0], t_emb[mask_atoms]], dim=1),
            h_atoms[1],
        )
        h_res = (torch.cat([h_res[0], t_emb[mask_res]], dim=1), h_res[1])

        if self.enable_masked_modeling:
            h_atoms = (
                torch.cat(
                    [
                        h_atoms[0],
                        known_x.float().unsqueeze(-1),
                        known_h.float().unsqueeze(-1),
                    ],
                    dim=1,
                ),
                h_atoms[1],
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
            bond_idx,
        )
        pred = {"vel": vel, "logits_e": self.edge_decoder(edge_logits)}
        if self.predict_confidence:
            pred["logits_h"] = h_final[:, :-1]
            pred["uncertainty_vel"] = self.uncertainty_act(h_final[:, -1])
        else:
            pred["logits_h"] = h_final
        return pred, {}

    # -- graph and edge features ------------------------------------------ #
    def get_edges(  # noqa: PLR0913
        self,
        x_l: torch.Tensor,
        h_l: tuple,
        mask_l: torch.Tensor,
        edges_l: torch.Tensor,
        feat_l: torch.Tensor,
        x_p: torch.Tensor,
        h_p: tuple,
        mask_p: torch.Tensor,
        v_p: torch.Tensor,  # noqa: ARG002
        edges_p: torch.Tensor,
        feat_p: torch.Tensor,
    ) -> tuple[dict, dict]:
        e_l, e_p, e_c = hetero_adjacency(
            x_l, mask_l, edges_l, x_p, mask_p, edges_p, self.cutoffs
        )
        fl = scatter_edge_features(
            self.ligand_nobond_emb, e_l, len(x_l), edges_l, feat_l
        )
        fl = self.ligand_edge_features(h_l, x_l, e_l, mask_l, fl)
        fp = scatter_edge_features(
            self.pocket_nobond_emb, e_p, len(x_p), edges_p, feat_p
        )
        fp = self.pocket_edge_features(h_p, x_p, e_p, fp)
        fc = self.cross_edge_features(h_l, x_l, h_p, x_p, e_c)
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
        h: tuple,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch_mask: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        row, col = edge_index
        diff = x[row] - x[col]
        rbf = rbf_expand(diff.norm(dim=-1), 0.0, self.d_max, self.num_rbf)
        edge_s = torch.cat([h[0][row], h[0][col], rbf, edge_attr], dim=1)
        edge_v = torch.cat(
            [h[1][row], h[1][col], normalize(diff).unsqueeze(-2)], dim=1
        )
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
        self,
        h: tuple,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        row, col = edge_index
        diff = x[row] - x[col]
        rbf = rbf_expand(diff.norm(dim=-1), 0.0, self.d_max, self.num_rbf)
        edge_s = torch.cat([h[0][row], h[0][col], rbf, edge_attr], dim=1)
        edge_v = torch.cat(
            [h[1][row], h[1][col], normalize(diff).unsqueeze(-2)], dim=1
        )
        return torch.nan_to_num(edge_s), torch.nan_to_num(edge_v)

    def cross_edge_features(
        self,
        h_l: tuple,
        x_l: torch.Tensor,
        h_p: tuple,
        x_p: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        li, pi = edge_index
        diff = x_l[li] - x_p[pi]
        rbf = rbf_expand(diff.norm(dim=-1), 0.0, self.d_max, self.num_rbf)
        edge_s = torch.cat([h_l[0][li], h_p[0][pi], rbf], dim=1)
        edge_v = torch.cat(
            [h_l[1][li], h_p[1][pi], normalize(diff).unsqueeze(-2)], dim=1
        )
        return torch.nan_to_num(edge_s), torch.nan_to_num(edge_v)
