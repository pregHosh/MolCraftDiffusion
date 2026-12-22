"""Semla equivariant attention layers and graph tensor helpers for CGFlow.

Ported from ``tsa87/cgflow`` (commit ``89fe0213``):
``src/cgflow/models/layers/{embedding,nn,semla}.py`` and
``src/cgflow/util/misc/functional.py``.
Parameter and submodule names are preserved verbatim for exact checkpoint
compatibility with ``cgflow_crossdock.ckpt``.
"""

from __future__ import annotations

import torch
from torch import nn


def pad_tensors(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Pad a list of ``[L_i, ...]`` tensors along dim 0 into ``[B, L, ...]``."""
    return torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True)


def adj_from_edges(
    edge_indices: torch.Tensor,
    edge_types: torch.Tensor,
    n_nodes: int,
    symmetric: bool = True,
) -> torch.Tensor:
    """Build dense ``[n_nodes, n_nodes]`` bond-class adjacency from edges.

    ``edge_indices`` has shape ``[E, 2]``; ``edge_types`` has shape ``[E]``.
    """
    adj = torch.zeros(
        (n_nodes, n_nodes),
        device=edge_types.device,
        dtype=edge_types.dtype,
    )
    if edge_indices.numel() == 0:
        return adj
    u = edge_indices[:, 0].long()
    v = edge_indices[:, 1].long()
    adj[u, v] = edge_types
    if symmetric:
        adj[v, u] = edge_types
    return adj


def bonds_from_adj(
    adj: torch.Tensor, lower_tri: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract sparse ``(bond_indices [E, 2], bond_types [E])`` from dense adj."""
    if lower_tri:
        adj = torch.tril(adj, diagonal=-1)
    u, v = torch.where(adj > 0)
    bond_indices = torch.stack([u, v], dim=-1)
    bond_types = adj[u, v]
    return bond_indices, bond_types


def get_adj_mask(
    coords: torch.Tensor,
    node_mask: torch.Tensor | None,
    self_connect: bool = True,
) -> torch.Tensor:
    """Construct boolean pairwise attention mask ``[B, N, N]`` from node mask."""
    bsz, n_nodes, _ = coords.shape
    dev = coords.device
    if node_mask is None:
        node_mask = torch.ones((bsz, n_nodes), device=dev, dtype=torch.bool)
    mask_bool = node_mask.bool()
    adj_mask = mask_bool.unsqueeze(1) & mask_bool.unsqueeze(2)
    if not self_connect:
        idx = torch.arange(n_nodes, device=dev)
        adj_mask[:, idx, idx] = False
    return adj_mask


def adj_to_attn_mask(
    adj: torch.Tensor, pos_inf: bool = False
) -> torch.Tensor:
    """Convert boolean adjacency mask to additive softmax attention bias."""
    adj_bool = adj.bool()
    inf = float("inf") if pos_inf else float("-inf")
    attn_mask = torch.zeros_like(adj_bool, dtype=torch.float32)
    attn_mask[~adj_bool] = inf
    attn_mask[~adj_bool.any(dim=-1)] = 0.0
    return attn_mask


def convert_to_residue_format(
    atoms: torch.Tensor,
    charges: torch.Tensor,
    residues: torch.Tensor,
    residue_ids: torch.Tensor,
    adjacency: torch.Tensor,
    coords: torch.Tensor,
    mask: torch.Tensor,
    max_atoms_per_residue: int = 14,
) -> dict[str, torch.Tensor]:
    """Group atom-level pocket batch into flat per-residue atom14 tensors."""
    batch_size = int(coords.shape[0])
    device = coords.device
    dtype = coords.dtype

    batch_results: list[dict[str, torch.Tensor]] = []
    batch_ids: list[torch.Tensor] = []

    for b in range(batch_size):
        valid_b = mask[b].bool()
        unique_rids = torch.unique(residue_ids[b][valid_b])
        n_res = int(len(unique_rids))

        b_atoms = torch.zeros(
            n_res, max_atoms_per_residue, dtype=torch.long, device=device
        )
        b_charges = torch.zeros(
            n_res, max_atoms_per_residue, dtype=torch.long, device=device
        )
        b_res = torch.zeros(
            n_res, max_atoms_per_residue, dtype=torch.long, device=device
        )
        b_coords = torch.zeros(
            n_res, max_atoms_per_residue, 3, dtype=dtype, device=device
        )
        b_adj = torch.zeros(
            n_res,
            max_atoms_per_residue,
            max_atoms_per_residue,
            dtype=torch.long,
            device=device,
        )
        b_mask = torch.zeros(
            n_res, max_atoms_per_residue, dtype=torch.bool, device=device
        )

        for res_idx, rid in enumerate(unique_rids):
            atom_indices = torch.where((residue_ids[b] == rid) & valid_b)[0]
            n_in_res = min(int(len(atom_indices)), max_atoms_per_residue)
            if n_in_res > 0:
                sel = atom_indices[:n_in_res]
                b_atoms[res_idx, :n_in_res] = atoms[b, sel]
                b_charges[res_idx, :n_in_res] = charges[b, sel]
                b_res[res_idx, :n_in_res] = residues[b, sel]
                b_coords[res_idx, :n_in_res] = coords[b, sel]
                b_mask[res_idx, :n_in_res] = True
                b_adj[res_idx, :n_in_res, :n_in_res] = adjacency[b][sel][:, sel]

        batch_results.append(
            {
                "atoms": b_atoms,
                "charges": b_charges,
                "residues": b_res,
                "coords": b_coords,
                "adjacency": b_adj,
                "mask": b_mask,
            }
        )
        batch_ids.append(
            torch.full((n_res,), b, dtype=torch.long, device=device)
        )

    result = {
        k: torch.cat([br[k] for br in batch_results], dim=0)
        for k in batch_results[0]
    }
    result["batch_ids"] = torch.cat(batch_ids, dim=0)
    return result


def aggregate_atoms_by_mean(
    features: torch.Tensor, atom_mask: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Masked mean pooling along the intra-residue atom axis (dim=1)."""
    mask_exp = atom_mask
    while mask_exp.dim() < features.dim():
        mask_exp = mask_exp.unsqueeze(-1)
    summed = (features * mask_exp).sum(dim=1)
    counts = torch.clamp(mask_exp.sum(dim=1), min=eps)
    return summed / counts


def pad_by_batch_id(
    data: torch.Tensor, batch_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack flat ``[total_items, ...]`` tensor into padded ``[B, N, ...]``."""
    bsz = int(batch_ids.max().item()) + 1
    counts = torch.bincount(batch_ids, minlength=bsz)
    max_n = int(counts.max().item())
    padded = data.new_zeros([bsz, max_n, *data.shape[1:]])
    mask = torch.zeros((bsz, max_n), dtype=torch.bool, device=data.device)
    for b in range(bsz):
        idx = (batch_ids == b).nonzero(as_tuple=True)[0]
        n = int(idx.size(0))
        padded[b, :n] = data[idx]
        mask[b, :n] = True
    return padded, mask


class InvariantEmbedding(nn.Module):
    """Node (atom + charge + optional extra) and bond embedding layer."""

    def __init__(
        self,
        d_inv: int,
        d_edge: int,
        n_atom_types: int,
        n_bond_types: int,
        n_charge_types: int,
        n_extra_feats: int = 0,
    ) -> None:
        super().__init__()
        self.n_extra_feats = n_extra_feats
        self.atom_type_emb = nn.Embedding(n_atom_types, d_inv)
        self.atom_charge_emb = nn.Embedding(n_charge_types, d_inv)
        if n_extra_feats > 0:
            self.atom_proj: nn.Module = nn.Linear(d_inv + n_extra_feats, d_inv)
        else:
            self.atom_proj = nn.Identity()
        self.bond_emb = nn.Embedding(n_bond_types, d_edge)

    def forward(
        self,
        atom_types: torch.Tensor,
        atom_charges: torch.Tensor,
        adjacency: torch.Tensor,
        mask: torch.Tensor,  # noqa: ARG002
        extra_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv = self.atom_type_emb(atom_types) + self.atom_charge_emb(
            atom_charges
        )
        if extra_feats is not None:
            inv = torch.cat([inv, extra_feats], dim=-1)
        x_inv = self.atom_proj(inv)
        x_edge = self.bond_emb(adjacency)
        return x_inv, x_edge


class LengthsMLP(nn.Module):
    """Invariant feedforward block conditioned on equivariant vector norms."""

    def __init__(
        self, d_model: int, n_coord_sets: int, d_ff: int | None = None
    ) -> None:
        super().__init__()
        d_ff = d_model * 4 if d_ff is None else d_ff
        self.node_ff = nn.Sequential(
            nn.Linear(d_model + n_coord_sets, d_ff),
            nn.SiLU(inplace=False),
            nn.Linear(d_ff, d_model),
        )

    def forward(
        self, coord_sets: torch.Tensor, node_feats: torch.Tensor
    ) -> torch.Tensor:
        lengths = torch.linalg.vector_norm(coord_sets, dim=-1).movedim(1, -1)
        in_feats = torch.cat((node_feats, lengths), dim=2)
        return self.node_ff(in_feats)


class CoordNorm(nn.Module):
    """Multi-channel equivariant coordinate normalization."""

    def __init__(
        self, d_equi: int, zero_com: bool = False, eps: float = 1e-3
    ) -> None:
        super().__init__()
        self.d_equi = d_equi
        self.zero_com = zero_com
        self.eps = eps
        self.set_weights = nn.Parameter(torch.ones((1, 1, 1, d_equi)))

    def forward(
        self, coords: torch.Tensor, node_mask: torch.Tensor
    ) -> torch.Tensor:
        bsz, n_nodes = node_mask.shape
        coords = coords * node_mask.view(bsz, n_nodes, 1, 1)
        n_real = node_mask.sum(dim=-1).clip(min=1)
        if self.zero_com:
            center = coords.sum(dim=-3) / n_real.view(bsz, 1, 1)
            coords = coords - center.unsqueeze(-3)
        lengths = torch.linalg.vector_norm(coords, dim=-2, keepdim=True)
        scaled_lengths = lengths.sum(dim=1, keepdim=True) / n_real.view(
            bsz, 1, 1, 1
        )
        return (coords * self.set_weights) / (scaled_lengths + self.eps)


class EquivariantMLP(nn.Module):
    """Gated equivariant channel-mixing MLP."""

    def __init__(self, d_equi: int, d_inv: int) -> None:
        super().__init__()
        self.node_proj = nn.Sequential(
            nn.Linear(d_equi + d_inv, d_equi),
            nn.SiLU(inplace=False),
            nn.Linear(d_equi, d_equi),
            nn.Sigmoid(),
        )
        self.coord_proj = nn.Linear(d_equi, d_equi, bias=False)
        self.attn_proj = nn.Linear(d_equi, d_equi, bias=False)

    def forward(
        self, equis: torch.Tensor, invs: torch.Tensor
    ) -> torch.Tensor:
        lengths = torch.linalg.vector_norm(equis, dim=2)
        invs = torch.cat((invs, lengths), dim=-1)
        inv_feats = self.node_proj(invs)
        proj_sets = self.coord_proj(equis)
        gated_equis = inv_feats.unsqueeze(2) * proj_sets
        return self.attn_proj(gated_equis)


class PairwiseMessages(nn.Module):
    """Compute pairwise invariant+geometric messages between query and key."""

    def __init__(
        self,
        d_equi: int | tuple[int, int],
        d_inv: int | tuple[int, int],
        d_edge: int | None,
        d_out: int,
        d_message: int,
        d_ff: int,
        include_dists: bool = True,
    ) -> None:
        super().__init__()
        d_q_inv, d_k_inv = (
            (d_inv, d_inv) if isinstance(d_inv, int) else d_inv
        )
        d_q_equi, d_k_equi = (
            (d_equi, d_equi) if isinstance(d_equi, int) else d_equi
        )
        in_feats = d_message * 3
        if include_dists:
            in_feats += d_message
        if d_edge:
            in_feats += d_edge

        self.d_message = d_message
        self.d_edge = d_edge
        self.include_dists = include_dists

        self.q_inv_proj = nn.Linear(d_q_inv, d_message)
        self.k_inv_proj = nn.Linear(d_k_inv, d_message)
        self.q_equi_proj = nn.Linear(d_q_equi, d_message)
        self.k_equi_proj = nn.Linear(d_k_equi, d_message)
        self.message_mlp = nn.Sequential(
            nn.Linear(in_feats, d_ff),
            nn.SiLU(inplace=False),
            nn.Linear(d_ff, d_out),
        )

    def forward(
        self,
        q_equi: torch.Tensor,
        q_inv: torch.Tensor,
        k_equi: torch.Tensor | None = None,
        k_inv: torch.Tensor | None = None,
        edge_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if k_equi is None:
            k_equi = q_equi
        if k_inv is None:
            k_inv = q_inv

        q_inv_p = (
            self.q_inv_proj(q_inv)
            .unsqueeze(2)
            .expand(-1, -1, k_inv.size(1), -1)
        )
        k_inv_p = (
            self.k_inv_proj(k_inv)
            .unsqueeze(1)
            .expand(-1, q_inv.size(1), -1, -1)
        )

        q_equi_p = self.q_equi_proj(q_equi)
        k_equi_p = self.k_equi_proj(k_equi)
        q_batched = q_equi_p.movedim(-1, 1).flatten(0, 1)
        k_batched = k_equi_p.movedim(-1, 1).flatten(0, 1)
        dotprods = torch.bmm(q_batched, k_batched.transpose(1, 2))
        dotprods = dotprods.unflatten(0, (-1, self.d_message)).movedim(1, -1)

        parts = [q_inv_p, k_inv_p, dotprods]
        if self.include_dists:
            vec_dists = q_equi_p.unsqueeze(2) - k_equi_p.unsqueeze(1)
            parts.append(torch.linalg.vector_norm(vec_dists, dim=3))
        if edge_feats is not None:
            parts.append(edge_feats)

        return self.message_mlp(torch.cat(parts, dim=-1))


class _EquiAttention(nn.Module):
    """Variance-preserving equivariant attention aggregation."""

    def __init__(self, d_equi: int, eps: float = 1e-3) -> None:
        super().__init__()
        self.d_equi = d_equi
        self.eps = eps
        self.coord_proj = nn.Linear(d_equi, d_equi, bias=False)
        self.attn_proj = nn.Linear(d_equi, d_equi, bias=False)

    def forward(
        self,
        v_equi: torch.Tensor,
        messages: torch.Tensor,
        adj_mask: torch.Tensor,
    ) -> torch.Tensor:
        proj_equi = self.coord_proj(v_equi)
        attn_mask = adj_to_attn_mask(adj_mask)
        attentions = torch.softmax(messages + attn_mask.unsqueeze(3), dim=2)
        attentions = attentions.movedim(-1, 1).flatten(0, 1)
        proj_equi = proj_equi.movedim(-1, 1).flatten(0, 1)
        attn_out = torch.bmm(attentions, proj_equi)
        weights = torch.sqrt((attentions**2).sum(dim=-1))
        attn_out = attn_out * weights.unsqueeze(-1)
        attn_out = attn_out.unflatten(0, (-1, self.d_equi)).movedim(1, -1)
        return self.attn_proj(attn_out)


class _InvAttention(nn.Module):
    """Variance-preserving multi-head invariant attention aggregation."""

    def __init__(
        self,
        d_inv: int,
        n_attn_heads: int,
        d_inv_cond: int | None = None,
    ) -> None:
        super().__init__()
        d_inv_in = d_inv_cond if d_inv_cond is not None else d_inv
        if d_inv_in % n_attn_heads != 0:
            raise ValueError(
                f"n_attn_heads ({n_attn_heads}) must divide d_inv ({d_inv_in})"
            )
        self.d_inv = d_inv
        self.n_attn_heads = n_attn_heads
        self.d_head = d_inv_in // n_attn_heads
        self.in_proj = nn.Linear(d_inv_in, d_inv_in)
        self.out_proj = nn.Linear(d_inv_in, d_inv)

    def forward(
        self,
        v_inv: torch.Tensor,
        messages: torch.Tensor,
        adj_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = adj_to_attn_mask(adj_mask)
        attentions = torch.softmax(messages + attn_mask.unsqueeze(-1), dim=2)
        proj_feats = self.in_proj(v_inv)
        head_feats = proj_feats.unflatten(-1, (self.n_attn_heads, self.d_head))
        head_feats = head_feats.movedim(-2, 1).flatten(0, 1)
        attentions = attentions.movedim(-1, 1).flatten(0, 1)
        attn_out = torch.bmm(attentions, head_feats)
        weights = torch.sqrt((attentions**2).sum(dim=-1))
        attn_out = attn_out * weights.unsqueeze(-1)
        attn_out = attn_out.unflatten(0, (-1, self.n_attn_heads))
        attn_out = attn_out.movedim(1, -2).flatten(2, 3)
        return self.out_proj(attn_out)


class SemlaSelfAttention(nn.Module):
    """Semla equivariant+invariant self-attention sublayer."""

    def __init__(
        self,
        d_equi: int,
        d_inv: int,
        d_edge: int,
        d_message: int,
        n_heads: int,
        d_ff: int,
        fixed_equi: bool = False,
        eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.d_equi = d_equi
        self.n_heads = n_heads
        self.d_edge = d_edge
        self.fixed_equi = fixed_equi
        d_out = n_heads if fixed_equi else n_heads + d_equi
        self.messages = PairwiseMessages(
            d_equi, d_inv, d_edge, d_out, d_message, d_ff
        )
        self.inv_attn = _InvAttention(d_inv, n_attn_heads=n_heads)
        if not fixed_equi:
            self.equi_attn = _EquiAttention(d_equi, eps=eps)

    def forward(
        self,
        equis: torch.Tensor,
        invs: torch.Tensor,
        edges: torch.Tensor,
        adj_mask: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        messages = self.messages(equis, invs, equis, invs, edges)
        if not self.fixed_equi:
            inv_msg, equi_msg = torch.split(
                messages, [self.n_heads, self.d_equi], dim=-1
            )
            inv_updates = self.inv_attn(invs, inv_msg, adj_mask)
            equi_updates = self.equi_attn(equis, equi_msg, adj_mask)
            return equi_updates, inv_updates
        return None, self.inv_attn(invs, messages, adj_mask)


class SemlaCondAttention(nn.Module):
    """Semla pocket-to-ligand cross-attention sublayer."""

    def __init__(
        self,
        d_equi: int,
        d_inv: int,
        d_message: int,
        n_heads: int,
        d_ff: int,
        d_inv_cond: int,
        d_equi_cond: int,
        d_edge_cond: int,
        eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.d_equi = d_equi
        self.n_heads = n_heads
        d_out = d_equi + n_heads
        self.messages = PairwiseMessages(
            (d_equi, d_equi_cond),
            (d_inv, d_inv_cond),
            d_edge_cond,
            d_out,
            d_message,
            d_ff,
        )
        self.equi_attn = _EquiAttention(d_equi, eps=eps)
        self.inv_attn = _InvAttention(
            d_inv, n_attn_heads=n_heads, d_inv_cond=d_inv_cond
        )

    def forward(
        self,
        equis: torch.Tensor,
        invs: torch.Tensor,
        cond_equis: torch.Tensor,
        cond_invs: torch.Tensor,
        cond_edges: torch.Tensor,
        adj_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        messages = self.messages(
            equis, invs, cond_equis, cond_invs, edge_feats=cond_edges
        )
        equi_msg, inv_msg = torch.split(
            messages, [self.d_equi, self.n_heads], dim=-1
        )
        equi_updates = self.equi_attn(cond_equis, equi_msg, adj_mask)
        inv_updates = self.inv_attn(cond_invs, inv_msg, adj_mask)
        return equi_updates, inv_updates


class SemlaLayer(nn.Module):
    """Core Semla transformer block (self-attn, optional cross-attn, FFN)."""

    def __init__(  # noqa: PLR0913
        self,
        d_equi: int,
        d_inv: int,
        d_edge: int,
        d_message: int,
        n_attn_heads: int,
        d_message_ff: int,
        d_inv_cond: int | None = None,
        d_equi_cond: int | None = None,
        d_edge_cond: int | None = None,
        use_condition: bool = False,
        fixed_equi: bool = False,
        zero_com: bool = False,
        eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.use_condition = use_condition
        self.fixed_equi = fixed_equi

        self.self_attn_inv_norm = nn.LayerNorm(d_inv)
        if not fixed_equi:
            self.self_attn_equi_norm = CoordNorm(
                d_equi, zero_com=zero_com, eps=eps
            )
        self.self_attention = SemlaSelfAttention(
            d_equi,
            d_inv,
            d_edge,
            d_message,
            n_attn_heads,
            d_message_ff,
            fixed_equi=fixed_equi,
            eps=eps,
        )

        if self.use_condition:
            if (
                d_inv_cond is None
                or d_equi_cond is None
                or d_edge_cond is None
            ):
                raise ValueError(
                    "Conditional attention requires d_inv_cond, "
                    "d_equi_cond, and d_edge_cond."
                )
            self.cond_attn_self_inv_norm = nn.LayerNorm(d_inv)
            self.cond_attn_cond_inv_norm = nn.LayerNorm(d_inv_cond)
            self.cond_attn_equi_norm = CoordNorm(
                d_equi, zero_com=zero_com, eps=eps
            )
            self.cond_attention = SemlaCondAttention(
                d_equi,
                d_inv,
                d_message,
                n_attn_heads,
                d_message_ff,
                d_equi_cond=d_equi_cond,
                d_inv_cond=d_inv_cond,
                d_edge_cond=d_edge_cond,
                eps=eps,
            )

        self.ff_inv_norm1 = nn.LayerNorm(d_inv)
        self.inv_ff = LengthsMLP(d_inv, d_equi)
        if not fixed_equi:
            self.ff_equi_norm = CoordNorm(d_equi, zero_com=zero_com, eps=eps)
            self.ff_inv_norm2 = nn.LayerNorm(d_inv)
            self.equi_ff = EquivariantMLP(d_equi, d_inv)

    def forward(  # noqa: PLR0913
        self,
        equis: torch.Tensor,
        invs: torch.Tensor,
        edges: torch.Tensor,
        node_mask: torch.Tensor,
        adj_mask: torch.Tensor,
        cond_equis: torch.Tensor | None = None,
        cond_invs: torch.Tensor | None = None,
        cond_edges: torch.Tensor | None = None,
        cond_adj_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        invs_norm = self.self_attn_inv_norm(invs)
        equis_norm = (
            self.self_attn_equi_norm(equis, node_mask)
            if not self.fixed_equi
            else equis
        )
        equi_updates, inv_updates = self.self_attention(
            equis_norm, invs_norm, edges, adj_mask
        )
        invs = invs + inv_updates
        if not self.fixed_equi and equi_updates is not None:
            equis = equis + equi_updates

        if self.use_condition:
            if (
                cond_equis is None
                or cond_invs is None
                or cond_edges is None
                or cond_adj_mask is None
            ):
                raise ValueError("Missing conditional attention inputs.")
            self_invs_n = self.cond_attn_self_inv_norm(invs)
            cond_invs_n = self.cond_attn_cond_inv_norm(cond_invs)
            equis_n = self.cond_attn_equi_norm(equis, node_mask)
            c_equi_upd, c_inv_upd = self.cond_attention(
                equis_n,
                self_invs_n,
                cond_equis,
                cond_invs_n,
                cond_edges,
                cond_adj_mask,
            )
            equis = equis + c_equi_upd
            invs = invs + c_inv_upd

        invs_norm = self.ff_inv_norm1(invs)
        equis_norm = (
            self.ff_equi_norm(equis, node_mask)
            if not self.fixed_equi
            else equis
        )
        invs = invs + self.inv_ff(equis_norm.movedim(-1, 1), invs_norm)

        if not self.fixed_equi:
            invs_norm = self.ff_inv_norm2(invs)
            equis = equis + self.equi_ff(equis_norm, invs_norm)

        return equis, invs
