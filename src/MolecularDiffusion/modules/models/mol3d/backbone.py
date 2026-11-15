"""Tensor-product regression backbone ported from lcmd-epfl/3DMol.

Upstream is ``models/equimol.py:EquiMol`` at tag ``TMC-benchmark-v1``
(d4de1297), a DiffDock-style e3nn convolution over a radius graph (Cho,
Briling, Calvino Alonso, Laplaza, Corminboeuf, Digital Discovery 5, 2103
(2026), doi:10.1039/D5DD00571J). Only the per-node representation
(``forward_repr_mol``) is ported. The readout is the shared
``ProperyPrediction`` head, so the upstream ``score_predictor_*`` heads are
not here.

The math is the tag's. The code layout follows upstream's ``rotation``
branch: a separate graph builder, irrep slices precomputed in ``__init__``,
an out-of-place residual. Parameter names are upstream's, so the parity
weight copy is the identity map (the RBF buffer is ``mu`` there and
``offset`` here; it is recomputed from the radius, not copied).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from ase.data import atomic_numbers
from e3nn import o3
from torch import nn
from torch_geometric.nn import radius_graph
from torch_geometric.nn.models.schnet import GaussianSmearing
from torch_scatter import scatter

if TYPE_CHECKING:
    from collections.abc import Sequence

# `arch` buffer layout: these four entries, then the sorted local-mask Z.
_ARCH_HEAD = 4  # n_conv_layers, max_radius, cap (-1 = none), invariant
_LAST_SEQ = 3  # index of the widest entry of the equivariant irrep sequence
_FULL_IRREPS_MIN_LAYERS = 3  # upstream adds the 0o block from 3 layers on


def _embedding(in_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
    """Upstream node/edge embedding, same Sequential slots (0 and 3)."""
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.ReLU(),
        nn.Dropout(dropout) if dropout else nn.Identity(),
        nn.Linear(out_dim, out_dim),
    )


def _describe(arch: torch.Tensor) -> str:
    """Readable form of an ``arch`` buffer, for the load-time error."""
    a = arch.tolist()
    if len(a) < _ARCH_HEAD:
        return f"arch={a}"
    cap = "null" if a[2] < 0 else int(a[2])
    mask_z = [int(z) for z in a[_ARCH_HEAD:]]
    return (
        f"n_conv_layers={int(a[0])}, max_radius={a[1]:g}, "
        f"max_num_neighbors={cap}, invariant={bool(a[3])}, "
        f"local_mask Z={mask_z}"
    )


class TensorProductConvLayer(nn.Module):
    """One e3nn convolution: per-edge TP weights from an MLP, mean on dst.

    Upstream ``TensorProductConvLayer`` as ``EquiMol`` builds it:
    ``residual=False``, ``aggr='mean'``, ReLU in ``fc_net``, per-edge weights
    (``internal_weights=False``; no reported run used shared weights).
    ponytail: lives in the mol3d package; move to ``modules/layers/`` when a
    second DiffDock-style model needs it.
    """

    def __init__(
        self,
        in_irreps: str,
        sh_irreps: o3.Irreps,
        out_irreps: str,
        edge_fdim: int,
        dropout: float,
    ) -> None:
        """Build the tensor product and its weight MLP.

        Args:
            in_irreps: Node input irreps.
            sh_irreps: Edge spherical-harmonics irreps.
            out_irreps: Node output irreps.
            edge_fdim: Width of the per-edge scalar input (and MLP hidden).
            dropout: Dropout inside the weight MLP.
        """
        super().__init__()
        self.tp = o3.FullyConnectedTensorProduct(
            in_irreps, sh_irreps, out_irreps, shared_weights=False
        )
        self.fc_net = nn.Sequential(
            nn.Linear(edge_fdim, edge_fdim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(edge_fdim, self.tp.weight_numel),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        edge_sh: torch.Tensor,
    ) -> torch.Tensor:
        """Return the raw per-node update (no residual)."""
        src, dst = edge_index
        msg = self.tp(x[src], edge_sh, self.fc_net(edge_attr))
        return scatter(msg, dst, dim=0, dim_size=x.shape[0], reduce="mean")


class Mol3DBackbone(nn.Module):
    """mol3d per-node representation for ``ProperyPrediction``.

    ``forward(graph)`` reads ``graph.x``, ``graph.pos``, ``graph.batch``
    (and ``graph.atomic_numbers`` when ``local_mask_elements`` is set),
    builds its own radius graph, and returns ``(h, None)`` with ``h`` of
    width ``hidden_nf``. Stored edges in the batch are ignored.

    A persistent ``arch`` buffer records the settings that change no weight
    shape (layer count, radius, neighbour cap, invariant flag, local-mask
    elements). Loading a state dict built with other values raises, also
    under ``strict=False`` (eval-predict loads that way).
    """

    arch: torch.Tensor

    def __init__(  # noqa: PLR0913
        self,
        node_fdim: int,
        *,
        n_s: int = 64,
        n_v: int = 48,
        n_conv_layers: int = 3,
        max_radius: float = 2.5,
        max_num_neighbors: int | None = None,
        distance_emb_dim: int = 64,
        dropout: float = 0.05,
        sh_lmax: int = 2,
        invariant: bool = True,
        sum_mode: str = "node",
        local_mask_elements: Sequence[str] | None = None,
    ) -> None:
        """Build the backbone.

        Args:
            node_fdim: Width of ``graph.x`` (one-hot + extra node features).
            n_s: Scalar channels per irrep block.
            n_v: Vector / pseudovector channels (equivariant mode only).
            n_conv_layers: Number of tensor-product convolutions.
            max_radius: Radius-graph cutoff and RBF stop, in Angstrom.
            max_num_neighbors: Radius-graph cap per atom. ``None`` builds the
                exact radius graph (cap = largest graph in the batch).
                Upstream's effective value was 32 (torch_cluster default).
            distance_emb_dim: Number of Gaussian RBFs on edge lengths.
            dropout: Dropout in the embeddings and the conv weight MLPs.
            sh_lmax: Spherical-harmonics degree (forced to 0 if invariant).
            invariant: ``True`` keeps scalars only (``n_s x 0e``).
                ``False`` is upstream's equivariant path; its output is the
                ``0e`` block only, so it stays mirror-invariant.
            sum_mode: ``node``, or ``both`` to append each atom's summed
                edge RBFs (upstream ``vector``/``both``).
            local_mask_elements: Element symbols kept before pooling; every
                other atom is zeroed (upstream ``vector_masked``).
        """
        super().__init__()
        if sum_mode not in ("node", "both"):
            msg = f"sum_mode must be 'node' or 'both', got {sum_mode!r}"
            raise ValueError(msg)
        self.node_fdim = node_fdim
        self.max_radius = max_radius
        self.max_num_neighbors = max_num_neighbors
        self.sum_mode = sum_mode
        self.scalar_key = f"{n_s}x0e"
        self.hidden_nf = n_s + (distance_emb_dim if sum_mode == "both" else 0)
        self.sh_irreps = o3.Irreps.spherical_harmonics(
            lmax=0 if invariant else sh_lmax
        )

        if invariant:
            seq = [f"{n_s}x0e"] * (_LAST_SEQ + 1)
            last = f"{n_s}x0e"
        else:
            seq = [
                f"{n_s}x0e",
                f"{n_s}x0e + {n_v}x1o",
                f"{n_s}x0e + {n_v}x1o + {n_v}x1e",
                f"{n_s}x0e + {n_v}x1o + {n_v}x1e + {n_s}x0o",
            ]
            last = (
                f"{n_s}x0e + {n_s}x0o"
                if n_conv_layers >= _FULL_IRREPS_MIN_LAYERS
                else f"{n_s}x0e"
            )

        self.node_embedding = _embedding(node_fdim, n_s, dropout)
        self.edge_embedding = _embedding(distance_emb_dim, n_s, dropout)
        self.dist_expansion = GaussianSmearing(
            0.0, max_radius, distance_emb_dim
        )
        self.conv_layers = nn.ModuleList(
            TensorProductConvLayer(
                seq[min(i, _LAST_SEQ)],
                self.sh_irreps,
                seq[min(i + 1, _LAST_SEQ)] if i < n_conv_layers - 1 else last,
                3 * n_s,
                dropout,
            )
            for i in range(n_conv_layers)
        )
        # (key, start, stop) of each irrep block in each layer's output.
        self._out_slices = [
            [
                (f"{mul}x{ir}", s.start, s.stop)
                for (mul, ir), s in zip(
                    layer.tp.irreps_out,
                    layer.tp.irreps_out.slices(),
                    strict=True,
                )
            ]
            for layer in self.conv_layers
        ]
        mask_z = sorted(atomic_numbers[e] for e in local_mask_elements or ())
        cap = -1 if max_num_neighbors is None else max_num_neighbors
        self.register_buffer(
            "arch",
            torch.tensor(
                [n_conv_layers, max_radius, cap, float(invariant), *mask_z],
                dtype=torch.float32,
            ),
        )

    def build_graph(
        self, pos: torch.Tensor, batch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Radius graph, edge RBFs and edge spherical harmonics.

        Returns ``(edge_index, edge_rbf, edge_sh)``; edges run src -> dst.
        """
        cap = self.max_num_neighbors
        if cap is None:  # largest graph: no edge can be dropped
            cap = int(torch.bincount(batch).max())
        edge_index = radius_graph(
            pos, self.max_radius, batch, max_num_neighbors=cap
        )
        src, dst = edge_index
        edge_vec = pos[dst] - pos[src]
        edge_rbf = self.dist_expansion(edge_vec.norm(dim=-1))
        edge_sh = o3.spherical_harmonics(
            self.sh_irreps, edge_vec, normalize=True, normalization="component"
        )
        return edge_index, edge_rbf, edge_sh

    def forward(
        self,
        graph: Any,
        use_embed: bool = True,  # noqa: FBT001, FBT002
    ) -> tuple[torch.Tensor, None]:
        """Per-node representation ``(N, hidden_nf)`` and ``None``.

        ``use_embed`` is accepted for ``ProperyPrediction``'s call and unused.
        """
        del use_embed
        dtype = next(self.parameters()).dtype
        pos = graph.pos.to(dtype)
        batch = graph.batch
        edge_index, edge_rbf, edge_sh = self.build_graph(pos, batch)
        src, dst = edge_index
        edge_emb = self.edge_embedding(edge_rbf)

        h = {self.scalar_key: self.node_embedding(graph.x.to(dtype))}
        for layer, slices in zip(
            self.conv_layers, self._out_slices, strict=True
        ):
            scalar = h[self.scalar_key]
            edge_attr = torch.cat([edge_emb, scalar[dst], scalar[src]], dim=-1)
            # Input = the blocks of the previous output, in its irrep order.
            update = layer(
                torch.cat(list(h.values()), dim=-1),
                edge_index,
                edge_attr,
                edge_sh,
            )
            # Upstream's dict residual: add each block to the same block of
            # the previous output; blocks this layer does not emit are dropped.
            h = {
                key: update[:, a:b] + h[key] if key in h else update[:, a:b]
                for key, a, b in slices
            }
        out = h[self.scalar_key]  # gate (a2): the 0o block is not returned

        if self.sum_mode == "both":
            per_atom_rbf = edge_rbf.new_zeros(len(out), edge_rbf.shape[1])
            out = torch.cat([out, per_atom_rbf.index_add(0, src, edge_rbf)], 1)

        if self.arch.numel() > _ARCH_HEAD:
            keep = torch.isin(
                graph.atomic_numbers.long(), self.arch[_ARCH_HEAD:].long()
            )
            n_graphs = int(batch.max()) + 1
            if (torch.bincount(batch[keep], minlength=n_graphs) == 0).any():
                msg = (
                    "local_mask_elements: a molecule in the batch has none "
                    "of the masked elements "
                    f"(Z {self.arch[_ARCH_HEAD:].long().tolist()})"
                )
                raise ValueError(msg)
            out = out * keep.unsqueeze(-1).to(out.dtype)
        return out, None

    def _load_from_state_dict(  # noqa: PLR0913
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,  # noqa: FBT001
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Refuse weights built with other shape-neutral settings."""
        saved = state_dict.get(prefix + "arch")
        if saved is not None and (
            saved.shape != self.arch.shape
            or not torch.equal(saved, self.arch.to(saved))
        ):
            msg = (
                f"mol3d checkpoint was built with {_describe(saved)}, but "
                f"this config builds {_describe(self.arch)}. Set the tasks "
                "keys to the training values."
            )
            raise ValueError(msg)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
