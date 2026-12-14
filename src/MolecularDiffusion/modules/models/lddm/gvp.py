"""Geometric Vector Perceptron blocks and the heterogeneous ligand-pocket
GVP-GNN of LDDM.

Ported from ``lddm/model/gvp.py`` (itself ``drorlab/gvp-pytorch``) and
``lddm/model/legacy/dynamics_hetero.py`` (b561661d). Module and parameter
names are kept identical to upstream so a released checkpoint's tensors map
onto this package by a prefix change only. The hetero conv is the same maths
as upstream's PyG ``MessagePassing`` subclass (messages from
``[x_j, e_ij, x_i]``, sum-aggregated at the destination), written with
``index_add_`` so it needs no PyG.

ponytail: ``node_mask`` partial updates, the autoregressive conv and the
``gvp_v2`` ``HeteroGVPGNN`` backbone are not ported; neither released
checkpoint uses them. Add them when a checkpoint needs them.

Reuse waiver: this is the PyG-era ``gvp-pytorch`` layout, not
``modules/layers/gvp`` (the DGL FlowMol port), because the released LDDM
weights fix parameter names/shapes (``ws``/``wv``/``wh``/``wsv``,
``dummy_param``, ``vector_norm.gamma``).
"""

from __future__ import annotations

import functools
from collections import defaultdict

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

Tup = tuple[torch.Tensor, torch.Tensor]


def tuple_sum(*args: tuple) -> tuple:
    """Elementwise sum of ``(s, V)`` tuples."""
    return tuple(map(sum, zip(*args)))


def tuple_cat(*args: tuple, dim: int = -1) -> Tup:
    """Concatenate ``(s, V)`` tuples; ``dim`` is the scalar-tensor axis."""
    dim %= len(args[0][0].shape)
    s_args, v_args = zip(*args)
    return torch.cat(s_args, dim=dim), torch.cat(v_args, dim=dim)


def tuple_index(x: Tup, idx: torch.Tensor) -> Tup:
    """Index an ``(s, V)`` tuple along its first dimension."""
    return x[0][idx], x[1][idx]


def scalar_cat(x: Tup, *scalars: torch.Tensor, dim: int = -1) -> Tup:
    """Append scalar channels, leave the vectors alone."""
    return torch.cat([x[0], *scalars], dim=dim), x[1]


def vector_cat(x: Tup, *vectors: torch.Tensor, dim: int = -2) -> Tup:
    """Append vector channels, leave the scalars alone."""
    return x[0], torch.cat([x[1], *vectors], dim=dim)


def ensure_tuple(x: torch.Tensor | Tup) -> Tup:
    """``(s, V)`` from a bare scalar ``(n, c)`` or vector ``(n, c, 3)``."""
    if isinstance(x, torch.Tensor):
        if x.dim() == 3:  # noqa: PLR2004
            return (
                torch.zeros(x.size(0), 0, dtype=x.dtype, device=x.device),
                x,
            )
        return (
            x,
            torch.zeros(x.size(0), 0, 3, dtype=x.dtype, device=x.device),
        )
    return x


def norm_no_nan(
    x: torch.Tensor,
    axis: int = -1,
    keepdims: bool = False,
    eps: float = 1e-8,
    sqrt: bool = True,
) -> torch.Tensor:
    """L2 norm clamped above ``eps`` (finite gradient at zero)."""
    out = torch.clamp(torch.sum(torch.square(x), axis, keepdims), min=eps)
    return torch.sqrt(out) if sqrt else out


def normalize(
    tensor: torch.Tensor, dim: int = -1, eps: float = 1e-8
) -> torch.Tensor:
    """Unit vectors along ``dim`` without NaNs."""
    return torch.nan_to_num(
        torch.div(tensor, torch.norm(tensor, dim=dim, keepdim=True) + eps)
    )


def _split(x: torch.Tensor, nv: int) -> Tup:
    v = torch.reshape(x[..., -3 * nv :], (*x.shape[:-1], nv, 3))
    return x[..., : -3 * nv], v


class GVP(nn.Module):
    """Geometric Vector Perceptron (``in_dims``/``out_dims`` = ``(s, V)``)."""

    def __init__(
        self,
        in_dims: tuple[int, int],
        out_dims: tuple[int, int],
        h_dim: int | None = None,
        activations: tuple = (F.relu, torch.sigmoid),
        vector_gate: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        super().__init__()
        self.si, self.vi = in_dims
        self.so, self.vo = out_dims
        self.vector_gate = vector_gate
        if self.vi:
            self.h_dim = h_dim or max(self.vi, self.vo)
            self.wh = nn.Linear(self.vi, self.h_dim, bias=False)
            self.ws = nn.Linear(self.h_dim + self.si, self.so)
            if self.vo:
                self.wv = nn.Linear(self.h_dim, self.vo, bias=False)
                if self.vector_gate:
                    self.wsv = nn.Linear(self.so, self.vo)
        else:
            self.ws = nn.Linear(self.si, self.so)

        self.scalar_act, self.vector_act = activations
        self.dummy_param = nn.Parameter(torch.empty(0))

    def forward(self, x: torch.Tensor | Tup) -> torch.Tensor | Tup:
        if self.vi:
            s, v = x
            v = torch.transpose(v, -1, -2)
            vh = self.wh(v)
            vn = norm_no_nan(vh, axis=-2)
            s = self.ws(torch.cat([s, vn], -1))
            if self.vo:
                v = self.wv(vh)
                v = torch.transpose(v, -1, -2)
                if self.vector_gate:
                    gate = self.wsv(
                        self.vector_act(s) if self.vector_act else s
                    )
                    v = v * torch.sigmoid(gate).unsqueeze(-1)
                elif self.vector_act:
                    v = v * self.vector_act(
                        norm_no_nan(v, axis=-1, keepdims=True)
                    )
        else:
            s = self.ws(x)
            if self.vo:
                v = torch.zeros(
                    s.shape[0], self.vo, 3, device=self.dummy_param.device
                )
        if self.scalar_act:
            s = self.scalar_act(s)
        return (s, v) if self.vo else s


class _VDropout(nn.Module):
    """Vector-channel dropout (each channel dropped as a whole)."""

    def __init__(self, drop_rate: float) -> None:
        super().__init__()
        self.drop_rate = drop_rate
        self.dummy_param = nn.Parameter(torch.empty(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        mask = torch.bernoulli(
            (1 - self.drop_rate)
            * torch.ones(x.shape[:-1], device=self.dummy_param.device)
        ).unsqueeze(-1)
        return mask * x / (1 - self.drop_rate)


class Dropout(nn.Module):
    """Dropout for ``(s, V)`` tuples."""

    def __init__(self, drop_rate: float) -> None:
        super().__init__()
        self.sdropout = nn.Dropout(drop_rate)
        self.vdropout = _VDropout(drop_rate)

    def forward(self, x: torch.Tensor | Tup) -> torch.Tensor | Tup:
        if isinstance(x, torch.Tensor):
            return self.sdropout(x)
        s, v = x
        return self.sdropout(s), self.vdropout(v)


class VectorLayerNorm(nn.Module):
    """Equivariant vector norm: ``x / RMS(|x|) * gamma`` (Equiformer 4.1)."""

    def __init__(self, n_channels: int, learnable_weight: bool = True) -> None:  # noqa: FBT001, FBT002
        super().__init__()
        self.gamma = (
            nn.Parameter(torch.ones(1, n_channels, 1))
            if learnable_weight
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm2 = norm_no_nan(x, axis=-1, keepdims=True, sqrt=False)
        rms = torch.sqrt(torch.mean(norm2, dim=-2, keepdim=True))
        x = x / rms
        return x * self.gamma if self.gamma is not None else x


class LayerNorm(nn.Module):
    """LayerNorm for ``(s, V)`` tuples."""

    def __init__(
        self,
        dims: tuple[int, int],
        learnable_vector_weight: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        super().__init__()
        self.s, self.v = dims
        self.scalar_norm = nn.LayerNorm(self.s)
        self.vector_norm = (
            VectorLayerNorm(self.v, learnable_vector_weight)
            if self.v > 0
            else None
        )

    def forward(self, x: torch.Tensor | Tup) -> torch.Tensor | Tup:
        if not self.v:
            return self.scalar_norm(x)
        s, v = x
        return self.scalar_norm(s), self.vector_norm(v)


class _ModuleDict(nn.ModuleDict):
    """``ModuleDict`` whose keys may be any ``str()``-able object."""

    def __init__(self, modules: dict) -> None:
        super().__init__({str(k): v for k, v in modules.items()})

    def __getitem__(self, key: object) -> nn.Module:
        return super().__getitem__(str(key))


def _group_edge_key(edge_type: tuple[str, str, str]) -> str:
    return "__".join(edge_type)


class _Convs(nn.Module):
    """Holds one :class:`GVPHeteroConv` per relation under upstream's
    ``conv.convs.<src>____<dst>`` keys.
    """

    def __init__(self, convs: dict) -> None:
        super().__init__()
        self.convs = nn.ModuleDict(
            {_group_edge_key(k): v for k, v in convs.items()}
        )
        self.vo: dict[str, int] = {}
        for k, module in convs.items():
            self.vo.setdefault(k[-1], module.vo)
            assert self.vo[k[-1]] == module.vo

    def forward(
        self, x_dict: dict, edge_index_dict: dict, edge_attr_dict: dict
    ) -> tuple[dict, dict]:
        out_dict: dict[str, list] = defaultdict(list)
        out_edge = {}
        for edge_type, edge_index in edge_index_dict.items():
            src, _, dst = edge_type
            conv = self.convs[_group_edge_key(edge_type)]
            msg, edge = conv(
                x_dict[src], x_dict[dst], edge_index, edge_attr_dict[edge_type]
            )
            out_dict[dst].append(msg)
            if edge is not None:
                out_edge[edge_type] = edge
        # sum over relations (upstream group(..., 'sum'))
        node_out = {
            k: tuple(torch.stack(t, dim=0).sum(0) for t in zip(*vals))
            for k, vals in out_dict.items()
        }
        return node_out, out_edge


class GVPHeteroConv(nn.Module):
    """Messages ``[x_j, e_ij, x_i] -> GVPs`` summed at the destination."""

    def __init__(
        self,
        in_dims: tuple[int, int],
        out_dims: tuple[int, int],
        edge_dims: tuple[int, int],
        in_dims_other: tuple[int, int] | None = None,
        n_layers: int = 3,
        activations: tuple = (F.relu, torch.sigmoid),
        vector_gate: bool = False,  # noqa: FBT001, FBT002
        update_edge_attr: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        super().__init__()
        in_dims_other = in_dims_other or in_dims
        self.vo = out_dims[1]
        self.update_edge_attr = update_edge_attr
        gvp = functools.partial(
            GVP, activations=activations, vector_gate=vector_gate
        )
        msg_in = (
            in_dims[0] + in_dims_other[0] + edge_dims[0],
            in_dims[1] + in_dims_other[1] + edge_dims[1],
        )

        def block(out: tuple[int, int]) -> nn.Sequential:
            if n_layers == 1:
                return nn.Sequential(
                    gvp(msg_in, out, activations=(None, None))
                )
            mods = [gvp(msg_in, out)]
            mods += [gvp(out, out) for _ in range(n_layers - 2)]
            mods.append(gvp(out, out, activations=(None, None)))
            return nn.Sequential(*mods)

        self.message_func = block(out_dims)
        self.edge_func = block(edge_dims) if update_edge_attr else None

    def forward(
        self,
        x_src: Tup,
        x_dst: Tup,
        edge_index: torch.Tensor,
        edge_attr: Tup,
    ) -> tuple[Tup, Tup | None]:
        j, i = edge_index
        feat = tuple_cat(
            tuple_index(x_src, j), edge_attr, tuple_index(x_dst, i)
        )
        s, v = self.message_func(feat)
        n_dst = x_dst[0].size(0)
        out_s = s.new_zeros(n_dst, *s.shape[1:]).index_add_(0, i, s)
        out_v = v.new_zeros(n_dst, *v.shape[1:]).index_add_(0, i, v)
        edge = self.edge_func(feat) if self.update_edge_attr else None
        return (out_s, out_v), edge


class GVPHeteroConvLayer(nn.Module):
    """One residual hetero message-passing layer (node and edge updates)."""

    def __init__(
        self,
        conv_dims: dict,
        n_message: int = 3,
        n_feedforward: int = 2,
        drop_rate: float = 0.1,
        activations: tuple = (F.relu, torch.sigmoid),
        vector_gate: bool = False,  # noqa: FBT001, FBT002
        update_edge_attr: bool = False,  # noqa: FBT001, FBT002
        ln_vector_weight: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        super().__init__()
        self.update_edge_attr = update_edge_attr
        conv = functools.partial(
            GVPHeteroConv,
            n_layers=n_message,
            activations=activations,
            vector_gate=vector_gate,
            update_edge_attr=update_edge_attr,
        )

        def feedforward(n_dims: tuple[int, int]) -> nn.Sequential:
            gvp = functools.partial(
                GVP, activations=activations, vector_gate=vector_gate
            )
            if n_feedforward == 1:
                return nn.Sequential(
                    gvp(n_dims, n_dims, activations=(None, None))
                )
            hid = (4 * n_dims[0], 2 * n_dims[1])
            mods = [gvp(n_dims, hid)]
            mods += [gvp(hid, hid) for _ in range(n_feedforward - 2)]
            mods.append(gvp(hid, n_dims, activations=(None, None)))
            return nn.Sequential(*mods)

        self.conv = _Convs({k: conv(*dims) for k, dims in conv_dims.items()})
        node_dims = {k[-1]: dims[1] for k, dims in conv_dims.items()}
        self.norm0 = _ModuleDict(
            {k: LayerNorm(d, ln_vector_weight) for k, d in node_dims.items()}
        )
        self.dropout0 = _ModuleDict({k: Dropout(drop_rate) for k in node_dims})
        self.ff_func = _ModuleDict(
            {k: feedforward(d) for k, d in node_dims.items()}
        )
        self.norm1 = _ModuleDict(
            {k: LayerNorm(d, ln_vector_weight) for k, d in node_dims.items()}
        )
        self.dropout1 = _ModuleDict({k: Dropout(drop_rate) for k in node_dims})
        if update_edge_attr:
            self.edge_norm0 = _ModuleDict(
                {
                    k: LayerNorm(d[2], ln_vector_weight)
                    for k, d in conv_dims.items()
                }
            )
            self.edge_dropout0 = _ModuleDict(
                {k: Dropout(drop_rate) for k in conv_dims}
            )
            self.edge_ff = _ModuleDict(
                {k: feedforward(d[2]) for k, d in conv_dims.items()}
            )
            self.edge_norm1 = _ModuleDict(
                {
                    k: LayerNorm(d[2], ln_vector_weight)
                    for k, d in conv_dims.items()
                }
            )
            self.edge_dropout1 = _ModuleDict(
                {k: Dropout(drop_rate) for k in conv_dims}
            )

    def forward(
        self, x_dict: dict, edge_index_dict: dict, edge_attr_dict: dict
    ) -> tuple[dict, dict] | dict:
        dh_dict, de_dict = self.conv(x_dict, edge_index_dict, edge_attr_dict)

        if self.update_edge_attr:
            for k, edge_attr in edge_attr_dict.items():
                de = de_dict[k]
                edge_attr = self.edge_norm0[k](  # noqa: PLW2901
                    tuple_sum(edge_attr, self.edge_dropout0[k](de))
                )
                de = self.edge_ff[k](edge_attr)
                edge_attr_dict[k] = self.edge_norm1[k](
                    tuple_sum(edge_attr, self.edge_dropout1[k](de))
                )

        for k, x in x_dict.items():
            dh = dh_dict[k]
            x = self.norm0[k](tuple_sum(x, self.dropout0[k](dh)))  # noqa: PLW2901
            dh = self.ff_func[k](x)
            x_dict[k] = self.norm1[k](tuple_sum(x, self.dropout1[k](dh)))

        return (x_dict, edge_attr_dict) if self.update_edge_attr else x_dict


class GVPModel(nn.Module):
    """Heterogeneous GVP-GNN over ligand/pocket nodes and four relations."""

    def __init__(  # noqa: PLR0913
        self,
        node_in_dim_ligand: tuple[int, int],
        node_in_dim_pocket: tuple[int, int],
        edge_in_dim_ligand: tuple[int, int],
        edge_in_dim_pocket: tuple[int, int],
        edge_in_dim_interaction: tuple[int, int],
        node_h_dim_ligand: tuple[int, int],
        node_h_dim_pocket: tuple[int, int],
        edge_h_dim_ligand: tuple[int, int],
        edge_h_dim_pocket: tuple[int, int],
        edge_h_dim_interaction: tuple[int, int],
        node_out_dim_ligand: tuple[int, int] | None = None,
        node_out_dim_pocket: tuple[int, int] | None = None,
        edge_out_dim_ligand: tuple[int, int] | None = None,
        edge_out_dim_pocket: tuple[int, int] | None = None,
        edge_out_dim_interaction: tuple[int, int] | None = None,
        num_layers: int = 3,
        drop_rate: float = 0.1,
        vector_gate: bool = False,  # noqa: FBT001, FBT002
        update_edge_attr: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        super().__init__()
        self.update_edge_attr = update_edge_attr
        none_act = (None, None)

        def gvp(i: tuple, o: tuple) -> GVP:
            return GVP(i, o, activations=none_act, vector_gate=vector_gate)

        ll, pp = ("ligand", "", "ligand"), ("pocket", "", "pocket")
        lp, pl = ("ligand", "", "pocket"), ("pocket", "", "ligand")
        self.node_in = nn.ModuleDict(
            {
                "ligand": gvp(node_in_dim_ligand, node_h_dim_ligand),
                "pocket": gvp(node_in_dim_pocket, node_h_dim_pocket),
            }
        )
        self.edge_in = _ModuleDict(
            {
                ll: gvp(edge_in_dim_ligand, edge_h_dim_ligand),
                pp: gvp(edge_in_dim_pocket, edge_h_dim_pocket),
                lp: gvp(edge_in_dim_interaction, edge_h_dim_interaction),
                pl: gvp(edge_in_dim_interaction, edge_h_dim_interaction),
            }
        )
        conv_dims = {
            ll: (node_h_dim_ligand, node_h_dim_ligand, edge_h_dim_ligand),
            pp: (node_h_dim_pocket, node_h_dim_pocket, edge_h_dim_pocket),
            lp: (
                node_h_dim_ligand,
                node_h_dim_pocket,
                edge_h_dim_interaction,
                node_h_dim_pocket,
            ),
            pl: (
                node_h_dim_pocket,
                node_h_dim_ligand,
                edge_h_dim_interaction,
                node_h_dim_ligand,
            ),
        }
        self.layers = nn.ModuleList(
            GVPHeteroConvLayer(
                conv_dims,
                drop_rate=drop_rate,
                update_edge_attr=update_edge_attr,
                activations=(F.relu, None),
                vector_gate=vector_gate,
                ln_vector_weight=True,
            )
            for _ in range(num_layers)
        )

        def opt(i: tuple, o: tuple | None) -> GVP | None:
            return gvp(i, o) if o is not None else None

        self.node_out = nn.ModuleDict(
            {
                "ligand": gvp(node_h_dim_ligand, node_out_dim_ligand),
                "pocket": opt(node_h_dim_pocket, node_out_dim_pocket),
            }
        )
        self.edge_out = _ModuleDict(
            {
                ll: opt(edge_h_dim_ligand, edge_out_dim_ligand),
                pp: opt(edge_h_dim_pocket, edge_out_dim_pocket),
                lp: opt(edge_h_dim_interaction, edge_out_dim_interaction),
                pl: opt(edge_h_dim_interaction, edge_out_dim_interaction),
            }
        )

    def forward(
        self,
        node_attr: dict,
        batch_mask: dict,  # noqa: ARG002 - kept for upstream signature parity
        edge_index: dict,
        edge_attr: dict,
    ) -> tuple[dict, dict]:
        for k in node_attr:
            node_attr[k] = self.node_in[k](node_attr[k])
        for k in edge_attr:
            edge_attr[k] = self.edge_in[k](edge_attr[k])
        for layer in self.layers:
            out = layer(node_attr, edge_index, edge_attr)
            if self.update_edge_attr:
                node_attr, edge_attr = out
            else:
                node_attr = out
        for k in node_attr:
            node_attr[k] = (
                self.node_out[k](node_attr[k])
                if self.node_out[k] is not None
                else None
            )
        if self.update_edge_attr:
            for k in edge_attr:
                if self.edge_out[k] is not None:
                    edge_attr[k] = self.edge_out[k](edge_attr[k])
        return node_attr, edge_attr


__all__: list[str] = [
    "GVP",
    "Dropout",
    "GVPHeteroConv",
    "GVPHeteroConvLayer",
    "GVPModel",
    "LayerNorm",
    "VectorLayerNorm",
    "ensure_tuple",
    "norm_no_nan",
    "normalize",
    "scalar_cat",
    "tuple_cat",
    "tuple_index",
    "tuple_sum",
    "vector_cat",
]
