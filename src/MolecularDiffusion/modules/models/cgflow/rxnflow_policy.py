"""RxnFlow GraphTransformer GFlowNet policy for 3DSynthFlow inference.

Ported from ``tsa87/cgflow`` (commit ``89fe0213``):
``src/gflownet/models/graph_transformer.py``,
``src/rxnflow/models/{gfn,nn}.py``, and
``src/rxnflow/policy/action_categorical.py``.
Parameter names match ``3dsynthflow_tacogfn.ckpt`` verbatim.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torch_geometric.data as gd
import torch_geometric.nn as gnn
from torch import nn
from torch_geometric.utils import add_self_loops

from .synth_env import (
    ActionSubspace,
    ActionSubspaceForProtocol,
    RxnActionType,
    SynthesisEnvContext3D,
)


def _gt_mlp(
    n_in: int,
    n_hid: int,
    n_out: int,
    n_layer: int,
    act: type[nn.Module] = nn.LeakyReLU,
) -> nn.Sequential:
    dims = [n_in] + [n_hid] * n_layer + [n_out]
    layers: list[nn.Module] = []
    for i in range(n_layer + 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < n_layer:
            layers.append(act())
    return nn.Sequential(*layers)


def _rxn_mlp(
    n_in: int,
    n_hid: int,
    n_out: int,
    n_layer: int,
    act: type[nn.Module] = nn.LeakyReLU,
    dropout: float = 0.0,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(n_layer):
        d_in = n_in if i == 0 else n_hid
        layers.append(nn.Linear(d_in, n_hid))
        layers.append(act())
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(n_hid, n_out))
    return nn.Sequential(*layers)


class GraphTransformer(nn.Module):
    """Virtual-node conditioned GraphTransformer matching upstream GFlowNet."""

    def __init__(
        self,
        x_dim: int,
        e_dim: int,
        g_dim: int,
        num_emb: int = 64,
        num_layers: int = 4,
        num_heads: int = 2,
        ln_type: str = "pre",
        concat: bool = True,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.ln_type = ln_type
        self.x2h = _gt_mlp(x_dim, num_emb, num_emb, 2)
        self.e2h = _gt_mlp(e_dim, num_emb, num_emb, 2)
        self.c2h = _gt_mlp(max(1, g_dim), num_emb, num_emb, 2)
        n_att = num_emb * num_heads if concat else num_emb
        blocks: list[nn.Module] = []
        for _ in range(num_layers):
            blocks.extend(
                [
                    gnn.GENConv(
                        num_emb, num_emb, num_layers=1, aggr="add", norm=None
                    ),
                    gnn.TransformerConv(
                        num_emb * 2,
                        n_att // num_heads,
                        edge_dim=num_emb,
                        heads=num_heads,
                    ),
                    gnn.Linear(n_att, num_emb),
                    gnn.LayerNorm(num_emb, affine=False),
                    _gt_mlp(num_emb, num_emb * 4, num_emb, 1),
                    gnn.LayerNorm(num_emb, affine=False),
                    gnn.Linear(num_emb, num_emb * 2),
                ]
            )
        self.graph2emb = nn.ModuleList(blocks)

    def forward(
        self, g: gd.Batch, cond: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        o = self.x2h(g.x)
        e = self.e2h(g.edge_attr)
        c = self.c2h(
            cond
            if cond is not None
            else torch.ones((g.num_graphs, 1), device=g.x.device)
        )
        n_nodes = int(g.x.shape[0])
        u = torch.arange(n_nodes, device=o.device)
        v = g.batch + n_nodes
        aug_ei = torch.cat(
            [g.edge_index, torch.stack([u, v]), torch.stack([v, u])], dim=1
        )
        e_p = torch.zeros((n_nodes * 2, e.shape[1]), device=o.device)
        e_p[:, 0] = 1.0
        aug_e = torch.cat([e, e_p], dim=0)
        aug_ei, aug_e = add_self_loops(aug_ei, aug_e, "mean")
        aug_batch = torch.cat(
            [g.batch, torch.arange(c.shape[0], device=o.device)], dim=0
        )
        o = torch.cat([o, c], dim=0)

        for i in range(self.num_layers):
            gen, trans, linear, norm1, ff, norm2, cscale = self.graph2emb[
                i * 7 : (i + 1) * 7
            ]
            cs = cscale(c[aug_batch])
            if self.ln_type == "post":
                agg = gen(o, aug_ei, aug_e)
                lh = linear(trans(torch.cat([o, agg], dim=1), aug_ei, aug_e))
                scale, shift = cs[:, : lh.shape[1]], cs[:, lh.shape[1] :]
                o = norm1(o + lh * scale + shift, aug_batch)
                o = norm2(o + ff(o), aug_batch)
            else:
                o_norm = norm1(o, aug_batch)
                agg = gen(o_norm, aug_ei, aug_e)
                lh = linear(
                    trans(torch.cat([o_norm, agg], dim=1), aug_ei, aug_e)
                )
                scale, shift = cs[:, : lh.shape[1]], cs[:, lh.shape[1] :]
                o = o + lh * scale + shift
                o = o + ff(norm2(o, aug_batch))

        o_final = o[: -c.shape[0]]
        glob = torch.cat(
            [gnn.global_mean_pool(o_final, g.batch), o[-c.shape[0] :]], dim=1
        )
        return o_final, glob


class BlockEmbedding(nn.Module):
    """Building-block embedding MLP (block type + property + MACCS/Morgan FP)."""

    def __init__(
        self,
        fp_dim: int,
        prop_dim: int,
        n_type: int,
        n_hid: int = 64,
        n_out: int = 64,
        n_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.emb_type = nn.Embedding(n_type, n_hid)
        self.lin_fp = nn.Sequential(
            nn.Linear(fp_dim, n_hid),
            nn.LayerNorm(n_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.lin_prop = nn.Sequential(
            nn.Linear(prop_dim, n_hid),
            nn.LayerNorm(n_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.mlp = _rxn_mlp(
            3 * n_hid, n_hid, n_out, n_layers, act=nn.SiLU, dropout=dropout
        )

    def forward(
        self, typ: torch.Tensor, prop: torch.Tensor, fp: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat(
            [self.emb_type(typ), self.lin_fp(fp), self.lin_prop(prop)], dim=-1
        )
        return self.mlp(x)


class RxnActionCategorical:
    """Importance-weighted categorical over subsampled synthesis actions."""

    def __init__(
        self,
        logits: list[torch.Tensor],
        action_subspace: ActionSubspace,
        ctx: SynthesisEnvContext3D,
    ) -> None:
        self.ctx = ctx
        self.action_subspace = action_subspace
        self.dev = logits[0].device
        self.num_graphs = int(logits[0].shape[0])
        self._masked_logits = logits

    def sample(self) -> list[tuple[int, int, int]]:
        """Sample ``(protocol_idx, block_type_idx, global_block_idx)`` per graph."""
        gumbels: list[torch.Tensor] = []
        for logit in self._masked_logits:
            if logit.shape[1] == 0:
                gumbels.append(
                    torch.full(
                        (self.num_graphs, 1), -torch.inf, device=self.dev
                    )
                )
                continue
            u = torch.rand(logit.shape, device=self.dev).clamp(1e-12, 1.0 - 1e-7)
            gumbels.append(logit - (-u.log()).log())

        max_pairs = [torch.max(t, dim=1) for t in gumbels]
        max_vals = torch.stack([p[0] for p in max_pairs], dim=0)
        proto_idxs = torch.argmax(max_vals, dim=0).tolist()
        col_idxs = [int(max_pairs[p][1][i]) for i, p in enumerate(proto_idxs)]

        actions: list[tuple[int, int, int]] = []
        for proto_idx, col_idx in zip(proto_idxs, col_idxs, strict=True):
            subspace = self.action_subspace[proto_idx]
            ofs = col_idx
            chosen: tuple[int, int, int] | None = None
            for btype_idx, idcs in enumerate(subspace.subsamples.values()):
                if ofs < len(idcs):
                    chosen = (proto_idx, btype_idx, int(idcs[ofs]))
                    break
                ofs -= len(idcs)
            if chosen is None:
                # Fallback to first valid entry of protocol.
                first_idcs = next(iter(subspace.subsamples.values()))
                chosen = (proto_idx, 0, int(first_idcs[0]))
            actions.append(chosen)
        return actions


class RxnFlowPolicy(nn.Module):
    """RxnFlow Trajectory-Balance policy for 3DSynthFlow inference."""

    def __init__(
        self,
        x_dim: int,
        e_dim: int,
        g_dim: int,
        num_cond_dim: int,
        block_fp_dim: int,
        block_prop_dim: int,
        num_block_types: int,
        protocol_names: list[str],
        num_emb: int = 64,
        num_mlp_layers: int = 1,
        num_emb_block: int = 64,
        num_mlp_layers_block: int = 1,
        gt_num_layers: int = 4,
        gt_num_heads: int = 2,
        gt_ln_type: str = "pre",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        num_glob_final = num_emb * 2
        self.transf = GraphTransformer(
            x_dim=x_dim,
            e_dim=e_dim,
            g_dim=g_dim,
            num_emb=num_emb,
            num_layers=gt_num_layers,
            num_heads=gt_num_heads,
            ln_type=gt_ln_type,
        )
        self.norm_state = nn.LayerNorm(num_glob_final)
        self.emb_block = BlockEmbedding(
            fp_dim=block_fp_dim,
            prop_dim=block_prop_dim,
            n_type=num_block_types,
            n_hid=num_emb_block,
            n_out=num_emb_block,
            n_layers=num_mlp_layers_block,
            dropout=0.0,
        )
        self.mlp_mdp = nn.ModuleDict(
            {
                "firstblock": _rxn_mlp(
                    num_glob_final,
                    num_emb,
                    num_emb_block,
                    num_mlp_layers,
                    act=nn.SiLU,
                    dropout=dropout,
                ),
                "birxn": _rxn_mlp(
                    num_glob_final,
                    num_emb,
                    num_emb_block,
                    num_mlp_layers,
                    act=nn.SiLU,
                    dropout=dropout,
                ),
            }
        )
        self.emb_protocol = nn.ParameterDict(
            {
                name: nn.Parameter(torch.randn(num_glob_final))
                for name in protocol_names
            }
        )
        self.act_mdp = nn.SiLU()
        self._emb2graph_out = _rxn_mlp(
            num_glob_final,
            num_emb,
            1,
            num_mlp_layers,
            act=nn.LeakyReLU,
            dropout=dropout,
        )
        self._logZ = _rxn_mlp(
            num_cond_dim, num_emb * 2, 1, 2, act=nn.LeakyReLU, dropout=dropout
        )
        self._logit_scale = _rxn_mlp(
            num_cond_dim, num_emb * 2, 1, 2, act=nn.LeakyReLU, dropout=dropout
        )

    def logit_scale(self, cond: torch.Tensor) -> torch.Tensor:
        return F.elu(self._logit_scale(cond).view(-1)) + 1.0

    def _score_protocol(
        self,
        emb: torch.Tensor,
        subspace: ActionSubspaceForProtocol,
        ctx: SynthesisEnvContext3D,
        protocol_name: str,
        head_key: str,
    ) -> torch.Tensor:
        dev = emb.device
        if not subspace.subsamples:
            return torch.full(
                (emb.shape[0], 0), -torch.inf, dtype=torch.float32, device=dev
            )
        block_data = [
            ctx.get_block_data(bt, idcs)
            for bt, idcs in subspace.subsamples.items()
        ]
        typs, props, fps = zip(*block_data, strict=True)
        typ = torch.cat(typs).to(dev)
        prop = torch.cat(props).to(dev)
        fp = torch.cat(fps).to(dtype=torch.float32, device=dev)
        e_proto = self.emb_protocol[protocol_name].view(1, -1)
        state_emb = self.mlp_mdp[head_key](self.act_mdp(emb + e_proto))
        block_emb = self.emb_block(typ, prop, fp)
        return state_emb @ block_emb.T

    @torch.no_grad()
    def forward_categorical(
        self,
        g: gd.Batch,
        cond: torch.Tensor,
        subspace: ActionSubspace,
        ctx: SynthesisEnvContext3D,
    ) -> RxnActionCategorical:
        _, emb = self.transf(g, torch.cat([cond, g.graph_attr], dim=-1))
        emb = self.norm_state(emb)
        protocol_masks = list(torch.unbind(g.protocol_mask, dim=1))
        scale = self.logit_scale(cond)
        dev = emb.device
        n_graphs = int(emb.shape[0])

        masked_logits: list[torch.Tensor] = []
        for idx, proto in enumerate(ctx.protocols):
            sub = subspace[proto.name]
            n_act = sub.num_actions
            pmask = protocol_masks[idx]
            head = (
                "firstblock"
                if proto.action is RxnActionType.FirstBlock
                else "birxn"
            )
            if pmask.all():
                lg = self._score_protocol(emb, sub, ctx, proto.name, head)
                lg = lg * scale.view(-1, 1)
            elif pmask.any():
                allowed = self._score_protocol(
                    emb[pmask], sub, ctx, proto.name, head
                )
                allowed = allowed * scale[pmask].view(-1, 1)
                lg = torch.full(
                    (n_graphs, n_act),
                    -torch.inf,
                    dtype=torch.float32,
                    device=dev,
                )
                lg[pmask] = allowed
            else:
                lg = torch.full(
                    (n_graphs, n_act),
                    -torch.inf,
                    dtype=torch.float32,
                    device=dev,
                )
            masked_logits.append(lg)
        return RxnActionCategorical(masked_logits, subspace, ctx)


class _DummyUnpickled:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


class _ShimUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.startswith(("gflownet", "rxnflow", "synthflow", "cgflow")):
            return _DummyUnpickled
        return super().find_class(module, name)


class _ShimPickleModule:
    Unpickler = _ShimUnpickler
    UnpicklingError = pickle.UnpicklingError

    @staticmethod
    def load(file_obj: Any) -> Any:
        return _ShimUnpickler(file_obj).load()


def load_rxnflow_checkpoint(
    ckpt_path: str | Path,
    protocol_names: list[str],
    device: str | torch.device = "cpu",
    use_sampling_model: bool = True,
) -> tuple[RxnFlowPolicy, dict[str, int]]:
    """Load an upstream ``3dsynthflow_tacogfn.ckpt`` into :class:`RxnFlowPolicy`.

    Inspects tensor shapes directly from the checkpoint state dict so both
    full Enamine Stock and subset ``smoke_env`` directories load cleanly
    with ``strict=True``.
    """
    ckpt = torch.load(
        str(ckpt_path),
        map_location="cpu",
        weights_only=False,
        pickle_module=_ShimPickleModule,
    )
    if use_sampling_model and "sampling_model_state_dict" in ckpt:
        sd = ckpt["sampling_model_state_dict"][0]
    elif "models_state_dict" in ckpt:
        sd = ckpt["models_state_dict"][0]
    elif "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    else:
        sd = ckpt

    x_dim = int(sd["transf.x2h.0.weight"].shape[1])
    e_dim = int(sd["transf.e2h.0.weight"].shape[1])
    g_dim = int(sd["transf.c2h.0.weight"].shape[1])
    num_emb = int(sd["transf.x2h.0.weight"].shape[0])
    num_cond_dim = int(sd["_logit_scale.0.weight"].shape[1])
    num_block_types = int(sd["emb_block.emb_type.weight"].shape[0])
    num_emb_block = int(sd["emb_block.emb_type.weight"].shape[1])
    block_fp_dim = int(sd["emb_block.lin_fp.0.weight"].shape[1])
    block_prop_dim = int(sd["emb_block.lin_prop.0.weight"].shape[1])

    # Count GraphTransformer layers (7 modules per layer).
    max_g2e = max(
        int(k.split(".")[2])
        for k in sd
        if k.startswith("transf.graph2emb.")
    )
    gt_num_layers = (max_g2e + 1) // 7

    ckpt_protos = [
        k.removeprefix("emb_protocol.")
        for k in sd
        if k.startswith("emb_protocol.")
    ]
    all_protos = list(dict.fromkeys([*ckpt_protos, *protocol_names]))

    policy = RxnFlowPolicy(
        x_dim=x_dim,
        e_dim=e_dim,
        g_dim=g_dim,
        num_cond_dim=num_cond_dim,
        block_fp_dim=block_fp_dim,
        block_prop_dim=block_prop_dim,
        num_block_types=num_block_types,
        protocol_names=all_protos,
        num_emb=num_emb,
        num_mlp_layers=1,
        num_emb_block=num_emb_block,
        num_mlp_layers_block=1,
        gt_num_layers=gt_num_layers,
        gt_num_heads=2,
        gt_ln_type="pre",
        dropout=0.0,
    )
    missing, unexpected = policy.load_state_dict(sd, strict=False)
    # Any missing keys must only be extra protocol_names not in ckpt.
    real_missing = [k for k in missing if not k.startswith("emb_protocol.")]
    if real_missing or unexpected:
        raise RuntimeError(
            f"RxnFlowPolicy checkpoint mismatch: missing={real_missing}, "
            f"unexpected={unexpected}"
        )
    policy.to(device).eval()
    meta = {
        "x_dim": x_dim,
        "e_dim": e_dim,
        "g_dim": g_dim,
        "num_cond_dim": num_cond_dim,
        "num_block_types": num_block_types,
    }
    return policy, meta
