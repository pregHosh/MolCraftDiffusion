"""Prediction heads and insertion decoders for Morph DiT."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical, Independent, Normal
from torch_geometric.utils import scatter

from MolecularDiffusion.modules.models.morph.layers import RBFEmbedding

if TYPE_CHECKING:
    from collections.abc import Mapping

    from MolecularDiffusion.modules.models.morph.vocab import (
        ChemBatch,
        InsertedAtoms,
    )


def _small_output_init(linear: nn.Linear, std: float) -> None:
    if std < 0:
        msg = f"output init std must be non-negative, got {std}"
        raise ValueError(msg)
    if std == 0:
        nn.init.zeros_(linear.weight)
    else:
        nn.init.normal_(linear.weight, mean=0.0, std=std)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


def _logit(probability: float) -> float:
    if not 0.0 < probability < 1.0:
        msg = f"initial_probability must lie in (0, 1), got {probability}"
        raise ValueError(msg)
    return math.log(probability) - math.log1p(-probability)


def _inverse_softplus(rate: float) -> float:
    if rate <= 0:
        msg = f"initial_rate must be positive, got {rate}"
        raise ValueError(msg)
    return rate if rate > 20.0 else math.log(math.expm1(rate))


def _set_categorical_bias(
    linear: nn.Linear, probabilities: torch.Tensor
) -> None:
    assert linear.bias is not None
    probs = torch.as_tensor(
        probabilities, device=linear.bias.device, dtype=linear.bias.dtype
    ).flatten()
    if probs.numel() != linear.out_features:
        msg = (
            f"categorical prior has {probs.numel()} entries, expected "
            f"{linear.out_features}"
        )
        raise ValueError(msg)
    log_prior = probs.clamp_min(1e-8).log()
    linear.bias.data.copy_(log_prior - log_prior.mean())


def _build_rbf_embedding(
    rbf_embedding_args: Mapping[str, Any] | RBFEmbedding | None,
) -> RBFEmbedding:
    if rbf_embedding_args is None:
        return RBFEmbedding()
    if isinstance(rbf_embedding_args, RBFEmbedding):
        return rbf_embedding_args
    kwargs = {
        k: v
        for k, v in dict(rbf_embedding_args).items()
        if not k.startswith("_")
    }
    return RBFEmbedding(**kwargs)


def get_typed_gmm_components(
    gmm_output: Mapping[str, torch.Tensor],
) -> tuple[Categorical, Independent, Categorical, Categorical]:
    """Build Torch distributions from GMM insertion head predictions."""
    mu = gmm_output["mu"]
    sigma = gmm_output["sigma"]
    pi = gmm_output["pi"]
    a_probs = gmm_output["a_probs"]
    c_probs = gmm_output["c_probs"]
    if mu.dim() == 2:
        mu = mu.unsqueeze(0)
        sigma = sigma.unsqueeze(0)
        pi = pi.unsqueeze(0)
        a_probs = a_probs.unsqueeze(0)
        c_probs = c_probs.unsqueeze(0)
    pi32 = pi.float()
    pi32 = pi32 / pi32.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    mix_dist = Categorical(probs=pi32.unsqueeze(1))
    x_dist = Independent(
        Normal(mu.unsqueeze(1), sigma.unsqueeze(1).unsqueeze(-1)), 1
    )
    a32 = a_probs.float()
    a32 = a32 / a32.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    c32 = c_probs.float()
    c32 = c32 / c32.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return (
        mix_dist,
        x_dist,
        Categorical(probs=a32.unsqueeze(1)),
        Categorical(probs=c32.unsqueeze(1)),
    )


def sample_from_typed_gmm(
    gmm_params: Mapping[str, torch.Tensor],
    num_samples: int,
    num_components: int = 10,
    dimension: int = 3,
    n_atom_types: int = 10,
    n_charge_types: int = 5,
    squeeze_output: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample inserted atom positions, types, and charges from a typed GMM."""
    del num_components
    mix_w, x_dist, a_dist, c_dist = get_typed_gmm_components(gmm_params)
    comp_idx = mix_w.sample((num_samples,)).permute(1, 0, 2).squeeze(-1)

    means_all = x_dist.base_dist.loc.squeeze(1)
    scales_all = x_dist.base_dist.scale.squeeze(1)
    logits_all_a = a_dist.logits.squeeze(1)
    logits_all_c = c_dist.logits.squeeze(1)

    idx = comp_idx.unsqueeze(-1)
    chosen_means = torch.gather(means_all, 1, idx.expand(-1, -1, dimension))
    chosen_scales = torch.gather(scales_all, 1, idx.expand(-1, -1, dimension))
    chosen_logits_a = torch.gather(
        logits_all_a, 1, idx.expand(-1, -1, n_atom_types)
    )
    chosen_logits_c = torch.gather(
        logits_all_c, 1, idx.expand(-1, -1, n_charge_types)
    )

    sampled_x = Normal(chosen_means, chosen_scales).sample()
    sampled_a = Categorical(logits=chosen_logits_a).sample()
    sampled_c = Categorical(logits=chosen_logits_c).sample()
    if squeeze_output:
        return (
            sampled_x.squeeze(0),
            sampled_a.squeeze(0),
            sampled_c.squeeze(0),
        )
    return sampled_x, sampled_a, sampled_c


class SwiGLUReadoutAdapter(nn.Module):
    """Pre-normalized SwiGLU feature adapter."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        """Initialize RMSNorm and SwiGLU gate/value projection."""
        super().__init__()
        if input_dim <= 0 or output_dim <= 0:
            msg = f"adapter dims must be positive: {input_dim}->{output_dim}"
            raise ValueError(msg)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.norm = nn.RMSNorm(self.input_dim, eps=1e-6)
        self.gate_value = nn.Linear(self.input_dim, 2 * self.output_dim)
        nn.init.xavier_uniform_(self.gate_value.weight)
        nn.init.zeros_(self.gate_value.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Normalize ``features`` and apply SiLU-gated projection."""
        gate, value = self.gate_value(self.norm(features)).chunk(2, dim=-1)
        return F.silu(gate) * value


class MultiHeadModule(nn.Module):
    """Task-specific SwiGLU readout adapters and linear projections."""

    _LEVEL_CONFIG_KEYS = {
        "node": "node_heads",
        "graph": "graph_heads",
        "edge": "edge_heads",
    }

    def __init__(
        self,
        heads_configs: Mapping[str, Any],
        output_init_std: float = 1e-3,
        independent_adapters: bool = True,
    ) -> None:
        """Initialize node, graph, and edge prediction heads."""
        super().__init__()
        self.output_init_std = float(output_init_std)
        self.independent_adapters = bool(independent_adapters)
        self.graph_aggregation = str(
            heads_configs.get("graph_aggregation", "mean")
        )
        self.adapters = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        self.head_types: dict[str, str] = {}
        self.head_adapter_keys: dict[str, str] = {}
        self.has_graph_heads = False
        self.has_edge_heads = False

        adapter_specs: dict[str, tuple[int, int]] = {}
        for level, config_key in self._LEVEL_CONFIG_KEYS.items():
            level_configs = heads_configs.get(config_key)
            if level_configs is None:
                continue
            if level == "graph":
                self.has_graph_heads = True
            elif level == "edge":
                self.has_edge_heads = True

            for name, cfg in level_configs.items():
                input_dim = int(cfg["input_dim"])
                output_dim = int(cfg["output_dim"])
                adapter_dim = int(cfg["adapter_dim"])
                group = (
                    name
                    if self.independent_adapters
                    else str(cfg.get("group", "default"))
                )
                adapter_key = f"{level}_{group}"
                spec = (input_dim, adapter_dim)
                if (
                    adapter_key in adapter_specs
                    and adapter_specs[adapter_key] != spec
                ):
                    msg = f"Adapter {adapter_key!r} dimension mismatch"
                    raise ValueError(msg)
                adapter_specs[adapter_key] = spec

                projection = nn.Linear(adapter_dim, output_dim)
                _small_output_init(projection, self.output_init_std)
                if "initial_probability" in cfg:
                    nn.init.constant_(
                        projection.bias,
                        _logit(float(cfg["initial_probability"])),
                    )
                elif "initial_rate" in cfg:
                    nn.init.constant_(
                        projection.bias,
                        _inverse_softplus(float(cfg["initial_rate"])),
                    )

                self.heads[name] = projection
                self.head_types[name] = level
                self.head_adapter_keys[name] = adapter_key

        for key, (in_dim, out_dim) in adapter_specs.items():
            self.adapters[key] = SwiGLUReadoutAdapter(in_dim, out_dim)
        self.rate_heads = tuple(name for name in self.heads if "rate" in name)
        self.edge_heads = tuple(
            name for name, lvl in self.head_types.items() if lvl == "edge"
        )

    def initialize_class_priors(
        self,
        *,
        atom: torch.Tensor | None = None,
        charge: torch.Tensor | None = None,
        edge: torch.Tensor | None = None,
    ) -> None:
        """Initialize categorical head output biases from token marginals."""
        priors = {
            "atom_type_head": atom,
            "charge_head": charge,
            "edge_type_head": edge,
        }
        for name, probs in priors.items():
            if probs is not None and name in self.heads:
                head = self.heads[name]
                assert isinstance(head, nn.Linear)
                _set_categorical_bias(head, probs)

    def _graph_features(
        self, h: torch.Tensor, batch: torch.Tensor | None
    ) -> torch.Tensor:
        if batch is None:
            msg = "batch is required when graph heads are configured"
            raise ValueError(msg)
        num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
        if self.graph_aggregation in {"mean", "sum"}:
            return scatter(
                h,
                batch,
                dim=0,
                dim_size=num_graphs,
                reduce=self.graph_aggregation,
            )
        msg = f"Unknown graph aggregation: {self.graph_aggregation}"
        raise ValueError(msg)

    def forward(
        self,
        h: torch.Tensor,
        batch: torch.Tensor | None,
        edge_attr: torch.Tensor | None = None,
        full_to_triu: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate node, graph, and edge heads."""
        sources: dict[str, torch.Tensor] = {"node": h}
        if self.has_graph_heads:
            sources["graph"] = self._graph_features(h, batch)
        if self.has_edge_heads:
            if edge_attr is None:
                msg = "edge_attr is required when edge heads are configured"
                raise ValueError(msg)
            sources["edge"] = edge_attr

        adapter_cache: dict[str, torch.Tensor] = {}
        outputs: dict[str, torch.Tensor] = {}
        for name, projection in self.heads.items():
            adapter_key = self.head_adapter_keys[name]
            if adapter_key not in adapter_cache:
                level = self.head_types[name]
                adapter_cache[adapter_key] = self.adapters[adapter_key](
                    sources[level]
                )
            outputs[name] = projection(adapter_cache[adapter_key])

        for name in self.rate_heads:
            outputs[name] = F.softplus(outputs[name])
        if full_to_triu is not None:
            for name in self.edge_heads:
                outputs[name] = outputs[name][full_to_triu]
        return outputs


class UnimodalInsertionHead(nn.Module):
    """Position and categorical content head for nearest pending insertion."""

    def __init__(
        self,
        hidden_dim: int,
        N_a: int,  # noqa: N803
        N_c: int,  # noqa: N803
        readout_dim: int,
        output_init_std: float = 1e-3,
        independent_adapters: bool = True,
    ) -> None:
        """Initialize unimodal insertion adapters and linear projections."""
        super().__init__()
        self.N_a = int(N_a)
        self.N_c = int(N_c)
        self.independent_adapters = bool(independent_adapters)
        if self.independent_adapters:
            self.adapters = nn.ModuleDict(
                {
                    name: SwiGLUReadoutAdapter(
                        int(hidden_dim), int(readout_dim)
                    )
                    for name in ("atom", "charge", "offset")
                }
            )
        else:
            self.adapter = SwiGLUReadoutAdapter(
                int(hidden_dim), int(readout_dim)
            )
        self.atom_projection = nn.Linear(int(readout_dim), self.N_a)
        self.charge_projection = nn.Linear(int(readout_dim), self.N_c)
        self.offset_projection = nn.Linear(int(readout_dim), 3)
        _small_output_init(self.atom_projection, float(output_init_std))
        _small_output_init(self.charge_projection, float(output_init_std))
        _small_output_init(self.offset_projection, float(output_init_std))

    def initialize_class_priors(
        self,
        atom: torch.Tensor | None = None,
        charge: torch.Tensor | None = None,
    ) -> None:
        """Initialize inserted-atom and charge biases from token priors."""
        if atom is not None:
            _set_categorical_bias(self.atom_projection, atom)
        if charge is not None:
            _set_categorical_bias(self.charge_projection, charge)

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        edge_index: tuple[torch.Tensor, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Predict insertion position ``mu`` and ``a_logits``/``c_logits``."""
        del edge_index
        if self.independent_adapters:
            atom_feat = self.adapters["atom"](h)
            charge_feat = self.adapters["charge"](h)
            offset_feat = self.adapters["offset"](h)
        else:
            feat = self.adapter(h)
            atom_feat = charge_feat = offset_feat = feat
        return {
            "mu": x + self.offset_projection(offset_feat),
            "a_logits": self.atom_projection(atom_feat),
            "c_logits": self.charge_projection(charge_feat),
        }


class GMMInsertionHead(nn.Module):
    """Mixture insertion head for multi-component spatial/type prediction."""

    def __init__(
        self,
        hidden_dim: int,
        num_components: int,
        N_a: int,  # noqa: N803
        N_c: int,  # noqa: N803
        readout_dim: int | None = None,
        output_init_std: float = 1e-3,
        sigma_min: float = 0.05,
        sigma_max: float = 2.0,
        sigma_init: float = 0.5,
    ) -> None:
        """Initialize bounded Gaussian mixture insertion head."""
        super().__init__()
        if readout_dim is None:
            readout_dim = hidden_dim
        self.num_components = int(num_components)
        self.N_a = int(N_a)
        self.N_c = int(N_c)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)

        self.adapter = SwiGLUReadoutAdapter(int(hidden_dim), int(readout_dim))
        self.mixture_projection = nn.Linear(
            int(readout_dim), self.num_components
        )
        self.scale_projection = nn.Linear(
            int(readout_dim), self.num_components
        )
        self.atom_projection = nn.Linear(
            int(readout_dim), self.num_components * self.N_a
        )
        self.charge_projection = nn.Linear(
            int(readout_dim), self.num_components * self.N_c
        )
        self.offset_projection = nn.Linear(
            int(readout_dim), self.num_components * 3
        )

        _small_output_init(self.mixture_projection, 0.0)
        _small_output_init(self.scale_projection, 0.0)
        _small_output_init(self.atom_projection, 0.0)
        _small_output_init(self.charge_projection, 0.0)
        _small_output_init(self.offset_projection, float(output_init_std))

        log_min = math.log(self.sigma_min)
        log_max = math.log(self.sigma_max)
        init_frac = (math.log(float(sigma_init)) - log_min) / (
            log_max - log_min
        )
        nn.init.constant_(self.scale_projection.bias, _logit(init_frac))

    def initialize_class_priors(
        self,
        atom: torch.Tensor | None = None,
        charge: torch.Tensor | None = None,
    ) -> None:
        """Initialize mixture component categorical biases."""
        if atom is not None:
            bias = self.atom_projection.bias
            atom_t = torch.as_tensor(
                atom, device=bias.device, dtype=bias.dtype
            )
            logits = atom_t.clamp_min(1e-8).log()
            bias.data.copy_(
                (logits - logits.mean()).repeat(self.num_components)
            )
        if charge is not None:
            bias = self.charge_projection.bias
            chg_t = torch.as_tensor(
                charge, device=bias.device, dtype=bias.dtype
            )
            logits = chg_t.clamp_min(1e-8).log()
            bias.data.copy_(
                (logits - logits.mean()).repeat(self.num_components)
            )

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        edge_index: tuple[torch.Tensor, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Predict typed Gaussian mixture parameters per spawning node."""
        del edge_index
        n_nodes = h.shape[0]
        feat = self.adapter(h)
        scale_frac = torch.sigmoid(self.scale_projection(feat))
        log_sigma = math.log(self.sigma_min) + scale_frac * (
            math.log(self.sigma_max) - math.log(self.sigma_min)
        )
        return {
            "pi": F.softmax(self.mixture_projection(feat), dim=-1),
            "mu": x.unsqueeze(1)
            + self.offset_projection(feat).view(
                n_nodes, self.num_components, 3
            ),
            "sigma": log_sigma.exp(),
            "a_probs": F.softmax(
                self.atom_projection(feat).view(
                    n_nodes, self.num_components, self.N_a
                ),
                dim=-1,
            ),
            "c_probs": F.softmax(
                self.charge_projection(feat).view(
                    n_nodes, self.num_components, self.N_c
                ),
                dim=-1,
            ),
        }


class InsertionEdgeHead(nn.Module):
    """Insertion-edge head with asymmetric existing and symmetric branches."""

    def __init__(
        self,
        hidden_dim: int,
        n_edge_types: int,
        n_atom_types: int,
        n_charge_types: int,
        readout_dim: int,
        rbf_embedding_args: Mapping[str, Any] | RBFEmbedding | None = None,
        output_init_std: float = 1e-3,
    ) -> None:
        """Initialize inserted-to-existing and inserted-pair decoders."""
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_edge_types = int(n_edge_types)
        self.n_atom_types = int(n_atom_types)
        self.n_charge_types = int(n_charge_types)
        self.rbf_embedding = _build_rbf_embedding(rbf_embedding_args)
        self._rbf_has_dropout = any(
            isinstance(module, nn.Dropout) and module.p > 0
            for module in self.rbf_embedding.modules()
        )

        dist_feat_dim = self.rbf_embedding.out_dim
        inserted_attr_dim = self.n_atom_types + self.n_charge_types
        existing_input_dim = (
            2 * self.hidden_dim
            + 2 * dist_feat_dim
            + self.n_atom_types
            + inserted_attr_dim
        )
        self.edge_mlp = self._make_decoder(
            existing_input_dim,
            int(readout_dim),
            self.n_edge_types,
            float(output_init_std),
        )

        endpoint_input_dim = (
            self.hidden_dim + dist_feat_dim + inserted_attr_dim
        )
        self.inserted_endpoint = nn.Sequential(
            nn.LayerNorm(endpoint_input_dim),
            nn.Linear(endpoint_input_dim, int(readout_dim)),
            nn.SiLU(),
        )
        pair_input_dim = 2 * int(readout_dim) + dist_feat_dim
        self.inserted_pair_decoder = self._make_decoder(
            pair_input_dim,
            int(readout_dim),
            self.n_edge_types,
            float(output_init_std),
        )
        endpoint_linear = self.inserted_endpoint[1]
        assert isinstance(endpoint_linear, nn.Linear)
        nn.init.xavier_uniform_(endpoint_linear.weight)
        nn.init.zeros_(endpoint_linear.bias)

    @staticmethod
    def _make_decoder(
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        output_init_std: float,
    ) -> nn.Sequential:
        decoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        first_lin = decoder[1]
        last_lin = decoder[-1]
        assert isinstance(first_lin, nn.Linear)
        assert isinstance(last_lin, nn.Linear)
        nn.init.kaiming_normal_(first_lin.weight, nonlinearity="relu")
        nn.init.zeros_(first_lin.bias)
        _small_output_init(last_lin, output_init_std)
        return decoder

    def initialize_edge_prior(self, probabilities: torch.Tensor) -> None:
        """Initialize both insertion-bond decoders from bond marginals."""
        edge_last = self.edge_mlp[-1]
        pair_last = self.inserted_pair_decoder[-1]
        assert isinstance(edge_last, nn.Linear)
        assert isinstance(pair_last, nn.Linear)
        _set_categorical_bias(edge_last, probabilities)
        _set_categorical_bias(pair_last, probabilities)

    def _inserted_endpoint_features(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        spawn_idx: torch.Tensor,
        inserted: InsertedAtoms,
    ) -> torch.Tensor:
        atom = F.one_hot(inserted.a.long(), num_classes=self.n_atom_types).to(
            device=h.device, dtype=h.dtype
        )
        charge = F.one_hot(
            inserted.c.long(), num_classes=self.n_charge_types
        ).to(device=h.device, dtype=h.dtype)
        dist = (inserted.x.detach() - x.detach()[spawn_idx]).norm(dim=-1)
        dist_feat = self.rbf_embedding(dist.clamp_min(1e-6))
        return self.inserted_endpoint(
            torch.cat([h[spawn_idx], dist_feat, atom, charge], dim=-1)
        )

    def forward_inserted_to_inserted(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        spawn_src_idx: torch.Tensor,
        spawn_dst_idx: torch.Tensor,
        src: InsertedAtoms,
        dst: InsertedAtoms,
    ) -> torch.Tensor:
        """Predict bond logits between pairs of newly inserted atoms."""
        if spawn_src_idx.numel() == 0:
            return torch.empty(
                (0, self.n_edge_types), device=h.device, dtype=h.dtype
            )
        src_feat = self._inserted_endpoint_features(h, x, spawn_src_idx, src)
        dst_feat = self._inserted_endpoint_features(h, x, spawn_dst_idx, dst)
        scale = math.sqrt(0.5)
        pair = torch.cat(
            [
                scale * (src_feat + dst_feat),
                scale * (src_feat - dst_feat).abs(),
                self.rbf_embedding(
                    (src.x.detach() - dst.x.detach())
                    .norm(dim=-1)
                    .clamp_min(1e-6)
                ),
            ],
            dim=-1,
        )
        return self.inserted_pair_decoder(pair)

    def _prepare_edge_features(
        self,
        h_spawn: torch.Tensor,
        h_existing: torch.Tensor,
        spawn_pos: torch.Tensor,
        existing_pos: torch.Tensor,
        existing_atom_idx: torch.Tensor,
        ins_pos: torch.Tensor,
        ins_a: torch.Tensor,
        ins_c: torch.Tensor,
        insertion_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ins_atom_type = F.one_hot(
            ins_a.long(), num_classes=self.n_atom_types
        ).to(dtype=h_spawn.dtype, device=h_spawn.device)
        ins_charge_type = F.one_hot(
            ins_c.long(), num_classes=self.n_charge_types
        ).to(dtype=h_spawn.dtype, device=h_spawn.device)

        dist_to_spawn = torch.norm(ins_pos - spawn_pos, dim=-1).clamp(min=1e-6)
        if insertion_index is not None:
            dist_spawn_feat = self.rbf_embedding(dist_to_spawn)[
                insertion_index
            ]
            h_spawn = h_spawn[insertion_index]
            ins_atom_type = ins_atom_type[insertion_index]
            ins_charge_type = ins_charge_type[insertion_index]
            ins_pos = ins_pos[insertion_index]

        dist_to_existing = torch.norm(ins_pos - existing_pos, dim=-1).clamp(
            min=1e-6
        )
        if insertion_index is None and not (
            self.training and self._rbf_has_dropout
        ):
            dist_feats = self.rbf_embedding(
                torch.cat([dist_to_spawn, dist_to_existing])
            )
            dist_spawn_feat, dist_existing_feat = dist_feats.chunk(2)
        else:
            if insertion_index is None:
                dist_spawn_feat = self.rbf_embedding(dist_to_spawn)
            dist_existing_feat = self.rbf_embedding(dist_to_existing)

        existing_atom_type = F.one_hot(
            existing_atom_idx.long(), num_classes=self.n_atom_types
        ).to(dtype=h_spawn.dtype, device=h_spawn.device)

        return torch.cat(
            [
                h_spawn,
                h_existing,
                dist_spawn_feat,
                existing_atom_type,
                dist_existing_feat,
                ins_atom_type,
                ins_charge_type,
            ],
            dim=-1,
        )

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        node_atom_types: torch.Tensor,
        spawn_node_idx: torch.Tensor,
        existing_node_idx: torch.Tensor,
        ins: InsertedAtoms,
    ) -> torch.Tensor:
        """Predict bond logits from future atoms to existing atoms."""
        if spawn_node_idx.numel() == 0:
            return torch.empty(
                (0, self.n_edge_types), device=h.device, dtype=h.dtype
            )
        x_detached = x.detach()
        edge_features = self._prepare_edge_features(
            h_spawn=h[spawn_node_idx],
            h_existing=h[existing_node_idx],
            spawn_pos=x_detached[spawn_node_idx],
            existing_pos=x_detached[existing_node_idx],
            existing_atom_idx=node_atom_types[existing_node_idx],
            ins_pos=ins.x.detach(),
            ins_a=ins.a,
            ins_c=ins.c,
        )
        return self.edge_mlp(edge_features)

    @staticmethod
    def _insertion_edge_pairs(
        insertion_indices: torch.Tensor,
        batch: torch.Tensor,
        node_counts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        insertion_graphs = batch[insertion_indices]
        pair_counts = node_counts[insertion_graphs]
        num_pairs = int(pair_counts.sum().item())
        local = torch.arange(
            insertion_indices.numel(), device=batch.device
        ).repeat_interleave(pair_counts, output_size=num_pairs)
        graph_offsets = node_counts.cumsum(0) - node_counts
        pair_offsets = pair_counts.cumsum(0) - pair_counts
        within_graph = (
            torch.arange(num_pairs, device=batch.device) - pair_offsets[local]
        )
        existing_idx = graph_offsets[insertion_graphs[local]] + within_graph
        return insertion_indices[local], existing_idx, local

    def predict_inserted_to_existing(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        node_atom_types: torch.Tensor,
        batch: torch.Tensor,
        insertion_indices: torch.Tensor,
        node_counts: torch.Tensor,
        ins: InsertedAtoms,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict bond logits from all insertions to all intra-graph nodes."""
        device = h.device
        if insertion_indices.numel() == 0:
            return (
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, self.n_edge_types, device=device),
            )
        spawn_idx, existing_idx, local = self._insertion_edge_pairs(
            insertion_indices, batch, node_counts
        )
        x_detached = x.detach()
        edge_features = self._prepare_edge_features(
            h_spawn=h[insertion_indices],
            h_existing=h[existing_idx],
            spawn_pos=x_detached[insertion_indices],
            existing_pos=x_detached[existing_idx],
            existing_atom_idx=node_atom_types[existing_idx],
            ins_pos=ins.x.detach(),
            ins_a=ins.a,
            ins_c=ins.c,
            insertion_index=local,
        )
        return spawn_idx, existing_idx, self.edge_mlp(edge_features)


class InsertionEdgePredictorMixin:
    """Shared prediction glue for Morph DiT backbones with heads."""

    heads: MultiHeadModule
    insertion_head: nn.Module
    ins_edge_head: InsertionEdgeHead

    def _assemble_outputs(
        self,
        h: torch.Tensor,
        x_out: torch.Tensor,
        e_out_triu: torch.Tensor,
        full_to_triu: torch.Tensor,
        x: torch.Tensor,
        batch: torch.Tensor,
        edge_index_tuple: tuple[torch.Tensor, torch.Tensor],
    ) -> dict[str, Any]:
        out_dict: dict[str, Any] = self.heads(
            h, batch, e_out_triu, full_to_triu=full_to_triu
        )
        out_dict["pos_head"] = x_out
        out_dict["insertion_head"] = self.insertion_head(
            h, x, edge_index_tuple
        )
        out_dict["h_latent"] = h
        return out_dict

    def predict_inserted_to_existing_edges(
        self,
        mols_t: ChemBatch,
        out_dict: Mapping[str, Any],
        spawn_node_idx: torch.Tensor,
        existing_node_idx: torch.Tensor,
        ins: InsertedAtoms,
    ) -> torch.Tensor:
        """Decode future-to-current bonds using cached ``h_latent``."""
        return self.ins_edge_head(
            h=out_dict["h_latent"],
            x=mols_t.x,
            node_atom_types=mols_t.a,
            spawn_node_idx=spawn_node_idx,
            existing_node_idx=existing_node_idx,
            ins=ins,
        )

    def predict_inserted_to_inserted_edges(
        self,
        mols_t: ChemBatch,
        out_dict: Mapping[str, Any],
        spawn_src_idx: torch.Tensor,
        spawn_dst_idx: torch.Tensor,
        src: InsertedAtoms,
        dst: InsertedAtoms,
    ) -> torch.Tensor:
        """Decode future-to-future bonds using cached ``h_latent``."""
        return self.ins_edge_head.forward_inserted_to_inserted(
            h=out_dict["h_latent"],
            x=mols_t.x,
            spawn_src_idx=spawn_src_idx,
            spawn_dst_idx=spawn_dst_idx,
            src=src,
            dst=dst,
        )
