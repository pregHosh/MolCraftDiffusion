"""Task factory for the mol3d backbone on the shared regression task.

Every regression factory hardcodes its backbone (``runmodes.train.tasks_esen``,
``tasks_equiformer``, ``tasks_egcl``), so mol3d gets a thin one: it builds
``Mol3DBackbone`` and hands it to the unchanged ``ProperyPrediction`` (loss,
target normalisation, readout head, metrics). Config:
``configs/tasks/regression_mol3d.yaml``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from MolecularDiffusion.modules.models.mol3d import Mol3DBackbone
from MolecularDiffusion.modules.tasks.predict.regression import (
    ProperyPrediction,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


class Mol3DTaskFactory:
    """Build ``ProperyPrediction(Mol3DBackbone(...))`` (seam S1).

    The keyword arguments are the Hydra key surface of
    ``configs/tasks/regression_mol3d.yaml``. ``cli.train`` and
    ``cli.eval_predict`` inject ``atom_vocab`` and ``node_feature_dim``;
    ``**kwargs`` takes the other injected keys (``extra_norm_values``,
    ``node_feature``, ``node_feature_choice``, eval-predict's ``act_fn``),
    which mol3d does not use.
    """

    def __init__(  # noqa: PLR0913
        self,
        task_type: str,
        atom_vocab: Sequence[str],
        node_feature_dim: int = 0,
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
        task_learn: Sequence[str] = ("gap",),
        criterion: str = "mse",
        metric: Sequence[str] = ("mae", "rmse"),
        num_mlp_layer: int = 2,
        mlp_hidden_dim: int | None = 128,
        mlp_dropout: float = 0.05,
        mlp_batch_norm: str | None = None,
        target_normalization: bool = True,
        prediction_mlp_type: str = "pernode",
        prediction_activation: str = "relu",
        aggregation_method: str = "sum",
        chkpt_path: str | None = None,
        **kwargs: Any,  # noqa: ARG002
    ) -> None:
        """Validate the settings; ``build()`` makes the task.

        Raises:
            ValueError: ``task_type`` is not ``regression``; ``sum_mode:
                both`` with the per-node head; or ``chkpt_path`` is set.
        """
        if task_type != "regression":
            msg = f"mol3d supports task_type 'regression', got {task_type!r}"
            raise ValueError(msg)
        if sum_mode == "both" and prediction_mlp_type == "pernode":
            msg = (
                "sum_mode 'both' appends per-atom edge features meant for a "
                "pooled head: use prediction_mlp_type 'padded'"
            )
            raise ValueError(msg)
        if chkpt_path:
            msg = (
                "mol3d does not load tasks.chkpt_path at build: fine-tune "
                "with trainer.load_weights_from; eval-predict reads "
                "tasks.chkpt_path itself"
            )
            raise ValueError(msg)
        self.task_type = task_type
        self.atom_vocab = list(atom_vocab)
        self.backbone_kwargs: dict[str, Any] = {
            "node_fdim": len(self.atom_vocab) + node_feature_dim,
            "n_s": n_s,
            "n_v": n_v,
            "n_conv_layers": n_conv_layers,
            "max_radius": max_radius,
            "max_num_neighbors": max_num_neighbors,
            "distance_emb_dim": distance_emb_dim,
            "dropout": dropout,
            "sh_lmax": sh_lmax,
            "invariant": invariant,
            "sum_mode": sum_mode,
            "local_mask_elements": local_mask_elements,
        }
        task_learn = (
            [task_learn] if isinstance(task_learn, str) else list(task_learn)
        )
        self.task_kwargs: dict[str, Any] = {
            "task": task_learn,
            "num_class": len(task_learn),  # head exists before the optimizer
            "criterion": criterion,
            "metric": metric,
            "num_mlp_layer": num_mlp_layer,
            "mlp_hidden_dim": mlp_hidden_dim,
            "mlp_dropout": mlp_dropout,
            "mlp_batch_norm": mlp_batch_norm,
            "normalization": target_normalization,
            "prediction_mlp_type": prediction_mlp_type,
            "prediction_activation": prediction_activation,
            "readout": aggregation_method,
            "condition_time": False,
        }

    def build(self) -> ProperyPrediction:
        """Build the task, cache it as ``.task`` and return it."""
        model = Mol3DBackbone(**self.backbone_kwargs)
        self.task = ProperyPrediction(model, **self.task_kwargs)
        # cli.train sets neither (as runmodes.train.tasks_esen does here).
        self.task.atom_vocab = self.atom_vocab
        self.task.task_type = self.task_type
        return self.task
