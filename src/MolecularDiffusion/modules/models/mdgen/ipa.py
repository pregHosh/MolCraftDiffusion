# Copyright 2021 AlQuraishi Laboratory
# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Invariant point attention (AlphaFold 2, algorithm 22) without a pair stack.

Ported from MDGen ``mdgen/model/ipa.py`` (OpenFold, Apache-2.0, notice in
``LICENSE``), keeping its parameter names so released weights load without
renaming: ``linear_q``, ``linear_kv``, ``linear_q_points``,
``linear_kv_points``, ``head_weights`` and ``linear_out``. MDGen always uses
``c_z = 0``, so the pair terms are not ported; the OpenFold ``Linear``
wrapper is a plain :class:`torch.nn.Linear` (the model re-initialises every
linear layer anyway).

The point projections are split in three contiguous blocks (all x, then all
y, then all z), as in upstream; do not reinterpret them as interleaved.

This is deliberately not
``MolecularDiffusion.modules.models.motiflow.ipa`` (CC BY-NC 4.0).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional

if TYPE_CHECKING:
    from collections.abc import Sequence

    from MolecularDiffusion.data.integrations.mdgen_rigid import Rigid

_SOFTPLUS_INVERSE_1 = 0.541324854612918
_XYZ = 3


def _permute_final_dims(
    tensor: torch.Tensor, inds: Sequence[int]
) -> torch.Tensor:
    """Permute the last ``len(inds)`` dimensions.

    Args:
        tensor: Any tensor.
        inds: New order of the final dimensions, counted from the first of
            them.

    Returns:
        The permuted view.
    """
    zero_index = -1 * len(inds)
    first_inds = list(range(len(tensor.shape[:zero_index])))
    return tensor.permute(first_inds + [zero_index + i for i in inds])


def _flatten_final_dims(tensor: torch.Tensor, no_dims: int) -> torch.Tensor:
    """Merge the last ``no_dims`` dimensions.

    Args:
        tensor: Any tensor.
        no_dims: How many trailing dimensions to merge.

    Returns:
        The reshaped tensor.
    """
    return tensor.reshape((*tensor.shape[:-no_dims], -1))


class InvariantPointAttention(nn.Module):
    """Attention over residues whose queries, keys and values include points.

    Points are predicted in each residue's local frame and compared in the
    global frame, so the output is invariant to a global rigid motion of
    ``r``.
    """

    def __init__(  # noqa: PLR0913 - upstream signature
        self,
        c_s: int,
        c_z: int,
        c_hidden: int,
        no_heads: int,
        no_qk_points: int,
        no_v_points: int,
        inf: float = 1e5,
        eps: float = 1e-8,
        dropout: float = 0.0,
    ) -> None:
        """Build the projections.

        Args:
            c_s: Single-representation channels.
            c_z: Pair-representation channels; only 0 is supported.
            c_hidden: Hidden channels per head.
            no_heads: Number of heads.
            no_qk_points: Query/key points per head.
            no_v_points: Value points per head.
            inf: Magnitude of the additive mask on padded pairs.
            eps: Added under the square root of the point norms.
            dropout: Dropout on the attention weights.

        Raises:
            ValueError: If ``c_z`` is not 0.
        """
        super().__init__()
        if c_z != 0:
            msg = "InvariantPointAttention supports c_z = 0 only (MDGen)"
            raise ValueError(msg)
        self.c_s = c_s
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.no_qk_points = no_qk_points
        self.no_v_points = no_v_points
        self.inf = inf
        self.eps = eps
        self.dropout = dropout

        hc = c_hidden * no_heads
        self.linear_q = nn.Linear(c_s, hc)
        self.linear_kv = nn.Linear(c_s, 2 * hc)
        self.linear_q_points = nn.Linear(c_s, no_heads * no_qk_points * 3)
        self.linear_kv_points = nn.Linear(
            c_s, no_heads * (no_qk_points + no_v_points) * 3
        )
        self.head_weights = nn.Parameter(
            torch.full((no_heads,), _SOFTPLUS_INVERSE_1)
        )
        self.linear_out = nn.Linear(
            no_heads * (c_hidden + no_v_points * 4), c_s
        )

    @staticmethod
    def _global_points(raw: torch.Tensor, r: Rigid) -> torch.Tensor:
        """Turn a projection into global-frame points.

        Args:
            raw: ``(*, N, n * 3)`` projection, x block then y block then z.
            r: ``(*, N)`` frames.

        Returns:
            ``(*, N, n, 3)`` points in the global frame.
        """
        pts = torch.stack(torch.split(raw, raw.shape[-1] // 3, dim=-1), dim=-1)
        return r[..., None].apply(pts)

    def forward(
        self,
        s: torch.Tensor,
        r: Rigid,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Update the single representation.

        Args:
            s: ``(*, N, c_s)`` single representation.
            r: ``(*, N)`` frames.
            frame_mask: ``(*, N)`` 1 for real residues, 0 for padding.

        Returns:
            ``(*, N, c_s)`` update (to be added to ``s`` by the caller).
        """
        heads = self.no_heads
        q = self.linear_q(s).reshape((*s.shape[:-1], heads, -1))
        kv = self.linear_kv(s).reshape((*s.shape[:-1], heads, -1))
        k, v = torch.split(kv, self.c_hidden, dim=-1)

        q_pts = self._global_points(self.linear_q_points(s), r)
        q_pts = q_pts.reshape((*q_pts.shape[:-2], heads, self.no_qk_points, 3))
        kv_pts = self._global_points(self.linear_kv_points(s), r)
        kv_pts = kv_pts.reshape((*kv_pts.shape[:-2], heads, -1, 3))
        k_pts, v_pts = torch.split(
            kv_pts, [self.no_qk_points, self.no_v_points], dim=-2
        )

        # Scalar part of the scores, [*, H, N, N].
        a = torch.matmul(
            _permute_final_dims(q, (1, 0, 2)),
            _permute_final_dims(k, (1, 2, 0)),
        )
        a = a * math.sqrt(1.0 / (3 * self.c_hidden))

        # Point part of the scores: squared distances, [*, N, N, H, P_q].
        pt_att = (q_pts.unsqueeze(-4) - k_pts.unsqueeze(-5)) ** 2
        pt_att = pt_att[..., 0] + pt_att[..., 1] + pt_att[..., 2]
        head_weights = functional.softplus(self.head_weights).view(
            *((1,) * len(pt_att.shape[:-2]) + (-1, 1))
        )
        head_weights = head_weights * math.sqrt(
            1.0 / (3 * (self.no_qk_points * 9.0 / 2))
        )
        pt_att = torch.sum(pt_att * head_weights, dim=-1) * (-0.5)
        pt_att = _permute_final_dims(pt_att, (2, 0, 1))

        a = a + pt_att
        if frame_mask is not None:
            frame_mask = frame_mask.to(a.dtype)
            square_mask = frame_mask.unsqueeze(-1) * frame_mask.unsqueeze(-2)
            a = a + (self.inf * (square_mask - 1)).unsqueeze(-3)

        a = functional.dropout(
            torch.softmax(a, dim=-1), p=self.dropout, training=self.training
        )

        # Scalar values, [*, N, H * C_hidden].
        o = torch.matmul(a, v.transpose(-2, -3).to(dtype=a.dtype))
        o = _flatten_final_dims(o.transpose(-2, -3), 2)

        # Point values, [*, N, H, P_v, 3] in the local frame of the query.
        o_pt = torch.sum(
            a[..., None, :, :, None]
            * _permute_final_dims(v_pts, (1, 3, 0, 2))[..., None, :, :],
            dim=-2,
        )
        o_pt = _permute_final_dims(o_pt, (2, 0, 3, 1))
        o_pt = r[..., None, None].invert_apply(o_pt)
        o_pt_norm = _flatten_final_dims(
            torch.sqrt(torch.sum(o_pt**2, dim=-1) + self.eps), 2
        )
        o_pt = o_pt.reshape((*o_pt.shape[:-3], -1, 3))

        return self.linear_out(
            torch.cat((o, *torch.unbind(o_pt, dim=-1), o_pt_norm), dim=-1).to(
                dtype=s.dtype
            )
        )
