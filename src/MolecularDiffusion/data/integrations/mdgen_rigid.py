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
"""Rotations and rigid transforms of residue backbone frames.

Ported from MDGen ``mdgen/rigid_utils.py``, which vendors OpenFold's
``openfold/utils/rigid_utils.py`` (Apache-2.0, Copyright 2021 AlQuraishi
Laboratory and DeepMind Technologies Limited; notice in
``modules/models/mdgen/LICENSE``).

This module lives in the data layer because the dataset computes frames in
its workers and a data module may not import ``modules`` (see
:mod:`.mdgen_residues`); the network package imports it upward.

Only what MDGen calls is kept. A rotation is always a ``(*, 3, 3)`` matrix
tensor (upstream's matrix-or-quaternion ``Rotation`` object is gone) and a
:class:`Rigid` is the pair ``(rots (*, 3, 3), trans (*, 3))``. The matrix
products stay hand-written so that mixed precision never downcasts a frame.
Tensors are float32 or float64 (anything else is promoted to float32, as
upstream forces float32); float64 is kept so that the invariance tests can
run in double precision.

The quaternion of a rotation matrix comes from the top eigenvector of the 4x4
matrix of Bar-Itzhack (as upstream), so its sign is arbitrary. Data tokens
fix the sign (real part >= 0) in ``modules.models.mdgen.tokens``; the sign
the network sees for the end-frame offsets of the inpainting and
interpolation variants follows upstream's ``eigh`` call.

This is deliberately not
``MolecularDiffusion.modules.models.motiflow.rigid_utils``: that copy is
CC BY-NC 4.0 (see ``motiflow/NOTICE``); this one is ported from the
Apache-2.0 original.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

_EPS = 1e-8
_QUAT_DIM = 4
_ROT_SHAPE = (3, 3)
_VEC_DIM = 3


def _full(x: torch.Tensor) -> torch.Tensor:
    """Promote anything but float32 and float64 to float32.

    Args:
        x: A tensor.

    Returns:
        ``x`` itself, or its float32 copy.
    """
    return x if x.dtype in (torch.float32, torch.float64) else x.float()


def _dot3(
    u: Sequence[torch.Tensor], v: Sequence[torch.Tensor]
) -> torch.Tensor:
    """Dot product of two 3-component coordinate lists.

    Args:
        u: Three tensors holding the x, y and z components.
        v: Three tensors holding the x, y and z components.

    Returns:
        The component-wise dot product.
    """
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def rot_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply two stacks of 3x3 matrices, written out by hand.

    Args:
        a: ``(*, 3, 3)`` left factors.
        b: ``(*, 3, 3)`` right factors.

    Returns:
        ``(*, 3, 3)`` products ``a @ b``.
    """

    def row_mul(i: int) -> torch.Tensor:
        return torch.stack(
            [
                a[..., i, 0] * b[..., 0, j]
                + a[..., i, 1] * b[..., 1, j]
                + a[..., i, 2] * b[..., 2, j]
                for j in range(3)
            ],
            dim=-1,
        )

    return torch.stack([row_mul(0), row_mul(1), row_mul(2)], dim=-2)


def rot_vec_mul(r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Rotate vectors by 3x3 matrices, written out by hand.

    Args:
        r: ``(*, 3, 3)`` rotation matrices.
        t: ``(*, 3)`` vectors.

    Returns:
        ``(*, 3)`` rotated vectors ``r @ t``.
    """
    x, y, z = torch.unbind(t, dim=-1)
    return torch.stack(
        [
            r[..., 0, 0] * x + r[..., 0, 1] * y + r[..., 0, 2] * z,
            r[..., 1, 0] * x + r[..., 1, 1] * y + r[..., 1, 2] * z,
            r[..., 2, 0] * x + r[..., 2, 1] * y + r[..., 2, 2] * z,
        ],
        dim=-1,
    )


def quat_to_rot(quat: torch.Tensor) -> torch.Tensor:
    """Convert quaternions ``(w, x, y, z)`` to rotation matrices.

    The quaternion is used as given: normalise it first.

    Args:
        quat: ``(*, 4)`` quaternions.

    Returns:
        ``(*, 3, 3)`` rotation matrices.
    """
    a, b, c, d = torch.unbind(_full(quat), dim=-1)
    aa, bb, cc, dd = a * a, b * b, c * c, d * d
    ab, ac, ad, bc, bd, cd = a * b, a * c, a * d, b * c, b * d, c * d
    rows = (
        (aa + bb - cc - dd, 2 * (bc - ad), 2 * (bd + ac)),
        (2 * (bc + ad), aa - bb + cc - dd, 2 * (cd - ab)),
        (2 * (bd - ac), 2 * (cd + ab), aa - bb - cc + dd),
    )
    return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)


def rot_to_quat(rot: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to quaternions ``(w, x, y, z)``.

    The quaternion is the top eigenvector of the symmetric 4x4 matrix built
    from the rotation, so its overall sign is arbitrary.

    Args:
        rot: ``(*, 3, 3)`` rotation matrices.

    Returns:
        ``(*, 4)`` unit quaternions.

    Raises:
        ValueError: If ``rot`` does not end in a 3x3 matrix.
    """
    if rot.shape[-2:] != _ROT_SHAPE:
        msg = "Input rotation is incorrectly shaped"
        raise ValueError(msg)
    r = [[rot[..., i, j] for j in range(3)] for i in range(3)]
    [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = r
    k = [
        [xx + yy + zz, zy - yz, xz - zx, yx - xy],
        [zy - yz, xx - yy - zz, xy + yx, xz + zx],
        [xz - zx, xy + yx, yy - xx - zz, yz + zy],
        [yx - xy, xz + zx, yz + zy, zz - xx - yy],
    ]
    k_mat = (1.0 / 3.0) * torch.stack(
        [torch.stack(row, dim=-1) for row in k], dim=-2
    )
    _, vectors = torch.linalg.eigh(k_mat)
    return vectors[..., -1]


class Rigid:
    """A stack of rigid transforms ``x -> rots @ x + trans``.

    Behaves like a tensor of shape ``rots.shape[:-2]``: indexing, ``cat``
    and ``unsqueeze`` act on those leading dimensions.
    """

    def __init__(self, rots: torch.Tensor, trans: torch.Tensor) -> None:
        """Store a stack of rotations and translations.

        Args:
            rots: ``(*, 3, 3)`` rotation matrices.
            trans: ``(*, 3)`` translations.

        Raises:
            ValueError: If the shapes are incompatible.
        """
        rots, trans = _full(rots), _full(trans)
        if (
            rots.shape[-2:] != _ROT_SHAPE
            or trans.shape[-1] != _VEC_DIM
            or rots.shape[:-2] != trans.shape[:-1]
        ):
            msg = (
                "Rigid needs rots (*, 3, 3) and trans (*, 3); got "
                f"{tuple(rots.shape)} and {tuple(trans.shape)}"
            )
            raise ValueError(msg)
        self.rots = rots
        self.trans = trans

    @property
    def shape(self) -> torch.Size:
        """The leading (batch) shape ``*``."""
        return self.trans.shape[:-1]

    @property
    def device(self) -> torch.device:
        """The device of both tensors."""
        return self.trans.device

    @property
    def dtype(self) -> torch.dtype:
        """The dtype of both tensors."""
        return self.trans.dtype

    @staticmethod
    def identity(
        shape: Sequence[int],
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> Rigid:
        """Build identity transforms.

        Args:
            shape: The leading shape ``*``.
            dtype: The dtype of both tensors.
            device: The device of both tensors.

        Returns:
            Identity transforms of shape ``shape``.
        """
        shape = tuple(shape)
        rots = torch.eye(3, dtype=dtype, device=device)
        rots = rots.expand(*shape, 3, 3).contiguous()
        return Rigid(
            rots, torch.zeros((*shape, 3), dtype=dtype, device=device)
        )

    def __getitem__(self, index: Any) -> Rigid:
        """Index the leading dimensions, as a tensor of shape ``*``.

        Args:
            index: A torch index (an ``Ellipsis`` and ``None`` work).

        Returns:
            The indexed transforms.
        """
        if not isinstance(index, tuple):
            index = (index,)
        return Rigid(
            self.rots[(*index, slice(None), slice(None))],
            self.trans[(*index, slice(None))],
        )

    def compose(self, other: Rigid) -> Rigid:
        """Return ``self`` after ``other``: ``x -> self(other(x))``.

        Args:
            other: The transform applied first.

        Returns:
            The composition.
        """
        return Rigid(
            rot_matmul(self.rots, other.rots),
            rot_vec_mul(self.rots, other.trans) + self.trans,
        )

    def invert(self) -> Rigid:
        """Return the inverse transforms.

        Returns:
            Transforms with ``rots^T`` and ``-rots^T @ trans``.
        """
        rots_inv = self.rots.transpose(-1, -2)
        return Rigid(rots_inv, -1 * rot_vec_mul(rots_inv, self.trans))

    def apply(self, pts: torch.Tensor) -> torch.Tensor:
        """Transform points.

        Args:
            pts: ``(*, 3)`` points, broadcast against the transforms.

        Returns:
            ``rots @ pts + trans``.
        """
        return rot_vec_mul(self.rots, pts) + self.trans

    def invert_apply(self, pts: torch.Tensor) -> torch.Tensor:
        """Apply the inverse transform to points.

        Args:
            pts: ``(*, 3)`` points, broadcast against the transforms.

        Returns:
            ``rots^T @ (pts - trans)``.
        """
        return rot_vec_mul(self.rots.transpose(-1, -2), pts - self.trans)

    def to_tensor_7(self) -> torch.Tensor:
        """Pack as a quaternion followed by the translation.

        Returns:
            ``(*, 7)``: ``(w, x, y, z, tx, ty, tz)``, the quaternion sign
            following :func:`rot_to_quat`.
        """
        return torch.cat([rot_to_quat(self.rots), self.trans], dim=-1)

    def to_tensor_7_canonical(self) -> torch.Tensor:
        """Like :meth:`to_tensor_7`, with a non-negative real part.

        ``q`` and ``-q`` are the same rotation, and the sign that
        :func:`rot_to_quat` returns changes with the LAPACK variant and
        with rounding (the lower three eigenvalues of its matrix are
        equal), so the sign is fixed here.

        Returns:
            ``(*, 7)`` as :meth:`to_tensor_7`, ``w >= 0``.
        """
        tensor = self.to_tensor_7()
        sign = torch.where(tensor[..., 0:1] < 0, -1.0, 1.0).to(tensor.dtype)
        return torch.cat([tensor[..., :4] * sign, tensor[..., 4:]], dim=-1)

    @staticmethod
    def from_tensor_7(
        t: torch.Tensor, *, normalize_quats: bool = False
    ) -> Rigid:
        """Unpack ``(*, 7)`` quaternion plus translation.

        Args:
            t: ``(*, 7)`` as written by :meth:`to_tensor_7`.
            normalize_quats: Whether to normalise the quaternion first.

        Returns:
            The transforms.

        Raises:
            ValueError: If the last dimension is not 7.
        """
        if t.shape[-1] != _QUAT_DIM + _VEC_DIM:
            msg = "Incorrectly shaped input tensor"
            raise ValueError(msg)
        quats, trans = _full(t[..., :_QUAT_DIM]), t[..., _QUAT_DIM:]
        if normalize_quats:
            quats = quats / torch.linalg.norm(quats, dim=-1, keepdim=True)
        return Rigid(quat_to_rot(quats), trans)

    @staticmethod
    def from_tensor_4x4(t: torch.Tensor) -> Rigid:
        """Unpack homogeneous ``(*, 4, 4)`` matrices.

        Args:
            t: ``(*, 4, 4)`` homogeneous transformation matrices.

        Returns:
            The transforms.

        Raises:
            ValueError: If the last two dimensions are not 4x4.
        """
        if t.shape[-2:] != (4, 4):
            msg = "Incorrectly shaped input tensor"
            raise ValueError(msg)
        return Rigid(t[..., :3, :3], t[..., :3, 3])

    @staticmethod
    def from_3_points(
        p_neg_x_axis: torch.Tensor,
        origin: torch.Tensor,
        p_xy_plane: torch.Tensor,
        eps: float = _EPS,
    ) -> Rigid:
        """Build frames from three points by Gram-Schmidt (AlphaFold alg. 21).

        Args:
            p_neg_x_axis: ``(*, 3)`` points on the negative x axis.
            origin: ``(*, 3)`` frame origins.
            p_xy_plane: ``(*, 3)`` points in the xy plane.
            eps: Added under the square root of both norms.

        Returns:
            Frames of shape ``*``.
        """
        a = torch.unbind(p_neg_x_axis, dim=-1)
        o = torch.unbind(origin, dim=-1)
        p = torch.unbind(p_xy_plane, dim=-1)
        e0 = [c1 - c2 for c1, c2 in zip(o, a, strict=True)]
        e1 = [c1 - c2 for c1, c2 in zip(p, o, strict=True)]
        denom = torch.sqrt(_dot3(e0, e0) + eps)
        e0 = [c / denom for c in e0]
        dot = _dot3(e0, e1)
        e1 = [c2 - c1 * dot for c1, c2 in zip(e0, e1, strict=True)]
        denom = torch.sqrt(_dot3(e1, e1) + eps)
        e1 = [c / denom for c in e1]
        e2 = [
            e0[1] * e1[2] - e0[2] * e1[1],
            e0[2] * e1[0] - e0[0] * e1[2],
            e0[0] * e1[1] - e0[1] * e1[0],
        ]
        rots = torch.stack(
            [c for tup in zip(e0, e1, e2, strict=True) for c in tup], dim=-1
        )
        return Rigid(
            rots.reshape((*rots.shape[:-1], 3, 3)), torch.stack(o, dim=-1)
        )

    def unsqueeze(self, dim: int) -> Rigid:
        """Insert a dimension, counted over the leading shape ``*``.

        Args:
            dim: The position, positive or negative.

        Returns:
            The unsqueezed transforms.

        Raises:
            ValueError: If ``dim`` is out of range.
        """
        if dim >= len(self.shape):
            msg = "Invalid dimension"
            raise ValueError(msg)
        return Rigid(
            self.rots.unsqueeze(dim if dim >= 0 else dim - 2),
            self.trans.unsqueeze(dim if dim >= 0 else dim - 1),
        )

    @staticmethod
    def cat(ts: Sequence[Rigid], dim: int) -> Rigid:
        """Concatenate along a leading dimension.

        Args:
            ts: The transforms to join.
            dim: The dimension, counted over the leading shape ``*``.

        Returns:
            The concatenation.
        """
        return Rigid(
            torch.cat([t.rots for t in ts], dim=dim if dim >= 0 else dim - 2),
            torch.cat([t.trans for t in ts], dim=dim if dim >= 0 else dim - 1),
        )
