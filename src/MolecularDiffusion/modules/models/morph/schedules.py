"""Flow-matching kappa schedules and exact integrated hazards for Morph."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
from scipy.stats import beta
from torch import nn

if TYPE_CHECKING:
    import numpy as np


class KappaSchedule(nn.Module, ABC):
    """Abstract base class for flow-matching time schedules (kappa CDFs)."""

    @abstractmethod
    def kappa_t(self, t: torch.Tensor) -> torch.Tensor:
        """Map time ``t`` in ``[0, 1]`` to ``kappa(t)``."""

    @abstractmethod
    def kappa_t_dot(self, t: torch.Tensor) -> torch.Tensor:
        """Evaluate derivative ``d kappa / d t``."""

    def rate(self, t: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
        """Evaluate instantaneous hazard ``kappa'(t) / (1 - kappa(t))``."""
        return self.kappa_and_rate(t, epsilon)[1]

    def kappa_and_rate(
        self, t: torch.Tensor, epsilon: float = 1e-6
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate CDF ``kappa(t)`` and hazard simultaneously."""
        k_t = self.kappa_t(t)
        k_t_dot = self.kappa_t_dot(t)
        denominator = torch.clamp(1.0 - k_t, min=epsilon)
        return k_t, k_t_dot / denominator

    def integrated_rate(
        self,
        t: torch.Tensor,
        dt: float | torch.Tensor,
        epsilon: float = 1e-6,
    ) -> torch.Tensor:
        """Return exact hazard integrated over ``[t, t + dt]``."""
        survival = torch.clamp(1.0 - self.kappa_t(t), min=epsilon)
        t_next = torch.clamp(t + dt, max=1.0)
        survival_next = torch.clamp(1.0 - self.kappa_t(t_next), min=epsilon)
        return torch.log(survival) - torch.log(survival_next)


class BetaSchedule(KappaSchedule):
    """Beta-CDF schedule evaluated through SciPy."""

    def __init__(self, k_alpha: float, k_beta: float) -> None:
        """Initialize Beta shape parameters."""
        super().__init__()
        self.k_alpha = float(k_alpha)
        self.k_beta = float(k_beta)

    @staticmethod
    def _to_numpy(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().numpy()

    @staticmethod
    def _to_tensor(x: np.ndarray, t_template: torch.Tensor) -> torch.Tensor:
        return torch.tensor(
            x, device=t_template.device, dtype=t_template.dtype
        )

    def kappa_t(self, t: torch.Tensor) -> torch.Tensor:
        """Evaluate Beta CDF."""
        return self._to_tensor(
            beta.cdf(self._to_numpy(t), self.k_alpha, self.k_beta), t
        )

    def kappa_t_dot(self, t: torch.Tensor) -> torch.Tensor:
        """Evaluate Beta PDF."""
        return self._to_tensor(
            beta.pdf(self._to_numpy(t), self.k_alpha, self.k_beta), t
        )


class CubicSchedule(KappaSchedule):
    """Cubic schedule ``kappa(t) = t^3``."""

    def kappa_t(self, t: torch.Tensor) -> torch.Tensor:
        """Evaluate cubic CDF."""
        return t**3

    def kappa_t_dot(self, t: torch.Tensor) -> torch.Tensor:
        """Evaluate cubic PDF."""
        return 3.0 * t**2


class LinearSchedule(KappaSchedule):
    """Linear schedule ``kappa(t) = t``."""

    def kappa_t(self, t: torch.Tensor) -> torch.Tensor:
        """Evaluate linear CDF."""
        return t

    def kappa_t_dot(self, t: torch.Tensor) -> torch.Tensor:
        """Evaluate constant unit derivative."""
        return torch.ones_like(t)


class FastPowerSchedule(KappaSchedule):
    """Analytic power schedule ``kappa(t) = 1 - (1 - t)^beta``."""

    beta: torch.Tensor

    def __init__(self, beta_val: float = 1.5) -> None:
        """Initialize power exponent ``beta_val``."""
        super().__init__()
        self.register_buffer("beta", torch.tensor(float(beta_val)))

    def kappa_t(self, t: torch.Tensor) -> torch.Tensor:
        """Evaluate analytic power CDF."""
        return 1.0 - torch.pow(1.0 - t, self.beta)

    def kappa_t_dot(self, t: torch.Tensor) -> torch.Tensor:
        """Evaluate analytic power PDF."""
        return self.beta * torch.pow(1.0 - t, self.beta - 1.0)

    def rate(self, t: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
        """Evaluate closed-form hazard ``beta / (1 - t)``."""
        return self.beta / torch.clamp(1.0 - t, min=epsilon)

    def kappa_and_rate(
        self, t: torch.Tensor, epsilon: float = 1e-6
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate power CDF and closed-form hazard together."""
        return self.kappa_t(t), self.rate(t, epsilon)


class SmoothstepSchedule(KappaSchedule):
    """Time-warped smoothstep schedule ``3 t^(2p) - 2 t^(3p)``."""

    def __init__(self, shift: float = 0.8) -> None:
        """Initialize time-warp exponent ``shift``."""
        super().__init__()
        self.shift = float(shift)

    def kappa_t(self, t: torch.Tensor) -> torch.Tensor:
        """Evaluate clamped smoothstep CDF."""
        p = self.shift
        return (3.0 * t ** (2.0 * p) - 2.0 * t ** (3.0 * p)).clamp(0.0, 1.0)

    def kappa_t_dot(self, t: torch.Tensor) -> torch.Tensor:
        """Evaluate smoothstep derivative."""
        p = self.shift
        t_safe = torch.clamp(t, min=1e-7)
        return (
            6.0 * p * (t_safe ** (2.0 * p - 1.0) - t_safe ** (3.0 * p - 1.0))
        )
