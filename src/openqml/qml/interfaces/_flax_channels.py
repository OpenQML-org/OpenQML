"""Linen parameter ownership for native CPTP channel layers."""

import flax.linen as nn
import jax.numpy as jnp

from ...errors import ValidationError
from ...ir.parameters import real
from ..channels import QuantumChannelPlan
from ._jax_hybrid import _dtype


class ChannelLayer(nn.Module):
    plan: QuantumChannelPlan = QuantumChannelPlan()
    dtype: object = jnp.float32
    init_scale: float = 0.1

    @nn.compact
    def __call__(self, rho, controls):
        _dtype(self.dtype)
        if not isinstance(self.plan, QuantumChannelPlan) or real(self.init_scale) < 0:
            raise ValidationError("Channels require a plan and nonnegative init_scale.")
        weights = self.param(
            "weights",
            nn.initializers.normal(self.init_scale),
            (len(self.plan.spec.weight_parameters),),
            self.dtype,
        )
        return self.plan.apply(weights, controls, rho, backend="jax")
