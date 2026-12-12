"""End-to-end hybrid quantum-classical PyTorch AI architectures for OpenQML.

Composes OpenQML's spectral state-space, linear-attention, tensor-network,
Butterfly Mixture-of-Experts, and 4-bit MPO-LoRA primitives into complete
trainable PyTorch models:

- ``HybridLMConfig``: Frozen configuration dataclass for causal language models
  with interleaved damped-unitary SSM and Nystrom/Born-rule linear attention
  layers.
- ``HybridQuantumLM``: Autoregressive causal language model supporting
  O(T log T) parallel training, O(1)-memory recurrent ``step()`` decoding for
  all-SSM configurations, automatic causal fallback for interleaved attention
  configurations, Butterfly MoE load-balancing loss, and in-place 4-bit
  MPO-QLoRA quantization.
- ``HybridQuantumTimeSeriesForecaster``: Multivariate long-horizon probabilistic
  forecaster pairing stacked damped-unitary spectral SSM blocks (strictly
  bounded spectrum ``|lambda_k| < 1``) with an optional Butterfly MoE
  regime-switching block and dual-head Gaussian ``(mean, std)`` outputs.

PyTorch is imported lazily via module-level ``__getattr__`` so importing this
module never eagerly loads ``torch``.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ..errors import MissingDependencyError, ValidationError

__all__ = [
    "HybridLMConfig",
    "HybridQuantumLM",
    "HybridQuantumTimeSeriesForecaster",
]

_CLASS_CACHE: dict[str, type] = {}
_AUTOCAST_DEVICE_TYPES = frozenset({"cpu", "cuda", "xpu", "mps", "hpu", "privateuseone"})


def _import_torch() -> tuple[Any, Any, Any]:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        return torch, nn, F
    except ImportError as exc:
        raise MissingDependencyError(
            "PyTorch is required for openqml.qml.ecosystem_models. "
            'Install with: python -m pip install "openqml[torch]".'
        ) from exc


def _validate_positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValidationError(f"{name} must be an integer >= {minimum}; got {value!r}.")
    return int(value)


def _validate_real(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    strictly_positive: bool = False,
    maximum_exclusive: float | None = None,
) -> float:
    if isinstance(value, (bool, complex)) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a finite real number; got {value!r}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValidationError(f"{name} must be a finite real number; got {value!r}.")
    if strictly_positive and val <= 0.0:
        raise ValidationError(f"{name} must be strictly positive; got {val!r}.")
    if minimum is not None and val < minimum:
        raise ValidationError(f"{name} must be >= {minimum}; got {val!r}.")
    if maximum_exclusive is not None and val >= maximum_exclusive:
        raise ValidationError(f"{name} must be < {maximum_exclusive}; got {val!r}.")
    return val


def _target_output_dtype(torch: Any, x: Any) -> Any:
    dev_type = x.device.type
    if dev_type in _AUTOCAST_DEVICE_TYPES and torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    return x.dtype


def _autocast_disabled(torch: Any, device_type: str) -> Any:
    if device_type in _AUTOCAST_DEVICE_TYPES:
        return torch.amp.autocast(device_type=device_type, enabled=False)
    return contextlib.nullcontext()


@dataclass(frozen=True)
class HybridLMConfig:
    """Configuration for ``HybridQuantumLM``.

    Attributes:
        vocab_size: Number of discrete vocabulary tokens.
        d_model: Hidden residual stream dimension.
        n_layers: Number of stacked sequence-mixing blocks.
        d_state: Complex state dimension for ``"ssm"`` blocks.
        num_heads: Attention head count for ``"nystrom"`` blocks.
        num_landmarks: Landmark count for bidirectional Nystrom attention.
        ffn_mult: Feed-forward inner dimension multiplier.
        mpo_bond_dim: Bond dimension for MPO-compressed FFN projections.
        layer_pattern: Cyclic tuple of mixer types (``"ssm"`` or ``"nystrom"``)
            applied across the ``n_layers`` stack.
        ffn_type: Feed-forward architecture: ``"mpo"``, ``"butterfly_moe"``,
            or ``"standard"``.
        num_experts: Number of Butterfly SO(d) experts when
            ``ffn_type="butterfly_moe"``.
        top_k: Active experts per token when ``ffn_type="butterfly_moe"``.
        dropout: Dropout probability in ``[0.0, 1.0)``.
        tie_embeddings: Whether to tie ``lm_head.weight`` to ``token_emb.weight``.
    """

    vocab_size: int
    d_model: int = 256
    n_layers: int = 4
    d_state: int = 64
    num_heads: int = 8
    num_landmarks: int = 32
    ffn_mult: int = 4
    mpo_bond_dim: int = 4
    layer_pattern: tuple[str, ...] = ("ssm", "ssm", "nystrom")
    ffn_type: str = "mpo"
    num_experts: int = 4
    top_k: int = 2
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        _validate_positive_int(self.vocab_size, "vocab_size")
        _validate_positive_int(self.d_model, "d_model")
        _validate_positive_int(self.n_layers, "n_layers")
        _validate_positive_int(self.d_state, "d_state")
        _validate_positive_int(self.num_heads, "num_heads")
        _validate_positive_int(self.num_landmarks, "num_landmarks")
        _validate_positive_int(self.ffn_mult, "ffn_mult")
        _validate_positive_int(self.mpo_bond_dim, "mpo_bond_dim")

        if not isinstance(self.layer_pattern, tuple) or len(self.layer_pattern) == 0:
            raise ValidationError(
                "layer_pattern must be a non-empty tuple of 'ssm' and/or 'nystrom'; "
                f"got {self.layer_pattern!r}."
            )
        for idx, mixer in enumerate(self.layer_pattern):
            if mixer not in ("ssm", "nystrom"):
                raise ValidationError(
                    f"layer_pattern[{idx}] must be 'ssm' or 'nystrom'; got {mixer!r}."
                )

        if "nystrom" in self.layer_pattern and self.d_model % self.num_heads != 0:
            raise ValidationError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads}) "
                "when 'nystrom' is in layer_pattern."
            )

        if self.ffn_type not in ("mpo", "butterfly_moe", "standard"):
            raise ValidationError(
                "ffn_type must be 'mpo', 'butterfly_moe', or 'standard'; "
                f"got {self.ffn_type!r}."
            )

        _validate_positive_int(self.num_experts, "num_experts")
        _validate_positive_int(self.top_k, "top_k")
        if self.top_k > self.num_experts:
            raise ValidationError(
                f"top_k ({self.top_k}) cannot exceed num_experts ({self.num_experts})."
            )

        _validate_real(self.dropout, "dropout", minimum=0.0, maximum_exclusive=1.0)
        if not isinstance(self.tie_embeddings, bool):
            raise ValidationError(
                f"tie_embeddings must be a bool; got {type(self.tie_embeddings).__name__}."
            )

    def layer_mixer_type(self, layer_idx: int) -> Literal["ssm", "nystrom"]:
        """Return the sequence mixer type assigned to ``layer_idx``."""
        mixer = self.layer_pattern[layer_idx % len(self.layer_pattern)]
        return mixer  # type: ignore[return-value]

    @property
    def is_all_ssm(self) -> bool:
        """Whether every instantiated layer in the stack uses the causal SSM mixer."""
        return all(self.layer_mixer_type(i) == "ssm" for i in range(self.n_layers))


def _build_hybrid_quantum_lm_cls() -> type:
    torch, nn, F = _import_torch()
    from .ecosystem_advanced import MPOQuantizedLoRALinear, QuantumButterflyMoE
    from .ecosystem_sequence import (
        HybridQuantumTransformerBlock,
        TorchQuantumNystromAttention,
        TorchUnitarySpectralSSM,
        _build_rmsnorm_cls,
    )

    RMSNormCls = _build_rmsnorm_cls()

    class _HybridMoEBlock(nn.Module):
        """Pre-RMSNorm residual block pairing SSM/Nystrom mixing with QuantumButterflyMoE."""

        def __init__(
            self,
            d_model: int,
            *,
            mixer: Literal["ssm", "nystrom"],
            d_state: int,
            num_heads: int,
            num_landmarks: int,
            causal: bool,
            ffn_mult: int,
            num_experts: int,
            top_k: int,
            dropout: float,
        ) -> None:
            super().__init__()
            self.d_model = d_model
            self.mixer_type = mixer
            self.ffn_type = "butterfly_moe"
            self.causal = causal

            self.norm1 = RMSNormCls(d_model)
            self.norm2 = RMSNormCls(d_model)
            if mixer == "ssm":
                self.mixer = TorchUnitarySpectralSSM(
                    d_model,
                    d_state=d_state,
                    bidirectional=not causal,
                    dropout=dropout,
                )
            else:
                self.mixer = TorchQuantumNystromAttention(
                    d_model,
                    num_heads=num_heads,
                    num_landmarks=num_landmarks,
                    causal=causal,
                    dropout=dropout,
                )
            self.ffn = QuantumButterflyMoE(
                d_model,
                num_experts=num_experts,
                top_k=top_k,
                ffn_mult=ffn_mult,
                dropout=dropout,
            )
            self.resid_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        def init_state(
            self,
            batch_size: int,
            device: Any = None,
            dtype: Any = None,
        ) -> Any:
            if self.mixer_type != "ssm" or not self.causal:
                raise ValidationError(
                    "init_state() is only supported for mixer='ssm' with causal=True."
                )
            return self.mixer.init_state(batch_size, device=device, dtype=dtype)

        def forward(
            self,
            x: Any,
            state: Any = None,
            return_state: bool = False,
            return_aux_loss: bool = False,
        ) -> Any:
            if self.mixer_type != "ssm" and (state is not None or return_state):
                raise ValidationError(
                    "state and return_state=True are only supported when mixer='ssm' and causal=True."
                )
            h = self.norm1(x)
            if self.mixer_type == "ssm":
                if return_state:
                    mixed, next_state = self.mixer(h, state=state, return_state=True)
                else:
                    mixed = self.mixer(h, state=state, return_state=False)
                    next_state = None
            else:
                mixed = self.mixer(h)
                next_state = None

            x = x + self.resid_dropout(mixed)
            if return_aux_loss:
                ffn_out, aux_loss = self.ffn(self.norm2(x), return_aux_loss=True)
            else:
                ffn_out = self.ffn(self.norm2(x), return_aux_loss=False)
                aux_loss = None
            x = x + self.resid_dropout(ffn_out)

            if return_state and return_aux_loss:
                return x, next_state, aux_loss
            if return_state:
                return x, next_state
            if return_aux_loss:
                return x, aux_loss
            return x

        def step(self, x_t: Any, state: Any = None) -> tuple[Any, Any]:
            if self.mixer_type != "ssm" or not self.causal:
                raise ValidationError(
                    "step() is only supported when mixer='ssm' and causal=True."
                )
            mixed, next_state = self.mixer.step(self.norm1(x_t), state=state)
            x_t = x_t + self.resid_dropout(mixed)
            moe_out = self.ffn(self.norm2(x_t).unsqueeze(1), return_aux_loss=False).squeeze(1)
            x_t = x_t + self.resid_dropout(moe_out)
            return x_t, next_state

    class HybridQuantumLM(nn.Module):
        """Autoregressive causal language model with interleaved SSM and Nystrom layers.

        Composes token embeddings, a stack of Pre-RMSNorm hybrid blocks configured
        by ``HybridLMConfig``, a final RMSNorm, and a (by default weight-tied)
        language modeling projection head. All-SSM configurations automatically use
        O(1)-memory recurrent ``step()`` decoding during ``generate()``.
        """

        def __init__(self, config: HybridLMConfig) -> None:
            super().__init__()
            if not isinstance(config, HybridLMConfig):
                raise ValidationError(
                    f"config must be a HybridLMConfig instance; got {type(config).__name__}."
                )
            self.config = config
            self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
            self.emb_dropout = (
                nn.Dropout(p=config.dropout) if config.dropout > 0.0 else nn.Identity()
            )

            layers: list[Any] = []
            for idx in range(config.n_layers):
                mixer = config.layer_mixer_type(idx)
                if config.ffn_type == "butterfly_moe":
                    block: Any = _HybridMoEBlock(
                        config.d_model,
                        mixer=mixer,
                        d_state=config.d_state,
                        num_heads=config.num_heads,
                        num_landmarks=config.num_landmarks,
                        causal=True,
                        ffn_mult=config.ffn_mult,
                        num_experts=config.num_experts,
                        top_k=config.top_k,
                        dropout=config.dropout,
                    )
                else:
                    block = HybridQuantumTransformerBlock(
                        config.d_model,
                        mixer=mixer,
                        ffn=config.ffn_type,
                        d_state=config.d_state,
                        num_heads=config.num_heads,
                        num_landmarks=config.num_landmarks,
                        causal=True,
                        ffn_mult=config.ffn_mult,
                        mpo_bond_dim=config.mpo_bond_dim,
                        dropout=config.dropout,
                    )
                layers.append(block)
            self.layers = nn.ModuleList(layers)
            self.final_norm = RMSNormCls(config.d_model)
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

            init_std = 1.0 / math.sqrt(float(config.d_model))
            nn.init.normal_(self.token_emb.weight, mean=0.0, std=init_std)
            if config.tie_embeddings:
                self.lm_head.weight = self.token_emb.weight
            else:
                nn.init.normal_(self.lm_head.weight, mean=0.0, std=init_std)

        @property
        def supports_recurrent_decoding(self) -> bool:
            """Whether all layers support O(1) recurrent ``step()`` decoding."""
            return self.config.is_all_ssm

        def _validate_input_ids(self, input_ids: Any) -> Any:
            if not isinstance(input_ids, torch.Tensor):
                raise ValidationError(
                    f"input_ids must be a torch.Tensor; got {type(input_ids).__name__}."
                )
            if input_ids.ndim != 2:
                raise ValidationError(
                    f"input_ids must have shape (B, T); got {tuple(input_ids.shape)}."
                )
            if input_ids.is_floating_point() or input_ids.is_complex() or input_ids.dtype == torch.bool:
                raise ValidationError(
                    f"input_ids must have an integer dtype; got {input_ids.dtype}."
                )
            return input_ids

        def init_states(
            self,
            batch_size: int,
            device: Any = None,
            dtype: Any = None,
        ) -> list[Any]:
            """Allocate initial complex recurrent states for all SSM layers."""
            if not self.supports_recurrent_decoding:
                raise ValidationError(
                    "init_states() is only supported when all layers use mixer='ssm'."
                )
            return [
                layer.init_state(batch_size, device=device, dtype=dtype)
                for layer in self.layers
            ]

        def _forward_impl(
            self,
            input_ids: Any,
            *,
            states: Sequence[Any] | None = None,
            return_states: bool = False,
            collect_aux_loss: bool = False,
        ) -> tuple[Any, list[Any] | None, Any]:
            self._validate_input_ids(input_ids)
            if (states is not None or return_states) and not self.supports_recurrent_decoding:
                raise ValidationError(
                    "states and return_states=True are only supported when all layers use mixer='ssm'."
                )
            if states is not None and len(states) != len(self.layers):
                raise ValidationError(
                    f"Expected {len(self.layers)} layer states; got {len(states)}."
                )

            x = self.emb_dropout(self.token_emb(input_ids))
            next_states: list[Any] | None = [] if return_states else None
            aux_losses: list[Any] = []

            for idx, layer in enumerate(self.layers):
                layer_state = None if states is None else states[idx]
                is_moe_block = isinstance(layer, _HybridMoEBlock)
                if is_moe_block and collect_aux_loss:
                    if return_states:
                        x, next_s, aux = layer(
                            x,
                            state=layer_state,
                            return_state=True,
                            return_aux_loss=True,
                        )
                        assert next_states is not None
                        next_states.append(next_s)
                    else:
                        x, aux = layer(
                            x,
                            state=layer_state,
                            return_state=False,
                            return_aux_loss=True,
                        )
                    aux_losses.append(aux)
                elif return_states:
                    x, next_s = layer(x, state=layer_state, return_state=True)
                    assert next_states is not None
                    next_states.append(next_s)
                else:
                    if layer.mixer_type == "ssm":
                        x = layer(x, state=layer_state, return_state=False)
                    else:
                        x = layer(x)

            x = self.final_norm(x)
            logits = self.lm_head(x)
            if aux_losses:
                total_aux = torch.stack(aux_losses).mean()
            else:
                total_aux = logits.new_zeros((), dtype=torch.float32)
            return logits, next_states, total_aux

        def forward(
            self,
            input_ids: Any,
            *,
            states: Sequence[Any] | None = None,
            return_states: bool = False,
        ) -> Any:
            """Compute next-token logits of shape ``(B, T, vocab_size)``."""
            logits, next_states, _ = self._forward_impl(
                input_ids,
                states=states,
                return_states=return_states,
                collect_aux_loss=False,
            )
            if return_states:
                return logits, next_states
            return logits

        def step(
            self,
            token_ids: Any,
            states: Sequence[Any] | None = None,
        ) -> tuple[Any, list[Any]]:
            """Exact O(1)-memory single-token autoregressive step for all-SSM models."""
            if not self.supports_recurrent_decoding:
                raise ValidationError(
                    "step() is only supported when all layers use mixer='ssm'."
                )
            if not isinstance(token_ids, torch.Tensor):
                raise ValidationError(
                    f"token_ids must be a torch.Tensor; got {type(token_ids).__name__}."
                )
            if token_ids.ndim == 2 and token_ids.shape[1] == 1:
                tok = token_ids.squeeze(1)
            elif token_ids.ndim == 1:
                tok = token_ids
            else:
                raise ValidationError(
                    f"token_ids must have shape (B,) or (B, 1); got {tuple(token_ids.shape)}."
                )
            if tok.is_floating_point() or tok.is_complex() or tok.dtype == torch.bool:
                raise ValidationError(
                    f"token_ids must have an integer dtype; got {tok.dtype}."
                )
            if states is not None and len(states) != len(self.layers):
                raise ValidationError(
                    f"Expected {len(self.layers)} layer states; got {len(states)}."
                )

            x_t = self.emb_dropout(self.token_emb(tok))
            next_states: list[Any] = []
            for idx, layer in enumerate(self.layers):
                layer_state = None if states is None else states[idx]
                x_t, next_s = layer.step(x_t, state=layer_state)
                next_states.append(next_s)
            x_t = self.final_norm(x_t)
            logits_t = self.lm_head(x_t)
            return logits_t, next_states

        def compute_loss(
            self,
            input_ids: Any,
            labels: Any,
            *,
            aux_loss_weight: float = 0.01,
            ignore_index: int = -100,
        ) -> tuple[Any, Any, Any]:
            """Compute ``(total_loss, logits, aux_loss)`` with cross-entropy and MoE aux loss."""
            self._validate_input_ids(input_ids)
            if not isinstance(labels, torch.Tensor):
                raise ValidationError(
                    f"labels must be a torch.Tensor; got {type(labels).__name__}."
                )
            if tuple(labels.shape) != tuple(input_ids.shape):
                raise ValidationError(
                    f"labels shape {tuple(labels.shape)} must match input_ids shape "
                    f"{tuple(input_ids.shape)}."
                )
            aux_w = _validate_real(aux_loss_weight, "aux_loss_weight", minimum=0.0)

            logits, _, aux_loss = self._forward_impl(
                input_ids,
                states=None,
                return_states=False,
                collect_aux_loss=True,
            )
            ce_loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size).float(),
                labels.reshape(-1).long(),
                ignore_index=ignore_index,
            )
            total_loss = ce_loss + aux_w * aux_loss.float()
            return total_loss, logits, aux_loss

        def _sample_next_token(
            self,
            logits_last: Any,
            *,
            temperature: float,
            top_k: int | None,
            greedy: bool,
        ) -> Any:
            if greedy:
                return torch.argmax(logits_last, dim=-1)
            scaled = logits_last.float() / temperature
            if top_k is not None and top_k < scaled.shape[-1]:
                topk_vals, _ = torch.topk(scaled, k=top_k, dim=-1)
                cutoff = topk_vals[:, -1:].contiguous()
                scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
            probs = F.softmax(scaled, dim=-1)
            return torch.multinomial(probs, num_samples=1).squeeze(-1)

        def generate(
            self,
            input_ids: Any,
            *,
            max_new_tokens: int = 32,
            temperature: float = 1.0,
            top_k: int | None = None,
            greedy: bool = False,
        ) -> Any:
            """Autoregressively generate ``max_new_tokens`` continuing ``input_ids``.

            Uses O(1)-memory recurrent ``step()`` decoding when all layers are
            ``"ssm"`` and falls back to full causal sequence decoding when
            ``"nystrom"`` layers are present.
            """
            self._validate_input_ids(input_ids)
            if input_ids.shape[1] < 1:
                raise ValidationError("input_ids must contain at least 1 prompt token.")
            n_new = _validate_positive_int(max_new_tokens, "max_new_tokens", minimum=0)
            if not isinstance(greedy, bool):
                raise ValidationError(f"greedy must be a bool; got {type(greedy).__name__}.")
            temp = _validate_real(temperature, "temperature", strictly_positive=True)
            k_val = None if top_k is None else _validate_positive_int(top_k, "top_k", minimum=1)

            if n_new == 0:
                return input_ids.clone()

            with torch.no_grad():
                if self.supports_recurrent_decoding:
                    logits, states = self.forward(input_ids, return_states=True)
                    next_tok = self._sample_next_token(
                        logits[:, -1, :],
                        temperature=temp,
                        top_k=k_val,
                        greedy=greedy,
                    )
                    generated = [next_tok]
                    for _ in range(n_new - 1):
                        logits_t, states = self.step(next_tok, states=states)
                        next_tok = self._sample_next_token(
                            logits_t,
                            temperature=temp,
                            top_k=k_val,
                            greedy=greedy,
                        )
                        generated.append(next_tok)
                    return torch.cat([input_ids, torch.stack(generated, dim=1)], dim=1)

                seq = input_ids
                for _ in range(n_new):
                    logits = self.forward(seq)
                    next_tok = self._sample_next_token(
                        logits[:, -1, :],
                        temperature=temp,
                        top_k=k_val,
                        greedy=greedy,
                    )
                    seq = torch.cat([seq, next_tok.unsqueeze(1)], dim=1)
                return seq

        def quantize_for_qlora(
            self,
            *,
            bond_dim: int = 4,
            block_size: int = 64,
            quant_type: Literal["nf4", "int4"] = "nf4",
        ) -> int:
            """Replace eligible ``nn.Linear`` layers with ``MPOQuantizedLoRALinear`` in-place.

            Excludes ``lm_head`` when embeddings are weight-tied and excludes
            lightweight MoE router projections. Returns the number of replaced
            linear layers.
            """
            b_dim = _validate_positive_int(bond_dim, "bond_dim")
            b_size = _validate_positive_int(block_size, "block_size")
            if quant_type not in ("nf4", "int4"):
                raise ValidationError(
                    f"quant_type must be 'nf4' or 'int4'; got {quant_type!r}."
                )

            replaced = 0
            for parent in list(self.modules()):
                for child_name, child in list(parent.named_children()):
                    if not isinstance(child, nn.Linear):
                        continue
                    if (
                        parent is self
                        and child_name == "lm_head"
                        and self.config.tie_embeddings
                    ):
                        continue
                    if isinstance(parent, QuantumButterflyMoE) and child_name == "router":
                        continue
                    q_layer = MPOQuantizedLoRALinear.from_linear(
                        child,
                        bond_dim=b_dim,
                        block_size=b_size,
                        quant_type=quant_type,
                    )
                    setattr(parent, child_name, q_layer)
                    replaced += 1
            return replaced

        def extra_repr(self) -> str:
            return (
                f"vocab_size={self.config.vocab_size}, d_model={self.config.d_model}, "
                f"n_layers={self.config.n_layers}, pattern={self.config.layer_pattern}, "
                f"ffn_type={self.config.ffn_type!r}, tie_embeddings={self.config.tie_embeddings}"
            )

    HybridQuantumLM.__name__ = "HybridQuantumLM"
    HybridQuantumLM.__qualname__ = "HybridQuantumLM"
    return HybridQuantumLM


def _build_hybrid_timeseries_forecaster_cls() -> type:
    torch, nn, F = _import_torch()
    from .ecosystem_advanced import QuantumButterflyMoE
    from .ecosystem_sequence import HybridQuantumTransformerBlock, _build_rmsnorm_cls

    RMSNormCls = _build_rmsnorm_cls()

    class HybridQuantumTimeSeriesForecaster(nn.Module):
        """Multivariate long-horizon probabilistic forecaster with damped-unitary SSMs.

        Maps an input window ``(B, T, in_features)`` through an input projection,
        stacked causal damped-unitary spectral SSM blocks (strictly bounded
        spectrum ``|lambda_k| < 1`` preventing long-horizon divergence), an
        optional ``QuantumButterflyMoE`` regime-switching residual block, and dual
        output heads producing Gaussian forecast ``(mean, std)`` tensors of shape
        ``(B, pred_len, out_features)`` with strictly positive ``std``.
        """

        def __init__(
            self,
            in_features: int,
            out_features: int,
            *,
            d_model: int = 64,
            n_layers: int = 2,
            d_state: int = 32,
            pred_len: int = 16,
            use_moe: bool = True,
            num_experts: int = 4,
            top_k: int = 2,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.in_features = _validate_positive_int(in_features, "in_features")
            self.out_features = _validate_positive_int(out_features, "out_features")
            self.d_model = _validate_positive_int(d_model, "d_model")
            self.n_layers = _validate_positive_int(n_layers, "n_layers")
            self.d_state = _validate_positive_int(d_state, "d_state")
            self.pred_len = _validate_positive_int(pred_len, "pred_len")
            if not isinstance(use_moe, bool):
                raise ValidationError(
                    f"use_moe must be a bool; got {type(use_moe).__name__}."
                )
            self.use_moe = use_moe
            self.num_experts = _validate_positive_int(num_experts, "num_experts")
            self.top_k = _validate_positive_int(top_k, "top_k")
            if self.top_k > self.num_experts:
                raise ValidationError(
                    f"top_k ({self.top_k}) cannot exceed num_experts ({self.num_experts})."
                )
            drop_p = _validate_real(dropout, "dropout", minimum=0.0, maximum_exclusive=1.0)
            self.dropout_p = drop_p
            self._min_std = 1e-4

            self.input_proj = nn.Linear(self.in_features, self.d_model)
            self.input_dropout = nn.Dropout(p=drop_p) if drop_p > 0.0 else nn.Identity()

            self.blocks = nn.ModuleList(
                [
                    HybridQuantumTransformerBlock(
                        self.d_model,
                        mixer="ssm",
                        ffn="mpo",
                        d_state=self.d_state,
                        causal=True,
                        ffn_mult=2,
                        mpo_bond_dim=4,
                        dropout=drop_p,
                    )
                    for _ in range(self.n_layers)
                ]
            )

            if self.use_moe:
                self.moe_norm: Any = RMSNormCls(self.d_model)
                self.regime_moe: Any = QuantumButterflyMoE(
                    self.d_model,
                    num_experts=self.num_experts,
                    top_k=self.top_k,
                    ffn_mult=2,
                    dropout=drop_p,
                )
                self.moe_dropout: Any = (
                    nn.Dropout(p=drop_p) if drop_p > 0.0 else nn.Identity()
                )
            else:
                self.moe_norm = None
                self.regime_moe = None
                self.moe_dropout = None

            self.final_norm = RMSNormCls(self.d_model)
            out_dim = self.pred_len * self.out_features
            self.mean_head = nn.Linear(self.d_model, out_dim)
            self.log_std_head = nn.Linear(self.d_model, out_dim)

        def max_spectral_radius(self) -> float:
            """Return the maximum SSM spectral radius across all blocks (strictly < 1.0)."""
            return max(float(block.mixer.spectral_radius()) for block in self.blocks)

        def forward(
            self,
            x: Any,
            *,
            return_aux_loss: bool = False,
        ) -> Any:
            """Forecast ``(mean, std)`` of shape ``(B, pred_len, out_features)``."""
            if not isinstance(x, torch.Tensor):
                raise ValidationError(
                    f"x must be a torch.Tensor; got {type(x).__name__}."
                )
            if x.ndim != 3 or int(x.shape[-1]) != self.in_features:
                raise ValidationError(
                    f"Expected x of shape (B, T, {self.in_features}); got {tuple(x.shape)}."
                )
            if int(x.shape[1]) < 1:
                raise ValidationError("Input time series must have length T >= 1.")

            bsz = int(x.shape[0])
            out_dtype = _target_output_dtype(torch, x)

            h = self.input_dropout(self.input_proj(x))
            for block in self.blocks:
                h = block(h)

            if self.use_moe:
                if return_aux_loss:
                    moe_out, aux_loss = self.regime_moe(
                        self.moe_norm(h), return_aux_loss=True
                    )
                else:
                    moe_out = self.regime_moe(self.moe_norm(h), return_aux_loss=False)
                    aux_loss = None
                h = h + self.moe_dropout(moe_out)
            else:
                aux_loss = h.new_zeros((), dtype=torch.float32) if return_aux_loss else None

            h = self.final_norm(h)
            summary = h[:, -1, :]

            mean = self.mean_head(summary).reshape(bsz, self.pred_len, self.out_features)
            raw_log_std = self.log_std_head(summary).reshape(
                bsz, self.pred_len, self.out_features
            )
            with _autocast_disabled(torch, x.device.type):
                std_f = F.softplus(raw_log_std.float()) + self._min_std
            std = std_f.to(dtype=out_dtype)

            if return_aux_loss:
                return mean, std, aux_loss
            return mean, std

        @staticmethod
        def gaussian_nll_loss(
            mean: Any,
            std: Any,
            target: Any,
            *,
            eps: float = 1e-6,
        ) -> Any:
            """Compute calibrated Gaussian negative log-likelihood in float32."""
            if not (
                isinstance(mean, torch.Tensor)
                and isinstance(std, torch.Tensor)
                and isinstance(target, torch.Tensor)
            ):
                raise ValidationError("mean, std, and target must all be torch.Tensors.")
            if tuple(mean.shape) != tuple(std.shape) or tuple(mean.shape) != tuple(target.shape):
                raise ValidationError(
                    f"mean {tuple(mean.shape)}, std {tuple(std.shape)}, and "
                    f"target {tuple(target.shape)} must have identical shapes."
                )
            eps_val = _validate_real(eps, "eps", strictly_positive=True)
            with _autocast_disabled(torch, mean.device.type):
                m_f = mean.float()
                s_f = std.float().clamp_min(eps_val)
                y_f = target.float()
                log_2pi = math.log(2.0 * math.pi)
                nll = 0.5 * (log_2pi + 2.0 * torch.log(s_f) + ((y_f - m_f) / s_f).pow(2))
                return nll.mean()

        def extra_repr(self) -> str:
            return (
                f"in_features={self.in_features}, out_features={self.out_features}, "
                f"d_model={self.d_model}, n_layers={self.n_layers}, d_state={self.d_state}, "
                f"pred_len={self.pred_len}, use_moe={self.use_moe}"
            )

    HybridQuantumTimeSeriesForecaster.__name__ = "HybridQuantumTimeSeriesForecaster"
    HybridQuantumTimeSeriesForecaster.__qualname__ = "HybridQuantumTimeSeriesForecaster"
    return HybridQuantumTimeSeriesForecaster


_BUILDERS = {
    "HybridQuantumLM": _build_hybrid_quantum_lm_cls,
    "HybridQuantumTimeSeriesForecaster": _build_hybrid_timeseries_forecaster_cls,
}


def _get_cached_class(name: str) -> type:
    cls = _CLASS_CACHE.get(name)
    if cls is None:
        cls = _BUILDERS[name]()
        _CLASS_CACHE[name] = cls
    return cls


def __getattr__(name: str) -> Any:
    if name in _BUILDERS:
        cls = _get_cached_class(name)
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
