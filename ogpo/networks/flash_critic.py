"""FlashSAC-style critic (Kim et al., 2026, arXiv:2604.04539), ported from the official PyTorch code.

Ensemble of residual MLPs with BatchNorm before each activation, a final RMSNorm, and a categorical
value head. All ensemble members share one set of batched kernels with a leading ensemble axis, so
weight normalization and per-member BatchNorm statistics are plain array ops.
"""

from typing import Any, Mapping

import flax.linen as nn
import jax
import jax.numpy as jnp


def _ensemble_orthogonal(key, shape, dtype=jnp.float32):
    """Orthogonal init for each ensemble member of an (N, in, out) kernel."""
    keys = jax.random.split(key, shape[0])
    init = nn.initializers.orthogonal()
    return jnp.stack([init(k, shape[1:], dtype) for k in keys])


class EnsembleLinear(nn.Module):
    """Bias-free linear layer with a per-member (N, in, out) kernel."""
    num_ensembles: int
    features: int

    @nn.compact
    def __call__(self, x):
        kernel = self.param('kernel', _ensemble_orthogonal, (self.num_ensembles, x.shape[-1], self.features))
        return jnp.einsum('nbi,nio->nbo', x, kernel)


class EnsembleBatchNorm(nn.Module):
    """BatchNorm with separate statistics and affine parameters per ensemble member."""
    num_ensembles: int
    momentum: float = 0.01
    epsilon: float = 1e-5

    @nn.compact
    def __call__(self, x, train: bool):
        d = x.shape[-1]
        scale = self.param('norm_scale', nn.initializers.ones, (self.num_ensembles, d))
        bias = self.param('norm_bias', nn.initializers.zeros, (self.num_ensembles, d))
        ra_mean = self.variable('batch_stats', 'mean', jnp.zeros, (self.num_ensembles, d))
        ra_var = self.variable('batch_stats', 'var', jnp.ones, (self.num_ensembles, d))
        if train:
            mean = x.mean(axis=1)
            var = x.var(axis=1)
            if not self.is_initializing():
                b = x.shape[1]
                ra_mean.value = ra_mean.value + self.momentum * (jax.lax.stop_gradient(mean) - ra_mean.value)
                unbiased = jax.lax.stop_gradient(var) * b / max(b - 1, 1)
                ra_var.value = ra_var.value + self.momentum * (unbiased - ra_var.value)
        else:
            mean, var = ra_mean.value, ra_var.value
        x = (x - mean[:, None]) * jax.lax.rsqrt(var[:, None] + self.epsilon)
        return x * scale[:, None] + bias[:, None]


class EnsembleLayerNorm(nn.Module):
    """LayerNorm with per-member affine parameters (ablation replacement for EnsembleBatchNorm)."""
    num_ensembles: int
    epsilon: float = 1e-5

    @nn.compact
    def __call__(self, x, train: bool):
        d = x.shape[-1]
        scale = self.param('norm_scale', nn.initializers.ones, (self.num_ensembles, d))
        bias = self.param('norm_bias', nn.initializers.zeros, (self.num_ensembles, d))
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        x = (x - mean) * jax.lax.rsqrt(var + self.epsilon)
        return x * scale[:, None] + bias[:, None]


class EnsembleRMSNorm(nn.Module):
    num_ensembles: int
    epsilon: float = 1e-6

    @nn.compact
    def __call__(self, x):
        scale = self.param('rms_scale', nn.initializers.ones, (self.num_ensembles, x.shape[-1]))
        x = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + self.epsilon)
        return x * scale[:, None]


class FlashCritic(nn.Module):
    """Q-ensemble with the FlashSAC architecture.

    Returns Q of shape (num_ensembles, *batch). With num_bins > 1 the head is categorical over
    num_bins atoms on [-g_max, g_max] (Q is the expectation); num_bins == 1 gives a scalar head.
    """
    num_ensembles: int = 2
    hidden_dim: int = 256
    num_blocks: int = 2
    expansion: int = 4
    num_bins: int = 101
    g_max: float = 5.0
    norm_type: str = 'batch'  # batch | layer

    def _norm(self, x, train):
        if self.norm_type == 'batch':
            return EnsembleBatchNorm(self.num_ensembles)(x, train)
        return EnsembleLayerNorm(self.num_ensembles)(x, train)

    @nn.compact
    def __call__(self, observations, actions=None, return_logits=False, is_encoded=False, images=None, train=False):
        x = jnp.concatenate([observations, actions], axis=-1)
        lead_shape = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])
        x = jnp.broadcast_to(x[None], (self.num_ensembles, *x.shape))

        x = self._norm(x, train)
        x = EnsembleLinear(self.num_ensembles, self.hidden_dim)(x)
        for _ in range(self.num_blocks):
            residual = x
            x = EnsembleLinear(self.num_ensembles, self.hidden_dim * self.expansion)(x)
            x = nn.relu(self._norm(x, train))
            x = EnsembleLinear(self.num_ensembles, self.hidden_dim)(x)
            x = nn.relu(self._norm(x, train))
            x = x + residual
        x = EnsembleRMSNorm(self.num_ensembles)(x)

        logits = EnsembleLinear(self.num_ensembles, self.num_bins)(x)
        logits = logits + self.param('head_bias', nn.initializers.zeros, (self.num_ensembles, self.num_bins))[:, None]

        if self.num_bins == 1:
            q = logits[..., 0].reshape(self.num_ensembles, *lead_shape)
            return (q, None) if return_logits else q

        log_probs = jax.nn.log_softmax(logits, axis=-1)
        support = jnp.linspace(-self.g_max, self.g_max, self.num_bins)
        q = jnp.sum(jnp.exp(log_probs) * support, axis=-1).reshape(self.num_ensembles, *lead_shape)
        if return_logits:
            return q, log_probs.reshape(self.num_ensembles, *lead_shape, self.num_bins)
        return q


def normalize_flash_params(params: Any) -> Any:
    """FlashSAC weight normalization, applied after every optimizer step.

    Each output unit's incoming weight vector is projected to unit norm; norm-layer affine parameters
    are rescaled to norm sqrt(d). The value-head bias is left free.
    """
    if not isinstance(params, Mapping):
        return params
    out = {k: normalize_flash_params(v) for k, v in params.items()}
    if 'kernel' in out:
        k = out['kernel']  # (N, in, out)
        out['kernel'] = k / (jnp.linalg.norm(k, axis=-2, keepdims=True) + 1e-8)
    if 'norm_scale' in out:
        s, b = out['norm_scale'], out['norm_bias']
        f = jnp.sqrt(s.shape[-1]) * jax.lax.rsqrt(jnp.sum(s * s + b * b, axis=-1, keepdims=True) + 1e-8)
        out['norm_scale'], out['norm_bias'] = s * f, b * f
    if 'rms_scale' in out:
        s = out['rms_scale']
        out['rms_scale'] = s * jnp.sqrt(s.shape[-1]) * jax.lax.rsqrt(jnp.sum(s * s, axis=-1, keepdims=True) + 1e-8)
    return out


def categorical_td_target(next_probs, rewards, masks, gamma, g_max):
    """Project r + gamma * mask * z onto the fixed atoms (C51), as in FlashSAC's update.py.

    next_probs: (B, K) target distribution at s'. Returns (B, K) target probabilities.
    """
    batch_size, num_bins = next_probs.shape
    support = jnp.linspace(-g_max, g_max, num_bins)
    bin_width = 2.0 * g_max / (num_bins - 1)

    target_atoms = jnp.clip(rewards[:, None] + gamma * masks[:, None] * support[None, :], -g_max, g_max)
    b = (target_atoms + g_max) / bin_width
    lower = jnp.floor(b)
    frac = b - lower
    lower = lower.astype(jnp.int32)
    upper = jnp.clip(lower + 1, 0, num_bins - 1)

    rows = jnp.arange(batch_size)[:, None]
    target = jnp.zeros_like(next_probs)
    target = target.at[rows, lower].add(next_probs * (1.0 - frac))
    target = target.at[rows, upper].add(next_probs * frac)
    return target
