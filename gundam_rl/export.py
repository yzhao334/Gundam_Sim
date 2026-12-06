"""Export Brax PPO policy parameters + running normalizer stats to a portable .npz checkpoint."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from gundam_rl.config import (
    ACTION_SCALE,
    CTRL_DT,
    NUM_ACTIONS,
    OBS_DIM,
    Q_DEFAULT,
    RL_ACTION_NAMES,
    RL_JOINT_NAMES,
    PolicyNP,
)


def _extract_dense_layers(policy_params: Any) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Extract ordered (kernel, bias) pairs from a Flax/Brax policy parameter pytree."""
    params_dict = policy_params.get("params", policy_params)
    # Brax MLP nests layers under e.g. {'MLP_0': {'hidden_0': {'kernel': ..., 'bias': ...}, ...}}
    if len(params_dict) == 1 and "kernel" not in next(iter(params_dict.values())):
        params_dict = next(iter(params_dict.values()))

    def sort_key(name: str) -> Tuple[int, str]:
        digits = "".join(ch for ch in name if ch.isdigit())
        return (int(digits) if digits else 999, name)

    layers: List[Tuple[np.ndarray, np.ndarray]] = []
    for layer_name in sorted(params_dict.keys(), key=sort_key):
        layer = params_dict[layer_name]
        if isinstance(layer, Mapping) and "kernel" in layer and "bias" in layer:
            layers.append((np.asarray(layer["kernel"], dtype=np.float32), np.asarray(layer["bias"], dtype=np.float32)))
    if not layers:
        raise ValueError(f"Could not locate dense layers in policy_params keys: {list(params_dict.keys())}")
    return layers


def export_brax_policy_npz(
    params: Any,
    out_path: Path | str,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save a Brax PPO (normalizer_params, policy_params, ...) tuple as a self-contained .npz."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    normalizer_params = params[0]
    policy_params = params[1]

    obs_mean = np.asarray(normalizer_params.mean, dtype=np.float32)
    obs_std = np.maximum(np.asarray(normalizer_params.std, dtype=np.float32), 1e-6)
    layers = _extract_dense_layers(policy_params)

    meta: Dict[str, Any] = {
        "obs_dim": OBS_DIM,
        "action_dim": NUM_ACTIONS,
        "ctrl_dt": CTRL_DT,
        "activation": "swish",
        "squash_tanh": True,
        "num_layers": len(layers),
        "action_names": list(RL_ACTION_NAMES),
        "joint_names": list(RL_JOINT_NAMES),
        "q_default": Q_DEFAULT.tolist(),
        "action_scale": ACTION_SCALE.tolist(),
    }
    if extra_meta:
        meta.update(extra_meta)

    payload: Dict[str, Any] = {
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "metadata": np.array(json.dumps(meta)),
    }
    for i, (w, b) in enumerate(layers):
        payload[f"w_{i}"] = w
        payload[f"b_{i}"] = b

    np.savez(str(out), **payload)
    return out


def verify_export_parity(make_inference_fn: Any, params: Any, npz_path: Path | str, num_samples: int = 8) -> float:
    """Assert that PolicyNP matches Brax's deterministic inference_fn within numerical tolerance."""
    import jax
    import jax.numpy as jnp

    policy_np = PolicyNP(npz_path)
    inference_fn = make_inference_fn(params, deterministic=True)

    rng = np.random.default_rng(0)
    max_err = 0.0
    jax_key = jax.random.PRNGKey(0)
    for _ in range(num_samples):
        obs = rng.normal(0.0, 0.5, size=(OBS_DIM,)).astype(np.float32)
        act_jax, _ = inference_fn(jnp.asarray(obs), jax_key)
        act_np = policy_np(obs)
        err = float(np.max(np.abs(np.asarray(act_jax) - act_np)))
        max_err = max(max_err, err)
    assert max_err < 1e-4, f"JAX vs NumPy policy parity mismatch: max_err={max_err:.6e}"
    return max_err
