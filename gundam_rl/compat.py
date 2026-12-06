"""Compatibility shims for running Brax 0.14.x + MuJoCo Playground on JAX >= 0.11."""

from __future__ import annotations

from typing import Any, Sequence


def patch_jax_for_brax() -> None:
    """Restore `jax.device_put_replicated` and `jax.device_put_sharded` when removed in JAX >= 0.11."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    if not hasattr(jax, "device_put_replicated"):

        def device_put_replicated(x: Any, devices: Sequence[Any]) -> Any:
            mesh = Mesh(np.array(list(devices)), ("x",))
            sharding = NamedSharding(mesh, P("x"))
            return jax.tree_util.tree_map(
                lambda leaf: jax.device_put(jnp.stack([leaf for _ in devices]), sharding),
                x,
            )

        jax.device_put_replicated = device_put_replicated  # type: ignore[attr-defined]

    if not hasattr(jax, "device_put_sharded"):

        def device_put_sharded(shards: Sequence[Any], devices: Sequence[Any]) -> Any:
            mesh = Mesh(np.array(list(devices)), ("x",))
            sharding = NamedSharding(mesh, P("x"))
            return jax.tree_util.tree_map(
                lambda *xs: jax.device_put(jnp.stack(xs), sharding),
                *shards,
            )

        jax.device_put_sharded = device_put_sharded  # type: ignore[attr-defined]
