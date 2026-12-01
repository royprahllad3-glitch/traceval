"""Environment registry and factory."""

from __future__ import annotations

from typing import Any

from traceval.envs.base import ToolEnvironment
from traceval.envs.customer_ops import CustomerOpsEnvironment
from traceval.envs.data_analyst import DataAnalystEnvironment
from traceval.envs.dev_workspace import DevWorkspaceEnvironment

ENV_REGISTRY: dict[str, type[ToolEnvironment]] = {
    "customer_ops": CustomerOpsEnvironment,
    "dev_workspace": DevWorkspaceEnvironment,
    "data_analyst": DataAnalystEnvironment,
}


def create_environment(env_type: str, initial_state: dict[str, Any]) -> ToolEnvironment:
    """Instantiate a sandboxed ToolEnvironment for the given env_type."""
    cls = ENV_REGISTRY.get(env_type)
    if cls is None:
        raise ValueError(f"Unknown environment type '{env_type}'")
    return cls(initial_state=initial_state)
