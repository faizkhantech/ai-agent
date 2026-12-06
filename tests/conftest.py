from __future__ import annotations

from pathlib import Path

import pytest

from ai_agent.tools import ToolRegistry, builtin_registry

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws


@pytest.fixture
def registry(workspace: Path) -> ToolRegistry:
    return builtin_registry(workspace, enable_web=False)
