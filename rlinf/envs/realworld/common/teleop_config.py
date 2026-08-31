# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Provider-style teleoperation configuration helpers."""

from __future__ import annotations

from typing import Any, Mapping, Optional


def supports_smooth_intervene(provider: Any, *, use_pico: bool = False) -> bool:
    """Return whether the configured teleop path owns action-chunk release."""
    normalized = str(provider or "").strip().lower().replace("-", "_")
    return bool(use_pico) or normalized == "isaac_teleop"


def configured_teleop_provider(
    cfg: Mapping[str, Any], *, legacy_modes: tuple[str, ...]
) -> tuple[Optional[str], dict[str, Any]]:
    """Resolve a provider config while rejecting mixed legacy selectors."""
    teleop_cfg = dict(cfg.get("teleop", {}) or {})
    provider = teleop_cfg.get("provider")
    if provider is None:
        return None, teleop_cfg

    provider = str(provider).strip().lower().replace("-", "_")
    if provider in ("", "none", "disabled"):
        provider = "none"

    active_legacy = [name for name in legacy_modes if bool(cfg.get(name, False))]
    if active_legacy:
        raise ValueError(
            "teleop.provider cannot be combined with legacy teleop flags. "
            f"Disable: {', '.join(active_legacy)}."
        )
    return provider, teleop_cfg
