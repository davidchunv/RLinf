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

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

try:
    import torch  # noqa: F401
except ModuleNotFoundError:
    _torch = MagicMock()
    _torch.Tensor = type("Tensor", (), {})
    sys.modules["torch"] = _torch

import gymnasium as gym
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_created_package_stubs: dict[str, ModuleType] = {}
for _name, _relative_path in (
    ("rlinf.envs.realworld", "rlinf/envs/realworld"),
    ("rlinf.envs.realworld.common", "rlinf/envs/realworld/common"),
    (
        "rlinf.envs.realworld.common.wrappers",
        "rlinf/envs/realworld/common/wrappers",
    ),
):
    if _name in sys.modules:
        continue
    _package = ModuleType(_name)
    _package.__path__ = [str(_REPO_ROOT / _relative_path)]
    sys.modules[_name] = _package
    _created_package_stubs[_name] = _package

from rlinf.envs.realworld.common.isaac_teleop.isaac_teleop_expert import (  # noqa: E402
    IsaacTeleopExpert,
    IsaacTeleopSample,
    _parse_result,
)
from rlinf.envs.realworld.common.teleop_config import (  # noqa: E402
    configured_teleop_provider,
    supports_smooth_intervene,
)
from rlinf.envs.realworld.common.wrappers.isaac_teleop_intervention import (  # noqa: E402
    DualFrankaTcpIsaacTeleopIntervention,
    IsaacTeleopIntervention,
)

# Avoid triggering real-world hardware package initialization in this focused
# unit test, but do not leave the temporary packages visible to other tests.
for _name, _package in reversed(_created_package_stubs.items()):
    sys.modules.pop(_name, None)
    _parent_name, _child_name = _name.rsplit(".", 1)
    _parent = sys.modules.get(_parent_name)
    if _parent is not None and getattr(_parent, _child_name, None) is _package:
        delattr(_parent, _child_name)


def _sample(
    *,
    left_active: bool = False,
    right_active: bool = False,
    left_delta: np.ndarray | None = None,
    right_delta: np.ndarray | None = None,
) -> IsaacTeleopSample:
    return IsaacTeleopSample(
        deltas={
            "left": np.zeros(6, dtype=np.float32) if left_delta is None else left_delta,
            "right": np.zeros(6, dtype=np.float32)
            if right_delta is None
            else right_delta,
        },
        grippers={"left": -1.0, "right": 1.0},
        active={"left": left_active, "right": right_active},
        ready={"left": True, "right": True},
        metadata={"returned_age_frames": 0},
    )


class _FakeExpert:
    def __init__(self, *samples: IsaacTeleopSample):
        self.samples = deque(samples)
        self.reset_count = 0
        self.closed = False

    def get_action(self) -> IsaacTeleopSample:
        return self.samples.popleft()

    def reset(self) -> None:
        self.reset_count += 1

    def close(self) -> None:
        self.closed = True


class _SingleArmEnv(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        self.config = SimpleNamespace(is_dummy=False)
        self.last_action = None

    def get_action_scale(self):
        return np.array([0.02, 0.1, 1.0], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        return {}, {}

    def step(self, action):
        self.last_action = np.asarray(action)
        return {}, 0.0, False, False, {}


class _DualArmEnv(gym.Env):
    PER_ARM_ACTION_DIM = 10

    def __init__(self):
        self.action_space = gym.spaces.Box(-2.0, 2.0, shape=(20,), dtype=np.float32)
        self.config = SimpleNamespace(is_dummy=False)
        self.tcp_pose = np.array(
            [
                0.5,
                -0.2,
                0.4,
                0.0,
                0.0,
                0.0,
                1.0,
                0.5,
                0.2,
                0.4,
                0.0,
                0.0,
                0.0,
                1.0,
            ],
            dtype=np.float32,
        )

    def get_tcp_pose(self):
        return self.tcp_pose.copy()

    def reset(self, *, seed=None, options=None):
        return {}, {}

    def step(self, action):
        return {}, 0.0, False, False, {}


def test_parse_result_uses_pose_validity_and_squeeze_threshold():
    class Index:
        GRIP_IS_VALID = 0
        SQUEEZE_VALUE = 1

    class Group:
        def __init__(self, values, *, is_none=False):
            self.values = values
            self.is_none = is_none

        def __getitem__(self, index):
            return self.values[index]

    result = {
        "right_controller": Group([True, 0.9]),
        "right_delta": Group([np.arange(6, dtype=np.float32)]),
        "right_gripper": Group([-1.0]),
    }
    sample = _parse_result(result, ("right",), Index, 0.85)

    assert sample.ready == {"right": True}
    assert sample.active == {"right": True}
    np.testing.assert_array_equal(sample.deltas["right"], np.arange(6))
    assert sample.grippers["right"] == -1.0


def test_reset_is_retried_until_the_current_request_is_acknowledged():
    class Index:
        GRIP_IS_VALID = 0
        SQUEEZE_VALUE = 1

    class Group:
        is_none = False

        def __init__(self, values):
            self.values = values

        def __getitem__(self, index):
            return self.values[index]

    class ExecutionEvents:
        def __init__(self, *, reset, execution_state):
            self.reset = reset
            self.execution_state = execution_state

    class Session:
        frame_count = 5

        def __init__(self):
            self.calls = []
            self.returned_frames = deque([(4, True), (5, True)])

        def step(self, **kwargs):
            self.calls.append(kwargs)
            frame_id, reset = self.returned_frames.popleft()
            self.last_context = SimpleNamespace(
                execution_events=SimpleNamespace(reset=reset)
            )
            self.last_step_info = SimpleNamespace(returned_frame_id=frame_id)
            return {
                "right_controller": Group([True, 0.9]),
                "right_delta": Group([np.zeros(6, dtype=np.float32)]),
                "right_gripper": Group([1.0]),
            }

    expert = object.__new__(IsaacTeleopExpert)
    expert.sides = ("right",)
    expert.control_threshold = 0.85
    expert._controller_input_index = Index
    expert._execution_events_cls = ExecutionEvents
    expert._execution_state_cls = SimpleNamespace(RUNNING="running")
    expert._session = Session()
    expert._reset_pending = True
    expert._reset_min_frame_id = 5

    expert.get_action()
    assert expert._reset_pending is True

    expert.get_action()
    assert expert._reset_pending is False
    assert len(expert._session.calls) == 2
    assert all(call["execution_events"].reset for call in expert._session.calls)


def test_single_arm_wrapper_normalizes_physical_delta_and_marks_intervention():
    expert = _FakeExpert(
        _sample(
            right_active=True,
            right_delta=np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.05]),
        )
    )
    env = _SingleArmEnv()
    wrapper = IsaacTeleopIntervention(
        env,
        expert=expert,
        hand="right",
        xr_to_robot_rotation=[
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
    )

    _, _, _, _, info = wrapper.step(np.zeros(7, dtype=np.float32))

    np.testing.assert_allclose(env.last_action[:3], [0.0, 0.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(env.last_action[3:6], [0.0, 0.0, 0.5], atol=1e-6)
    assert env.last_action[6] == 1.0
    np.testing.assert_array_equal(info["intervene_action"], env.last_action)
    assert info["isaac_teleop_active"] is True


def test_dual_arm_wrapper_holds_last_intervention_until_next_chunk():
    active = _sample(
        left_active=True,
        left_delta=np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]),
    )
    inactive = _sample()
    expert = _FakeExpert(active, inactive, inactive)
    wrapper = DualFrankaTcpIsaacTeleopIntervention(
        _DualArmEnv(),
        expert=expert,
        hand="dual",
        hold_current_when_inactive=False,
    )
    policy_action = np.zeros(20, dtype=np.float32)

    first, replaced, _ = wrapper.action(policy_action)
    assert replaced is True
    np.testing.assert_allclose(first[:3], [0.6, -0.2, 0.4], atol=1e-6)
    np.testing.assert_allclose(first[3:9], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    assert first[9] == -1.0

    held, replaced, _ = wrapper.action(policy_action)
    assert replaced is False
    np.testing.assert_array_equal(held[:10], first[:10])

    wrapper.on_action_chunk_begin()
    released, replaced, _ = wrapper.action(policy_action)
    assert replaced is False
    np.testing.assert_array_equal(released, policy_action)


def test_provider_config_rejects_mixed_legacy_and_new_modes():
    with pytest.raises(ValueError, match="legacy teleop flags"):
        configured_teleop_provider(
            {
                "use_pico": True,
                "teleop": {"provider": "isaac_teleop"},
            },
            legacy_modes=("use_pico",),
        )


def test_smooth_intervene_accepts_isaac_teleop_provider():
    assert supports_smooth_intervene("isaac_teleop") is True
    assert supports_smooth_intervene("isaac-teleop") is True
    assert supports_smooth_intervene("spacemouse") is False
