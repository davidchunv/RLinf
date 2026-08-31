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

"""RLinf action-space adapters for Isaac Teleop sessions."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation as R

from rlinf.envs.realworld.common.isaac_teleop import (
    IsaacTeleopExpert,
    IsaacTeleopSample,
)
from rlinf.utils.rot6d import matrix_to_rot6d


def _xr_to_robot_rotation(value: Any) -> np.ndarray:
    """Validate the configured proper rotation from XR space to robot base."""
    rotation = np.asarray(
        np.eye(3, dtype=np.float64) if value is None else value,
        dtype=np.float64,
    )
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("xr_to_robot_rotation must be a finite 3x3 matrix.")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-5
    ):
        raise ValueError("xr_to_robot_rotation must be a proper rotation matrix.")
    return rotation


def _transform_delta(delta: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    delta = np.asarray(delta, dtype=np.float64).reshape(-1)
    if delta.size != 6:
        raise ValueError(f"Isaac Teleop delta must have 6 values, got {delta.size}.")
    return np.concatenate([rotation @ delta[:3], rotation @ delta[3:6]])


def _sample_info(sample: IsaacTeleopSample) -> dict[str, Any]:
    info: dict[str, Any] = {
        "isaac_teleop_active": any(sample.active.values()),
        "isaac_teleop_ready": any(sample.ready.values()),
    }
    for side in sample.active:
        info[f"{side}_isaac_teleop_active"] = sample.active[side]
        info[f"{side}_isaac_teleop_ready"] = sample.ready[side]
    for name, value in sample.metadata.items():
        info[f"isaac_teleop_{name}"] = value
    return info


class IsaacTeleopIntervention(gym.ActionWrapper):
    """Override a single-arm RLinf delta action with Isaac Teleop input."""

    def __init__(
        self,
        env: gym.Env,
        gripper_enabled: bool = True,
        expert: IsaacTeleopExpert | None = None,
        **isaac_teleop_config: Any,
    ) -> None:
        super().__init__(env)
        self.gripper_enabled = bool(gripper_enabled)
        self.xr_to_robot_rotation = _xr_to_robot_rotation(
            isaac_teleop_config.pop("xr_to_robot_rotation", None)
        )
        hand = str(isaac_teleop_config.get("hand", "right")).lower()
        if hand not in ("left", "right"):
            raise ValueError(
                "Single-arm IsaacTeleopIntervention hand must be 'left' or 'right'."
            )
        self.hand = hand
        isaac_teleop_config["hand"] = hand
        self.expert = (
            expert if expert is not None else IsaacTeleopExpert(**isaac_teleop_config)
        )
        self.left = False
        self.right = False

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.expert.reset()
        self.left = False
        self.right = False
        return obs, info

    def action(self, action: np.ndarray) -> tuple[np.ndarray, bool, IsaacTeleopSample]:
        sample = self.expert.get_action()
        active = bool(sample.active.get(self.hand, False))
        self.left = active and self.hand == "left"
        self.right = active and self.hand == "right"
        if not active:
            return action, False, sample

        delta = _transform_delta(sample.deltas[self.hand], self.xr_to_robot_rotation)
        action_scale = np.asarray(
            self.get_wrapper_attr("get_action_scale")(), dtype=np.float64
        )
        if action_scale.size < 2 or np.any(action_scale[:2] <= 0.0):
            raise ValueError(
                "IsaacTeleopIntervention requires positive position and rotation "
                "entries from get_action_scale()."
            )

        normalized_position = delta[:3] / float(action_scale[0])
        normalized_rotation = R.from_rotvec(delta[3:6]).as_euler("xyz") / float(
            action_scale[1]
        )
        expert_action = np.concatenate(
            [normalized_position, normalized_rotation]
        ).astype(np.float32)
        if self.gripper_enabled:
            expert_action = np.concatenate(
                [
                    expert_action,
                    np.array([sample.grippers[self.hand]], dtype=np.float32),
                ]
            )

        if expert_action.shape != self.env.action_space.shape:
            raise ValueError(
                "Isaac Teleop action does not match the wrapped environment: "
                f"produced {expert_action.shape}, expected {self.env.action_space.shape}."
            )
        expert_action = np.clip(
            expert_action, self.env.action_space.low, self.env.action_space.high
        )
        return expert_action, True, sample

    def step(self, action):
        new_action, replaced, sample = self.action(action)
        obs, rew, done, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = new_action
        info.update(_sample_info(sample))
        info["left"] = self.left
        info["right"] = self.right
        return obs, rew, done, truncated, info

    def close(self):
        self.expert.close()
        return super().close()


class DualFrankaTcpIsaacTeleopIntervention(gym.ActionWrapper):
    """Adapt Isaac Teleop deltas to dual-Franka absolute TCP Rot6D actions."""

    def __init__(
        self,
        env: gym.Env,
        gripper_enabled: bool = True,
        hold_current_when_inactive: bool = True,
        expert: IsaacTeleopExpert | None = None,
        **isaac_teleop_config: Any,
    ) -> None:
        super().__init__(env)
        self.gripper_enabled = bool(gripper_enabled)
        self.hold_current_when_inactive = bool(hold_current_when_inactive)
        self.xr_to_robot_rotation = _xr_to_robot_rotation(
            isaac_teleop_config.pop("xr_to_robot_rotation", None)
        )
        self.hand = str(isaac_teleop_config.get("hand", "dual")).lower()
        if self.hand not in ("left", "right", "dual"):
            raise ValueError(
                "Dual-arm Isaac Teleop hand must be 'left', 'right', or 'dual'."
            )
        isaac_teleop_config["hand"] = self.hand
        self.expert = (
            expert if expert is not None else IsaacTeleopExpert(**isaac_teleop_config)
        )
        self.sides = ("left", "right") if self.hand == "dual" else (self.hand,)
        self.left = False
        self.right = False
        self._post_intervene_hold = dict.fromkeys(self.sides, False)
        self._last_arm_action: dict[str, np.ndarray | None] = dict.fromkeys(self.sides)

    @staticmethod
    def _arm_index(side: str) -> int:
        return 0 if side == "left" else 1

    @staticmethod
    def _tcp_pose_to_action(
        tcp_pose: np.ndarray, gripper_action: float = 0.0
    ) -> np.ndarray:
        rot6d = matrix_to_rot6d(R.from_quat(tcp_pose[3:7]).as_matrix())
        return np.concatenate(
            [
                np.asarray(tcp_pose[:3], dtype=np.float32),
                rot6d,
                np.array([gripper_action], dtype=np.float32),
            ]
        )

    def _validate_and_flatten_action(self, action: np.ndarray) -> np.ndarray:
        action_flat = np.asarray(action, dtype=np.float32).reshape(-1)
        if action_flat.size != 20 or int(np.prod(self.env.action_space.shape)) != 20:
            raise ValueError(
                "DualFrankaTcpIsaacTeleopIntervention requires a 20D "
                "DualFrankaTCPEnv action space."
            )
        return action_flat

    def _current_tcp_action(
        self,
        tcp_pose: np.ndarray,
        fallback_action: np.ndarray,
        arm_idx: int,
    ) -> np.ndarray:
        tcp_slice = slice(arm_idx * 7, arm_idx * 7 + 7)
        action_slice = slice(arm_idx * 10, arm_idx * 10 + 10)
        return self._tcp_pose_to_action(
            tcp_pose[tcp_slice], float(fallback_action[action_slice][-1])
        )

    def _delta_to_tcp_action(
        self,
        delta: np.ndarray,
        tcp_pose: np.ndarray,
        gripper: float,
    ) -> np.ndarray:
        delta = _transform_delta(delta, self.xr_to_robot_rotation)
        current_position = np.asarray(tcp_pose[:3], dtype=np.float64)
        current_rotation = R.from_quat(np.asarray(tcp_pose[3:7], dtype=np.float64))
        target_position = current_position + delta[:3]
        target_rotation = R.from_rotvec(delta[3:6]) * current_rotation
        target_pose = np.concatenate([target_position, target_rotation.as_quat()])
        return self._tcp_pose_to_action(target_pose, gripper)

    def on_action_chunk_begin(self) -> None:
        """Allow policy control again after a mid-chunk teleop release."""
        self._post_intervene_hold = dict.fromkeys(self.sides, False)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.expert.reset()
        self.left = False
        self.right = False
        self.on_action_chunk_begin()
        self._last_arm_action = dict.fromkeys(self.sides)
        return obs, info

    def get_hold_action(self, fallback_action: np.ndarray | None = None) -> np.ndarray:
        target_shape = self.env.action_space.shape
        if fallback_action is None:
            fallback = np.zeros(20, dtype=np.float32)
        else:
            fallback = self._validate_and_flatten_action(fallback_action)
        tcp_pose = np.asarray(
            self.get_wrapper_attr("get_tcp_pose")(), dtype=np.float32
        ).reshape(-1)
        if tcp_pose.size != 14:
            raise ValueError(
                "Dual-arm Isaac Teleop requires 14 values from get_tcp_pose()."
            )
        hold = np.concatenate(
            [
                self._current_tcp_action(tcp_pose, fallback, 0),
                self._current_tcp_action(tcp_pose, fallback, 1),
            ]
        )
        return np.clip(
            hold,
            self.env.action_space.low.reshape(-1),
            self.env.action_space.high.reshape(-1),
        ).reshape(target_shape)

    def action(self, action: np.ndarray) -> tuple[np.ndarray, bool, IsaacTeleopSample]:
        target_shape = self.env.action_space.shape
        action_flat = self._validate_and_flatten_action(action)
        tcp_pose = np.asarray(
            self.get_wrapper_attr("get_tcp_pose")(), dtype=np.float32
        ).reshape(-1)
        if tcp_pose.size != 14:
            raise ValueError(
                "Dual-arm Isaac Teleop requires 14 values from get_tcp_pose()."
            )

        if self.hold_current_when_inactive:
            new_action = self.get_hold_action(action_flat).reshape(-1)
        else:
            new_action = action_flat.copy()

        sample = self.expert.get_action()
        replaced_any = False
        for side in self.sides:
            active = bool(sample.active.get(side, False))
            if side == "left":
                self.left = active
            else:
                self.right = active

            arm_idx = self._arm_index(side)
            tcp_slice = slice(arm_idx * 7, arm_idx * 7 + 7)
            action_slice = slice(arm_idx * 10, arm_idx * 10 + 10)
            if active:
                gripper = (
                    sample.grippers[side]
                    if self.gripper_enabled
                    else float(action_flat[action_slice][-1])
                )
                arm_action = self._delta_to_tcp_action(
                    sample.deltas[side],
                    tcp_pose[tcp_slice],
                    gripper,
                )
                new_action[action_slice] = arm_action
                self._last_arm_action[side] = arm_action.copy()
                self._post_intervene_hold[side] = True
                replaced_any = True
            elif (
                self._post_intervene_hold[side]
                and not self.hold_current_when_inactive
                and self._last_arm_action[side] is not None
            ):
                new_action[action_slice] = self._last_arm_action[side]

        new_action = np.clip(
            new_action,
            self.env.action_space.low.reshape(-1),
            self.env.action_space.high.reshape(-1),
        )
        return new_action.reshape(target_shape), replaced_any, sample

    def step(self, action):
        new_action, replaced, sample = self.action(action)
        obs, rew, done, truncated, info = self.env.step(new_action)
        if replaced or self.hold_current_when_inactive:
            info["intervene_action"] = new_action
            info["intervene_flag"] = np.ones(1)
        info.update(_sample_info(sample))
        info["left"] = self.left
        info["right"] = self.right
        return obs, rew, done, truncated, info

    def close(self):
        self.expert.close()
        return super().close()
