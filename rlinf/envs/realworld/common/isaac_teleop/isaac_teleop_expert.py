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

"""Manage an Isaac Teleop session and expose device-neutral teleop samples."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_SIDES = ("left", "right")


@dataclass(frozen=True)
class IsaacTeleopSample:
    """One synchronized Isaac Teleop controller/retargeting result."""

    deltas: dict[str, np.ndarray]
    grippers: dict[str, float]
    active: dict[str, bool]
    ready: dict[str, bool]
    metadata: dict[str, Any] = field(default_factory=dict)


def _as_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    return dict(value)


def _parse_result(
    result: Mapping[str, Any],
    sides: tuple[str, ...],
    controller_input_index: Any,
    control_threshold: float,
    step_info: Any = None,
) -> IsaacTeleopSample:
    """Convert Isaac Teleop tensor groups into NumPy/scalar values."""
    deltas: dict[str, np.ndarray] = {}
    grippers: dict[str, float] = {}
    active: dict[str, bool] = {}
    ready: dict[str, bool] = {}
    metadata: dict[str, Any] = {}

    for side in sides:
        controller = result.get(f"{side}_controller")
        side_ready = controller is not None and not bool(
            getattr(controller, "is_none", False)
        )
        squeeze = 0.0
        pose_valid = False
        if side_ready:
            squeeze = float(controller[controller_input_index.SQUEEZE_VALUE])
            pose_valid = bool(controller[controller_input_index.GRIP_IS_VALID])

        delta_group = result.get(f"{side}_delta")
        if delta_group is None:
            delta = np.zeros(6, dtype=np.float32)
        else:
            delta = np.asarray(delta_group[0], dtype=np.float32).reshape(-1)
        if delta.size != 6:
            raise ValueError(
                "Isaac Teleop SE(3) retargeting must return 6 values, "
                f"got {delta.size} for {side}."
            )

        gripper_group = result.get(f"{side}_gripper")
        gripper = 1.0 if gripper_group is None else float(gripper_group[0])

        deltas[side] = delta
        grippers[side] = float(np.clip(gripper, -1.0, 1.0))
        ready[side] = bool(side_ready and pose_valid)
        active[side] = bool(ready[side] and squeeze >= control_threshold)
        metadata[f"{side}_squeeze"] = squeeze

    if step_info is not None:
        for name in (
            "returned_age_frames",
            "returned_age_s",
            "compute_duration_s",
            "dropped_submissions",
            "frame_deadline_miss",
        ):
            value = getattr(step_info, name, None)
            if value is not None:
                metadata[name] = value

    return IsaacTeleopSample(
        deltas=deltas,
        grippers=grippers,
        active=active,
        ready=ready,
        metadata=metadata,
    )


class IsaacTeleopExpert:
    """Own one Isaac Teleop session for an RLinf environment worker.

    Isaac Teleop owns OpenXR/CloudXR, device polling, and retargeting. This
    class deliberately stops at physical controller deltas and gripper values;
    the Gym wrappers convert those outputs into each RLinf action space.
    """

    def __init__(self, **config: Any) -> None:
        hand = str(config.get("hand", "right")).lower()
        if hand not in (*_SIDES, "dual"):
            raise ValueError("Isaac Teleop hand must be 'left', 'right', or 'dual'.")
        self.sides = _SIDES if hand == "dual" else (hand,)
        self.control_threshold = float(config.get("control_threshold", 0.85))
        if not 0.0 <= self.control_threshold <= 1.0:
            raise ValueError("Isaac Teleop control_threshold must be in [0, 1].")

        backend = self._load_backend()
        self._controller_input_index = backend["ControllerInputIndex"]
        self._execution_events_cls = backend["ExecutionEvents"]
        self._execution_state_cls = backend["ExecutionState"]
        pipeline = self._build_pipeline(config, backend)
        session_config = self._build_session_config(config, pipeline, backend)

        replay_path = config.get("mcap_replay_path")
        cloudxr_cfg = _as_mapping(config.get("cloudxr"))
        cloudxr_enabled = bool(cloudxr_cfg.pop("enabled", True)) and not replay_path
        if cloudxr_enabled:
            allowed = {
                "install_dir",
                "env_config",
                "device_profile",
                "accept_eula",
                "setup_oob",
                "usb_local",
                "host_client",
                "run_embedded",
            }
            unknown = set(cloudxr_cfg) - allowed
            if unknown:
                raise ValueError(
                    "Unsupported Isaac Teleop cloudxr settings: "
                    + ", ".join(sorted(unknown))
                )
            self._launcher_context = backend["CloudXRLauncher"](**cloudxr_cfg)
        else:
            self._launcher_context = nullcontext()

        self._session = backend["TeleopSession"](session_config)
        self._session_entered = False
        self._launcher_entered = False
        self._reset_pending = True
        self._reset_min_frame_id = int(getattr(self._session, "frame_count", 0))
        self._start()

    @staticmethod
    def _load_backend() -> dict[str, Any]:
        try:
            from isaacteleop.cloudxr import CloudXRLauncher
            from isaacteleop.deviceio import McapRecordingConfig, McapReplayConfig
            from isaacteleop.retargeters import (
                GripperRetargeter,
                GripperRetargeterConfig,
                Se3RelRetargeter,
                Se3RetargeterConfig,
            )
            from isaacteleop.retargeting_engine.deviceio_source_nodes import (
                ControllersSource,
            )
            from isaacteleop.retargeting_engine.interface import OutputCombiner
            from isaacteleop.retargeting_engine.interface.execution_events import (
                ExecutionEvents,
                ExecutionState,
            )
            from isaacteleop.retargeting_engine.tensor_types import ControllerInputIndex
            from isaacteleop.teleop_session_manager import (
                PluginConfig,
                RetargetingExecutionConfig,
                SessionMode,
                TeleopSession,
                TeleopSessionConfig,
            )
        except ImportError as exc:
            raise ImportError(
                "Isaac Teleop support requires Python 3.11+ and the "
                "isaacteleop package. Re-run requirements/install.sh with "
                "--with-isaac-teleop."
            ) from exc

        return {
            "CloudXRLauncher": CloudXRLauncher,
            "ControllerInputIndex": ControllerInputIndex,
            "ControllersSource": ControllersSource,
            "ExecutionEvents": ExecutionEvents,
            "ExecutionState": ExecutionState,
            "GripperRetargeter": GripperRetargeter,
            "GripperRetargeterConfig": GripperRetargeterConfig,
            "McapRecordingConfig": McapRecordingConfig,
            "McapReplayConfig": McapReplayConfig,
            "OutputCombiner": OutputCombiner,
            "PluginConfig": PluginConfig,
            "RetargetingExecutionConfig": RetargetingExecutionConfig,
            "Se3RelRetargeter": Se3RelRetargeter,
            "Se3RetargeterConfig": Se3RetargeterConfig,
            "SessionMode": SessionMode,
            "TeleopSession": TeleopSession,
            "TeleopSessionConfig": TeleopSessionConfig,
        }

    def _build_pipeline(
        self, config: Mapping[str, Any], backend: Mapping[str, Any]
    ) -> Any:
        controllers = backend["ControllersSource"](name="rlinf_controllers")
        outputs: dict[str, Any] = {}

        for side in self.sides:
            controller_key = getattr(backend["ControllersSource"], side.upper())
            se3_config = backend["Se3RetargeterConfig"](
                input_device=controller_key,
                zero_out_xy_rotation=bool(config.get("zero_out_xy_rotation", False)),
                use_wrist_rotation=True,
                use_wrist_position=True,
                delta_pos_scale_factor=float(config.get("position_scale", 1.0)),
                delta_rot_scale_factor=float(config.get("rotation_scale", 1.0)),
                alpha_pos=float(config.get("alpha_position", 0.5)),
                alpha_rot=float(config.get("alpha_rotation", 0.5)),
            )
            se3 = backend["Se3RelRetargeter"](
                se3_config, name=f"rlinf_{side}_se3"
            ).connect({controller_key: controllers.output(controller_key)})

            gripper_config = backend["GripperRetargeterConfig"](
                hand_side=side,
                controller_threshold=float(config.get("gripper_close_threshold", 0.5)),
            )
            gripper = backend["GripperRetargeter"](
                gripper_config, name=f"rlinf_{side}_gripper"
            ).connect({controller_key: controllers.output(controller_key)})

            outputs[f"{side}_delta"] = se3.output("ee_delta")
            outputs[f"{side}_gripper"] = gripper.output("gripper_command")
            outputs[f"{side}_controller"] = controllers.output(controller_key)

        return backend["OutputCombiner"](outputs)

    def _build_session_config(
        self,
        config: Mapping[str, Any],
        pipeline: Any,
        backend: Mapping[str, Any],
    ) -> Any:
        replay_path = config.get("mcap_replay_path")
        record_path = config.get("mcap_record_path")
        if replay_path and record_path:
            raise ValueError(
                "Isaac Teleop mcap_replay_path and mcap_record_path are mutually exclusive."
            )

        mode = backend["SessionMode"].LIVE
        mcap_config = None
        if replay_path:
            mode = backend["SessionMode"].REPLAY
            mcap_config = backend["McapReplayConfig"](str(replay_path))
        elif record_path:
            mcap_config = backend["McapRecordingConfig"](str(record_path))

        plugins = []
        for raw_plugin in config.get("plugins", ()):
            plugin = _as_mapping(raw_plugin)
            plugin["search_paths"] = [Path(path) for path in plugin["search_paths"]]
            plugins.append(backend["PluginConfig"](**plugin))

        execution = backend["RetargetingExecutionConfig"](
            mode=str(config.get("execution_mode", "sync"))
        )
        return backend["TeleopSessionConfig"](
            app_name=str(config.get("app_name", "RLinfIsaacTeleop")),
            pipeline=pipeline,
            trackers=[],
            plugins=plugins,
            verbose=bool(config.get("verbose", False)),
            mode=mode,
            mcap_config=mcap_config,
            retargeting_execution=execution,
        )

    def _start(self) -> None:
        try:
            self._launcher_context.__enter__()
            self._launcher_entered = True
            self._session.__enter__()
            self._session_entered = True
        except BaseException:
            if self._launcher_entered:
                self._launcher_context.__exit__(*sys.exc_info())
                self._launcher_entered = False
            raise

    def reset(self) -> None:
        """Reset relative-retargeting state on the next device frame."""
        self._reset_pending = True
        self._reset_min_frame_id = int(getattr(self._session, "frame_count", 0))

    def get_action(self) -> IsaacTeleopSample:
        """Poll devices once and return synchronized retargeted values."""
        step_kwargs = {}
        if self._reset_pending:
            step_kwargs["execution_events"] = self._execution_events_cls(
                reset=True,
                execution_state=self._execution_state_cls.RUNNING,
            )

        result = self._session.step(**step_kwargs)
        if self._reset_pending:
            context = getattr(self._session, "last_context", None)
            execution_events = getattr(context, "execution_events", None)
            step_info = getattr(self._session, "last_step_info", None)
            returned_frame_id = getattr(step_info, "returned_frame_id", None)
            reset_applied = bool(getattr(execution_events, "reset", False))
            current_reset_applied = returned_frame_id is None or (
                int(returned_frame_id) >= self._reset_min_frame_id
            )
            if reset_applied and current_reset_applied:
                self._reset_pending = False

        return _parse_result(
            result,
            self.sides,
            self._controller_input_index,
            self.control_threshold,
            getattr(self._session, "last_step_info", None),
        )

    def close(self) -> None:
        """Close the Isaac Teleop session, then release its launcher context."""
        exc_info = (None, None, None)
        try:
            if self._session_entered:
                self._session.__exit__(*exc_info)
                self._session_entered = False
        finally:
            if self._launcher_entered:
                self._launcher_context.__exit__(*exc_info)
                self._launcher_entered = False
