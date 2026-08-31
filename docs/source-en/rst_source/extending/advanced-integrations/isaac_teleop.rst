Isaac Teleop Integration Design
===============================

Status
------

This integration makes `Isaac Teleop <https://github.com/NVIDIA/IsaacTeleop>`_
the preferred XR device and retargeting backend for RLinf real-world Franka
environments. Existing SpaceMouse, GELLO, and PICO implementations remain
available for backward compatibility while deployments migrate.

Goals
-----

* Let Isaac Teleop own OpenXR/CloudXR, device polling, plugins, synchronized
  tracker data, retargeting, and optional MCAP recording/replay.
* Preserve RLinf's Gym environment, robot safety, intervention metadata, data
  collection, Human-Gated DAgger, and RL training contracts.
* Keep the dependency optional: importing RLinf does not import or initialize
  Isaac Teleop unless the provider is selected.
* Support controller-driven single-arm Franka delta actions and dual-Franka
  TCP Rot6D actions first.

Non-goals
---------

This change does not move robot control into Isaac Teleop, replace RLinf's
trajectory format, or remove legacy teleop providers. Dexterous-hand output,
full-body control, and dual-arm joint-space control require additional action
adapters and are not enabled by this initial integration.

Architecture
------------

.. code-block:: text

   XR headset/controller
           |
           v
   Isaac Teleop CloudXR/OpenXR + DeviceIO
           |
           v
   TeleopSession + SE(3)/gripper retargeters
           |  physical delta xyz + rotvec, gripper, squeeze/validity
           v
   RLinf IsaacTeleopIntervention
           |  environment-native action + intervene_action/intervene_flag
           v
   RLinf real-world environment -> robot controller
           |
           +-> collection / DAgger / replay buffer / actor training

The integration creates one ``TeleopSession`` for each real-world environment
wrapper. It is created with the environment, stepped once for every Gym step,
reset when the environment resets, and closed before the wrapped environment
is released. A session is never created per action or in an actor/rollout
worker.

Component ownership
~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Component
     - Responsibility
   * - Isaac Teleop
     - Runtime launch/attach, OpenXR session, controller tracking, synchronized
       DeviceIO samples, retargeting graph, plugins, MCAP I/O.
   * - ``IsaacTeleopExpert``
     - Build and own the Isaac Teleop session, apply squeeze/pose-validity gating, and
       return synchronized NumPy deltas and gripper values.
   * - RLinf intervention wrappers
     - Convert physical Isaac Teleop outputs into the selected RLinf action space and
       publish intervention state through Gym ``info``.
   * - RLinf environment
     - Enforce action bounds and workspace safety, execute robot commands,
       acquire observations, and calculate reward/termination.

Action contracts
----------------

Single-arm Franka
~~~~~~~~~~~~~~~~~

Isaac Teleop's relative SE(3) retargeter produces physical
``[dx, dy, dz, rx, ry, rz]``
where rotation is a rotation vector. ``IsaacTeleopIntervention`` divides
translation by RLinf's position scale, converts the rotation vector to XYZ
Euler delta, divides by the orientation scale, appends the gripper command,
and clips the result to the Gym action space. The final layout remains RLinf's
``[normalized xyz delta, normalized Euler delta, gripper]``.

Both wrappers apply ``xr_to_robot_rotation`` to translation and rotation-vector
deltas before constructing an RLinf action. It must be a proper 3x3 rotation.
Identity is the conservative default; the examples include the usual OpenXR
(X right, Y up, -Z forward) to Franka-base (X forward, Y left, Z up) mapping.
Verify the mapping at low gain because the physical robot mounting and the XR
reference space can differ.

Dual-arm Franka
~~~~~~~~~~~~~~~

``DualFrankaTcpIsaacTeleopIntervention`` composes each active controller delta
with the measured TCP pose, converts the resulting quaternion to Rot6D, and
writes only that arm's slice:

``[L_xyz, L_rot6d, L_grip, R_xyz, R_rot6d, R_grip]``.

With ``hold_current_when_inactive: False``, inactive arms retain the policy
action. A controller released in the middle of an action chunk holds its last
absolute command until ``on_action_chunk_begin`` so it cannot snap back to a
stale policy waypoint. With the option set to ``True``, measured TCP poses are
used as hold commands; this is the collection-oriented default.

Intervention contract
~~~~~~~~~~~~~~~~~~~~~

Controller grip/squeeze is the human-control clutch. A side is active only
when its controller pose is valid and squeeze meets ``control_threshold``.
Active actions are written to ``info["intervene_action"]``. RLinf's existing
real-world vector environment derives ``intervene_flag`` and forwards both to
collectors and DAgger workers. Diagnostic fields use the
``isaac_teleop_*`` prefix and include readiness, per-side activity, squeeze,
and pipelined-execution age/timing when available.

Configuration
-------------

The provider-style configuration is mutually exclusive with legacy
``use_spacemouse``, ``use_gello``, ``use_gello_joint``, and ``use_pico`` flags.
Set inherited legacy flags to ``False`` before selecting the provider:

.. code-block:: yaml

   env:
     train:
       use_spacemouse: False
       use_gello: False
       use_pico: False
       teleop:
         provider: isaac_teleop
         isaac_teleop:
           hand: right            # left, right, or dual where supported
           control_threshold: 0.85
           gripper_close_threshold: 0.5
           position_scale: 1.0
           rotation_scale: 1.0
           xr_to_robot_rotation:
             - [0.0, 0.0, -1.0]
             - [-1.0, 0.0, 0.0]
             - [0.0, 1.0, 0.0]
           execution_mode: sync   # sync or pipelined
           cloudxr:
             device_profile: Quest3
             accept_eula: False

``sync`` is the default because live robot control benefits from exact
sample/compute/return behavior. ``pipelined`` may reduce blocking at the cost
of returning an older completed frame; monitor the exported age and deadline
metrics before enabling it on hardware.

Installation
------------

Use Python 3.11 or newer and add the optional backend to the environment that
owns the real-world env worker:

.. code-block:: bash

   bash requirements/install.sh embodied --env franka \
       --with-isaac-teleop

The installer obtains ``isaacteleop[cloudxr,retargeters-lite]`` from NVIDIA's
Python package index. CloudXR license acceptance remains explicit. Do not set
``cloudxr.accept_eula: True`` until the operator has reviewed and accepted the
NVIDIA CloudXR EULA.

Recording and deterministic replay
----------------------------------

Set ``mcap_record_path`` in ``teleop.isaac_teleop`` to record live DeviceIO
input. Set ``mcap_replay_path`` instead to run the same retargeting/action
adapter from a recording without OpenXR or CloudXR. The settings are mutually
exclusive. Replay is the preferred hardware-independent integration-test path
because it exercises the real Isaac Teleop graph with deterministic tracker input.

Failure and safety behavior
---------------------------

* Missing or invalid controller poses disable intervention for that side.
* A missing optional dependency raises an installation-focused error only when
  the provider is constructed.
* Provider and legacy selector conflicts fail during environment construction.
* Every generated action is clipped to the wrapped environment's action space;
  RLinf's robot environment remains responsible for Cartesian safety boxes.
* ``close()`` tears down the Isaac Teleop session before releasing its launcher context.
  A detached CloudXR service may intentionally outlive the RLinf process, as
  defined by Isaac Teleop's launcher behavior.

Migration
---------

Start with the supplied
``realworld_collect_data_isaac_teleop`` or
``realworld_dual_franka_collect_data_isaac_teleop`` config and validate:

#. Controller validity and squeeze activation without a robot command.
#. Coordinate direction and rotation convention at low motion gain.
#. Gripper polarity.
#. Workspace clipping and release behavior.
#. MCAP replay equivalence.
#. Collection and DAgger ``intervene_flag`` behavior.

After hardware parity is established, deployments can retire their external
PICO/ZeroMQ publisher and ``PicoExpert`` configuration. Legacy providers stay
independent so SpaceMouse, GELLO, and unsupported action layouts continue to
work during migration.
