# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2021 ETH Zurich, Nikita Rudin
# SPDX-FileCopyrightText: Copyright (c) 2024 Beijing RobotEra TECHNOLOGY CO.,LTD. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# Copyright (c) 2024, AgiBot Inc. All rights reserved.

import math
import numpy as np
import mujoco, mujoco_viewer
from collections import deque
from scipy.spatial.transform import Rotation as R
from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.envs import *
from humanoid.utils import  Logger
import torch
import pygame
from threading import Thread
from humanoid.utils.helpers import get_load_path
import os
import time

x_vel_cmd, y_vel_cmd, yaw_vel_cmd = 0.0, 0.0, 0.0
joystick_opened = False
exit_flag = False
joystick = None
joystick_thread = None

def start_joystick_listener(joystick_use):
    global joystick_opened, joystick, joystick_thread, exit_flag

    if not joystick_use:
        return

    pygame.init()
    try:
        # get joystick
        joystick = pygame.joystick.Joystick(0)
        joystick.init()
        joystick_opened = True
    except Exception as e:
        print(f"无法打开手柄：{e}")
    # joystick thread exit flag
    exit_flag = False

    def handle_joystick_input():
        global exit_flag, x_vel_cmd, y_vel_cmd, yaw_vel_cmd, head_vel_cmd

        while not exit_flag:
            # get joystick input
            pygame.event.get()
            # update robot command
            x_vel_cmd = -joystick.get_axis(1) * 1
            y_vel_cmd = -joystick.get_axis(0) * 1
            yaw_vel_cmd = -joystick.get_axis(3) * 1
            pygame.time.delay(100)

    if joystick_opened:
        joystick_thread = Thread(target=handle_joystick_input)
        joystick_thread.daemon = True
        joystick_thread.start()

class cmd:
    vx = 0.0
    vy = 0.0
    dyaw = 0.0

def quaternion_to_euler_array(quat):
    # Ensure quaternion is in the correct format [x, y, z, w]
    x, y, z, w = quat
    
    # Roll (x-axis rotation)
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = np.arctan2(t0, t1)
    
    # Pitch (y-axis rotation)
    t2 = +2.0 * (w * y - z * x)
    t2 = np.clip(t2, -1.0, 1.0)
    pitch_y = np.arcsin(t2)
    
    # Yaw (z-axis rotation)
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = np.arctan2(t3, t4)
    
    # Returns roll, pitch, yaw in a NumPy array in radians
    return np.array([roll_x, pitch_y, yaw_z])

def _sensor_data(data, names):
    for name in names:
        try:
            return data.sensor(name).data
        except KeyError:
            continue
    raise KeyError(f"None of the expected sensors were found: {names}")

def _find_joint_id(model, joint_name):
    candidates = [joint_name]
    if joint_name.endswith('_joint'):
        candidates.append(joint_name[:-len('_joint')])

    for candidate in candidates:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, candidate)
        if joint_id != -1:
            return joint_id
    raise KeyError(f"Joint '{joint_name}' was not found in the Mujoco model")

def _find_actuator_id(model, joint_id, joint_name):
    actuator_ids = np.where(model.actuator_trnid[:, 0] == joint_id)[0]
    if len(actuator_ids) > 0:
        return int(actuator_ids[0])

    actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint_name)
    if actuator_id != -1:
        return actuator_id
    raise KeyError(f"No actuator was found for joint '{joint_name}'")

def _get_joint_state_indices(model, joint_names):
    qpos_indices = []
    qvel_indices = []
    for joint_name in joint_names:
        joint_id = _find_joint_id(model, joint_name)
        joint_type = model.jnt_type[joint_id]
        if joint_type not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            raise ValueError(f"Joint '{joint_name}' is not a single-DOF hinge/slide joint")
        qpos_indices.append(model.jnt_qposadr[joint_id])
        qvel_indices.append(model.jnt_dofadr[joint_id])
    return np.array(qpos_indices, dtype=np.int32), np.array(qvel_indices, dtype=np.int32)

def _get_control_indices(model, joint_names):
    joint_ids = [_find_joint_id(model, name) for name in joint_names]
    qpos_indices, qvel_indices = _get_joint_state_indices(model, joint_names)
    actuator_indices = np.array([
        _find_actuator_id(model, joint_id, joint_name)
        for joint_id, joint_name in zip(joint_ids, joint_names)
    ], dtype=np.int32)
    return qpos_indices, qvel_indices, actuator_indices

def get_obs(data,model):
    '''Extracts an observation from the mujoco data structure
    '''
    q = data.qpos.astype(np.double)
    dq = data.qvel.astype(np.double)
    quat = _sensor_data(data, ('body-orientation', 'Body_Quat', 'torso_quat'))[[1, 2, 3, 0]].astype(np.double)
    r = R.from_quat(quat)
    v = r.apply(data.qvel[:3], inverse=True).astype(np.double)  # In the base frame
    omega = _sensor_data(data, ('body-angular-velocity', 'Body_Gyro', 'torso_ang_vel')).astype(np.double)
    gvec = r.apply(np.array([0., 0., -1.]), inverse=True).astype(np.double)
    foot_positions = []
    foot_forces = []
    base_pos = data.qpos[:3].copy().astype(np.double)
    for i in range(model.nbody):
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        if body_name and any(name in body_name for name in ('5_link', 'ankle_roll', 'ankle_x')):
            foot_positions.append(data.xpos[i][2].copy().astype(np.double))
            foot_forces.append(data.cfrc_ext[i][2].copy().astype(np.double)) 
    return (q, dq, quat, v, omega, gvec, base_pos, foot_positions, foot_forces)

def pd_control(target_q, q, kp, target_dq, dq, kd, cfg):
    '''Calculates torques from position commands
    '''
    torque_out = (target_q + cfg.robot_config.default_dof_pos - q ) * kp - dq * kd
    return torque_out

def _gain_array(gains, joint_names, num_actions):
    if len(gains) == num_actions:
        if all(name in gains for name in joint_names):
            return np.array([gains[name] for name in joint_names], dtype=np.double)
        return np.array(list(gains.values()), dtype=np.double)

    if len(gains) * 2 == num_actions:
        return np.array(list(gains.values()) * 2, dtype=np.double)

    values = []
    for joint_name in joint_names:
        for gain_name, gain_value in gains.items():
            if gain_name in joint_name:
                values.append(gain_value)
                break
        else:
            raise KeyError(f"No gain was found for joint '{joint_name}'")
    return np.array(values, dtype=np.double)

def _sim2sim_list(env_cfg, name, fallback):
    sim2sim_cfg = getattr(env_cfg, "sim2sim", None)
    values = getattr(sim2sim_cfg, name, None) if sim2sim_cfg is not None else None
    if values is None:
        return list(fallback)
    return list(values)

def _sim2sim_tau_limits(env_cfg, joint_names):
    sim2sim_cfg = getattr(env_cfg, "sim2sim", None)
    torque_limits = getattr(sim2sim_cfg, "torque_limits", None) if sim2sim_cfg is not None else None
    if torque_limits is None:
        return 500. * np.ones(len(joint_names), dtype=np.double)
    return _gain_array(torque_limits, joint_names, len(joint_names)) * env_cfg.safety.torque_limit


def _sim2sim_joint_angles(env_cfg, joint_names):
    sim2sim_cfg = getattr(env_cfg, "sim2sim", None)
    joint_angles = getattr(sim2sim_cfg, "locked_joint_angles", None) if sim2sim_cfg is not None else None
    if joint_angles is None:
        return None
    return np.array([joint_angles.get(joint_name, 0.0) for joint_name in joint_names], dtype=np.double)

def _actuator_ctrl_limits(model, actuator_indices, fallback):
    limits = fallback.copy()
    ctrl_limited = model.actuator_ctrllimited[actuator_indices].astype(bool)
    if np.any(ctrl_limited):
        ctrl_ranges = np.abs(model.actuator_ctrlrange[actuator_indices[ctrl_limited]])
        limits[ctrl_limited] = np.minimum(limits[ctrl_limited], np.min(ctrl_ranges, axis=1))
    return limits


def _joint_position_limits(model, qpos_indices, margin):
    limited = model.jnt_limited.astype(bool)
    lower = np.full(len(qpos_indices), -np.inf, dtype=np.double)
    upper = np.full(len(qpos_indices), np.inf, dtype=np.double)

    for i, qpos_index in enumerate(qpos_indices):
        joint_ids = np.where(model.jnt_qposadr == qpos_index)[0]
        if len(joint_ids) == 0:
            continue
        joint_id = int(joint_ids[0])
        if not limited[joint_id]:
            continue
        lower[i], upper[i] = model.jnt_range[joint_id]

    finite = np.isfinite(lower) & np.isfinite(upper)
    lower[finite] += margin
    upper[finite] -= margin
    return lower, upper


def run_mujoco(policy, cfg, env_cfg):
    """
    Run the Mujoco simulation using the provided policy and configuration.

    Args:
        policy: The policy used for controlling the simulation.
        cfg: The configuration object containing simulation settings.

    Returns:
        None
    """
    print("Load mujoco xml from:", cfg.sim_config.mujoco_model_path)
    # load model xml
    model = mujoco.MjModel.from_xml_path(cfg.sim_config.mujoco_model_path)
    # simulation timestep
    model.opt.timestep = cfg.sim_config.dt
    # model data
    data = mujoco.MjData(model)
    if cfg.sim_config.init_base_z is not None:
        data.qpos[2] = cfg.sim_config.init_base_z
    controlled_joint_names = cfg.robot_config.joint_names
    qpos_indices, qvel_indices, actuator_indices = _get_control_indices(model, controlled_joint_names)
    tau_limit = _actuator_ctrl_limits(model, actuator_indices, cfg.robot_config.tau_limit)
    joint_lower, joint_upper = _joint_position_limits(model, qpos_indices, cfg.sim_config.joint_limit_margin)
    data.qpos[qpos_indices] = cfg.robot_config.default_dof_pos

    hard_locked_joint_names = cfg.robot_config.hard_locked_joint_names
    if hard_locked_joint_names:
        hard_locked_qpos_indices, hard_locked_qvel_indices = _get_joint_state_indices(model, hard_locked_joint_names)
        hard_locked_qpos = cfg.robot_config.hard_locked_dof_pos
        if hard_locked_qpos is None:
            hard_locked_qpos = data.qpos[hard_locked_qpos_indices].copy()
        data.qpos[hard_locked_qpos_indices] = hard_locked_qpos
        data.qvel[hard_locked_qvel_indices] = 0.
        print("Hard lock joints:", hard_locked_joint_names)
        print("Hard lock positions:", hard_locked_qpos)
    else:
        hard_locked_qpos_indices = np.array([], dtype=np.int32)
        hard_locked_qvel_indices = np.array([], dtype=np.int32)
        hard_locked_qpos = np.array([], dtype=np.double)

    hard_locked_joint_set = set(hard_locked_joint_names)
    locked_joint_names = [
        joint_name
        for joint_name in cfg.robot_config.locked_joint_names
        if joint_name not in hard_locked_joint_set
    ]
    if cfg.sim_config.passive_lock_mode == "none":
        locked_joint_names = []
    if locked_joint_names:
        locked_qpos_indices, locked_qvel_indices = _get_joint_state_indices(model, locked_joint_names)
        locked_qpos = cfg.robot_config.locked_dof_pos
        if locked_qpos is None:
            locked_qpos = data.qpos[locked_qpos_indices].copy()
        data.qpos[locked_qpos_indices] = locked_qpos
        print("Lock passive joints:", locked_joint_names)
        print("Passive joint positions:", locked_qpos)
        if cfg.sim_config.passive_lock_mode == "pd":
            _, _, locked_actuator_indices = _get_control_indices(model, locked_joint_names)
            locked_tau_limit = _actuator_ctrl_limits(
                model,
                locked_actuator_indices,
                cfg.robot_config.locked_tau_limit,
            )
        else:
            locked_actuator_indices = np.array([], dtype=np.int32)
            locked_tau_limit = np.array([], dtype=np.double)
    else:
        locked_qpos_indices = np.array([], dtype=np.int32)
        locked_qvel_indices = np.array([], dtype=np.int32)
        locked_qpos = np.array([], dtype=np.double)
        locked_actuator_indices = np.array([], dtype=np.int32)
        locked_tau_limit = np.array([], dtype=np.double)

    print("Control joints:", controlled_joint_names)


    mujoco.mj_forward(model, data)
    viewer = mujoco_viewer.MujocoViewer(model, data)
    target_q = np.zeros((env_cfg.env.num_actions), dtype=np.double)
    action = np.zeros((env_cfg.env.num_actions), dtype=np.double)

    hist_obs = deque()
    for _ in range(env_cfg.env.frame_stack):
        hist_obs.append(np.zeros([1, env_cfg.env.num_single_obs], dtype=np.double))

    count_lowlevel = 1
    count_policy = 0
    logger = Logger(cfg.sim_config.dt)
    
    stop_state_log = 40000

    np.set_printoptions(formatter={'float': '{:0.4f}'.format})

    for _ in range(int(cfg.sim_config.sim_duration / cfg.sim_config.dt)):
        sim_time = _ * cfg.sim_config.dt
        if cfg.sim_config.command_ramp_time > 0.:
            command_ramp_scale = min(1.0, sim_time / cfg.sim_config.command_ramp_time)
        else:
            command_ramp_scale = 1.0
        command_x = x_vel_cmd * command_ramp_scale
        command_y = y_vel_cmd * command_ramp_scale
        command_yaw = yaw_vel_cmd * command_ramp_scale

        if hard_locked_joint_names:
            data.qpos[hard_locked_qpos_indices] = hard_locked_qpos
            data.qvel[hard_locked_qvel_indices] = 0.

        if locked_joint_names and cfg.sim_config.passive_lock_mode == "reset":
            data.qpos[locked_qpos_indices] = locked_qpos
            data.qvel[locked_qvel_indices] = 0.

        # Obtain an observation
        q, dq, quat, v, omega, gvec, base_pos, foot_positions, foot_forces = get_obs(data,model)
        q = q[qpos_indices]
        dq = dq[qvel_indices]
        
        base_z = base_pos[2]
        foot_z = foot_positions
        foot_force_z = foot_forces
        # 1000hz -> 100hz
        if count_lowlevel % cfg.sim_config.decimation == 0:
            ####### for stand only #######
            if hasattr(env_cfg.commands,"sw_switch"):
                vel_norm = np.sqrt(command_x**2 + command_y**2 + command_yaw**2)
                if env_cfg.commands.sw_switch and vel_norm <= env_cfg.commands.stand_com_threshold:
                    count_lowlevel = 0
                    
            obs = np.zeros([1, env_cfg.env.num_single_obs], dtype=np.float32)
            eu_ang = quaternion_to_euler_array(quat)
            eu_ang[eu_ang > math.pi] -= 2 * math.pi

            if env_cfg.env.num_commands == 5:
                obs[0, 0] = math.sin(2 * math.pi * count_lowlevel * cfg.sim_config.dt  / env_cfg.rewards.cycle_time)
                obs[0, 1] = math.cos(2 * math.pi * count_lowlevel * cfg.sim_config.dt  / env_cfg.rewards.cycle_time)
                obs[0, 2] = command_x * env_cfg.normalization.obs_scales.lin_vel
                obs[0, 3] = command_y * env_cfg.normalization.obs_scales.lin_vel
                obs[0, 4] = command_yaw * env_cfg.normalization.obs_scales.ang_vel
            if env_cfg.env.num_commands == 3:
                obs[0, 0] = command_x * env_cfg.normalization.obs_scales.lin_vel
                obs[0, 1] = command_y * env_cfg.normalization.obs_scales.lin_vel
                obs[0, 2] = command_yaw * env_cfg.normalization.obs_scales.ang_vel
            obs[0, env_cfg.env.num_commands:env_cfg.env.num_commands+env_cfg.env.num_actions] = (q - cfg.robot_config.default_dof_pos) * env_cfg.normalization.obs_scales.dof_pos
            obs[0, env_cfg.env.num_commands+env_cfg.env.num_actions:env_cfg.env.num_commands+2*env_cfg.env.num_actions] = dq * env_cfg.normalization.obs_scales.dof_vel
            obs[0, env_cfg.env.num_commands+2*env_cfg.env.num_actions:env_cfg.env.num_commands+3*env_cfg.env.num_actions] = action
            obs[0, env_cfg.env.num_commands+3*env_cfg.env.num_actions:env_cfg.env.num_commands+3*env_cfg.env.num_actions+3] = omega
            obs[0, env_cfg.env.num_commands+3*env_cfg.env.num_actions+3:env_cfg.env.num_commands+3*env_cfg.env.num_actions+6] = eu_ang
            
            ####### for stand only #######
            if env_cfg.env.add_stand_bool:
                vel_norm = np.sqrt(command_x**2 + command_y**2 + command_yaw**2)
                stand_command = (vel_norm <= env_cfg.commands.stand_com_threshold)
                obs[0, -1] = stand_command
            
            obs = np.clip(obs, -env_cfg.normalization.clip_observations, env_cfg.normalization.clip_observations)

            if count_policy == 0 and cfg.sim_config.warm_start_history:
                hist_obs.clear()
                for _ in range(env_cfg.env.frame_stack):
                    hist_obs.append(obs.copy())
            else:
                hist_obs.append(obs)
                hist_obs.popleft()

            policy_input = np.zeros([1, env_cfg.env.num_observations], dtype=np.float32)
            for i in range(env_cfg.env.frame_stack):
                policy_input[0, i * env_cfg.env.num_single_obs : (i + 1) * env_cfg.env.num_single_obs] = hist_obs[i][0, :]
            
            command_norm = np.sqrt(command_x**2 + command_y**2 + command_yaw**2)
            stand_hold = (
                cfg.sim_config.hold_stand_command
                and command_norm <= cfg.sim_config.stand_hold_threshold
            )
            if cfg.sim_config.hold_default or stand_hold:
                raw_action = np.zeros((env_cfg.env.num_actions), dtype=np.float32)
            else:
                raw_action = policy(torch.tensor(policy_input))[0].detach().numpy()
            action = np.clip(raw_action, -env_cfg.normalization.clip_actions, env_cfg.normalization.clip_actions)
            if cfg.sim_config.action_clip > 0.:
                action = np.clip(action, -cfg.sim_config.action_clip, cfg.sim_config.action_clip)
            target_q = action * env_cfg.control.action_scale
            if cfg.sim_config.clip_target_to_joint_limits:
                dof_pos_target = np.clip(
                    target_q + cfg.robot_config.default_dof_pos,
                    joint_lower,
                    joint_upper,
                )
                target_q = dof_pos_target - cfg.robot_config.default_dof_pos
                action = target_q / env_cfg.control.action_scale
            count_policy += 1

            if cfg.sim_config.debug_interval > 0 and count_policy % cfg.sim_config.debug_interval == 0:
                print(
                    "cmd=",
                    np.array([command_x, command_y, command_yaw]),
                    "raw_action=",
                    raw_action,
                    "action=",
                    action,
                    "target_q=",
                    target_q,
                    "stand_hold=",
                    stand_hold,
                )

        target_dq = np.zeros((env_cfg.env.num_actions), dtype=np.double)
        # Generate PD control
        tau = pd_control(target_q, q, cfg.robot_config.kps,
                        target_dq, dq, cfg.robot_config.kds, cfg)  # Calc torques
        tau = np.clip(tau, -tau_limit, tau_limit)  # Clamp torques
        
        data.ctrl[:] = 0.
        data.ctrl[actuator_indices] = tau
        if locked_joint_names and cfg.sim_config.passive_lock_mode == "pd":
            locked_tau = (
                (locked_qpos - data.qpos[locked_qpos_indices]) * cfg.robot_config.locked_kps
                - data.qvel[locked_qvel_indices] * cfg.robot_config.locked_kds
            )
            data.ctrl[locked_actuator_indices] = np.clip(
                locked_tau,
                -locked_tau_limit,
                locked_tau_limit,
            )
        applied_tau = data.actuator_force[actuator_indices]

        mujoco.mj_step(model, data)
        if hard_locked_joint_names:
            data.qpos[hard_locked_qpos_indices] = hard_locked_qpos
            data.qvel[hard_locked_qvel_indices] = 0.
            mujoco.mj_forward(model, data)
        viewer.render()

        count_lowlevel += 1
        idx = 5
        dof_pos_target = target_q + cfg.robot_config.default_dof_pos
        if _ < stop_state_log:
            dict = {
                    'base_height': base_z,
                    'foot_z_l': foot_z[0],
                    'foot_z_r': foot_z[1],
                    'foot_forcez_l': foot_force_z[0],
                    'foot_forcez_r': foot_force_z[1],
                    'base_vel_x': v[0],
                    'command_x': command_x,
                    'base_vel_y': v[1],
                    'command_y': command_y,
                    'base_vel_z': v[2],
                    'base_vel_yaw': omega[2],
                    'command_yaw': command_yaw,
                    'dof_pos_target': dof_pos_target[idx],
                    'dof_pos': q[idx],
                    'dof_vel': dq[idx],
                    'dof_torque': applied_tau[idx],
                    'cmd_dof_torque': tau[idx],
                }

            # add dof_pos_target
            for i in range(env_cfg.env.num_actions):
                dict[f'dof_pos_target[{i}]'] = dof_pos_target[i].item()

            # add dof_pos
            for i in range(env_cfg.env.num_actions):
                dict[f'dof_pos[{i}]'] = q[i].item()

            # add dof_torque
            for i in range(env_cfg.env.num_actions):
                dict[f'dof_torque[{i}]'] = applied_tau[i].item()

            # add dof_vel
            for i in range(env_cfg.env.num_actions):
                dict[f'dof_vel[{i}]'] = dq[i].item()
            logger.log_states(dict=dict)
        
        elif _== stop_state_log:
            logger.plot_states()

    viewer.close()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Deployment script.')
    parser.add_argument('--load_model', type=str,
                        help='Name of the run to load when resume=True. If -1: will load the last run. Overrides config file if provided.')
    parser.add_argument('--task', type=str, required=True,
                        help='task name.')
    parser.add_argument('--cmd-vx', type=float, default=0.0,
                        help='Fixed forward velocity command. A non-zero fixed command disables joystick input.')
    parser.add_argument('--cmd-vy', type=float, default=0.0,
                        help='Fixed lateral velocity command. A non-zero fixed command disables joystick input.')
    parser.add_argument('--cmd-yaw', type=float, default=0.0,
                        help='Fixed yaw velocity command. A non-zero fixed command disables joystick input.')
    parser.add_argument('--cmd-ramp-time', type=float, default=0.0,
                        help='Ramp fixed velocity commands from zero to the requested value over this many seconds.')
    parser.add_argument('--no-joystick', action='store_true',
                        help='Disable joystick input and use the fixed command arguments.')
    parser.add_argument('--debug-interval', type=int, default=50,
                        help='Print cmd/action/target_q every N policy steps. Set 0 to disable.')
    parser.add_argument('--action-clip', type=float, default=3.0,
                        help='Deployment-only action clamp before converting to target joint positions. Set 0 to disable.')
    parser.add_argument('--no-joint-limit-clip', action='store_true',
                        help='Disable target joint-position clipping against MuJoCo joint limits.')
    parser.add_argument('--joint-limit-margin', type=float, default=0.02,
                        help='Safety margin in radians used when clipping target joint positions to MuJoCo joint limits.')
    parser.add_argument('--sim-duration', type=float, default=100.0,
                        help='Simulation duration in seconds.')
    parser.add_argument('--zero-history', action='store_true',
                        help='Keep the original zero-filled observation history at startup.')
    parser.add_argument('--init-base-z', type=float,
                        help='Override the initial floating-base z position in MuJoCo.')
    parser.add_argument('--hold-default', action='store_true',
                        help='Bypass the policy and send zero actions to hold the default joint pose.')
    parser.add_argument('--hold-stand-command', action='store_true',
                        help='Bypass the policy and send zero actions while the velocity command is within the stand threshold.')
    parser.add_argument('--stand-hold-threshold', type=float,
                        help='Command norm threshold for --hold-stand-command. Defaults to env_cfg.commands.stand_com_threshold.')
    parser.add_argument('--passive-lock-mode', choices=('pd', 'reset', 'init', 'none'), default='pd',
                        help='How to handle passive full-body joints: PD-servo them, reset every step, set only at init, or leave free.')
    parser.add_argument('--pd-kp-scale', type=float, default=1.0,
                        help='Deployment-only scale applied to controlled-joint position gains.')
    parser.add_argument('--pd-kd-scale', type=float, default=1.0,
                        help='Deployment-only scale applied to controlled-joint damping gains.')
    parser.add_argument('--passive-pd-kp-scale', type=float, default=1.0,
                        help='Deployment-only scale applied to passive lock position gains.')
    parser.add_argument('--passive-pd-kd-scale', type=float, default=1.0,
                        help='Deployment-only scale applied to passive lock damping gains.')
    args = parser.parse_args()

    x_vel_cmd = args.cmd_vx
    y_vel_cmd = args.cmd_vy
    yaw_vel_cmd = args.cmd_yaw
    fixed_command = any(abs(command) > 1e-9 for command in (x_vel_cmd, y_vel_cmd, yaw_vel_cmd))
    start_joystick_listener((not args.no_joystick) and (not fixed_command))

    env_cfg, _ = task_registry.get_cfgs(name=args.task)

    class Sim2simCfg():

        class sim_config:
            mujoco_model_path = env_cfg.asset.xml_file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
            sim_duration = args.sim_duration
            dt = env_cfg.sim.dt
            decimation = env_cfg.control.decimation
            command_ramp_time = args.cmd_ramp_time
            debug_interval = args.debug_interval
            action_clip = args.action_clip
            clip_target_to_joint_limits = not args.no_joint_limit_clip
            joint_limit_margin = args.joint_limit_margin
            warm_start_history = not args.zero_history
            init_base_z = args.init_base_z
            hold_default = args.hold_default
            hold_stand_command = args.hold_stand_command
            stand_hold_threshold = (
                args.stand_hold_threshold
                if args.stand_hold_threshold is not None
                else getattr(env_cfg.commands, "stand_com_threshold", 0.05)
            )
            passive_lock_mode = args.passive_lock_mode

        class robot_config:
            joint_names = _sim2sim_list(env_cfg, "joint_names", env_cfg.init_state.default_joint_angles.keys())
            hard_locked_joint_names = _sim2sim_list(env_cfg, "hard_locked_joint_names", [])
            locked_joint_names = _sim2sim_list(env_cfg, "locked_joint_names", [])
            # get PD gain
            kps = _gain_array(env_cfg.control.stiffness, joint_names, env_cfg.env.num_actions) * args.pd_kp_scale
            kds = _gain_array(env_cfg.control.damping, joint_names, env_cfg.env.num_actions) * args.pd_kd_scale

            tau_limit = _sim2sim_tau_limits(env_cfg, joint_names)  # 定义关节力矩的限制

            default_dof_pos = np.array(
                [env_cfg.init_state.default_joint_angles[joint_name] for joint_name in joint_names],
                dtype=np.double,
            )
            hard_locked_dof_pos = _sim2sim_joint_angles(env_cfg, hard_locked_joint_names)
            locked_dof_pos = _sim2sim_joint_angles(env_cfg, locked_joint_names)
            locked_stiffness = getattr(getattr(env_cfg, "sim2sim", None), "locked_stiffness", {})
            locked_damping = getattr(getattr(env_cfg, "sim2sim", None), "locked_damping", {})
            locked_kps = _gain_array(locked_stiffness, locked_joint_names, len(locked_joint_names)) * args.passive_pd_kp_scale
            locked_kds = _gain_array(locked_damping, locked_joint_names, len(locked_joint_names)) * args.passive_pd_kd_scale
            locked_tau_limit = 500. * np.ones(len(locked_joint_names), dtype=np.double)

    # load model
    root_path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', args.task, 'exported_policies')
    if args.load_model == None:
        jit_path = os.listdir(root_path)
        jit_path.sort()
        model_path = os.path.join(root_path, jit_path[-1])
    else:
        model_path = os.path.join(root_path, args.load_model)
    jit_name = [name for name in os.listdir(model_path) if name.endswith(".jit")]
    if not jit_name:
        raise ValueError("No .jit policy found in this directory: " + model_path)
    jit_name.sort()
    model_path = os.path.join(model_path, jit_name[-1])
    policy = torch.jit.load(model_path)
    print("Load model from:", model_path)

    try:
        run_mujoco(policy, Sim2simCfg(), env_cfg)
    finally:
        exit_flag = True
