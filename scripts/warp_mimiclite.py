#!/usr/bin/env python3
"""Adapt an RP1 24/28-DoF dual-input MimicLite student to inference_node."""
import argparse
import io
import json
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import compose, helper
import onnxruntime as ort
import torch
import yaml

if __package__:
    from .warp_output import check_outputs, write_outputs
else:
    from warp_output import check_outputs, write_outputs

REFERENCE_STEPS = [-8, -4, -2, 0, 1, 2, 3, 4]
HISTORY_STEPS = [0, 1, 2, 3, 4, 8, 16]
ACTION_STEPS = [0, 1, 2]


def obs_layout(joints):
    actions = '|'.join(map(str, ACTION_STEPS))
    taps = '|'.join(map(str, HISTORY_STEPS))
    window = len(REFERENCE_STEPS) * (12 + joints)
    return (f'motion_mimiclite:{window}@0, root_quat:4@0, '
            f'ang_vel:3@{taps}, gravity_b:3@{taps}, dof_pos:{joints}@{taps}, '
            f'dof_vel:{joints}@{taps}, prev_action:{joints}@{actions}')


class StudentAdapter(torch.nn.Module):
    def __init__(self, default):
        super().__init__()
        self.register_buffer('default', torch.tensor(default, dtype=torch.float32))
        self.register_buffer('axis_x', torch.tensor([1., 0.]))
        self.current = REFERENCE_STEPS.index(0)
        self.joints = len(default)
        j, n, h = self.joints, len(REFERENCE_STEPS), len(HISTORY_STEPS)
        self.sizes = [3*n, 9*n, n*j, 4, 6*h, j*h, j*h, len(ACTION_STEPS)*j]

    def unit_xy(self, axis):
        # ReferenceGenerator uses yaw zero for a vertical X axis. Avoid ONNX atan2(0, 0).
        norm = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
        return torch.where(norm > 0, axis / norm.clamp_min(1e-20), self.axis_x)

    def forward(self, obs):
        pos, rot, joints, quat, imu, q, dq, actions = obs.split(self.sizes, dim=1)
        pos = pos.reshape(1, -1, 3)
        rot = rot.reshape(1, -1, 3, 3)
        quat = quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True).clamp_min(1e-8)
        w, x, y, z = quat.unbind(-1)
        robot = torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                             2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                             2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), dim=-1).reshape(1, 3, 3)
        relative = robot.transpose(-1, -2).unsqueeze(1) @ rot
        q = q.reshape(1, -1, self.joints) + self.default
        current = rot[:, self.current]
        forward = current[:, :2, 0]
        ax, ay = self.unit_xy(forward).unbind(-1)
        # Rotate from reference yaw to the student's projected heading near vertical.
        fallback = torch.where(current[:, 2, 0:1] < 0, 1.0, -1.0) * current[:, :2, 2]
        heading = torch.where(torch.linalg.vector_norm(forward, dim=-1, keepdim=True) > .1,
                              forward, fallback)
        bx, by = self.unit_xy(heading).unbind(-1)
        c, s = (ax*bx + ay*by)[:, None], (ay*bx - ax*by)[:, None]
        positions = torch.stack((c*pos[:, :, 0] - s*pos[:, :, 1],
                                 s*pos[:, :, 0] + c*pos[:, :, 1], pos[:, :, 2]), dim=-1)
        command = torch.cat((positions.flatten(1), relative[:, :, :2, :].flatten(1), joints), dim=1)
        policy = torch.cat((imu, q.flatten(1), dq, actions), dim=1)
        return policy.squeeze(0), command.squeeze(0)


def load_config(config, source, generate=False):
    params = yaml.safe_load(config.read_text())
    joints = params.get('joint_num')
    if joints not in (24, 28) or len(params['joint_default_angle']) != joints:
        raise ValueError('Expected a 24- or 28-DoF RP1 configuration')
    layout = dict(reference_steps=REFERENCE_STEPS, obs_layout=obs_layout(joints),
                  obs_stack_order='obs_major', frame_stack=max(HISTORY_STEPS) + 1)
    if generate:
        robot = 'rp1_24dof' if joints == 24 else 'rp1'
        base = Path(__file__).resolve().parents[1] / 'robots' / robot / 'configs/default.yaml'
        loco = yaml.safe_load(base.read_text())
        params.update(layout, dt=loco['dt'], decimation=loco['decimation'])
        for key in ('joint_limits', 'gravity_z_upper'):
            params.setdefault(key, loco[key])
    else:
        for key, value in layout.items():
            actual = params.get(key)
            if key == 'frame_stack':
                # All fields have explicit taps, so extra history doesn't change the input.
                if not isinstance(actual, int) or not value <= actual < 2**31:
                    raise ValueError(f'Expected frame_stack to be a 32-bit integer >= {value}')
                continue
            if key == 'obs_layout' and isinstance(actual, str):
                actual = re.sub(r'\s*([,:@|])\s*', r'\1', actual.strip()).replace(',', ', ')
            if actual != value:
                raise ValueError(f'Expected {key}: {value}')
    if 'stand_height' not in params or params.get('usd2urdf') != list(range(joints)):
        raise ValueError('Expected stand_height and RP1 logical joint order')
    if abs(params['dt'] * params.get('decimation', 10) - .02) > 1e-8:
        raise ValueError('Expected 50 Hz inference')
    for name in ('ang_vel', 'dof_pos', 'dof_vel', 'gravity_b'):
        if params.get('obs_scales_' + name, 1.0) != 1.0:
            raise ValueError(f'Observation scale for {name} must be 1')
    contract_path = source.parent / 'contract.json'
    if contract_path.exists():
        contract = json.loads(contract_path.read_text())
        for key, config_key in [('default_joint_pos', 'joint_default_angle'),
                                ('kp', 'kp'), ('kd', 'kd'), ('action_scale', 'action_scale')]:
            np.testing.assert_allclose(params[config_key], contract[key], atol=1e-7, rtol=0, err_msg=key)
    return params


def wrap(source, output, config, policy_out=None):
    check_outputs(output, policy_out)
    session = ort.InferenceSession(str(source), providers=['CPUExecutionProvider'])
    inputs = {i.name: i.shape for i in session.get_inputs()}
    params = load_config(config, source, generate=policy_out is not None)
    joints = params['joint_num']
    adapter = StudentAdapter(params['joint_default_angle']).eval()
    sample = torch.zeros(1, sum(adapter.sizes))
    names = ['policy', 'command']
    shapes = {name: list(t.shape) for name, t in zip(names, adapter(sample))}
    if inputs != shapes or {o.name: o.shape for o in session.get_outputs()}.get('action') != [joints]:
        raise ValueError(f'Expected {shapes} -> action[{joints}]')
    original = onnx.load(source)
    buffer = io.BytesIO()
    opset = next(o.version for o in original.opset_import if o.domain == '')
    torch.onnx.export(adapter, sample, buffer, input_names=['obs'], output_names=names,
                      opset_version=opset, dynamo=False)
    pre = onnx.load_model_from_string(buffer.getvalue())
    pre.ir_version = original.ir_version = max(pre.ir_version, original.ir_version)
    result = compose.merge_models(pre, original, io_map=[(k, k) for k in names],
                                  prefix1='adapter/', prefix2='student/')
    result.graph.initializer.append(onnx.numpy_helper.from_array(np.array([1, joints], dtype=np.int64), 'action_shape'))
    result.graph.node.append(helper.make_node('Reshape', ['student/action', 'action_shape'], ['action']))
    del result.graph.output[:]
    result.graph.output.append(helper.make_tensor_value_info('action', onnx.TensorProto.FLOAT, [1, joints]))
    onnx.checker.check_model(result)
    payload = result.SerializeToString()
    wrapped = ort.InferenceSession(payload, providers=['CPUExecutionProvider'])
    rng = np.random.default_rng(42)
    for i in range(21):
        obs = sample.numpy() if i == 0 else rng.normal(0, .2, sample.shape).astype(np.float32)
        feed = {name: t.numpy() for name, t in zip(names, adapter(torch.from_numpy(obs)))}
        expected = session.run(['action'], feed)[0]
        actual = wrapped.run(None, {'adapter/obs': obs})[0]
        if not np.isfinite(actual).all():
            raise ValueError('Non-finite action during ONNX parity check')
        np.testing.assert_allclose(actual, expected.reshape(1, joints), atol=2e-5, rtol=1e-4)
    write_outputs(output, payload, policy_out, params)
    print(f'{output}: {sample.numel()} -> {shapes} -> {joints}; ONNX parity passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--policy-out', type=Path, help='Generate a new policy YAML from RP1 parameters')
    args = parser.parse_args()
    wrap(args.onnx, args.output, args.config, args.policy_out)
