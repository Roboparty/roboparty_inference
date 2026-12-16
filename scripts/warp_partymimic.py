#!/usr/bin/env python3
"""Pack a PartyMimic deploy ONNX into one flat input and one joint-action output.

The graph keeps the official observation/goal calculations. For the RP1 24/28-DoF joint
interface, --policy-out also writes an inference_node single-policy YAML.
Requires numpy, onnx, onnxruntime and, with --config, PyYAML.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, compose, helper, numpy_helper
import onnxruntime as ort

if __package__:
    from .warp_output import check_outputs, write_outputs
else:
    from warp_output import check_outputs, write_outputs


GROUP_INFO = {
    'proprio': 'Oldest-first frames of [joint_pos-default, joint_vel, body_ang_vel, projected_gravity, previous_action], in policy joint order.',
    'root_quat_hist': 'Oldest-first frames of [robot_root_quat, reference_root_quat], wxyz. Robot and reference use the same motion coordinate frame.',
    'ref_joint_pos': 'Frame-major joint angles in policy order, reference frames f through f+K+1, clamped at clip boundaries.',
    'ref_root': 'Frame-major [root_xyz, root_quat_wxyz], reference frames f through f+K+1 in the motion world frame.',
    'ref_kp': 'Frame-major [xyz, quat_wxyz] of pelvis, head/torso, left wrist, right wrist, left ankle, right ankle, frames f through f+W in the motion world frame.',
    'hold': 'Oldest-first binary hold flags, one per history step. The body policy does not control finger motors.',
}
TARGETS = {
    'proprio': 'supermimic.proprio_history',
    'root_quat_hist': 'supermimic.root_quat_history',
    'ref_joint_pos': 'supermimic.ref_joint_pos',
    'ref_root': 'supermimic.ref_anchor',
    'ref_kp': 'supermimic.ref_bodies',
    'hold': 'supermimic.hold_history',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vector_size(value):
    tensor = value.type.tensor_type
    dims = tensor.shape.dim
    require(tensor.elem_type == TensorProto.FLOAT, f'{value.name} must be float32')
    require(len(dims) == 1 and dims[0].dim_value > 0,
            f'{value.name} must be a static, positive rank-one vector')
    return dims[0].dim_value


def inspect_model(model):
    require(not model.training_info, 'Training graphs are not supported')
    inputs = {x.name: vector_size(x) for x in model.graph.input}
    outputs = {x.name: vector_size(x) for x in model.graph.output}
    require(not any(x.name in inputs for x in model.graph.initializer),
            'Overridable initializer inputs are not supported')
    is_joint = 'ref_joint_pos' in inputs
    order = ['proprio', 'root_quat_hist']
    order += ['ref_joint_pos', 'ref_root'] if is_joint else ['ref_kp']
    if not is_joint and 'hold' in inputs:
        order.append('hold')
    require(inputs.keys() == set(order),
            'Expected joint inputs or sparse5 inputs, optionally with hold')
    require(outputs.keys() in ({'action'}, {'action', 'load_est'}), 'Expected action and optional load_est outputs')
    require('load_est' not in outputs or ('hold' in inputs and outputs['load_est'] == 3),
            'load_est must have three values and accompany a hold input')
    J = outputs['action']
    require(inputs['root_quat_hist'] % 8 == 0, 'root_quat_hist must contain quaternion pairs')
    H = inputs['root_quat_hist'] // 8
    require(inputs['proprio'] == H * (3 * J + 6), 'proprio size does not match J and H')
    if 'hold' in inputs:
        require(inputs['hold'] == H, 'hold history length does not match H')
    contract = {'interface': 'joint' if is_joint else 'sparse5', 'joint_num': J,
                'history_steps': H, 'policy_dt': 0.02, 'history_order': 'oldest_first'}
    if is_joint:
        require(inputs['ref_joint_pos'] % J == 0, 'ref_joint_pos has incomplete frames')
        frames = inputs['ref_joint_pos'] // J
        require(frames >= 3 and inputs['ref_root'] == frames * 7, 'Reference frame counts do not match')
        contract['goal_frames'] = frames - 2
    else:
        require(inputs['ref_kp'] % 42 == 0 and inputs['ref_kp'] >= 84,
                'ref_kp must contain at least two frames of six xyz+wxyz poses')
        frames = inputs['ref_kp'] // 42
        contract['reference_window_steps'] = frames - 1
    contract['reference_frames'] = frames
    contract['groups'] = []
    start = 0
    for name in order:
        stop = start + inputs[name]
        contract['groups'].append({'name': name, 'start': start, 'stop': stop,
                                   'shape': [inputs[name]], 'semantics': GROUP_INFO[name]})
        start = stop
    contract.update(input_name='obs', input_shape=[1, start], output_name='action', output_shape=[1, J],
                    discarded_outputs=[name for name in outputs if name != 'action'],
                    action_semantics='joint_target = default_joint_pos + action_scale * action')
    return contract


def check_config(path, contract):
    import yaml
    data = path.read_bytes()
    config = yaml.safe_load(data)
    require(isinstance(config, dict), 'Deploy config must be a map')
    names = config.get('policy_joint_names')
    require(isinstance(names, list) and len(names) == contract['joint_num'] and
            all(isinstance(x, str) and x for x in names) and len(set(names)) == len(names),
            'policy_joint_names must match the model joint count')
    groups = {g['name'] for g in contract['groups']}
    observations = config.get('observation')
    require(isinstance(observations, dict) and set(observations) == groups,
            'YAML observation groups must match the ONNX input groups')
    steps = list(range(-1, contract['reference_frames'] - 1))
    for name in groups:
        group = observations[name]
        term = group.get(name) if isinstance(group, dict) and set(group) == {name} else None
        require(isinstance(term, dict) and term.get('_target_') == TARGETS[name],
                f'Unexpected observation term for {name}')
        if name in ('proprio', 'root_quat_hist', 'hold'):
            require(term.get('history_steps') == contract['history_steps'], f'History mismatch for {name}')
        else:
            require(term.get('future_steps') == steps, f'Reference steps mismatch for {name}')
    motion = config.get('motion')
    require(isinstance(motion, dict) and motion.get('future_steps') == steps, 'Motion reference steps mismatch')
    require(motion.get('joint_names') == names, 'Motion joint order must match policy_joint_names')
    if contract['interface'] == 'sparse5':
        bodies = observations['ref_kp']['ref_kp'].get('body_names')
        require(isinstance(bodies, list) and len(bodies) == 6 and len(set(bodies)) == 6,
                'sparse5 requires six distinct keypoint bodies in policy order')
        contract['keypoint_bodies'] = bodies
    contract['policy_joint_names'] = names
    contract['config'] = str(path)
    contract['config_sha256'] = hashlib.sha256(data).hexdigest()
    return config


def rp1_policy(config, contract, motions):
    import yaml
    require(contract['interface'] == 'joint', '--policy-out supports the RP1 joint interface only')

    # Motion columns and action indices use the same RP1 joint order.
    def limbs(parts):
        return [f'{side}_{part}_joint' for side in ('left', 'right') for part in parts.split()]

    J = contract['joint_num']
    require(J in (24, 28), 'Expected a 24- or 28-DoF RP1 joint model')
    wrist = 'wrist' if J == 24 else 'wrist_roll wrist_yaw wrist_pitch'
    names = (limbs('hip_pitch hip_roll hip_yaw knee ankle_pitch ankle_roll') +
             ['waist_roll_joint', 'waist_yaw_joint'] +
             limbs(f'shoulder_pitch shoulder_roll shoulder_yaw elbow {wrist}'))
    require(config['policy_joint_names'] == names, f'Expected the RP1 {J}-DoF logical joint order')
    motion = config['motion']
    require(motion.get('root_body_name') == motion.get('anchor_body_name') == 'base_link',
            'RP1 joint references must use base_link as the root and anchor')
    robot = 'rp1_24dof' if J == 24 else 'rp1'
    rp1 = Path(__file__).resolve().parents[1] / 'robots' / robot
    for file in motions:
        path = rp1 / 'motions' / file
        require(path.suffix == '.npz', 'Expected NPZ motion filenames')
        if path.is_file():
            with np.load(path, allow_pickle=False) as clip:
                if 'joint_names' in clip.files:
                    require(clip['joint_names'].astype(str).tolist() == names, f'Wrong RP1 joint order in {file}')
    base = yaml.safe_load((rp1 / 'configs/default.yaml').read_text())
    require(base['joint_num'] == J and abs(base['dt'] * base['decimation'] - contract['policy_dt']) < 1e-8,
            'RP1 base policy must match the joint count and run at 50 Hz')
    window = contract['reference_frames'] * (J + 7)
    policy = dict(motions=motions,
                  obs_layout=f'partymimic_proprio:{3 * J + 6}, partymimic_quat:8, motion_partymimic:{window}@0',
                  frame_stack=contract['history_steps'], obs_stack_order='obs_major',
                  act_alpha=1.0, action_rescale=1.0, usd2urdf=list(range(J)))
    for key in ('joint_num', 'dt', 'decimation', 'intra_threads', 'joint_limits', 'gravity_z_upper'):
        policy[key] = base[key]
    for src, dst in [('default_joint_pos', 'joint_default_angle'), ('action_scale', 'action_scale'),
                     ('joint_kp', 'kp'), ('joint_kd', 'kd')]:
        values = config.get(src)
        require(isinstance(values, dict) and set(values) == set(names), f'Expected one {src} value per RP1 joint')
        ordered = [values[n] for n in names]
        require(all(type(v) in (int, float) and np.isfinite(v) for v in ordered), f'Invalid {src} values')
        policy[dst] = ordered
    require(min(policy['kp']) > 0 and min(policy['kd']) >= 0, 'Expected positive kp and non-negative kd')
    return policy


def pack_graph(model, contract):
    versions = [x.version for x in model.opset_import if x.domain in ('', 'ai.onnx')]
    require(len(versions) == 1 and versions[0] >= 13, 'An ONNX default opset of at least 13 is required')
    # Prefix the complete source graph so its tensor names cannot collide with the adapter.
    packed = compose.add_prefix(model, 'policy/')
    groups = contract['groups']
    constants = {
        'flat_shape': [contract['input_shape'][1]],
        'input_sizes': [group['shape'][0] for group in groups],
        'action_shape': contract['output_shape'],
    }
    for name, values in constants.items():
        packed.graph.initializer.append(numpy_helper.from_array(np.asarray(values, np.int64), 'adapter/' + name))
    nodes = [
        helper.make_node('Reshape', ['obs', 'adapter/flat_shape'], ['adapter/flat_obs']),
        helper.make_node('Split', ['adapter/flat_obs', 'adapter/input_sizes'],
                         ['policy/' + group['name'] for group in groups], axis=0),
    ]
    existing = list(packed.graph.node)
    del packed.graph.node[:]
    packed.graph.node.extend(nodes + existing)
    packed.graph.node.append(helper.make_node('Reshape', ['policy/action', 'adapter/action_shape'],
                                               ['action'], name='adapter/action'))
    del packed.graph.input[:]
    packed.graph.input.append(helper.make_tensor_value_info('obs', TensorProto.FLOAT, contract['input_shape']))
    del packed.graph.output[:]
    packed.graph.output.append(helper.make_tensor_value_info('action', TensorProto.FLOAT, contract['output_shape']))
    onnx.checker.check_model(packed)
    return packed


def sample_inputs(contract, rng):
    data = {g['name']: rng.normal(0, .2, g['shape']).astype(np.float32) for g in contract['groups']}
    J = contract['joint_num']
    prop = data['proprio'].reshape(-1, 3 * J + 6)

    def unit_vectors(view):
        view[:] = rng.normal(size=view.shape)
        view[:] /= np.linalg.norm(view, axis=-1, keepdims=True)

    unit_vectors(prop[:, 2 * J + 3:2 * J + 6])
    unit_vectors(data['root_quat_hist'].reshape(-1, 4))
    poses = data['ref_root' if 'ref_root' in data else 'ref_kp'].reshape(-1, 7)
    unit_vectors(poses[:, 3:])
    poses[:, 2] += .8
    if 'hold' in data:
        data['hold'][:] = rng.integers(0, 2, size=data['hold'].shape)
    return data


def check_parity(source, payload, contract):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    original = ort.InferenceSession(str(source), sess_options=options, providers=['CPUExecutionProvider'])
    wrapped = ort.InferenceSession(payload, sess_options=options, providers=['CPUExecutionProvider'])
    rng = np.random.default_rng(42)
    maximum = 0.0
    for _ in range(20):
        data = sample_inputs(contract, rng)
        flat = np.concatenate([data[g['name']] for g in contract['groups']]).reshape(1, -1)
        expected = original.run(['action'], data)[0].reshape(1, -1)
        actual = wrapped.run(['action'], {'obs': flat})[0]
        require(np.isfinite(expected).all() and np.isfinite(actual).all(), 'Non-finite action during parity check')
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-4)
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
    return {'samples': 20, 'atol': 2e-5, 'rtol': 1e-4, 'max_abs_error': maximum,
            'scope': 'Original versus packed ONNX action output on synthetic raw inputs. Does not test runtime observation generation or robot behavior.'}


def wrap(source, output, config=None, *, policy_out=None, motions=None):
    source = source.expanduser().resolve(strict=True)
    output = output.expanduser().absolute()
    if policy_out is not None:
        policy_out = policy_out.expanduser().absolute()
    sidecar = output.with_suffix('.contract.json')
    check_outputs(output, policy_out, sidecar)
    model = onnx.load(source)
    onnx.checker.check_model(model)
    contract = inspect_model(model)
    deploy = check_config(config.expanduser().resolve(strict=True), contract) if config is not None else None
    if policy_out is not None:
        require(deploy is not None and motions, '--policy-out requires --config and --motions')
        policy = rp1_policy(deploy, contract, motions)
    else:
        require(not motions, '--motions requires --policy-out')
        policy = None
    payload = pack_graph(model, contract).SerializeToString()
    contract['parity'] = check_parity(source, payload, contract)
    contract['source'] = str(source)
    contract['source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    contract['source_loaded_sha256'] = hashlib.sha256(model.SerializeToString()).hexdigest()
    contract['source_hash_scope'] = 'source_sha256 covers the ONNX container. source_loaded_sha256 covers the loaded graph with external tensor data embedded.'
    contract['note'] = 'Parity checks cover model I/O packing. Validate tracking with the intended robot and motion files.'
    contract['output_sha256'] = hashlib.sha256(payload).hexdigest()
    write_outputs(output, payload, policy_out, policy, contract)
    print(f'{output}: {contract["interface"]}, {contract["input_shape"]} -> {contract["output_shape"]}. 20 ONNX parity checks passed')
    print(f'Input layout saved to {sidecar}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx', type=Path, required=True, help='Official export_deploy_onnx.py output')
    parser.add_argument('--output', type=Path, required=True, help='New single-input ONNX path')
    parser.add_argument('--config', type=Path, help='Optional official deploy YAML to validate joint order and windows')
    parser.add_argument('--policy-out', type=Path, help='New RP1 joint policy YAML (requires --config and --motions)')
    parser.add_argument('--motions', nargs='+', help='Motion NPZ filenames in the robot motions directory or absolute paths')
    args = parser.parse_args()
    wrap(args.onnx, args.output, args.config, policy_out=args.policy_out, motions=args.motions)


if __name__ == '__main__':
    main()
