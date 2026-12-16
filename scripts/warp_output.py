"""Output handling shared by the ONNX conversion scripts."""
import json


def check_outputs(output, policy_out, sidecar=None):
    if output.suffix != '.onnx':
        raise ValueError('--output must be an ONNX file')
    if policy_out is not None and policy_out.suffix != '.yaml':
        raise ValueError('--policy-out must be a YAML file')
    for path in (output, policy_out, sidecar):
        if path is not None and path.exists():
            raise ValueError(f'Output already exists: {path}')


def write_outputs(output, payload, policy_out, policy, contract=None):
    files = [(output, payload)]
    if contract is not None:
        data = json.dumps(contract, indent=2, ensure_ascii=False) + '\n'
        files.append((output.with_suffix('.contract.json'), data.encode()))
    if policy_out is not None:
        import yaml
        model = output.resolve()
        model_path = model.name if model.parent == policy_out.resolve().parent.parent / 'models' else str(model)
        policy = {'model': model_path, **{k: v for k, v in policy.items() if k != 'model'}}
        data = yaml.safe_dump(policy, sort_keys=False, default_flow_style=None, width=110)
        files.append((policy_out, data.encode()))

    # Register each file only after exclusive creation so rollback preserves existing outputs.
    created = []
    try:
        for path, data in files:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                created.append(path)
                stream.write(data)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    if policy_out is not None:
        print(f'RP1 policy saved to {policy_out}')
