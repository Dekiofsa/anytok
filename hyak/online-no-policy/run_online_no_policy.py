"""Run the online tokenizer training with a policy that never learns.

The online run (Online-RL) proposes a new Unigram tokenizer every update from a small policy and then
updates that policy with the transfer gap as its reward. This wrapper runs the same launcher, from the same
Uniform step-20,000 checkpoint, with the policy's update removed. Every update still draws its settings
from the policy, so the proposals are random draws from the policy's starting distribution for the whole
run. Nothing else changes: the text draws, the generator seeds, the training step, the checks and the saves
are the launcher's own.

    python /path/to/run_online_no_policy.py --launcher CLONE/scripts/run_online_tokenizer_training.py \
        --inputs INPUT --checkpoint UNIFORM_STEP_020000 --output RUN [--stop-after N] [--resume]

CLONE is the clone the online run used. Every argument except --launcher (and --help) goes to the launcher
unchanged. None of the launcher's files is edited. Three names in the loaded launcher module are replaced
before its main() runs:

* PolicyState becomes a subclass whose observe() does nothing: no baseline, no gradient, no optimizer step.
  The subclass refuses to save or to restore a policy that is not exactly at its start.
* atomic_json and read are wrapped for run-config.json only. Before the file is written, the launcher's own
  description of the run must equal the online run's saved one (online-run-config.json next to this file),
  so the two runs share code, inputs, seeds and save schedule. It is then written with `policy` changed and
  three fields added. On --resume the stored file is turned back before the launcher compares it, so the
  launcher's own check still guards every other field.

A folder made by this wrapper therefore cannot be resumed with the plain launcher (its run-config.json
differs), and this wrapper refuses, before the launcher touches anything, to resume a folder the plain
launcher made.

Three things to know when running it:

* Never point the plain launcher, or the online run's own helper, at a no-policy folder. The launcher does
  refuse, but like every refusal inside its train() it first rewrites that folder's status.json as "failed".
* run-config.json records this file's hash, and a resume is refused when the hash has changed. Do not edit the
  copy that a running or stopped run was started with.
* The comparison with the online run's description happens inside the launcher's train(), that is, after the
  job has a GPU. If it refuses there, the output folder is left with .run.lock, status.json and events.jsonl
  and must be cleared before a fresh start. To find such a difference before a job is submitted, run

      python /path/to/run_online_no_policy.py --preflight --launcher CLONE/scripts/... [--staged PARENT]

  which compares every file hash of that description (the launcher, its six source files, the tokenizer
  generator, and the trainer's files as the launcher would stage them into PARENT) without loading the launcher.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
# The online run's own run-config.json (the completed run of 2026-11-30), byte for byte.
REFERENCE = HERE / 'online-run-config.json'
REFERENCE_SHA256 = '735c0a17321d2de9d093cfd40e5959155f3f93839611d4e80f1a0c8b6ba1e6b8'
# scripts/run_online_tokenizer_training.py as the online run used it (upstream 384350b plus the gap-reward patch).
LAUNCHER_SHA256 = 'bec4c5926daf66d8d6de297004fc375de4c927c009e7196246363bb1ddfe129e'
CONFIG_NAME = 'run-config.json'
LEARNING_POLICY = 'direct REINFORCE'
NO_POLICY = 'none: the tokenizer policy keeps its starting parameters and is never updated'
POLICY_UPDATE = ('never: PolicyState.observe is replaced by a function that does nothing '
                 '(no baseline, no gradient, no optimizer step)')
ADDED_FIELDS = ('policy_update', 'no_policy_wrapper', 'online_run_config')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_reference():
    """The online run's saved configuration, checked against its pinned hash."""
    if file_sha256(REFERENCE) != REFERENCE_SHA256:
        raise ValueError(f'{REFERENCE} is not the online run\'s run-config.json')
    reference = json.loads(REFERENCE.read_text())
    if reference.get('policy') != LEARNING_POLICY or reference.get('launcher') != LAUNCHER_SHA256:
        raise ValueError(f'{REFERENCE} does not describe the launcher this wrapper was written for')
    return reference


def to_no_policy(identity, wrapper_sha, reference):
    """The launcher's description of this run, rewritten to say that the policy never learns.

    It must first equal the online run's description in every field (`smoke` may differ), so that the only
    difference between the two runs is the policy's update.
    """
    expected = dict(reference, smoke=identity.get('smoke'))
    if identity != expected or not isinstance(identity.get('smoke'), bool):
        differing = sorted(key for key in set(identity) | set(expected)
                           if key not in identity or key not in expected or identity[key] != expected[key]
                           or (key == 'smoke' and not isinstance(identity[key], bool)))
        raise ValueError('This run would differ from the online run in more than the policy: ' + ', '.join(differing))
    return dict(identity, policy=NO_POLICY, policy_update=POLICY_UPDATE, no_policy_wrapper=wrapper_sha,
                online_run_config=REFERENCE_SHA256)


def from_no_policy(stored, wrapper_sha):
    """Turn a stored no-policy run-config.json back into what the launcher compares on --resume."""
    if not isinstance(stored, dict) or any(stored.get(key) != value for key, value in (
            ('policy', NO_POLICY), ('policy_update', POLICY_UPDATE), ('online_run_config', REFERENCE_SHA256))):
        raise ValueError('This folder was not started by the no-policy wrapper: its run-config.json does not say so')
    if stored.get('no_policy_wrapper') != wrapper_sha:
        raise ValueError('This folder was started by a different version of the no-policy wrapper')
    plain = {key: value for key, value in stored.items() if key not in ADDED_FIELDS}
    plain['policy'] = LEARNING_POLICY
    return plain


def _copy(value):
    return value.detach().clone() if hasattr(value, 'detach') else copy.deepcopy(value)


def _same(left, right):
    return bool(left.equal(right)) if hasattr(left, 'equal') else left == right


def make_no_policy_state(base):
    """A subclass of the launcher's PolicyState without the learning step."""

    class NoPolicyState(base):

        def __init__(self):
            super().__init__()
            self._start = {name: _copy(value) for name, value in self.model.state_dict().items()}

        def observe(self, log_prob, reward_bpb):
            # The launcher logs this return value as policy_advantage_bpb: null in every row.
            return None

        def require_start(self):
            current = self.model.state_dict()
            moved = sorted(name for name in set(current) | set(self._start)
                           if name not in current or name not in self._start or not _same(current[name], self._start[name]))
            if moved:
                raise ValueError('The policy is no longer at its starting parameters: ' + ', '.join(moved))
            if self.baseline is not None:
                raise ValueError('The policy has a reward baseline, so it has observed a reward')
            if self.optimizer.state_dict()['state']:
                raise ValueError('The policy\'s optimizer has taken a step')

        def weights_dict(self):
            self.require_start()
            return super().weights_dict()

        def state_dict(self):
            self.require_start()
            return super().state_dict()

        def restore(self, state):
            super().restore(state)
            self.require_start()

    return NoPolicyState


def load_launcher(path):
    """Load the launcher as a module without running its main(), with its own folder first on the path."""
    path = Path(path).resolve()
    if file_sha256(path) != LAUNCHER_SHA256:
        raise ValueError(f'{path} is not the launcher the online run used')
    # A plain launcher run has the launcher's folder first on the import path and this folder nowhere.
    sys.path[:] = [entry for entry in sys.path if Path(entry or '.').resolve() != HERE]
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('run_online_tokenizer_training', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def trainer_manifest(launcher):
    """The trainer's files as the launcher's prepare_code() would stage them: their hashes, the name of the
    staged folder, and the hash of the manifest it writes there (the `trainer` field of the run's description)."""
    spec = importlib.util.spec_from_file_location('run_raw_bpb_training_for_preflight',
                                                  launcher.with_name('run_raw_bpb_training.py'))
    staging = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(staging)
    hashes = {name: file_sha256(source) for name, source in sorted(staging.source_files().items())}
    revision = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    manifest = json.dumps(hashes, indent=2, sort_keys=True) + '\n'
    return hashes, '.raw-bpb-code-' + revision[:16], hashlib.sha256(manifest.encode()).hexdigest()


def preflight(launcher, staged_parent, reference):
    """The file hashes of the run's description that can be compared before a job exists. Returns the problems."""
    problems = []
    launcher = Path(launcher).resolve()
    if not launcher.is_file() or file_sha256(launcher) != LAUNCHER_SHA256:
        problems.append(f'{launcher} is not the launcher the online run used')
    for name, expected in sorted(reference['sources'].items()):
        source = launcher.with_name(name)
        if not source.is_file() or file_sha256(source) != expected:
            problems.append(f'{name} next to the launcher is not the file the online run used')
    try:
        import anytok_online
        generator = [file_sha256(anytok_online.__file__), file_sha256(anytok_online.anytok_online_native.__file__)]
    except Exception as exc:
        problems.append(f'the tokenizer generator cannot be read in this Python environment: {exc}')
    else:
        if generator != reference['generator']:
            problems.append('the tokenizer generator in this Python environment is not the one the online run used')
    try:
        hashes, folder, manifest = trainer_manifest(launcher)
    except Exception as exc:
        problems.append(f'the trainer\'s files cannot be read through run_raw_bpb_training.py: {exc}')
    else:
        if manifest != reference['trainer']:
            problems.append('the trainer\'s files in the clone are not the ones the online run used')
        elif staged_parent is not None:
            # prepare_code() reuses this folder and refuses to start when a file in it was modified
            staged = Path(staged_parent) / folder
            changed = sorted(name for name, expected in hashes.items()
                             if (staged / name).is_file() and file_sha256(staged / name) != expected)
            if changed:
                problems.append(f'staged trainer files in {staged} were modified: ' + ', '.join(changed[:5]))
    return problems


def patch(module, wrapper_sha, reference):
    """Replace the policy's learning step and the two run-config.json accessors in the loaded launcher."""
    for name in ('PolicyState', 'atomic_json', 'read', 'main'):
        if not hasattr(module, name):
            raise ValueError(f'The launcher has no {name}')
    write_json, read_json = module.atomic_json, module.read

    def atomic_json(path, value):
        if Path(path).name == CONFIG_NAME:
            value = to_no_policy(value, wrapper_sha, reference)
        return write_json(path, value)

    def read(path):
        value = read_json(path)
        return from_no_policy(value, wrapper_sha) if Path(path).name == CONFIG_NAME else value

    module.PolicyState = make_no_policy_state(module.PolicyState)
    module.atomic_json, module.read = atomic_json, read


def require_resumable(output, wrapper_sha):
    """Refuse a --resume of a folder this wrapper did not start, before the launcher writes anything there."""
    if output is None:
        raise ValueError('--resume needs --output')
    config = Path(output) / CONFIG_NAME
    if not config.is_file():
        raise ValueError(f'Nothing to resume: {config} does not exist')
    from_no_policy(json.loads(config.read_text()), wrapper_sha)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument('--launcher', type=Path, required=True,
                        help='scripts/run_online_tokenizer_training.py in the clone the online run used')
    parser.add_argument('--preflight', action='store_true',
                        help='compare the file hashes of the run\'s description with the online run\'s, then exit')
    parser.add_argument('--staged', type=Path, help='with --preflight: the folder that holds the staged trainer')
    own, rest = parser.parse_known_args(argv)
    if own.preflight:
        try:
            problems = preflight(own.launcher, own.staged, load_reference())
        except (ValueError, OSError) as exc:
            problems = [str(exc)]
        print(json.dumps(dict(preflight='failed' if problems else 'passed', problems=problems)))
        raise SystemExit(1 if problems else 0)
    if own.staged is not None:
        parser.error('--staged goes with --preflight')
    # Read the two launcher arguments the resume check needs, the way the launcher's own parser reads them
    # (it accepts unambiguous prefixes such as --res).
    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument('--output', type=Path)
    peek.add_argument('--resume', action='store_true')
    seen, _ = peek.parse_known_args(rest)
    wrapper_sha = file_sha256(__file__)
    try:
        reference = load_reference()
        if seen.resume:
            require_resumable(seen.output, wrapper_sha)
        module = load_launcher(own.launcher)
        patch(module, wrapper_sha, reference)
    except (ValueError, OSError) as exc:
        raise SystemExit(f'no-policy wrapper: {exc}') from exc
    print(json.dumps(dict(no_policy_wrapper=wrapper_sha, launcher=LAUNCHER_SHA256, policy=NO_POLICY)), flush=True)
    sys.argv = [str(Path(own.launcher).resolve()), *rest]
    module.main()


if __name__ == '__main__':
    main()
