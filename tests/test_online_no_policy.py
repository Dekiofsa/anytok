"""Tests of the no-policy wrapper for the online tokenizer run (hyak/online-no-policy/).

They need no GPU and no torch. Three kinds:
* the real launcher's source (read from git, commit d60ee75, the code the online run used) is checked for the
  exact places the wrapper replaces, and for its hash;
* a stand-in launcher with the same control flow, whose policy really learns, is run through a copy of the
  wrapper and on its own, to show what the wrapper changes and what it refuses;
* the submit helper is run against stand-in sbatch, squeue and sha256sum commands.
"""

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import textwrap

import pytest


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'hyak' / 'online-no-policy'
WRAPPER = FOLDER / 'run_online_no_policy.py'
ONLINE_COMMIT = 'd60ee75'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wrapper = load(WRAPPER, 'no_policy_wrapper_under_test')
REFERENCE = json.loads((FOLDER / 'online-run-config.json').read_text())


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else Path(data).read_bytes()).hexdigest()


def online_source(name):
    """A file of the online run's code, from git; the test is skipped where that commit is not available."""
    done = subprocess.run(['git', '-C', str(ROOT), 'show', f'{ONLINE_COMMIT}:scripts/{name}'], capture_output=True)
    if done.returncode == 0:
        return done.stdout
    copy = ROOT / 'modal_results' / 'worktrees' / 'online-regret' / 'scripts' / name
    if copy.is_file():
        return copy.read_bytes()
    pytest.skip(f'the online run\'s code (commit {ONLINE_COMMIT}) is not available here')


# ---------------------------------------------------------------------------------------------------------
# The real launcher


def test_pins_are_the_code_and_the_config_of_the_online_run():
    assert sha256(online_source('run_online_tokenizer_training.py')) == wrapper.LAUNCHER_SHA256
    assert sha256(FOLDER / 'online-run-config.json') == wrapper.REFERENCE_SHA256
    assert REFERENCE['launcher'] == wrapper.LAUNCHER_SHA256
    assert REFERENCE['policy'] == wrapper.LEARNING_POLICY == 'direct REINFORCE'
    assert REFERENCE['smoke'] is False and REFERENCE['entropy'] == 0
    assert REFERENCE['sources']['direct_tokenizer_policy.py'] == sha256(online_source('direct_tokenizer_policy.py'))
    assert wrapper.load_reference() == REFERENCE


def test_a_changed_reference_file_is_refused(tmp_path, monkeypatch):
    changed = tmp_path / 'online-run-config.json'
    changed.write_text(json.dumps(dict(REFERENCE, seed=7), indent=2, sort_keys=True) + '\n')
    monkeypatch.setattr(wrapper, 'REFERENCE', changed)
    with pytest.raises(ValueError, match='is not the online run'):
        wrapper.load_reference()
    # a file with the right hash that describes another launcher or a policy that is not the online run's
    monkeypatch.setattr(wrapper, 'REFERENCE_SHA256', sha256(changed))
    assert wrapper.load_reference()['seed'] == 7
    for change in (dict(launcher='0' * 64), dict(policy='none')):
        changed.write_text(json.dumps(dict(REFERENCE, **change)))
        monkeypatch.setattr(wrapper, 'REFERENCE_SHA256', sha256(changed))
        with pytest.raises(ValueError, match='does not describe the launcher'):
            wrapper.load_reference()


def calls(tree, name):
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == name]


def test_the_real_launcher_has_the_places_the_wrapper_replaces():
    tree = ast.parse(online_source('run_online_tokenizer_training.py'))
    top = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    assert {'read', 'PolicyState', 'train', 'main'} <= set(top)
    imported = {alias.name for node in tree.body if isinstance(node, ast.ImportFrom) for alias in node.names}
    assert 'atomic_json' in imported
    # main() runs only when the file is the program, so loading it as a module starts nothing
    guard = tree.body[-1]
    assert isinstance(guard, ast.If) and ast.unparse(guard.test) == "__name__ == '__main__'"
    assert ast.unparse(guard.body[0]) == 'main()'

    policy = top['PolicyState']
    methods = {node.name: node for node in policy.body if isinstance(node, ast.FunctionDef)}
    assert {'__init__', 'observe', 'weights_dict', 'state_dict', 'restore'} == set(methods)
    assert [argument.arg for argument in methods['__init__'].args.args] == ['self']
    assert [argument.arg for argument in methods['observe'].args.args] == ['self', 'log_prob', 'reward_bpb']
    assigned = {target.attr for node in ast.walk(methods['__init__']) if isinstance(node, ast.Assign)
                for target in node.targets if isinstance(target, ast.Attribute)}
    assert assigned == {'model', 'optimizer', 'baseline', 'seed_rng'}
    # the only things observe() changes are the ones the wrapper's guard looks at
    changed = {target.attr for node in ast.walk(methods['observe']) if isinstance(node, ast.Assign)
               for target in node.targets if isinstance(target, ast.Attribute)}
    assert changed == {'baseline'}
    assert 'self.optimizer.step()' in ast.unparse(methods['observe'])

    train = top['train']
    # the policy object is made by the module-level name, once, and is the only thing that learns
    made = calls(train, 'PolicyState')
    assert len(made) == 1 and not made[0].args and not made[0].keywords
    assert len(calls(tree, 'PolicyState')) == 1
    observed = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'observe']
    assert len(observed) == 1 and ast.unparse(observed[0]) == 'policy.observe(log_prob, gap_bpb)'
    steps = [node for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr == 'step'
             and 'optimizer' in ast.unparse(node.value)]
    assert [ast.unparse(node) for node in steps] == ['self.optimizer.step']
    source = ast.unparse(train)
    assert "config = output / 'run-config.json'" in source
    assert 'read(config) != identity' in source
    assert 'atomic_json(config, identity)' in source
    assert source.count('atomic_json(config') == 1 and source.count('read(config)') == 1
    assert "advantage = None if args.smoke else policy.observe(log_prob, gap_bpb)" in source
    assert 'bandit=policy' in source and 'policy.restore(state[' in source

    identity = next(node.value for node in ast.walk(train) if isinstance(node, ast.Assign)
                    and ast.unparse(node.targets[0]) == 'identity')
    keywords = {keyword.arg: keyword.value for keyword in identity.keywords}
    assert set(keywords) == set(REFERENCE)
    assert ast.literal_eval(keywords['policy']) == 'direct REINFORCE'
    assert ast.literal_eval(keywords['entropy']) == 0


# ---------------------------------------------------------------------------------------------------------
# The run's description


def test_the_description_is_rewritten_and_turned_back():
    written = wrapper.to_no_policy(dict(REFERENCE), 'w' * 64, REFERENCE)
    assert written['policy'] == wrapper.NO_POLICY and 'never' in written['policy_update']
    assert written['no_policy_wrapper'] == 'w' * 64
    assert written['online_run_config'] == wrapper.REFERENCE_SHA256
    assert {key: value for key, value in written.items() if key not in wrapper.ADDED_FIELDS and key != 'policy'} \
        == {key: value for key, value in REFERENCE.items() if key != 'policy'}
    assert wrapper.from_no_policy(written, 'w' * 64) == REFERENCE
    # a smoke test differs from the online run in `smoke` only
    smoke = wrapper.to_no_policy(dict(REFERENCE, smoke=True), 'w' * 64, REFERENCE)
    assert wrapper.from_no_policy(smoke, 'w' * 64) == dict(REFERENCE, smoke=True)


@pytest.mark.parametrize('change', [dict(seed=7), dict(launcher='0' * 64), dict(weights_every=250),
                                    dict(sources={}), dict(extra=1), dict(policy='something else')])
def test_a_run_that_differs_from_the_online_run_is_refused(change):
    with pytest.raises(ValueError, match='differ from the online run') as caught:
        wrapper.to_no_policy(dict(REFERENCE, **change), 'w' * 64, REFERENCE)
    assert next(iter(change)) in str(caught.value)


def test_a_missing_field_is_refused():
    identity = {key: value for key, value in REFERENCE.items() if key != 'generator'}
    with pytest.raises(ValueError, match='generator'):
        wrapper.to_no_policy(identity, 'w' * 64, REFERENCE)
    with pytest.raises(ValueError, match='smoke'):
        wrapper.to_no_policy({key: value for key, value in REFERENCE.items() if key != 'smoke'}, 'w' * 64, REFERENCE)


def test_only_a_folder_this_wrapper_started_is_turned_back():
    written = wrapper.to_no_policy(dict(REFERENCE), 'w' * 64, REFERENCE)
    with pytest.raises(ValueError, match='not started by the no-policy wrapper'):
        wrapper.from_no_policy(dict(REFERENCE), 'w' * 64)                      # the online run's own folder
    with pytest.raises(ValueError, match='different version'):
        wrapper.from_no_policy(written, 'v' * 64)
    for broken in (dict(written, policy_update='sometimes'), dict(written, online_run_config='0' * 64),
                   dict(written, policy=wrapper.LEARNING_POLICY), [], None):
        with pytest.raises(ValueError):
            wrapper.from_no_policy(broken, 'w' * 64)
    # any other field that was changed by hand still fails the launcher's own comparison
    assert wrapper.from_no_policy(dict(written, seed=7), 'w' * 64) != REFERENCE


# ---------------------------------------------------------------------------------------------------------
# A stand-in launcher: the real one's control flow, with a policy that learns without torch.

SIBLING = "MARK = 'the module next to the launcher'\n"
DECOY = "raise ImportError('the module next to the wrapper was imported in place of the launcher\\'s')\n"
STAND_IN = textwrap.dedent('''
    """Stand-in for scripts/run_online_tokenizer_training.py."""
    import argparse
    import json
    from pathlib import Path
    import random

    import stand_in_sibling

    try:
        import only_next_to_the_wrapper
    except ImportError:
        WRAPPER_FOLDER_ON_THE_PATH = False
    else:
        WRAPPER_FOLDER_ON_THE_PATH = True

    TOTAL_UPDATES = 20000


    def read(path):
        return json.loads(Path(path).read_text())


    def atomic_json(path, value):
        Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + '\\n')


    class Model:
        def __init__(self):
            self.values = dict(vocab_preferences=[0., 0.], split_logits=[0., 0., 0.])

        def state_dict(self):
            return {name: list(value) for name, value in self.values.items()}

        def load_state_dict(self, state):
            self.values = {name: list(value) for name, value in state.items()}


    class Optimizer:
        def __init__(self):
            self.state = {}

        def state_dict(self):
            return dict(state=dict(self.state))

        def load_state_dict(self, state):
            self.state = dict(state['state'])


    class PolicyState:
        def __init__(self):
            self.model = Model()
            self.optimizer = Optimizer()
            self.baseline = None
            self.seed_rng = random.Random(45)

        def observe(self, log_prob, reward_bpb):
            advantage = 0. if self.baseline is None else reward_bpb - self.baseline
            self.model.values['split_logits'][0] += .001 * (1 + advantage)
            self.optimizer.state['steps'] = self.optimizer.state.get('steps', 0) + 1
            self.baseline = reward_bpb if self.baseline is None else .99 * self.baseline + .01 * reward_bpb
            return advantage

        def weights_dict(self):
            return self.model.state_dict()

        def state_dict(self):
            return dict(model=self.weights_dict(), optimizer=self.optimizer.state_dict(), baseline=self.baseline,
                        seed_rng=self.seed_rng.getstate())

        def restore(self, state):
            self.model.load_state_dict(state['model'])
            self.optimizer.load_state_dict(state['optimizer'])
            self.baseline = state['baseline']
            version, internal, gauss = state['seed_rng']
            self.seed_rng.setstate((version, tuple(internal), gauss))


    def train(args):
        output = args.output
        identity = dict(read(Path(__file__).with_name('identity.json')), smoke=args.smoke)
        config = output / 'run-config.json'
        if args.resume:
            if not config.is_file() or read(config) != identity:
                raise ValueError('Run configuration differs from the original')
        else:
            atomic_json(config, identity)
        saved = output / 'state.json'
        state = read(saved) if saved.is_file() else None
        start = state['step'] if state else 0
        if start >= args.stop_after:
            raise ValueError('The requested update has already been committed')
        policy = PolicyState()
        if state:
            policy.restore(state['bandit'])
        for step in range(start + 1, args.stop_after + 1):
            seed = policy.seed_rng.getrandbits(64)
            gap = (seed % 1000) / 10000
            advantage = None if args.smoke else policy.observe(None, gap)
            row = dict(stage='train', step=step, sibling=stand_in_sibling.MARK,
                       wrapper_folder_on_the_path=WRAPPER_FOLDER_ON_THE_PATH,
                       result=dict(policy_advantage_bpb=advantage, gap_bpb=gap, settings=dict(seed=seed)))
            with (output / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\\n')
        atomic_json(output / 'policy.json', policy.weights_dict())
        atomic_json(saved, dict(step=args.stop_after, bandit=policy.state_dict()))
        atomic_json(output / 'status.json', dict(stage='complete' if args.stop_after == TOTAL_UPDATES else 'stopped',
                                                 step=args.stop_after))


    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument('--inputs', type=Path, required=True)
        parser.add_argument('--checkpoint', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
        parser.add_argument('--stop-after', type=int, default=TOTAL_UPDATES)
        parser.add_argument('--resume', action='store_true')
        parser.add_argument('--prepare-only', action='store_true')
        parser.add_argument('--smoke', action='store_true')
        args = parser.parse_args()
        if args.smoke:
            args.stop_after = 1
        if args.prepare_only:
            print(json.dumps(dict(stage='ready')))
            return
        args.output.mkdir(parents=True, exist_ok=True)
        if not args.resume and any(args.output.iterdir()):
            parser.error('Choose an empty output directory or use --resume')
        try:
            train(args)
        except Exception as exc:
            atomic_json(args.output / 'status.json', dict(stage='failed', step=0, error=str(exc)))
            raise


    if __name__ == '__main__':
        main()
''').lstrip()


STAGING = textwrap.dedent('''
    """Stand-in for scripts/run_raw_bpb_training.py: only what the preflight uses."""
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]


    def source_files():
        return {'scripts/train.py': ROOT / 'runtime' / 'train.py', 'hf_hypernet/model.py': ROOT / 'runtime' / 'model.py'}
''').lstrip()


class Bench:
    """A stand-in clone and a copy of the wrapper pinned to it, in a temporary folder."""

    def __init__(self, tmp, identity_change=None):
        self.tmp = tmp
        scripts = tmp / 'clone' / 'scripts'
        scripts.mkdir(parents=True)
        self.launcher = scripts / 'run_online_tokenizer_training.py'
        self.launcher.write_text(STAND_IN)
        (scripts / 'stand_in_sibling.py').write_text(SIBLING)
        for name in REFERENCE['sources']:
            (scripts / name).write_text(f'# stand-in for {name}\n')
        generator = tmp / 'site' / 'anytok_online'
        generator.mkdir(parents=True)
        (generator / '__init__.py').write_text('from . import anytok_online_native\n')
        (generator / 'anytok_online_native.py').write_text('NATIVE = True\n')
        # the trainer's files, the module that lists them, and the folder the launcher would stage them into
        self.runtime = tmp / 'clone' / 'runtime'
        self.runtime.mkdir()
        (self.runtime / 'train.py').write_text('# the trainer\n')
        (self.runtime / 'model.py').write_text('# the model\n')
        (scripts / 'run_raw_bpb_training.py').write_text(STAGING)
        hashes = {'hf_hypernet/model.py': sha256(self.runtime / 'model.py'), 'scripts/train.py': sha256(self.runtime / 'train.py')}
        revision = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        self.work = tmp / 'work'
        self.staged = self.work / ('.raw-bpb-code-' + revision[:16])
        for name in hashes:
            (self.staged / name).parent.mkdir(parents=True)
            shutil.copy(self.runtime / Path(name).name, self.staged / name)
        manifest = json.dumps(hashes, indent=2, sort_keys=True) + '\n'
        reference = dict(REFERENCE, launcher=sha256(self.launcher), trainer=sha256(manifest.encode()),
                         sources={name: sha256(scripts / name) for name in REFERENCE['sources']},
                         generator=[sha256(generator / '__init__.py'), sha256(generator / 'anytok_online_native.py')])
        (scripts / 'identity.json').write_text(json.dumps(dict(reference, **(identity_change or {}))))
        home = tmp / 'wrapper'
        home.mkdir()
        (home / 'stand_in_sibling.py').write_text(DECOY)
        (home / 'only_next_to_the_wrapper.py').write_text('')
        reference_text = json.dumps(reference, indent=2, sort_keys=True) + '\n'
        (home / 'online-run-config.json').write_text(reference_text)
        source = WRAPPER.read_text()
        for old, new in ((wrapper.LAUNCHER_SHA256, sha256(self.launcher)),
                         (wrapper.REFERENCE_SHA256, sha256(reference_text.encode()))):
            assert source.count(f"'{old}'") == 1
            source = source.replace(f"'{old}'", f"'{new}'")
        self.wrapper = home / 'run_online_no_policy.py'
        self.wrapper.write_text(source)
        self.reference = reference

    def arguments(self, output, *extra):
        return ['--inputs', str(self.tmp / 'input'), '--checkpoint', str(self.tmp / 'checkpoint'),
                '--output', str(output), *extra]

    def run(self, command):
        return subprocess.run([sys.executable, '-B', *map(str, command)], capture_output=True, text=True, cwd=self.tmp,
                              env=dict(os.environ, PYTHONPATH=str(self.tmp / 'site')))

    def preflight(self, *extra, launcher=None):
        return self.run([self.wrapper, '--preflight', '--launcher', launcher or self.launcher, *extra])

    def wrapped(self, output, *extra, launcher=None):
        return self.run([self.wrapper, '--launcher', launcher or self.launcher, *self.arguments(output, *extra)])

    def plain(self, output, *extra):
        return self.run([self.launcher, *self.arguments(output, *extra)])


def rows(output):
    return [json.loads(line) for line in (output / 'events.jsonl').read_text().splitlines()]


def listing(folder):
    return {str(path.relative_to(folder)): sha256(path) for path in sorted(folder.rglob('*')) if path.is_file()}


def test_the_stand_in_policy_learns_on_its_own(tmp_path):
    bench = Bench(tmp_path)
    done = bench.plain(tmp_path / 'plain', '--stop-after', '5')
    assert done.returncode == 0, done.stderr
    assert [row['result']['policy_advantage_bpb'] is not None for row in rows(tmp_path / 'plain')] == [True] * 5
    state = json.loads((tmp_path / 'plain' / 'state.json').read_text())['bandit']
    assert state['model']['split_logits'][0] != 0 and state['baseline'] is not None and state['optimizer']['state']
    assert json.loads((tmp_path / 'plain' / 'run-config.json').read_text()) == bench.reference


def test_through_the_wrapper_the_policy_never_learns(tmp_path):
    bench = Bench(tmp_path)
    output = tmp_path / 'run'
    done = bench.wrapped(output, '--stop-after', '5')
    assert done.returncode == 0, done.stderr
    first_line = json.loads(done.stdout.splitlines()[0])
    assert first_line == dict(no_policy_wrapper=sha256(bench.wrapper), launcher=sha256(bench.launcher),
                              policy=wrapper.NO_POLICY)
    logged = rows(output)
    assert [row['step'] for row in logged] == [1, 2, 3, 4, 5]
    assert [row['result']['policy_advantage_bpb'] for row in logged] == [None] * 5
    assert {row['sibling'] for row in logged} == {'the module next to the launcher'}
    assert {row['wrapper_folder_on_the_path'] for row in logged} == {False}
    assert json.loads((output / 'policy.json').read_text()) == dict(vocab_preferences=[0., 0.], split_logits=[0., 0., 0.])
    state = json.loads((output / 'state.json').read_text())['bandit']
    assert state['baseline'] is None and state['optimizer'] == dict(state={})
    config = json.loads((output / 'run-config.json').read_text())
    assert config['policy'] == wrapper.NO_POLICY and config['no_policy_wrapper'] == sha256(bench.wrapper)
    assert {key: config[key] for key in bench.reference if key != 'policy'} \
        == {key: value for key, value in bench.reference.items() if key != 'policy'}
    # the same generator seeds as the run that learns, update for update
    plain = bench.plain(tmp_path / 'plain', '--stop-after', '5')
    assert plain.returncode == 0, plain.stderr
    seeds = [row['result']['settings']['seed'] for row in logged]
    assert seeds == [row['result']['settings']['seed'] for row in rows(tmp_path / 'plain')]
    generator = random.Random(45)
    assert seeds == [generator.getrandbits(64) for _ in range(5)]


def test_a_resume_through_the_wrapper_carries_on(tmp_path):
    bench = Bench(tmp_path)
    assert bench.wrapped(tmp_path / 'two', '--stop-after', '5').returncode == 0
    done = bench.wrapped(tmp_path / 'two', '--resume', '--stop-after', '10')
    assert done.returncode == 0, done.stderr
    assert bench.wrapped(tmp_path / 'one', '--stop-after', '10').returncode == 0
    two, one = rows(tmp_path / 'two'), rows(tmp_path / 'one')
    assert [row['step'] for row in two] == list(range(1, 11))
    assert [row['result'] for row in two] == [row['result'] for row in one]
    assert all(row['result']['policy_advantage_bpb'] is None for row in two)
    assert json.loads((tmp_path / 'two' / 'policy.json').read_text())['split_logits'] == [0., 0., 0.]
    # the launcher's own check still guards the other fields: a config edited by hand is refused
    config = tmp_path / 'two' / 'run-config.json'
    config.write_text(json.dumps(dict(json.loads(config.read_text()), seed=7)))
    refused = bench.wrapped(tmp_path / 'two', '--resume', '--stop-after', '12')
    assert refused.returncode != 0 and 'Run configuration differs from the original' in refused.stderr


@pytest.mark.parametrize('flag', ['--resume', '--res'])
def test_the_wrapper_will_not_resume_a_run_that_learns_and_leaves_it_untouched(tmp_path, flag):
    bench = Bench(tmp_path)
    output = tmp_path / 'learning'
    assert bench.plain(output, '--stop-after', '5').returncode == 0
    before = listing(output)
    refused = bench.wrapped(output, flag, '--stop-after', '10')
    assert refused.returncode != 0
    assert 'not started by the no-policy wrapper' in refused.stderr
    assert listing(output) == before
    assert json.loads((output / 'status.json').read_text())['stage'] == 'stopped'


def test_the_plain_launcher_will_not_resume_a_no_policy_run(tmp_path):
    bench = Bench(tmp_path)
    output = tmp_path / 'run'
    assert bench.wrapped(output, '--stop-after', '5').returncode == 0
    refused = bench.plain(output, '--resume', '--stop-after', '10')
    assert refused.returncode != 0 and 'Run configuration differs from the original' in refused.stderr
    assert len(rows(output)) == 5
    assert json.loads((output / 'policy.json').read_text())['split_logits'] == [0., 0., 0.]


def test_a_saved_policy_that_has_learned_is_refused_even_under_a_no_policy_config(tmp_path):
    bench = Bench(tmp_path)
    output = tmp_path / 'run'
    assert bench.wrapped(output, '--stop-after', '5').returncode == 0
    saved = output / 'state.json'
    for change in (dict(baseline=.05), dict(optimizer=dict(state=dict(steps=1))),
                   dict(model=dict(vocab_preferences=[0., 0.], split_logits=[.001, 0., 0.]))):
        state = json.loads(saved.read_text())
        original = json.dumps(state)
        state['bandit'].update(change)
        saved.write_text(json.dumps(state))
        refused = bench.wrapped(output, '--resume', '--stop-after', '10')
        assert refused.returncode != 0
        assert 'The policy' in refused.stderr
        assert len(rows(output)) == 5
        saved.write_text(original)
    assert bench.wrapped(output, '--resume', '--stop-after', '10').returncode == 0


def test_another_launcher_is_refused_before_anything_is_written(tmp_path):
    bench = Bench(tmp_path)
    other = bench.launcher.with_name('other_launcher.py')
    other.write_text(STAND_IN + '\n# one more line\n')
    refused = bench.wrapped(tmp_path / 'run', '--stop-after', '5', launcher=other)
    assert refused.returncode != 0 and 'is not the launcher the online run used' in refused.stderr
    assert not (tmp_path / 'run').exists()


def test_a_missing_reference_is_refused_before_anything_is_written(tmp_path):
    bench = Bench(tmp_path)
    (bench.wrapper.parent / 'online-run-config.json').write_text('{}\n')
    refused = bench.wrapped(tmp_path / 'run', '--stop-after', '5')
    assert refused.returncode != 0 and 'no-policy wrapper:' in refused.stderr
    assert not (tmp_path / 'run').exists()
    (bench.wrapper.parent / 'online-run-config.json').unlink()
    refused = bench.wrapped(tmp_path / 'run', '--stop-after', '5')
    assert refused.returncode != 0 and 'no-policy wrapper:' in refused.stderr
    assert not (tmp_path / 'run').exists()


def test_a_run_that_differs_from_the_online_run_writes_no_config(tmp_path):
    bench = Bench(tmp_path, identity_change=dict(seed=7))
    refused = bench.wrapped(tmp_path / 'run', '--stop-after', '5')
    assert refused.returncode != 0
    assert 'differ from the online run in more than the policy: seed' in refused.stderr
    assert not (tmp_path / 'run' / 'run-config.json').exists()
    assert not (tmp_path / 'run' / 'events.jsonl').exists()


def test_nothing_to_resume_is_refused_before_anything_is_written(tmp_path):
    bench = Bench(tmp_path)
    refused = bench.wrapped(tmp_path / 'absent', '--resume', '--stop-after', '5')
    assert refused.returncode != 0 and 'Nothing to resume' in refused.stderr
    assert not (tmp_path / 'absent').exists()


def test_a_smoke_test_and_a_preparation_pass_through(tmp_path):
    bench = Bench(tmp_path)
    done = bench.wrapped(tmp_path / 'smoke', '--smoke')
    assert done.returncode == 0, done.stderr
    config = json.loads((tmp_path / 'smoke' / 'run-config.json').read_text())
    assert config['smoke'] is True and config['policy'] == wrapper.NO_POLICY
    ready = bench.wrapped(tmp_path / 'never', '--prepare-only')
    assert ready.returncode == 0 and json.loads(ready.stdout.splitlines()[-1]) == dict(stage='ready')
    assert not (tmp_path / 'never').exists()


# ---------------------------------------------------------------------------------------------------------
# The guard on the policy object, on its own


class Tensor:
    """Just enough of a tensor for the guard: clone, detach and equal."""

    def __init__(self, values):
        self.values = list(values)

    def detach(self):
        return self

    def clone(self):
        return Tensor(self.values)

    def equal(self, other):
        return self.values == other.values


class TensorModel:
    def __init__(self):
        self.weights = dict(first=Tensor([0., 0.]), second=Tensor([0.]))

    def state_dict(self):
        return self.weights

    def load_state_dict(self, state):
        self.weights = state


class LearningPolicy:
    def __init__(self):
        self.model = TensorModel()
        self.optimizer = type('Optimizer', (), dict(state={}, state_dict=lambda self: dict(state=self.state)))()
        self.baseline = None

    def observe(self, log_prob, reward_bpb):
        self.model.weights['first'].values[0] += 1
        self.baseline = reward_bpb
        return 1.

    def weights_dict(self):
        return self.model.state_dict()

    def state_dict(self):
        return dict(model=self.weights_dict(), baseline=self.baseline)

    def restore(self, state):
        self.model.load_state_dict(state['model'])
        self.baseline = state['baseline']


def test_the_guard_works_on_tensors_and_names_what_moved():
    policy = wrapper.make_no_policy_state(LearningPolicy)()
    assert isinstance(policy, LearningPolicy)
    assert policy.observe(object(), .05) is None
    assert policy.weights_dict()['first'].values == [0., 0.] and policy.state_dict()['baseline'] is None
    # the snapshot is a copy: changing the live tensor in place is seen
    policy.model.weights['second'].values[0] = .5
    with pytest.raises(ValueError, match='starting parameters: second'):
        policy.weights_dict()
    with pytest.raises(ValueError, match='starting parameters: second'):
        policy.state_dict()
    policy.model.weights['second'].values[0] = 0.
    policy.baseline = .05
    with pytest.raises(ValueError, match='baseline'):
        policy.state_dict()
    policy.baseline = None
    policy.optimizer.state = {0: dict(step=1)}
    with pytest.raises(ValueError, match='optimizer'):
        policy.state_dict()
    policy.optimizer.state = {}
    policy.restore(dict(model=dict(first=Tensor([0., 0.]), second=Tensor([0.])), baseline=None))
    with pytest.raises(ValueError, match='starting parameters: first'):
        policy.restore(dict(model=dict(first=Tensor([0., .1]), second=Tensor([0.])), baseline=None))
    with pytest.raises(ValueError, match='starting parameters'):
        wrapper.make_no_policy_state(LearningPolicy)().restore(dict(model=dict(first=Tensor([0., 0.])), baseline=None))


# ---------------------------------------------------------------------------------------------------------
# The comparison of file hashes before a job is submitted


def test_preflight_passes_on_the_online_runs_files_and_writes_nothing(tmp_path):
    bench = Bench(tmp_path)
    before = listing(tmp_path)
    done = bench.preflight('--staged', bench.work)
    assert done.returncode == 0, done.stdout + done.stderr
    assert json.loads(done.stdout) == dict(preflight='passed', problems=[])
    assert listing(tmp_path) == before
    # a folder with no staged trainer yet is not a problem: the first job stages it
    assert bench.preflight('--staged', tmp_path / 'empty').returncode == 0
    assert bench.preflight().returncode == 0


def test_preflight_names_each_file_that_differs(tmp_path):
    bench = Bench(tmp_path)
    scripts = bench.launcher.parent

    def problems(**options):
        done = bench.preflight('--staged', bench.work, **options)
        assert done.returncode == 1, done.stdout + done.stderr
        answer = json.loads(done.stdout)
        assert answer['preflight'] == 'failed'
        return ' | '.join(answer['problems'])

    source = scripts / 'online_reward_scoring.py'
    original = source.read_text()
    source.write_text(original + '# changed\n')
    assert 'online_reward_scoring.py next to the launcher' in problems()
    source.write_text(original)
    native = tmp_path / 'site' / 'anytok_online' / 'anytok_online_native.py'
    original = native.read_text()
    native.write_text(original + 'CHANGED = True\n')
    assert 'tokenizer generator in this Python environment is not' in problems()
    native.write_text(original)
    staged = bench.staged / 'scripts' / 'train.py'
    original = staged.read_text()
    staged.write_text(original + '# edited in place\n')
    assert 'were modified: scripts/train.py' in problems()
    staged.write_text(original)
    trainer = bench.runtime / 'train.py'
    trainer.write_text(original + '# changed in the clone\n')
    assert "the trainer's files in the clone are not the ones the online run used" in problems()
    trainer.write_text(original)
    assert bench.preflight('--staged', bench.work).returncode == 0
    other = scripts / 'other_launcher.py'
    other.write_text(STAND_IN + '\n# one more line\n')
    assert 'is not the launcher the online run used' in problems(launcher=other)
    (scripts / 'natural_transfer.py').unlink()
    assert 'natural_transfer.py next to the launcher' in problems()
    (scripts / 'run_raw_bpb_training.py').unlink()
    assert "the trainer's files cannot be read through run_raw_bpb_training.py" in problems()


def test_preflight_fails_without_the_generator_or_with_a_wrong_reference(tmp_path):
    bench = Bench(tmp_path)
    environment = {name: value for name, value in os.environ.items() if name != 'PYTHONPATH'}
    done = subprocess.run([sys.executable, '-B', str(bench.wrapper), '--preflight', '--launcher', str(bench.launcher)],
                          capture_output=True, text=True, cwd=tmp_path, env=environment)
    assert done.returncode == 1 and 'tokenizer generator cannot be read' in done.stdout
    refused = bench.wrapped(tmp_path / 'run', '--staged', bench.work)       # --staged goes with --preflight
    assert refused.returncode == 2 and not (tmp_path / 'run').exists()
    (bench.wrapper.parent / 'online-run-config.json').write_text('{}\n')
    done = bench.preflight()
    assert done.returncode == 1 and 'is not the online run' in done.stdout


# ---------------------------------------------------------------------------------------------------------
# The check of a finished folder against the online run's log


def checker(monkeypatch):
    monkeypatch.syspath_prepend(str(FOLDER))
    monkeypatch.delitem(sys.modules, 'run_online_no_policy', raising=False)
    return load(FOLDER / 'check_no_policy_run.py', 'no_policy_check_under_test')


def online_row(step):
    seeds = random.Random(45)
    seed = [seeds.getrandbits(64) for _ in range(step)][-1]
    settings = dict(mixture=dict.fromkeys('abcdefghi', 1 / 9), language_mix={}, vocab_size=80000 + step,
                    pretokenizer=('regex', 'line256', 'no-regex')[step % 3], seed=seed)
    return dict(settings=settings, tokenizer_sha256=f'tokenizer-{step}', raw_batch_sha256=f'text-{step}',
                paired_batch_sha256=f'pairs-{step}', raw_bpb=.9 + step / 1000, canonical_bpb=.85, gap_bpb=.05 + step / 1000,
                policy_advantage_bpb=.01, rejected_settings=[])


def write_log(path, results, extra=()):
    pairs = list(results.items()) if isinstance(results, dict) else list(results)
    with path.open('w') as stream:
        stream.write(json.dumps(dict(stage='Loading Uniform student and optimizer', step=0)) + '\n')
        for step, result in pairs:
            stream.write(json.dumps(dict(stage='train', step=step, result=result)) + '\n')
        for row in extra:
            stream.write(json.dumps(row) + '\n')
        stream.write(json.dumps(dict(stage='stopped', step=pairs[-1][0])) + '\n')


def no_policy_rows(count):
    results = {}
    for step in range(1, count + 1):
        row = online_row(step)
        row['policy_advantage_bpb'] = None
        if step > 2:        # from update 3 the frozen policy's draws differ from the online run's
            row['settings'] = dict(row['settings'], vocab_size=40000 + step, mixture=dict(a=1.))
            row['tokenizer_sha256'] = f'other-{step}'
            row['paired_batch_sha256'] = f'other-pairs-{step}'
        results[step] = row
    return results


def build_run(run, check, results, reference=REFERENCE):
    """A folder as a no-policy run stopped at its last update would leave it."""
    run.mkdir(exist_ok=True)
    this_wrapper = check.wrapper.file_sha256(check.wrapper.__file__)
    (run / 'run-config.json').write_text(json.dumps(check.wrapper.to_no_policy(dict(reference), this_wrapper, reference)))
    write_log(run / 'events.jsonl', results)
    last = max(results)
    (run / 'status.json').write_text(json.dumps(dict(stage='stopped', step=last)))
    for step in sorted({*range(500, last + 1, 500), last}):
        folder = run / f'step-{step:06d}'
        folder.mkdir(exist_ok=True)
        for name in ('manifest.json', 'policy.pt') + (('state.pt',) if step % 2000 == 0 or step == last else ()):
            (folder / name).write_text('')
    wanted = [prefix for prefix in reference['milestones'] if prefix <= last]
    if wanted:
        winner = lambda prefix: -max((results[step]['gap_bpb'], -step) for step in results if step <= prefix)[1]
        (run / 'milestones.json').write_text(json.dumps([dict(prefix=prefix, winner=dict(step=winner(prefix)))
                                                          for prefix in wanted]))
    return run


@pytest.fixture
def folders(tmp_path, monkeypatch):
    check = checker(monkeypatch)
    write_log(tmp_path / 'online.jsonl', {step: online_row(step) for step in range(1, 13)})
    return check, build_run(tmp_path / 'run', check, no_policy_rows(10)), tmp_path / 'online.jsonl'


def verdict(check, run, online, capsys, last=10, *extra):
    status = check.main(['--run', str(run), '--online-events', str(online), '--expect-last', str(last), *map(str, extra)])
    return status, json.loads(capsys.readouterr().out)


def failed_with(summary, message):
    return any(message in failure for failure in summary['failures'])


def test_a_sound_folder_passes_the_check(folders, capsys):
    check, run, online = folders
    status, summary = verdict(check, run, online, capsys)
    assert status == 0 and summary['passed'] and summary['failures'] == []
    assert summary['config']['policy'] == wrapper.NO_POLICY and summary['config']['written_by_this_wrapper']
    assert summary['progress'] == dict(training_rows=10, status='stopped', starts=1, failed_jobs_recovered_from=[],
                                       superseded_folder=False)
    log = summary['log']
    assert log['first_proposal_that_differs_from_online'] == 3
    assert log['text_batches_equal_to_online'] == 10 and log['first_text_batch_that_differs_from_online'] is None
    assert log['accepted_proposals_with_all_nine_domains'] == pytest.approx(.2)
    assert log['largest_difference_in_updates_1_and_2'] == 0
    assert summary['saves'] == dict(step_folders=1, milestone_checks=0)
    assert len(summary['checks_not_run']) == 2


def break_log(run, change, extra=()):
    results = no_policy_rows(10)
    changed = change(results)
    write_log(run / 'events.jsonl', results if changed is None else changed, extra)


@pytest.mark.parametrize('change, message', [
    (lambda rows: rows[7].update(policy_advantage_bpb=.02), 'have a policy advantage, the first is update 7'),
    (lambda rows: rows[4]['settings'].update(seed=1), 'generator seed differs'),
    (lambda rows: rows[2]['settings'].update(vocab_size=1), 'update 2: settings differs'),
    (lambda rows: rows[1].update(tokenizer_sha256='x'), 'update 1: tokenizer_sha256 differs'),
    (lambda rows: rows[1].update(raw_batch_sha256='x'), 'update 1: raw_batch_sha256 differs'),
    (lambda rows: rows[1].update(gap_bpb=rows[1]['gap_bpb'] + 1e-3), 'update 1: gap_bpb differs'),
    (lambda rows: rows[2].update(canonical_bpb=.86), 'update 2: canonical_bpb differs'),
    (lambda rows: [(step, row) for step, row in rows.items() if step != 6], 'row 6 is update 7'),
    (lambda rows: [*rows.items(), (10, rows[10])], 'row 11 is update 10'),
    (lambda rows: [*list(rows.items())[:5], (5, dict(rows[5], gap_bpb=.5)), *list(rows.items())[5:]], 'row 6 is update 5'),
    (lambda rows: list(rows.items())[::-1], 'row 1 is update 10'),
    (lambda rows: list(rows.items())[:9], 'the last training row is update 9, not 10'),
])
def test_the_check_fails_on_each_fault_in_the_log(folders, capsys, change, message):
    check, run, online = folders
    break_log(run, change)
    status, summary = verdict(check, run, online, capsys)
    assert status == 1 and not summary['passed']
    assert failed_with(summary, message), summary['failures']


def test_the_check_fails_on_a_run_that_failed_stopped_early_or_started_off_a_save(folders, capsys):
    check, run, online = folders
    break_log(run, lambda rows: None, extra=[dict(stage='failed', step=10, error='The policy has a reward baseline')])
    status, summary = verdict(check, run, online, capsys)
    assert status == 1 and failed_with(summary, 'the log has 1 "failed" rows after its last start, the first says: The policy has a reward baseline')
    break_log(run, lambda rows: None)
    for status_row, message in ((dict(stage='failed', step=10), "status.json says 'failed' at update 10"),
                                (dict(stage='stopped', step=9), "status.json says 'stopped' at update 9"),
                                (dict(stage='train', step=10), "not 'stopped' at 10")):
        (run / 'status.json').write_text(json.dumps(status_row))
        status, summary = verdict(check, run, online, capsys)
        assert status == 1 and failed_with(summary, message), summary['failures']
    (run / 'status.json').unlink()
    status, summary = verdict(check, run, online, capsys)
    assert status == 1 and failed_with(summary, 'status.json:')
    (run / 'status.json').write_text(json.dumps(dict(stage='stopped', step=10)))
    # the folder is sound again; asked for an update it did not reach, it fails
    assert verdict(check, run, online, capsys)[0] == 0
    status, summary = verdict(check, run, online, capsys, 12)
    assert status == 1 and failed_with(summary, 'the last training row is update 10, not 12')
    # a job that started at update 5 needs a full save there
    break_log(run, lambda rows: None, extra=[dict(stage='Loading Uniform student and optimizer', step=5)])
    status, summary = verdict(check, run, online, capsys)
    assert status == 1 and failed_with(summary, 'a job started at update 5, where there is no full save')
    (run / 'step-000005').mkdir()
    (run / 'step-000005' / 'state.pt').write_text('')
    status, summary = verdict(check, run, online, capsys)
    assert status == 0 and summary['progress']['starts'] == 2


def test_a_job_that_failed_and_was_recovered_is_reported_not_judged(folders, capsys):
    check, run, online = folders
    results = no_policy_rows(10)
    rows = [dict(stage='Loading Uniform student and optimizer', step=0),
            *(dict(stage='train', step=step, result=results[step]) for step in range(1, 6)),
            dict(stage='stopped', step=5),
            dict(stage='failed', step=5, error='CUDA error: device lost'),            # a resume that died while loading
            dict(stage='Loading Uniform student and optimizer', step=5),
            *(dict(stage='train', step=step, result=results[step]) for step in range(6, 11)),
            dict(stage='stopped', step=10)]
    (run / 'events.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    (run / 'step-000005').mkdir()
    (run / 'step-000005' / 'state.pt').write_text('')
    status, summary = verdict(check, run, online, capsys)
    assert status == 0, summary['failures']
    assert summary['progress']['failed_jobs_recovered_from'] == ['CUDA error: device lost'] and summary['progress']['starts'] == 2
    # the same row after the last start is a run that ended in failure
    rows.insert(-1, dict(stage='failed', step=10, error='Disk quota exceeded'))
    (run / 'events.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    status, summary = verdict(check, run, online, capsys)
    assert status == 1 and failed_with(summary, 'after its last start, the first says: Disk quota exceeded')


def test_the_check_wants_the_step_folders_and_the_milestone_checks(tmp_path, monkeypatch, capsys):
    check = checker(monkeypatch)
    write_log(tmp_path / 'online.jsonl', {step: online_row(step) for step in range(1, 601)})
    run = build_run(tmp_path / 'run', check, no_policy_rows(600))
    status, summary = verdict(check, run, tmp_path / 'online.jsonl', capsys, 600)
    assert status == 0, summary['failures']
    assert summary['saves'] == dict(step_folders=2, milestone_checks=3)
    (run / 'step-000500' / 'policy.pt').unlink()
    (run / 'step-000600' / 'state.pt').unlink()
    status, summary = verdict(check, run, tmp_path / 'online.jsonl', capsys, 600)
    assert status == 1 and failed_with(summary, 'step-000500 lacks policy.pt') and failed_with(summary, 'step-000600 lacks state.pt')
    build_run(run, check, no_policy_rows(600))
    milestones = json.loads((run / 'milestones.json').read_text())
    assert [entry['prefix'] for entry in milestones] == [100, 250, 500]
    assert [entry['winner']['step'] for entry in milestones] == [100, 250, 500]
    (run / 'milestones.json').write_text(json.dumps(milestones[:2]))
    status, summary = verdict(check, run, tmp_path / 'online.jsonl', capsys, 600)
    assert status == 1 and failed_with(summary, 'milestones.json holds the checks [100, 250], not [100, 250, 500]')
    milestones[1]['winner']['step'] = 17
    (run / 'milestones.json').write_text(json.dumps(milestones))
    status, summary = verdict(check, run, tmp_path / 'online.jsonl', capsys, 600)
    assert status == 1 and failed_with(summary, 'the check at 250 is not on the tokenizer with the highest gap')
    (run / 'milestones.json').unlink()
    status, summary = verdict(check, run, tmp_path / 'online.jsonl', capsys, 600)
    assert status == 1 and failed_with(summary, 'milestones.json')


def test_the_check_fails_on_a_wrong_or_missing_config_and_on_a_longer_log(folders, capsys):
    check, run, online = folders
    good = (run / 'run-config.json').read_text()
    (run / 'run-config.json').write_text(json.dumps(REFERENCE))
    status, summary = verdict(check, run, online, capsys)
    assert status == 1 and failed_with(summary, 'not started by the no-policy wrapper')
    stored = wrapper.to_no_policy(dict(REFERENCE), 'w' * 64, REFERENCE)
    (run / 'run-config.json').write_text(json.dumps(dict(stored, seed=7)))
    status, summary = verdict(check, run, online, capsys)
    assert status == 1 and failed_with(summary, 'more than the policy')
    (run / 'run-config.json').write_text(json.dumps(wrapper.to_no_policy(dict(REFERENCE, smoke=True), 'w' * 64, REFERENCE)))
    status, summary = verdict(check, run, online, capsys)
    assert status == 1 and failed_with(summary, "is a smoke test's")
    (run / 'run-config.json').write_text(json.dumps(dict(stored, policy=wrapper.LEARNING_POLICY)))
    status, summary = verdict(check, run, online, capsys)
    assert status == 1 and failed_with(summary, 'not started by the no-policy wrapper')
    (run / 'run-config.json').unlink()
    status, summary = verdict(check, run, online, capsys)
    assert status == 1 and failed_with(summary, 'run-config.json:')
    (run / 'run-config.json').write_text(good)
    assert verdict(check, run, online, capsys)[0] == 0
    # a log that goes past the online run's last update, and one that cannot be read
    build_run(run, check, no_policy_rows(14))
    status, summary = verdict(check, run, online, capsys, 14)
    assert status == 1 and failed_with(summary, 'online log has no row for 2')
    (run / 'events.jsonl').write_text('not json\n')
    status, summary = verdict(check, run, online, capsys, 14)
    assert status == 1 and failed_with(summary, 'a log cannot be read')


def test_a_tiny_difference_is_reported_and_allowed(folders, capsys):
    check, run, online = folders
    break_log(run, lambda rows: rows[1].update(raw_bpb=rows[1]['raw_bpb'] + 2e-7))
    status, summary = verdict(check, run, online, capsys)
    assert status == 0 and summary['log']['largest_difference_in_updates_1_and_2'] == pytest.approx(2e-7)


STAND_IN_POLICY = textwrap.dedent('''
    class TokenizerPolicy:
        """Stand-in for the real policy at its start: every draw comes from the stream it is given."""

        def draw(self, rng):
            size = 32000 + int(rng.integers(96001))
            rule = ('regex', 'line256', 'no-regex')[int(rng.integers(3))]
            share = float(rng.random())
            return dict(mixture=dict(web=share, code=1 - share), language_mix=dict(web=dict(en=1.)), vocab_size=size,
                        pretokenizer=rule), None
''').lstrip()


@pytest.fixture
def replay(tmp_path, monkeypatch):
    numpy = pytest.importorskip('numpy')
    check = checker(monkeypatch)
    policy_file = tmp_path / 'direct_tokenizer_policy.py'
    policy_file.write_text(STAND_IN_POLICY)
    reference = dict(REFERENCE, sources=dict(REFERENCE['sources'], **{policy_file.name: sha256(policy_file)}))
    monkeypatch.setattr(check.wrapper, 'load_reference', lambda: reference)
    policy = load(policy_file, 'stand_in_policy').TokenizerPolicy()
    stream, seeds, results = numpy.random.default_rng(43), random.Random(45), {}
    for step in range(1, 11):
        seed = seeds.getrandbits(64)
        rejected = [dict(settings=dict(policy.draw(stream)[0], seed=seed), reason='too few bytes')] if step in (4, 7) else []
        results[step] = dict(settings=dict(policy.draw(stream)[0], seed=seed), tokenizer_sha256=f'tokenizer-{step}',
                             raw_batch_sha256=f'text-{step}', paired_batch_sha256=f'pairs-{step}', raw_bpb=.9,
                             canonical_bpb=.85, gap_bpb=.05 + step / 1000, policy_advantage_bpb=None,
                             rejected_settings=rejected)
    write_log(tmp_path / 'online.jsonl', {step: dict(row, policy_advantage_bpb=.01) for step, row in results.items()})
    run = build_run(tmp_path / 'run', check, results, reference)
    return check, run, tmp_path / 'online.jsonl', policy_file, results


def replay_verdict(replay, capsys, results=None, policy_file=None):
    check, run, online, default_policy, _ = replay
    if results is not None:
        write_log(run / 'events.jsonl', results)
    return verdict(check, run, online, capsys, 10, '--replay-with', policy_file or default_policy)


def test_every_logged_proposal_must_be_the_starting_policys_next_draw(replay, capsys, tmp_path):
    results = replay[4]
    status, summary = replay_verdict(replay, capsys)
    assert status == 0, summary['failures']
    assert summary['replay'] == dict(replayed_draws=12) and summary['checks_not_run'] == ['saved policies (--weights)']
    changed = json.loads(json.dumps(results))

    def fails(update):
        status, summary = replay_verdict(replay, capsys, {int(step): row for step, row in changed.items()})
        assert status == 1 and failed_with(summary, f"update {update}: a proposal is not the starting policy's next draw")

    changed['6']['settings']['vocab_size'] += 1
    fails(6)
    changed = json.loads(json.dumps(results))
    changed['3']['settings']['mixture']['web'] += 1e-6
    fails(3)
    changed = json.loads(json.dumps(results))
    changed['9']['settings']['mixture'] = dict(reversed(list(changed['9']['settings']['mixture'].items())))
    fails(9)
    changed = json.loads(json.dumps(results))
    changed['4']['rejected_settings'] = []                 # one draw missing: everything after it is out of step
    fails(4)
    changed = json.loads(json.dumps(results))
    changed['7']['rejected_settings'][0]['settings']['pretokenizer'] = 'none'
    fails(7)
    changed = json.loads(json.dumps(results))
    changed['5']['settings']['language_mix'] = {}
    fails(5)
    # a share that differs in the last digits only is the same proposal
    changed = json.loads(json.dumps(results))
    changed['3']['settings']['mixture']['web'] += 1e-13
    status, summary = replay_verdict(replay, capsys, {int(step): row for step, row in changed.items()})
    assert status == 0, summary['failures']
    # the replay must use the policy file of the run's description
    other = tmp_path / 'elsewhere' / 'direct_tokenizer_policy.py'
    other.parent.mkdir()
    other.write_text(STAND_IN_POLICY + '\n# another version\n')
    status, summary = replay_verdict(replay, capsys, results, other)
    assert status == 1 and failed_with(summary, 'is not the policy file the online run used')


# ---------------------------------------------------------------------------------------------------------
# The submit helper, against stand-in Slurm commands

CODE_FILES = ('run_online_no_policy.py', 'online-run-config.json', 'online_no_policy.sbatch', 'submit_no_policy.sh',
              'check_no_policy_run.py')
SCRUBBED = 'mmfs1 FILESET {used} 1300000 1300000 36 {grace} | 1323981039 0 0 4336 none'
MINE = 'mmfs1 scrubbed USR {used} 102400 112640 0 {grace} | 10234 0 0 0 none'
COMMIT = '384350b4bb1f9dcd7b299ae81fec8d592236d34f'


class Cluster:
    def __init__(self, tmp):
        self.tmp = tmp
        self.p, self.s, self.bin = tmp / 'projects' / 'stf' / 'me', tmp / 'scrubbed' / 'me', tmp / 'bin'
        self.home = self.p / 'anytok-online-no-policy'
        self.work = self.s / 'anytok-online-20k'
        self.clone = self.p / 'anytok-online-regret'
        self.setup = self.p / 'anytok-online-setup'
        interpreter = self.p / 'anytok-data' / 'env' / 'train' / 'bin' / 'python'
        for folder in (self.home, self.clone / 'scripts', self.p / 'anytok-data' / 'input', interpreter.parent, self.setup,
                       self.work / 'uniform-init' / 'checkpoints' / 'step-020000', self.bin):
            folder.mkdir(parents=True)
        for name in CODE_FILES:
            shutil.copy(FOLDER / name, self.home / name)
        self.wrapper_sha = sha256(self.home / 'run_online_no_policy.py')
        (self.clone / 'scripts' / 'run_online_tokenizer_training.py').write_text('the launcher\n')
        (self.p / 'anytok-data' / 'input' / 'recipe.json').write_text('{}')
        (self.work / 'uniform-init' / 'checkpoints' / 'step-020000' / 'manifest.json').write_text('{}')
        (self.setup / 'pip-freeze-regret-run.txt').write_text('numpy==2.4.1\ntorch==2.15.0+cu132\n')
        (self.setup / 'online-regret.sha256').write_text('0  scripts/run_online_tokenizer_training.py\n')
        self.calls = tmp / 'sbatch-calls.jsonl'
        self.python_calls = tmp / 'python-calls.txt'
        self.script(interpreter, f'''
            echo "$*" >> "{self.python_calls}"
            case " $* " in
              *" -m pip freeze --all "*) cat "${{FAKE_FREEZE:-{self.setup}/pip-freeze-regret-run.txt}}";;
              *" --preflight "*)
                if [ -n "${{FAKE_PREFLIGHT_FAILS:-}}" ]; then echo '{{"preflight": "failed", "problems": ["x differs"]}}'; exit 1; fi
                echo '{{"preflight": "passed", "problems": []}}';;
            esac
        ''')
        self.script(self.bin / 'sbatch', f'''
            "{sys.executable}" - "$@" <<'PY'
            import json, os, sys
            keep = ('ANYTOK_PYTHON', 'ANYTOK_NO_POLICY_WRAPPER', 'HF_HUB_OFFLINE', 'HF_HOME', 'PYTHONDONTWRITEBYTECODE',
                    'PYTHONNOUSERSITE')
            with open({str(self.calls)!r}, 'a') as stream:
                stream.write(json.dumps(dict(arguments=sys.argv[1:], cwd=os.getcwd(),
                                             environment={{name: os.environ.get(name) for name in keep}})) + '\\n')
            PY
            [ -z "${{FAKE_SBATCH_FAILS:-}}" ] || {{ echo "sbatch: error: no" >&2; exit 1; }}
            case " $* " in
              *" --test-only "*) echo "sbatch: Job 1 to start at 2026-12-10T08:00:00" >&2;;
              *) echo "${{FAKE_SBATCH_ANSWER:-700001}}";;
            esac
        ''')
        self.script(self.bin / 'squeue', '''
            [ -z "${FAKE_SQUEUE_FAILS:-}" ] || { echo "squeue: error: timeout" >&2; exit 1; }
            if [ -n "${FAKE_QUEUE_LATER:-}" ]; then           # empty at the first call, a job from the second call on
              calls=$(cat "$FAKE_QUEUE_CALLS" 2>/dev/null || echo 0)
              echo $((calls + 1)) > "$FAKE_QUEUE_CALLS"
              [ "$calls" -lt 1 ] || echo "$FAKE_QUEUE_LATER"
            else
              cat "${FAKE_QUEUE:-/dev/null}"
            fi
        ''')
        self.script(self.bin / 'git', f'''
            case " $* " in
              *" rev-parse HEAD "*) echo "${{FAKE_HEAD:-{COMMIT}}}";;
              *" status --short "*)
                printf ' M docs/online-tokenizer-handoff/README.md\\n M scripts/online_tokenizer_training.py\\n'
                printf ' M scripts/run_online_tokenizer_training.py\\n M tests/test_online_tokenizer_training.py\\n'
                [ -z "${{FAKE_NEW_FILE:-}}" ] || echo "?? scripts/extra.py";;
            esac
        ''')
        self.script(self.bin / 'sha256sum', f'''
            case "$1" in
              --quiet) [ -z "${{FAKE_PATCH_CHANGED:-}}" ] || exit 1; exit 0;;
              */scripts/run_online_tokenizer_training.py) echo "${{FAKE_SHA:-{wrapper.LAUNCHER_SHA256}}}  $1";;
              *) "{sys.executable}" -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest() + "  " + sys.argv[1])' "$1";;
            esac
        ''')
        self.script(self.bin / 'mmlsquota', f'''
            echo "                         Block Limits                                               |     File Limits"
            case " $* " in
              *" -u "*)
                echo "Filesystem Fileset    type         blocks      quota      limit   in_doubt    grace |    files   quota    limit in_doubt    grace  Remarks"
                echo "${{FAKE_MINE:-{MINE.format(used=1150, grace='none')}}}"
                echo "mmfs1      home       USR              1         10         11          0     none |      523       0        0        0     none";;
              *)
                echo "Filesystem type         blocks      quota      limit   in_doubt    grace |    files   quota    limit in_doubt    grace  Remarks"
                echo "${{FAKE_SCRUBBED:-{SCRUBBED.format(used=1297458, grace='none')}}}";;
            esac
        ''')
        self.environment = dict(os.environ, PATH=f'{self.bin}:{os.environ["PATH"]}', USER='me', NO_POLICY_P=str(self.p),
                                NO_POLICY_S=str(self.s), NO_POLICY_JSON_PYTHON=sys.executable,
                                NO_POLICY_MMLSQUOTA=str(self.bin / 'mmlsquota'))

    @staticmethod
    def script(path, body):
        path.write_text('#!/bin/bash\n' + textwrap.dedent(body).strip() + '\n')
        path.chmod(0o755)

    def submit(self, *arguments, **environment):
        return subprocess.run(['bash', str(self.home / 'submit_no_policy.sh'), *map(str, arguments)], capture_output=True,
                              text=True, env=dict(self.environment, **environment), cwd=self.tmp)

    def sbatch_calls(self):
        return [json.loads(line) for line in self.calls.read_text().splitlines()] if self.calls.exists() else []

    def rows(self):
        path = self.home / 'submissions.jsonl'
        return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []

    def folder_at(self, folder, step, stage='stopped', full_saves=None, started_with=None):
        """A run folder whose status says `stage` at `step`, with full saves at the given updates."""
        run = self.work / f'no-policy-{folder}'
        run.mkdir(parents=True, exist_ok=True)
        (run / 'status.json').write_text(json.dumps(dict(stage=stage, step=step)))
        (run / 'run-config.json').write_text(json.dumps(dict(no_policy_wrapper=started_with or self.wrapper_sha)))
        for save in ([step] if full_saves is None else full_saves):
            (run / f'step-{save:06d}').mkdir(exist_ok=True)
            (run / f'step-{save:06d}' / 'state.pt').write_text('')
        return run


@pytest.fixture
def cluster(tmp_path):
    return Cluster(tmp_path)


def test_check_runs_every_gate_asks_slurm_and_submits_nothing(cluster):
    done = cluster.submit('check', 'otherlab', 'rehearsal', 'fresh', 60, 'debug', '00:30:00')
    assert done.returncode == 0, done.stderr
    assert 'RESULT: every gate passed; nothing was submitted' in done.stdout
    assert 'Job 1 to start at' in done.stdout
    assert 'scrubbed, all users together: 1297458 of 1300000 GiB used, 2506 GiB free' in done.stdout
    (call,) = cluster.sbatch_calls()
    assert call['arguments'][0] == '--test-only'
    asked = cluster.python_calls.read_text().splitlines()
    assert asked[0] == '-m pip freeze --all'
    assert asked[1] == (f'{cluster.home}/run_online_no_policy.py --preflight --launcher '
                        f'{cluster.clone}/scripts/run_online_tokenizer_training.py --staged {cluster.work}')
    assert cluster.rows() == [] and not (cluster.home / '.submit.lock').exists()
    assert not (cluster.work / 'logs' / 'no-policy-code').exists()


def test_the_first_job_of_the_run_is_the_online_runs_line_with_the_wrapper(cluster):
    done = cluster.submit('submit', 'otherlab', 'run', 'fresh', 16000, 'normal', '24:00:00')
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[-1] == '700001'
    (call,) = cluster.sbatch_calls()
    run, home = cluster.work / 'no-policy-run', cluster.home
    assert call['arguments'] == [
        '--parsable', '--account=otherlab', '--qos=normal', '--time=24:00:00', '--job-name=anytok-online-no-policy',
        f'--output={cluster.work}/logs/no-policy-run-%j.log', f'{home}/online_no_policy.sbatch',
        '--inputs', f'{cluster.p}/anytok-data/input',
        '--checkpoint', f'{cluster.work}/uniform-init/checkpoints/step-020000', '--output', str(run),
        '--stop-after', '16000']
    assert Path(call['cwd']).resolve() == cluster.clone.resolve()
    assert call['environment'] == dict(
        ANYTOK_PYTHON=f'{cluster.p}/anytok-data/env/train/bin/python',
        ANYTOK_NO_POLICY_WRAPPER=f'{home}/run_online_no_policy.py', HF_HUB_OFFLINE='1',
        HF_HOME=f'{cluster.work}/.hf-home', PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
    (record,) = cluster.rows()
    assert {key: record[key] for key in record if key != 'at'} == dict(
        job='700001', account='otherlab', folder='run', kind='fresh', start=0, stop=16000, qos='normal', limit='24:00:00',
        after='', wrapper=cluster.wrapper_sha)
    assert not (home / '.submit.lock').exists()
    # the files as submitted are kept next to the logs
    kept = cluster.work / 'logs' / 'no-policy-code' / '700001'
    assert {path.name: sha256(path) for path in kept.iterdir()} == {name: sha256(home / name) for name in CODE_FILES}
    # every path of the job is in the stf project folder or on scrubbed, whatever the billing account
    everything = ' '.join(call['arguments'] + list(call['environment'].values()) + [call['cwd']])
    assert 'otherlab' not in everything.replace('--account=otherlab', '') and '/gpfs/projects/' not in everything


def test_the_second_job_waits_for_the_first_and_runs_to_the_end(cluster, tmp_path):
    assert cluster.submit('submit', 'stf', 'run', 'fresh', 16000, 'normal', '24:00:00').returncode == 0
    queue = tmp_path / 'queue'
    queue.write_text('700001\n')
    done = cluster.submit('submit', 'stf', 'run', 'resume', 20000, 'normal', '06:00:00', 700001, FAKE_QUEUE=str(queue))
    assert done.returncode == 0, done.stderr
    arguments = cluster.sbatch_calls()[-1]['arguments']
    assert arguments[:8] == ['--parsable', '--account=stf', '--qos=normal', '--time=06:00:00',
                             '--job-name=anytok-online-no-policy', f'--output={cluster.work}/logs/no-policy-run-%j.log',
                             '--dependency=afterok:700001', '--kill-on-invalid-dep=yes']
    assert arguments[-1] == '--resume' and '--stop-after' not in arguments
    last = cluster.rows()[-1]
    assert last['stop'] == 20000 and last['start'] == 16000 and last['after'] == '700001'
    # nothing may be queued behind a job that runs to the end
    refused = cluster.submit('submit', 'stf', 'run', 'resume', 20000, 'normal', '06:00:00', 700001, FAKE_QUEUE=str(queue))
    assert refused.returncode == 1 and 'runs to the end' in refused.stderr
    # the remainder does not fit four hours
    assert len(cluster.sbatch_calls()) == 2


def test_a_follow_up_is_refused_when_the_wrapper_changed_or_the_job_is_not_the_last(cluster, tmp_path):
    assert cluster.submit('submit', 'stf', 'run', 'fresh', 16000, 'normal', '24:00:00').returncode == 0
    queue = tmp_path / 'queue'
    queue.write_text('700001\n')
    with (cluster.home / 'run_online_no_policy.py').open('a') as stream:
        stream.write('# edited after the first job was submitted\n')
    refused = cluster.submit('submit', 'stf', 'run', 'resume', 20000, 'normal', '06:00:00', 700001, FAKE_QUEUE=str(queue))
    assert refused.returncode == 1 and 'another version of the wrapper' in refused.stderr
    shutil.copy(FOLDER / 'run_online_no_policy.py', cluster.home / 'run_online_no_policy.py')
    refused = cluster.submit('submit', 'stf', 'run', 'resume', 20000, 'normal', '04:00:00', 700001, FAKE_QUEUE=str(queue))
    assert refused.returncode == 1 and 'more than the limit' in refused.stderr
    queue.write_text('700002\n')
    refused = cluster.submit('submit', 'stf', 'run', 'resume', 20000, 'normal', '06:00:00', 700002, FAKE_QUEUE=str(queue))
    assert refused.returncode == 1 and 'is not the last submission for the run folder' in refused.stderr
    assert len(cluster.sbatch_calls()) == 1


def test_a_resume_needs_a_stopped_folder_a_full_save_and_the_same_wrapper(cluster):
    cluster.folder_at('run', 16000)
    done = cluster.submit('submit', 'stf', 'run', 'resume', 20000, 'normal', '06:00:00')
    assert done.returncode == 0, done.stderr
    assert cluster.sbatch_calls()[-1]['arguments'][-1] == '--resume'
    assert cluster.rows()[-1]['start'] == 16000
    for stage in ('complete', 'failed', 'train', 'Loading Uniform student and optimizer'):
        cluster.folder_at('run', 16000, stage=stage)
        refused = cluster.submit('submit', 'stf', 'run', 'resume', 20000, 'normal', '06:00:00')
        assert refused.returncode == 1 and f"status is '{stage.replace(' ', '_')}', not 'stopped'" in refused.stderr
    cluster.folder_at('rehearsal', 60, full_saves=[])
    refused = cluster.submit('submit', 'stf', 'rehearsal', 'resume', 120, 'debug', '00:30:00')
    assert refused.returncode == 1 and 'no full save at update 60' in refused.stderr
    cluster.folder_at('rehearsal', 60, started_with='0' * 64)
    refused = cluster.submit('submit', 'stf', 'rehearsal', 'resume', 120, 'debug', '00:30:00')
    assert refused.returncode == 1 and 'started with another version of the wrapper' in refused.stderr
    cluster.folder_at('run', 16000)
    refused = cluster.submit('submit', 'stf', 'run', 'resume', 16000, 'normal', '06:00:00')
    assert refused.returncode == 1 and 'is not after update 16000' in refused.stderr
    assert len(cluster.sbatch_calls()) == 1


def test_recover_continues_a_killed_or_failed_run_from_its_newest_full_save(cluster):
    for stage in ('train', 'failed'):
        cluster.folder_at('run', 17437, stage=stage, full_saves=[2000, 14000, 16000])
        done = cluster.submit('submit', 'stf', 'run', 'recover', 20000, 'normal', '06:00:00')
        assert done.returncode == 0, done.stderr
        assert f"recovering from the full save at update 16000 (the folder's status is '{stage}' at update 17437)" in done.stdout
        assert cluster.sbatch_calls()[-1]['arguments'][-1] == '--resume'
        assert cluster.rows()[-1]['start'] == 16000 and cluster.rows()[-1]['kind'] == 'recover'
    for stage in ('stopped', 'complete'):
        cluster.folder_at('run', 16000, stage=stage)
        refused = cluster.submit('submit', 'stf', 'run', 'recover', 20000, 'normal', '06:00:00')
        assert refused.returncode == 1 and 'recover is for a killed job' in refused.stderr
    # a job killed while it was loading, at a full save
    cluster.folder_at('run', 16000, stage='Loading Uniform student and optimizer')
    done = cluster.submit('submit', 'stf', 'run', 'recover', 20000, 'normal', '06:00:00')
    assert done.returncode == 0 and cluster.rows()[-1]['start'] == 16000
    # no full save yet: the launcher redoes the run from the start
    shutil.rmtree(cluster.work / 'no-policy-run')
    run = cluster.folder_at('run', 300, stage='train', full_saves=[])
    refused = cluster.submit('submit', 'stf', 'run', 'recover', 20000, 'normal', '24:00:00')
    assert refused.returncode == 1 and 'more than the limit' in refused.stderr
    done = cluster.submit('submit', 'stf', 'run', 'recover', 16000, 'normal', '24:00:00')
    assert done.returncode == 0, done.stderr
    assert 'recovering from the start' in done.stdout and "its status is 'train' at update 300" in done.stdout
    assert cluster.rows()[-1]['start'] == 0 and '--resume' in cluster.sbatch_calls()[-1]['arguments']
    # a job that never wrote its description leaves nothing to recover
    (run / 'run-config.json').unlink()
    refused = cluster.submit('submit', 'stf', 'run', 'recover', 16000, 'normal', '24:00:00')
    assert refused.returncode == 1 and 'nothing to recover' in refused.stderr
    cluster.folder_at('run', 17437, stage='train', full_saves=[16000], started_with='0' * 64)
    refused = cluster.submit('submit', 'stf', 'run', 'recover', 20000, 'normal', '06:00:00')
    assert refused.returncode == 1 and 'another version of the wrapper' in refused.stderr
    refused = cluster.submit('submit', 'stf', 'run', 'recover', 20000, 'normal', '06:00:00', 700001)
    assert refused.returncode == 1 and 'AFTER_JOB goes with resume only' in refused.stderr
    assert len(cluster.sbatch_calls()) == 4


@pytest.mark.parametrize('arguments, environment, message', [
    (('submit', 'stf', 'run', 'fresh', 18500, 'normal', '24:00:00'), {}, 'more than the limit'),
    (('submit', 'stf', 'run', 'fresh', 16001, 'normal', '24:00:00'), {}, 'multiple of 500'),
    (('submit', 'stf', 'run', 'fresh', 20500, 'normal', '24:00:00'), {}, 'between 1 and 20000'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '02:00:00'), {}, 'at most 01:00:00'),
    (('submit', 'stf', 'run', 'fresh', 2000, 'normal', '30:00:00'), {}, 'at most 24:00:00'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00', 5), {}, 'AFTER_JOB goes with resume only'),
    (('submit', 'stf', 'rehearsal', 'resume', 120, 'debug', '00:30:00'), {}, 'nothing to continue'),
    (('submit', 'stf', 'rehearsal', 'recover', 120, 'debug', '00:30:00'), {}, 'nothing to continue'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_SHA='0' * 64), 'not the one the online run used'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_SHA='not a hash'), 'not the one the online run used'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(SOME_CACHE='/gpfs/projects/otherlab/cache'),
     'point into another group\'s project folder: SOME_CACHE'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'),
     dict(SOME_PATH='/gpfs/projects/stf/me/bin:/gpfs/projects/otherlab/bin'), 'SOME_PATH'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(NO_POLICY_S='/gpfs/projects/otherlab/me'),
     'is in another group\'s project folder'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_FREEZE='/dev/null'), 'packages differ'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_PREFLIGHT_FAILS='1'),
     'differs from what the online run used'),
    (('submit', 'stf', 'run', 'fresh', 16000, 'normal', '24:00:00'),
     dict(FAKE_SCRUBBED=SCRUBBED.format(used=1299500, grace='none')), 'only 464 GiB are free'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'),
     dict(FAKE_SCRUBBED=SCRUBBED.format(used=1299900, grace='none')), 'only 64 GiB are free'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'),
     dict(FAKE_SCRUBBED=SCRUBBED.format(used=1297458, grace='expired')), 'over its quota'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_SCRUBBED='mmfs1 FILESET no data'),
     "cannot read the scrubbed fileset's quota"),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(NO_POLICY_MMLSQUOTA='/nonexistent/mmlsquota'),
     "cannot read the scrubbed fileset's quota"),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_SQUEUE_FAILS='1'), 'squeue failed'),
    (('check', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_SQUEUE_FAILS='1'), 'squeue failed'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_HEAD='0' * 40), 'the clone is not at commit'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_PATCH_CHANGED='1'),
     'differs from the reviewed patch'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_NEW_FILE='1'),
     'shows 5 changed or new files'),
    (('submit', 'stf', 'run', 'fresh', 16000, 'normal', '24:00:00'), dict(FAKE_MINE=MINE.format(used=102000, grace='none')),
     'only 400 GiB are left of my own scrubbed quota'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_MINE=MINE.format(used=1150, grace='7days')),
     'my own scrubbed quota is exceeded'),
    (('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00'), dict(FAKE_MINE='mmfs1 scrubbed USR'),
     'cannot read my own scrubbed quota'),
])
def test_refusals_submit_nothing(cluster, arguments, environment, message):
    refused = cluster.submit(*arguments, **environment)
    assert refused.returncode == 1, refused.stdout + refused.stderr
    assert message in refused.stderr
    assert cluster.sbatch_calls() == [] and cluster.rows() == []
    assert not (cluster.home / '.submit.lock').exists()


def test_a_job_that_appears_while_the_helper_runs_stops_the_submit(cluster, tmp_path):
    refused = cluster.submit('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00', FAKE_QUEUE_LATER='700055',
                             FAKE_QUEUE_CALLS=str(tmp_path / 'queue-calls'))
    assert refused.returncode == 1 and 'already queued or running: 700055' in refused.stderr
    assert (tmp_path / 'queue-calls').read_text().strip() == '2'
    assert cluster.sbatch_calls() == [] and cluster.rows() == [] and not (cluster.home / '.submit.lock').exists()


def test_the_stf_project_folder_in_the_environment_is_allowed(cluster):
    allowed = dict(SOME_CACHE='/gpfs/projects/stf/me/cache', SOME_PATH='/gpfs/projects/stf/me/bin:/usr/bin',
                   EXACT='/gpfs/projects/stf')
    done = cluster.submit('check', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00', **allowed)
    assert done.returncode == 0, done.stderr
    # a group whose name only starts like the allowed one is another group
    refused = cluster.submit('check', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00', SOME_CACHE='/gpfs/projects/stfx/cache')
    assert refused.returncode == 1 and 'SOME_CACHE' in refused.stderr


def test_a_rehearsal_needs_less_room_than_the_run(cluster):
    little = dict(FAKE_SCRUBBED=SCRUBBED.format(used=1299500, grace='none'))
    assert cluster.submit('check', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00', **little).returncode == 0
    cluster.folder_at('run', 16000)
    assert cluster.submit('check', 'stf', 'run', 'resume', 20000, 'normal', '06:00:00', **little).returncode == 0
    refused = cluster.submit('check', 'stf', 'run', 'resume', 20000, 'normal', '06:00:00',
                             FAKE_SCRUBBED=SCRUBBED.format(used=1299800, grace='none'))
    assert refused.returncode == 1 and 'only 164 GiB are free' in refused.stderr
    # my own quota: 400 GiB left is enough to continue the run and for a rehearsal, not for a fresh run
    tight = dict(FAKE_MINE=MINE.format(used=102000, grace='none'))
    assert cluster.submit('check', 'stf', 'run', 'resume', 20000, 'normal', '06:00:00', **tight).returncode == 0
    assert cluster.submit('check', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00', **tight).returncode == 0


def test_more_refusals_that_depend_on_the_cluster_state(cluster, tmp_path):
    queue = tmp_path / 'queue'
    queue.write_text('700009\n')
    refused = cluster.submit('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00', FAKE_QUEUE=str(queue))
    assert refused.returncode == 1 and 'already queued or running: 700009' in refused.stderr
    refused = cluster.submit('submit', 'stf', 'run', 'resume', 20000, 'normal', '06:00:00', 700001, FAKE_QUEUE=str(queue))
    assert refused.returncode == 1 and 'is not the one job of this run' in refused.stderr
    queue.write_text('700001\n')
    refused = cluster.submit('submit', 'stf', 'run', 'resume', 20000, 'normal', '06:00:00', 700001, FAKE_QUEUE=str(queue))
    assert refused.returncode == 1 and 'not known' in refused.stderr
    (cluster.work / 'no-policy-rehearsal').mkdir()
    (cluster.work / 'no-policy-rehearsal' / 'status.json').write_text('{}')
    refused = cluster.submit('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00')
    assert refused.returncode == 1 and 'is not empty' in refused.stderr
    (cluster.home / 'online-run-config.json').unlink()
    refused = cluster.submit('submit', 'stf', 'run', 'fresh', 16000, 'normal', '24:00:00')
    assert refused.returncode == 1 and 'missing' in refused.stderr
    assert cluster.sbatch_calls() == []


def test_after_sbatch_was_called_the_lock_stays_until_the_line_is_written(cluster):
    lock = cluster.home / '.submit.lock'
    failed = cluster.submit('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00', FAKE_SBATCH_FAILS='1')
    assert failed.returncode == 3 and 'sbatch failed' in failed.stderr
    assert cluster.rows() == [] and 'sbatch called' in (lock / 'note').read_text()
    blocked = cluster.submit('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00')
    assert blocked.returncode == 1 and 'one ended after calling sbatch' in blocked.stderr
    assert len(cluster.sbatch_calls()) == 1
    shutil.rmtree(lock)
    odd = cluster.submit('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00', FAKE_SBATCH_ANSWER='CPUs: 4')
    assert odd.returncode == 3 and "sbatch answered 'CPUs: 4', not a job id" in odd.stderr
    assert cluster.rows() == [] and lock.is_dir()
    shutil.rmtree(lock)
    (cluster.home / 'submissions.jsonl').mkdir()
    unwritten = cluster.submit('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00')
    assert unwritten.returncode == 4 and 'job 700001 is submitted but' in unwritten.stderr
    assert 'submitted job 700001' in (lock / 'note').read_text()
    shutil.rmtree(lock)
    (cluster.home / 'submissions.jsonl').rmdir()
    # a check never takes the lock, and a failed --test-only is a refusal
    refused = cluster.submit('check', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00', FAKE_SBATCH_FAILS='1')
    assert refused.returncode == 1 and 'did not accept the line' in refused.stderr and not lock.exists()
    done = cluster.submit('submit', 'stf', 'rehearsal', 'fresh', 60, 'debug', '00:30:00')
    assert done.returncode == 0 and not lock.exists() and len(cluster.rows()) == 1


@pytest.mark.parametrize('arguments', [
    ('submit', 'Not-An-Account', 'run', 'fresh', 16000, 'normal', '24:00:00'),
    ('submit', 'stf;other', 'run', 'fresh', 16000, 'normal', '24:00:00'),
    ('submit', 'stf', 'elsewhere', 'fresh', 60, 'debug', '00:30:00'),
    ('launch', 'stf', 'run', 'fresh', 16000, 'normal', '24:00:00'),
    ('submit', 'stf', 'run', 'restart', 16000, 'normal', '24:00:00'),
    ('submit', 'stf', 'run', 'fresh', 'many', 'normal', '24:00:00'),
    ('submit', 'stf', 'run', 'fresh', 16000, 'urgent', '24:00:00'),
    ('submit', 'stf', 'run', 'fresh', 16000, 'normal', '24h'),
    ('submit', 'stf', 'run', 'fresh', 16000, 'normal'),
])
def test_wrong_usage_is_refused(cluster, arguments):
    refused = cluster.submit(*arguments)
    assert refused.returncode == 2 and 'usage: submit_no_policy.sh' in refused.stderr
    assert cluster.sbatch_calls() == []


def test_the_batch_file_is_the_online_runs_with_the_wrapper_in_front():
    ours = (FOLDER / 'online_no_policy.sbatch').read_text().splitlines()
    theirs = online_source('online_tokenizer_training.sbatch').decode().splitlines()
    directives = lambda lines: sorted(line for line in lines if line.startswith('#SBATCH') and 'job-name' not in line)
    assert directives(ours) == directives(theirs)
    assert not any('--mem' in line or '--cpus' in line or line.startswith('#SBATCH -c') for line in ours)
    commands = lambda lines: [line for line in lines if line and not line.startswith('#')]
    assert commands(theirs)[:-1] == [line for line in commands(ours)[:-1] if not line.startswith('wrapper=')]
    assert commands(theirs)[-1] == 'exec "$runner" -u scripts/run_online_tokenizer_training.py "$@"'
    assert commands(ours)[-1] == 'exec "$runner" -u "$wrapper" --launcher scripts/run_online_tokenizer_training.py "$@"'
