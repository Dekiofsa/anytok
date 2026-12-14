"""Tests of the from-scratch wrapper for the online tokenizer runs (hyak/online-from-scratch/), part 1:
the wrapper, its two pinned copies and the start check.

They need no GPU and no torch. Five kinds:
* pins: the launcher, Online-RL's config, the start's manifest and the warm-up hashes;
* the real launcher and online_tokenizer_training.py (from git, commit d60ee75, or the worktree) are checked for
  the places the wrapper replaces, and the real trainer's learning-rate functions are run without torch;
* each guard of the wrapper is driven in-process with a stand-in launcher module;
* a stand-in launcher with the real one's control flow is run through a copy of the wrapper, in both modes;
* the start check's torch-free comparisons and its refusals.
"""

import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import textwrap
import types

import pytest


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'hyak' / 'online-from-scratch'
WRAPPER = FOLDER / 'run_online_from_scratch.py'
CHECK = FOLDER / 'check_scratch_start.py'
NO_POLICY_FOLDER = ROOT / 'hyak' / 'online-no-policy'
NOTES = ROOT / 'modal_results' / 'archive' / '2026-11-scratch' / 'cf12d1cf-no-policy-check' / 'from-scratch-setup'
SCHEDULE_SOURCE = ROOT / 'runtime' / 'anytok_pool_20k' / 'hf_hypernet' / 'joint_training.py'
TRAINER_SOURCE = ROOT / 'runtime' / 'anytok_pool_raw_bpb_rl_20k' / 'scripts' / 'train_joint_smollm_input.py'
BUNDLE = ROOT / 'docs' / 'raw-bpb-handoff' / 'BUNDLE_MANIFEST.json'
ONLINE_COMMIT = 'd60ee75'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wrapper = load(WRAPPER, 'from_scratch_wrapper_under_test')
no_policy = load(NO_POLICY_FOLDER / 'run_online_no_policy.py', 'no_policy_wrapper_for_comparison')
REFERENCE = json.loads((FOLDER / 'online-run-config.json').read_text())


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else Path(data).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def online_source(name):
    """A file of Online-RL's code, from git; the test is skipped where that commit is not available."""
    done = subprocess.run(['git', '-C', str(ROOT), 'show', f'{ONLINE_COMMIT}:scripts/{name}'], capture_output=True)
    if done.returncode == 0:
        return done.stdout
    copy = ROOT / 'modal_results' / 'worktrees' / 'online-regret' / 'scripts' / name
    if copy.is_file():
        return copy.read_bytes()
    pytest.skip(f'Online-RL\'s code (commit {ONLINE_COMMIT}) is not available here')


def function_source(path, name):
    text = Path(path).read_text()
    node = next(node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == name)
    return ast.get_source_segment(text, node)


def real_learning_rates(schedule=None):
    """The staged trainer's zett_main_learning_rate and set_learning_rates, run without torch."""
    namespace = {'math': math}
    exec(function_source(SCHEDULE_SOURCE, 'zett_main_learning_rate'), namespace)
    if schedule is not None:
        namespace['zett_main_learning_rate'] = schedule
    exec(function_source(TRAINER_SOURCE, 'set_learning_rates'), namespace)
    return namespace['zett_main_learning_rate'], namespace['set_learning_rates']


def calls(tree, name):
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == name]


# ---------------------------------------------------------------------------------------------------------
# Pins


def test_pins_are_online_rls_launcher_and_config():
    assert sha256(online_source('run_online_tokenizer_training.py')) == wrapper.LAUNCHER_SHA256
    assert (FOLDER / 'online-run-config.json').read_bytes() == (NO_POLICY_FOLDER / 'online-run-config.json').read_bytes()
    assert sha256(FOLDER / 'online-run-config.json') == wrapper.REFERENCE_SHA256 == no_policy.REFERENCE_SHA256
    assert REFERENCE['launcher'] == wrapper.LAUNCHER_SHA256 == no_policy.LAUNCHER_SHA256
    assert REFERENCE['sources']['online_tokenizer_training.py'] == sha256(online_source('online_tokenizer_training.py'))
    assert REFERENCE['initial_checkpoint'].startswith('badfeb74') and REFERENCE['initial_student_step'] == 20000
    assert REFERENCE['final_student_step'] == 40000 and REFERENCE['smoke'] is False
    assert wrapper.load_reference() == REFERENCE


def test_the_start_manifest_copy_is_the_published_one():
    text = (FOLDER / 'scratch-start-manifest.json').read_bytes()
    assert sha256(text) == wrapper.START_MANIFEST_SHA256
    assert wrapper.START_MANIFEST_SHA256.startswith('143b853f8c72')
    manifest = json.loads(text)
    assert digest(manifest) == wrapper.manifest_digest(manifest) == wrapper.START_DIGEST
    assert wrapper.START_DIGEST == 'ef61582a643cbbaac76bd7e422767d4a7be67eacffc3261283127c3a423e09e0'
    assert manifest['kind'] == 'full_restart_checkpoint' and manifest['step'] == 0
    assert {name: (row['bytes'], row['sha256']) for name, row in manifest['files'].items()
            if name in wrapper.START_FILES} == wrapper.START_FILES
    # the four files the launcher loads from a start (INITIAL_FILES) are the pinned ones
    tree = ast.parse(online_source('run_online_tokenizer_training.py'))
    initial = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                   and ast.unparse(node.targets[0]) == 'INITIAL_FILES')
    assert set(ast.literal_eval(initial)) == set(wrapper.START_FILES)
    if (NOTES / 'hf-raw-bpb-step-000000-manifest.json').is_file():
        assert (NOTES / 'hf-raw-bpb-step-000000-manifest.json').read_bytes() == text
    assert wrapper.start_manifest_problems(FOLDER.parent / 'no-such-start') == [
        f'{FOLDER.parent / "no-such-start" / "manifest.json"} is missing']


def test_the_warmup_pins_are_the_bundle_manifests():
    files = json.loads(BUNDLE.read_text())['files']
    assert {name: (files['input/' + name]['bytes'], files['input/' + name]['sha256'])
            for name in wrapper.WARMUP_FILES} == wrapper.WARMUP_FILES


def test_a_pinned_manifest_copy_with_another_digest_or_listing_is_refused(tmp_path, monkeypatch):
    listed = json.loads((FOLDER / 'scratch-start-manifest.json').read_text())
    listed['files']['lm.pt']['sha256'] = '0' * 64
    copy = tmp_path / 'scratch-start-manifest.json'
    copy.write_text(json.dumps(listed))
    monkeypatch.setattr(wrapper, 'START_MANIFEST', copy)
    monkeypatch.setattr(wrapper, 'START_MANIFEST_SHA256', sha256(copy))
    problems = ' | '.join(wrapper.start_manifest_problems(tmp_path))
    assert 'does not have the digest' in problems and 'does not list the pinned start files' in problems
    monkeypatch.setattr(wrapper, 'START_DIGEST', digest(listed))
    problems = ' | '.join(wrapper.start_manifest_problems(tmp_path))
    assert 'does not have the digest' not in problems and 'does not list the pinned start files' in problems


def test_a_changed_reference_file_is_refused(tmp_path, monkeypatch):
    changed = tmp_path / 'online-run-config.json'
    changed.write_text(json.dumps(dict(REFERENCE, seed=7)))
    monkeypatch.setattr(wrapper, 'REFERENCE', changed)
    with pytest.raises(ValueError, match='is not Online-RL'):
        wrapper.load_reference()
    for change in (dict(launcher='0' * 64), dict(policy='none')):
        changed.write_text(json.dumps(dict(REFERENCE, **change)))
        monkeypatch.setattr(wrapper, 'REFERENCE_SHA256', sha256(changed))
        with pytest.raises(ValueError, match='does not describe the launcher'):
            wrapper.load_reference()


# ---------------------------------------------------------------------------------------------------------
# The real launcher, online_tokenizer_training.py and the trainer's schedule


def test_the_real_launcher_has_the_places_the_wrapper_replaces():
    tree = ast.parse(online_source('run_online_tokenizer_training.py'))
    top = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    assigned = {ast.unparse(node.targets[0]): node.value for node in tree.body if isinstance(node, ast.Assign)}
    imported = {alias.name for node in tree.body if isinstance(node, ast.ImportFrom) for alias in node.names}
    assert set(wrapper.REQUIRED_NAMES) <= set(top) | set(assigned) | imported
    assert ast.literal_eval(assigned['INITIAL_STEP']) == 20000 == ast.literal_eval(assigned['TOTAL_UPDATES'])
    assert ast.literal_eval(assigned['CHECKPOINT_SHA']) == REFERENCE['initial_checkpoint']
    assert 'JointScorer' in imported and 'atomic_json' in imported
    # no function takes a replaced name as a default argument, so every use reads the module global at call time
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for default in node.args.defaults + node.args.kw_defaults:
                assert not {name.id for name in ast.walk(default) if isinstance(name, ast.Name)} & set(wrapper.REQUIRED_NAMES)
    assert 'digest(manifest) != CHECKPOINT_SHA' in ast.unparse(top['verify_inputs'])
    # 20,000 appears only as the run's length and Uniform's step, and INITIAL_STEP only labels
    numbers = [node for node in ast.walk(tree) if isinstance(node, ast.Constant) and node.value == 20000]
    assert len(numbers) == 2
    uses = [node for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == 'INITIAL_STEP'
            and isinstance(node.ctx, ast.Load)]
    assert len(uses) == 4
    source = ast.unparse(tree)
    assert source.count('student_step=INITIAL_STEP + step') == 2
    assert 'initial_student_step=INITIAL_STEP' in source and 'final_student_step=INITIAL_STEP + TOTAL_UPDATES' in source

    train = top['train']
    body = train.body
    loaded = next(index for index, node in enumerate(body) if 'optimizer.load_state_dict(' in ast.unparse(node))
    assert ast.unparse(body[loaded + 1]) == 'verify_optimizer(scorer, optimizer)'
    assert len(calls(tree, 'verify_optimizer')) == 1
    assert [ast.unparse(node) for node in calls(tree, 'load_trainer')] == ['load_trainer(code)']
    made = calls(tree, 'JointScorer')
    assert [ast.unparse(node) for node in made] == [
        "JointScorer(trainer, args.inputs, latest or args.checkpoint, read(args.inputs / 'recipe.json'))"]
    assert "scorer.update(batch, optimizer, step, reward_callback=reward_ready)" in ast.unparse(train)
    assert "read(config) != identity" in ast.unparse(train) and 'atomic_json(config, identity)' in ast.unparse(train)
    identity = next(node.value for node in ast.walk(train) if isinstance(node, ast.Assign)
                    and ast.unparse(node.targets[0]) == 'identity')
    assert {keyword.arg for keyword in identity.keywords} == set(REFERENCE)
    # the launcher's own optimizer check wants moments for every trained parameter: it refuses the empty start
    assert "state is None or any(" in ast.unparse(top['verify_optimizer'])
    # the policy object is made once, by the module-level name
    assert len(calls(tree, 'PolicyState')) == 1 and len(calls(train, 'PolicyState')) == 1


def test_online_tokenizer_training_sets_the_learning_rate_once_before_any_gradient():
    text = online_source('online_tokenizer_training.py').decode()
    assert [line.strip() for line in text.splitlines()].count(wrapper.OFFSET_LINE) == 1
    tree = ast.parse(text)
    scorer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'JointScorer')
    update = next(node for node in scorer.body if isinstance(node, ast.FunctionDef) and node.name == 'update')
    setting = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
               and node.func.attr == 'set_learning_rates']
    assert len(setting) == 1 and setting[0] in list(ast.walk(update))
    assert ast.unparse(setting[0].func.value) == 'trainer'
    assert [ast.unparse(argument) for argument in setting[0].args] == ['optimizer', '20000 + step - 1']
    assert 'trainer = self.trainer' in [ast.unparse(node) for node in update.body]
    later = [node for node in ast.walk(update) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and node.func.attr in ('zero_grad', 'backward', 'step', 'backward_hypernetwork')]
    assert later and all(node.lineno > setting[0].lineno for node in later)
    numbers = [node for node in ast.walk(tree) if isinstance(node, ast.Constant) and node.value == 20000]
    assert len(numbers) == 1
    for name in ('run_online_tokenizer_training.py', 'online_reward_scoring.py'):
        assert b'set_learning_rates' not in online_source(name)


def test_the_closed_form_is_the_trainers_schedule_at_every_position_of_the_run():
    schedule, set_learning_rates = real_learning_rates()
    for position in range(0, 20001):
        assert wrapper.schedule(position, 6e-5) == schedule(position, 6e-5)
        assert wrapper.schedule(position, 1e-6) == schedule(position, 1e-6)
    assert schedule(0, 6e-5) == 0.0 and schedule(9, 6e-5) == 6e-5 * 9 / 10000
    assert schedule(10000, 6e-5) == 6e-5 and schedule(190000, 6e-5) == pytest.approx(6e-6)
    assert wrapper.nearly(1.0, 1.0 + 1e-13) and wrapper.nearly(0.0, 0.0)
    assert not wrapper.nearly(1.0, 1.0 + 1e-11) and not wrapper.nearly(0.0, 1e-30)
    # Online-RL's update 1 used position 20,000
    assert schedule(20000, 6e-5) == pytest.approx(5.959e-5, rel=1e-4)
    optimizer = types.SimpleNamespace(param_groups=[dict(lr=None) for _ in range(4)])
    assert set_learning_rates(optimizer, 120) == (schedule(120, 6e-5), schedule(120, 1e-6))
    assert [group['lr'] for group in optimizer.param_groups] == [schedule(120, 6e-5)] * 2 + [schedule(120, 1e-6)] * 2
    constants = {node.value for node in ast.walk(ast.parse(function_source(TRAINER_SOURCE, 'set_learning_rates')))
                 if isinstance(node, ast.Constant)}
    assert {6e-5, 1e-6} <= constants
    assert (wrapper.HN_PEAK, wrapper.LM_PEAK) == (6e-5, 1e-6)


# ---------------------------------------------------------------------------------------------------------
# The pieces copied from the no-policy wrapper


@pytest.mark.parametrize('name', ['make_no_policy_state', '_copy', '_same', 'file_sha256', 'trainer_manifest'])
def test_the_copied_functions_equal_the_no_policy_wrappers(name):
    def node(path):
        return next(ast.dump(node) for node in ast.parse(Path(path).read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == name)

    assert node(WRAPPER) == node(no_policy.__file__)


def test_the_copied_strings_equal_the_no_policy_wrappers():
    for name in ('NO_POLICY', 'POLICY_UPDATE', 'LEARNING_POLICY', 'REFERENCE_SHA256', 'LAUNCHER_SHA256', 'CONFIG_NAME'):
        assert getattr(wrapper, name) == getattr(no_policy, name)


# ---------------------------------------------------------------------------------------------------------
# The run's description


SCRATCH = dict(initial_checkpoint=wrapper.START_DIGEST, initial_student_step=0, final_student_step=20000)


def identity(**change):
    """What the launcher describes once the start's names are replaced."""
    return dict(REFERENCE, **dict(SCRATCH, **change))


@pytest.mark.parametrize('mode', ['learning', 'none'])
def test_the_description_is_rewritten_and_turned_back(mode):
    written = wrapper.to_from_scratch(identity(), 'w' * 64, REFERENCE, mode)
    assert written['policy_mode'] == mode and written['from_scratch_wrapper'] == 'w' * 64
    assert written['online_run_config'] == wrapper.REFERENCE_SHA256
    assert written['start'] == wrapper.START and 'positions 0 to 19,999' in written['learning_rate_positions']
    assert written['initial_checkpoint'] == wrapper.START_DIGEST
    assert (written['initial_student_step'], written['final_student_step']) == (0, 20000)
    if mode == 'none':
        assert written['policy'] == wrapper.NO_POLICY and written['policy_update'] == wrapper.POLICY_UPDATE
    else:
        assert written['policy'] == 'direct REINFORCE' and 'policy_update' not in written
    differing = sorted(key for key in set(written) | set(REFERENCE) if written.get(key) != REFERENCE.get(key))
    named = ['final_student_step', 'from_scratch_wrapper', 'initial_checkpoint', 'initial_student_step',
             'learning_rate_positions', 'online_run_config', 'policy_mode', 'start']
    assert differing == sorted(named + (['policy', 'policy_update'] if mode == 'none' else []))
    assert wrapper.from_from_scratch(written, 'w' * 64, mode) == identity()
    smoke = wrapper.to_from_scratch(identity(smoke=True), 'w' * 64, REFERENCE, mode)
    assert wrapper.from_from_scratch(smoke, 'w' * 64, mode) == identity(smoke=True)


@pytest.mark.parametrize('field', sorted(SCRATCH))
def test_each_part_of_the_start_must_be_replaced(field):
    # a launcher whose start was not replaced describes Online-RL's start in these three fields
    with pytest.raises(ValueError, match='more than the start and the policy: ' + field):
        wrapper.to_from_scratch(identity(**{field: REFERENCE[field]}), 'w' * 64, REFERENCE, 'learning')
    with pytest.raises(ValueError, match='final_student_step, initial_checkpoint, initial_student_step'):
        wrapper.to_from_scratch(dict(REFERENCE), 'w' * 64, REFERENCE, 'none')


@pytest.mark.parametrize('change', [dict(seed=7), dict(launcher='0' * 64), dict(weights_every=250), dict(sources={}),
                                    dict(extra=1), dict(policy='something else'), dict(trainer='0' * 64),
                                    dict(panel='0' * 64), dict(milestones=[100]), dict(action_seed=44)])
@pytest.mark.parametrize('mode', ['learning', 'none'])
def test_a_run_that_differs_from_online_rl_in_anything_else_is_refused(change, mode):
    with pytest.raises(ValueError, match='differ from Online-RL in more than the start and the policy') as caught:
        wrapper.to_from_scratch(identity(**change), 'w' * 64, REFERENCE, mode)
    assert next(iter(change)) in str(caught.value)


def test_a_missing_field_or_a_smoke_that_is_not_a_bool_is_refused():
    with pytest.raises(ValueError, match='generator'):
        wrapper.to_from_scratch({key: value for key, value in identity().items() if key != 'generator'},
                                'w' * 64, REFERENCE, 'none')
    with pytest.raises(ValueError, match='smoke'):
        wrapper.to_from_scratch(identity(smoke=0), 'w' * 64, REFERENCE, 'none')
    with pytest.raises(ValueError, match='Unknown policy mode'):
        wrapper.to_from_scratch(identity(), 'w' * 64, REFERENCE, 'frozen')


def test_only_a_folder_this_wrapper_started_in_the_same_mode_is_turned_back():
    learning = wrapper.to_from_scratch(identity(), 'w' * 64, REFERENCE, 'learning')
    frozen = wrapper.to_from_scratch(identity(), 'w' * 64, REFERENCE, 'none')
    with pytest.raises(ValueError, match='not started by the from-scratch wrapper'):
        wrapper.from_from_scratch(dict(REFERENCE), 'w' * 64, 'learning')                 # Online-RL's own folder
    plain_no_policy = no_policy.to_no_policy(dict(REFERENCE), 'w' * 64, REFERENCE)        # the no-policy run's folder
    with pytest.raises(ValueError, match='not started by the from-scratch wrapper'):
        wrapper.from_from_scratch(plain_no_policy, 'w' * 64, 'none')
    with pytest.raises(ValueError, match='started with --policy learning, not --policy none'):
        wrapper.from_from_scratch(learning, 'w' * 64, 'none')
    with pytest.raises(ValueError, match='started with --policy none, not --policy learning'):
        wrapper.from_from_scratch(frozen, 'w' * 64, 'learning')
    with pytest.raises(ValueError, match='different version'):
        wrapper.from_from_scratch(learning, 'v' * 64, 'learning')
    for broken, mode in ((dict(frozen, policy='direct REINFORCE'), 'none'), (dict(frozen, policy_update='often'), 'none'),
                         (dict(learning, policy=wrapper.NO_POLICY), 'learning'),
                         (dict(learning, policy_update=wrapper.POLICY_UPDATE), 'learning')):
        with pytest.raises(ValueError, match='policy fields'):
            wrapper.from_from_scratch(broken, 'w' * 64, mode)
    for broken in (dict(learning, start='from Uniform'), dict(learning, online_run_config='0' * 64),
                   {key: value for key, value in learning.items() if key != 'from_scratch_wrapper'}, [], None):
        with pytest.raises(ValueError, match='not started by the from-scratch wrapper'):
            wrapper.from_from_scratch(broken, 'w' * 64, 'learning')
    # any other field changed by hand is left for the launcher's own comparison to refuse
    assert wrapper.from_from_scratch(dict(learning, seed=7), 'w' * 64, 'learning') != identity()


# ---------------------------------------------------------------------------------------------------------
# The guards, driven in-process through a stand-in launcher module


class Optimizer:
    """Just enough of the launcher's AdamW: four parameter groups and a per-parameter state."""

    def __init__(self, state=None, groups=4, **change):
        decay = [0.01, 0.0, 0.01, 0.0, 0.0]
        self.param_groups = [dict(params=[f'p{index}'], lr=0.0, weight_decay=decay[index], betas=(0.9, 0.95), eps=1e-8)
                             for index in range(groups)]
        for name, values in change.items():
            for group, value in zip(self.param_groups, values):
                group[name] = value
        self.state = dict(state or {})


class LearningPolicy:
    def __init__(self):
        self.model = types.SimpleNamespace(state_dict=lambda: dict(weights=[0.]))
        self.optimizer = types.SimpleNamespace(state_dict=lambda: dict(state={}))
        self.baseline = None

    def observe(self, log_prob, reward_bpb):
        return 0.


def stand_in_module(trainer, position=lambda step: 20000 + step - 1, calls_per_update=1, reported=None):
    """A launcher module with the names the wrapper replaces; its scorer asks for the learning rate as
    online_tokenizer_training.py does, unless told otherwise."""
    module = types.ModuleType('stand_in_launcher')
    module.CHECKPOINT_SHA, module.INITIAL_STEP, module.TOTAL_UPDATES = REFERENCE['initial_checkpoint'], 20000, 20000
    module.PolicyState = LearningPolicy
    module.read = lambda path: json.loads(Path(path).read_text())
    module.atomic_json = lambda path, value: Path(path).write_text(json.dumps(value))
    module.main = lambda: None
    module.load_trainer = lambda code: trainer

    def verify_optimizer(scorer, optimizer):            # the launcher's: every trained parameter has moments
        if any(name not in optimizer.state for group in optimizer.param_groups for name in group['params']):
            raise ValueError('AdamW state does not match the student trainable parameters')

    class JointScorer:
        def __init__(self, trainer, inputs, checkpoint, recipe):
            self.trainer = trainer

        def update(self, batch, optimizer, step, reward_callback=None):
            trainer = self.trainer
            rates = (None, None)
            for _ in range(calls_per_update):
                rates = trainer.set_learning_rates(optimizer, position(step))
            if reported is not None:
                rates = reported(rates)
            return dict(hn_lr=rates[0], lm_lr=rates[1], gap_bpb=0.)

    module.verify_optimizer, module.JointScorer = verify_optimizer, JointScorer
    return module


def trainer_with(schedule=None, set_learning_rates=None):
    real_schedule, real_set = real_learning_rates(schedule)
    return types.SimpleNamespace(zett_main_learning_rate=real_schedule, set_learning_rates=set_learning_rates or real_set)


def started(tmp_path, trainer=None, mode='learning', optimizer=None, checkpoint=None, **launcher):
    """A patched stand-in launcher with its scorer made and its optimizer checked, as the launcher's train() does."""
    module = stand_in_module(trainer or trainer_with(), **launcher)
    run = wrapper.RunState(mode, tmp_path / 'start', tmp_path / 'run', False)
    wrapper.patch(module, mode, run, 'w' * 64, REFERENCE)
    scorer = module.JointScorer(module.load_trainer(None), None, checkpoint or tmp_path / 'start', None)
    optimizer = optimizer or Optimizer()
    module.verify_optimizer(scorer, optimizer)
    return module, run, scorer, optimizer


def test_the_start_pin_and_label_are_replaced_and_the_policy_follows_the_mode(tmp_path):
    for mode in ('learning', 'none'):
        module = stand_in_module(trainer_with())
        wrapper.patch(module, mode, wrapper.RunState(mode, tmp_path, tmp_path / 'run', False), 'w' * 64, REFERENCE)
        assert module.CHECKPOINT_SHA == wrapper.START_DIGEST and module.INITIAL_STEP == 0
        assert module.TOTAL_UPDATES == 20000
        if mode == 'learning':
            assert module.PolicyState is LearningPolicy
        else:
            assert module.PolicyState is not LearningPolicy and issubclass(module.PolicyState, LearningPolicy)
            assert module.PolicyState().observe(None, .05) is None
    # a launcher that does not start from Uniform's step 20,000 as Online-RL did is not patched
    for name, value in (('CHECKPOINT_SHA', '0' * 64), ('INITIAL_STEP', 0), ('TOTAL_UPDATES', 10000)):
        module = stand_in_module(trainer_with())
        setattr(module, name, value)
        with pytest.raises(ValueError, match='does not start from Uniform'):
            wrapper.patch(module, 'none', wrapper.RunState('none', tmp_path, tmp_path, False), 'w' * 64, REFERENCE)
    module = stand_in_module(trainer_with())
    del module.verify_optimizer
    with pytest.raises(ValueError, match='has no verify_optimizer'):
        wrapper.patch(module, 'none', wrapper.RunState('none', tmp_path, tmp_path, False), 'w' * 64, REFERENCE)


def test_updates_1_to_20000_get_positions_0_to_19999(tmp_path, capsys):
    schedule, real_set = real_learning_rates()
    positions = []

    def recording(optimizer, position):
        positions.append(position)
        return real_set(optimizer, position)

    module, run, scorer, optimizer = started(tmp_path, trainer_with(set_learning_rates=recording))
    results = [scorer.update(None, optimizer, step) for step in range(1, 20001)]
    assert positions == list(range(20000))
    assert results[0] == dict(hn_lr=0.0, lm_lr=0.0, gap_bpb=0.)
    assert [(row['hn_lr'], row['lm_lr']) for row in results] == [(schedule(step - 1, 6e-5), schedule(step - 1, 1e-6))
                                                                 for step in range(1, 20001)]
    assert results[119]['hn_lr'] == pytest.approx(7.14e-7) and results[10000]['hn_lr'] == 6e-5
    assert [group['lr'] for group in optimizer.param_groups] == [results[-1]['hn_lr']] * 2 + [results[-1]['lm_lr']] * 2
    assert json.loads(capsys.readouterr().out) == dict(from_scratch_start=dict(optimizer_state_entries=0,
                                                                                group_sizes=[1, 1, 1, 1]))


def test_without_the_wrapper_the_same_launcher_continues_uniforms_schedule(tmp_path):
    # what the shift undoes: the plain call asks for position 20,000 at update 1
    module = stand_in_module(trainer_with())
    scorer = module.JointScorer(module.load_trainer(None), None, tmp_path, None)
    assert scorer.update(None, Optimizer(), 1)['hn_lr'] == pytest.approx(5.959e-5, rel=1e-4)


@pytest.mark.parametrize('step', [1, 5000])
@pytest.mark.parametrize('position', [lambda step: step - 1, lambda step: 20000 + step, lambda step: 20000 + step - 2],
                         ids=['unshifted', 'one-later', 'one-earlier'])
def test_a_launcher_that_passes_another_position_is_refused(tmp_path, position, step):
    module, run, scorer, optimizer = started(tmp_path, position=position)
    with pytest.raises(ValueError, match=rf'is not 20000 \+ update - 1 for update {step},'):
        scorer.update(None, optimizer, step)
    assert [group['lr'] for group in optimizer.param_groups] == [0.0] * 4


def test_a_second_learning_rate_call_or_none_is_refused(tmp_path):
    module, run, scorer, optimizer = started(tmp_path, calls_per_update=2)
    with pytest.raises(ValueError, match='A second learning-rate call in update 3'):
        scorer.update(None, optimizer, 3)
    module, run, scorer, optimizer = started(tmp_path, calls_per_update=0)
    with pytest.raises(ValueError, match='set the learning rates 0 times'):
        scorer.update(None, optimizer, 3)
    # an update that reports other rates than the ones it set
    module, run, scorer, optimizer = started(tmp_path, reported=lambda rates: (rates[0] * 2, rates[1]))
    with pytest.raises(ValueError, match='reports the rates'):
        scorer.update(None, optimizer, 5000)


def test_rates_that_are_not_the_trainers_own_schedule_are_refused(tmp_path):
    _, real_set = real_learning_rates()
    trainer = trainer_with(set_learning_rates=lambda optimizer, position: real_set(optimizer, position + 1))
    module, run, scorer, optimizer = started(tmp_path, trainer)
    with pytest.raises(ValueError, match='not its own schedule at position 0'):
        scorer.update(None, optimizer, 1)


def test_a_first_update_that_does_not_start_at_zero_is_refused(tmp_path):
    schedule, _ = real_learning_rates()
    trainer = trainer_with(schedule=lambda update, peak: schedule(update, peak) + (peak * 1e-9 if update == 0 else 0.))
    module, run, scorer, optimizer = started(tmp_path, trainer)
    with pytest.raises(ValueError, match=r'at update 1, not \(0.0, 0.0\)'):
        scorer.update(None, optimizer, 1)


def test_a_schedule_that_is_not_the_from_scratch_one_is_refused(tmp_path):
    schedule, _ = real_learning_rates()
    trainer = trainer_with(schedule=lambda update, peak: schedule(update, peak * 1.01))
    module, run, scorer, optimizer = started(tmp_path, trainer)
    with pytest.raises(ValueError, match='not the from-scratch schedule'):
        scorer.update(None, optimizer, 5000)


def test_optimizer_groups_with_other_rates_are_refused(tmp_path):
    schedule, _ = real_learning_rates()

    def only_the_hypernetwork(optimizer, position):
        rates = schedule(position, 6e-5), schedule(position, 1e-6)
        for group in optimizer.param_groups[:2]:
            group['lr'] = rates[0]
        return rates

    module, run, scorer, optimizer = started(tmp_path, trainer_with(set_learning_rates=only_the_hypernetwork))
    with pytest.raises(ValueError, match="optimizer's learning rates are"):
        scorer.update(None, optimizer, 5000)
    module, run, scorer, optimizer = started(tmp_path)
    optimizer.param_groups.append(dict(params=['p4'], lr=0.0, weight_decay=0.0, betas=(0.9, 0.95), eps=1e-8))
    with pytest.raises(ValueError, match="optimizer's learning rates are"):
        scorer.update(None, optimizer, 5000)


def test_the_trainer_must_be_shifted_once_and_have_the_two_functions(tmp_path):
    run = wrapper.RunState('learning', tmp_path / 'start', tmp_path / 'run', False)
    trainer = wrapper.shift_learning_rates(trainer_with(), run)
    with pytest.raises(ValueError, match='already shifted'):
        wrapper.shift_learning_rates(trainer, run)
    with pytest.raises(ValueError, match='has no set_learning_rates'):
        wrapper.shift_learning_rates(types.SimpleNamespace(set_learning_rates=trainer.set_learning_rates.original), run)
    # a scorer handed a trainer that did not come through the replaced load_trainer is refused
    module = stand_in_module(trainer_with())
    wrapper.patch(module, 'none', wrapper.RunState('none', tmp_path / 'start', tmp_path / 'run', False), 'w' * 64, REFERENCE)
    with pytest.raises(ValueError, match='were not shifted'):
        module.JointScorer(trainer_with(), None, tmp_path / 'start', None)


def test_the_fresh_start_wants_an_empty_adamw(tmp_path, capsys):
    started(tmp_path)                                    # accepted (the launcher's own check would refuse it)
    module = stand_in_module(trainer_with())
    with pytest.raises(ValueError, match='AdamW state does not match'):
        module.verify_optimizer(None, Optimizer())
    with pytest.raises(ValueError, match='not an empty AdamW: it holds state for 4 parameters'):
        started(tmp_path, optimizer=Optimizer(state={f'p{index}': dict(step=20000) for index in range(4)}))


@pytest.mark.parametrize('optimizer, message', [
    (Optimizer(lr=[1e-5] * 4), 'learning rates are'), (Optimizer(weight_decay=[0.01] * 4), 'weight decays'),
    (Optimizer(betas=[(0.9, 0.999)] * 4), 'betas'), (Optimizer(eps=[1e-6] * 4), 'eps values'),
    (Optimizer(groups=3), '3 parameter groups'), (Optimizer(groups=5), '5 parameter groups')])
def test_a_fresh_optimizer_with_other_settings_is_refused(tmp_path, optimizer, message):
    with pytest.raises(ValueError, match=message):
        started(tmp_path, optimizer=optimizer)


def test_an_update_before_the_optimizer_check_is_refused(tmp_path):
    module = stand_in_module(trainer_with())
    wrapper.patch(module, 'learning', wrapper.RunState('learning', tmp_path / 'start', tmp_path / 'run', False),
                  'w' * 64, REFERENCE)
    with pytest.raises(ValueError, match='before the scorer knew'):
        module.verify_optimizer(None, Optimizer())
    scorer = module.JointScorer(module.load_trainer(None), None, tmp_path / 'start', None)
    with pytest.raises(ValueError, match='before the optimizer was checked'):
        scorer.update(None, Optimizer(), 1)


def test_a_resume_runs_the_launchers_check_and_reads_the_step_counters(tmp_path, capsys):
    restart = tmp_path / 'run' / 'step-000060'
    module, run, scorer, optimizer = started(tmp_path, checkpoint=restart,
                                             optimizer=Optimizer(state={f'p{index}': dict(step=60) for index in range(4)}))
    assert (run.kind, run.resume_step) == ('resume', 60)
    assert json.loads(capsys.readouterr().out) == dict(from_scratch_resume=dict(
        optimizer_state_entries=4, max_step=60, entries_below=0, restart_step=60))
    assert scorer.update(None, optimizer, 61)['hn_lr'] == real_learning_rates()[0](60, 6e-5)
    # a parameter that missed some updates is reported, not refused
    started(tmp_path, checkpoint=restart, optimizer=Optimizer(state=dict(p0=dict(step=59), p1=dict(step=60),
                                                                         p2=dict(step=60), p3=dict(step=60))))
    assert json.loads(capsys.readouterr().out)['from_scratch_resume']['entries_below'] == 1
    # a state that continued Uniform's, or one that has not reached the restart's update
    for steps in (20060, 59):
        with pytest.raises(ValueError, match=f"step counters reach {steps}, not the restart's update 60"):
            started(tmp_path, checkpoint=restart, optimizer=Optimizer(state={f'p{i}': dict(step=steps) for i in range(4)}))
    # the launcher's own check still runs
    with pytest.raises(ValueError, match='AdamW state does not match'):
        started(tmp_path, checkpoint=restart, optimizer=Optimizer(state=dict(p0=dict(step=60))))
    with pytest.raises(ValueError, match='no step counters'):
        started(tmp_path, checkpoint=restart, optimizer=Optimizer(state={f'p{i}': {} for i in range(4)}))


@pytest.mark.parametrize('where', ['elsewhere/step-000060', 'run/step-000000', 'run/latest', 'run', 'elsewhere/start'])
def test_the_scorer_loads_only_the_start_or_a_restart_save_of_the_output_folder(tmp_path, where):
    with pytest.raises(ValueError, match='neither the start'):
        started(tmp_path, checkpoint=tmp_path / where)


# ---------------------------------------------------------------------------------------------------------
# status.json is written over the existing file; every other file keeps the launcher's writer


def launcher_writer():
    """The launcher's atomic_json (package_training_inputs.py as Online-RL used it), run as it is."""
    text = online_source('package_training_inputs.py').decode()
    node = next(node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == 'atomic_json')
    namespace = {'json': json, 'Path': Path}
    exec(ast.get_source_segment(text, node), namespace)
    return namespace['atomic_json']


def patched_writer(tmp_path, mode='learning'):
    """A stand-in launcher whose atomic_json is the launcher's own, patched; returns its atomic_json and the
    (file name, value) pairs that reached the launcher's writer."""
    original, given = launcher_writer(), []

    def recorded(path, value):
        given.append((Path(path).name, value))
        return original(path, value)

    module = stand_in_module(trainer_with())
    module.atomic_json = recorded
    wrapper.patch(module, mode, wrapper.RunState(mode, tmp_path / 'start', tmp_path / 'run', False), 'w' * 64,
                  REFERENCE)
    return module.atomic_json, given


def launcher_bytes(tmp_path, value):
    """What the launcher's own atomic_json writes for this value."""
    folder = tmp_path / 'launcher-writes'
    launcher_writer()(folder / 'status.json', value)
    return (folder / 'status.json').read_bytes()


ROWS = [dict(stage='training', step=step, total=20000, gap_bpb=0.5 / step, note='x' * (300 if step == 2 else 0))
        for step in (1, 2, 3, 4)]


def test_the_first_status_write_creates_the_file_through_the_launchers_writer(tmp_path):
    write, given = patched_writer(tmp_path)
    status = tmp_path / 'run' / 'status.json'
    assert not status.parent.exists()
    write(status, ROWS[0])
    assert status.read_bytes() == launcher_bytes(tmp_path, ROWS[0])
    assert given == [('status.json', ROWS[0])]
    assert sorted(path.name for path in status.parent.iterdir()) == ['status.json']
    # the file it made is the one the next write overwrites
    inode = status.stat().st_ino
    write(status, ROWS[1])
    assert status.stat().st_ino == inode and given == [('status.json', ROWS[0])]


@pytest.mark.skipif(os.name != 'posix' or os.geteuid() == 0, reason='needs folder permissions that bind')
def test_later_status_writes_overwrite_the_same_file_and_make_no_new_one(tmp_path):
    write, given = patched_writer(tmp_path)
    status = tmp_path / 'run' / 'status.json'
    write(status, ROWS[0])
    inode = status.stat().st_ino
    status.parent.chmod(0o500)              # from here on no file can be made or renamed in the folder
    try:
        with pytest.raises(PermissionError):
            launcher_writer()(status, ROWS[1])      # the launcher's own writer needs a new file
        for row in ROWS[1:]:
            write(status, row)
            assert status.stat().st_ino == inode
            assert sorted(path.name for path in status.parent.iterdir()) == ['status.json']
            assert json.loads(status.read_text()) == row
    finally:
        status.parent.chmod(0o700)
    assert given == [('status.json', ROWS[0])]


def test_each_status_write_has_the_launchers_bytes_after_a_longer_and_a_shorter_text(tmp_path):
    write, given = patched_writer(tmp_path)
    status = tmp_path / 'run' / 'status.json'
    sizes = []
    for row in ROWS:
        write(status, row)
        expected = (json.dumps(row, indent=2, sort_keys=True) + '\n').encode()
        assert status.read_bytes() == expected == launcher_bytes(tmp_path, row)
        sizes.append(len(expected))
    assert sizes[1] > sizes[0] and sizes[2] < sizes[1]      # the third write cut a longer file
    assert len(given) == 1


@pytest.mark.parametrize('mode', wrapper.POLICY_MODES)
def test_run_config_and_milestones_keep_the_launchers_writer(tmp_path, mode):
    write, given = patched_writer(tmp_path, mode)
    run = tmp_path / 'run'
    config = identity(smoke=False)
    milestones = dict(milestones=[dict(prefix=2000, winner=dict(tokenizer_sha256='a' * 64))])
    write(run / 'run-config.json', config)
    rewritten = wrapper.to_from_scratch(config, 'w' * 64, REFERENCE, mode)
    write(run / 'status.json', ROWS[0])
    write(run / 'milestones.json', milestones)
    inode = (run / 'milestones.json').stat().st_ino
    write(run / 'status.json', ROWS[1])
    write(run / 'milestones.json', milestones)
    assert given == [('run-config.json', rewritten), ('status.json', ROWS[0]), ('milestones.json', milestones),
                     ('milestones.json', milestones)]
    assert (run / 'milestones.json').stat().st_ino != inode     # replaced by a new file, as the launcher does
    assert (run / 'run-config.json').read_bytes() == (json.dumps(rewritten, indent=2, sort_keys=True) + '\n').encode()


@pytest.mark.skipif(os.name != 'posix' or os.geteuid() == 0, reason='needs file permissions that bind')
def test_a_status_file_that_cannot_be_overwritten_goes_to_the_launchers_writer(tmp_path):
    write, given = patched_writer(tmp_path)
    status = tmp_path / 'run' / 'status.json'
    write(status, ROWS[1])
    write(status, ROWS[2])                  # overwritten in place: not given to the launcher's writer
    status.chmod(0o400)                     # opening it for writing raises PermissionError, an OSError
    write(status, ROWS[0])
    assert given == [('status.json', ROWS[1]), ('status.json', ROWS[0])]
    assert status.read_bytes() == launcher_bytes(tmp_path, ROWS[0])
    assert sorted(path.name for path in status.parent.iterdir()) == ['status.json']


def test_an_error_during_the_overwrite_goes_to_the_launchers_writer(tmp_path, monkeypatch):
    write, given = patched_writer(tmp_path)
    status = tmp_path / 'run' / 'status.json'
    write(status, ROWS[1])
    write(status, ROWS[2])
    opened = []

    def failing_open(self, mode='r', *args, **kwargs):
        if mode == 'r+b':
            opened.append(self.name)
            raise OSError(5, 'Input/output error')
        return open(self, mode, *args, **kwargs)

    monkeypatch.setattr(wrapper.Path, 'open', failing_open)
    write(status, ROWS[3])
    monkeypatch.undo()
    assert opened == ['status.json']
    assert given == [('status.json', ROWS[1]), ('status.json', ROWS[3])]
    assert status.read_bytes() == launcher_bytes(tmp_path, ROWS[3])


# ---------------------------------------------------------------------------------------------------------
# A stand-in launcher with the real one's control flow, run through a copy of the wrapper


SIBLING = "MARK = 'the module next to the launcher'\n"
DECOY = "raise ImportError('the module next to the wrapper was imported in place of the launcher\\'s')\n"
WRAPPER_ONLY = "raise ImportError('a module only the wrapper\\'s folder holds was imported by the launcher')\n"
STAND_IN = textwrap.dedent('''
    """Stand-in for scripts/run_online_tokenizer_training.py: the real one's control flow without torch."""
    import argparse
    import hashlib
    import importlib.util
    import json
    from pathlib import Path
    import random
    import sys

    import stand_in_sibling
    from online_tokenizer_training import JointScorer
    try:
        import stand_in_wrapper_only    # only next to the wrapper: a plain launcher run cannot import it
    except ModuleNotFoundError:
        pass

    TOTAL_UPDATES = 20000
    INITIAL_STEP = 20000
    CHECKPOINT_SHA = 'UNIFORM_DIGEST'
    INITIAL_FILES = ('lm.pt', 'hypernet/config.json', 'hypernet/model.safetensors', 'optimizer.pt')


    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


    def read(path):
        return json.loads(Path(path).read_text())


    def atomic_json(path, value):
        Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + '\\n')


    def verify_inputs(inputs, checkpoint):
        manifest = read(checkpoint / 'manifest.json')
        if digest(manifest) != CHECKPOINT_SHA:
            raise ValueError('Expected the original Uniform 20k checkpoint manifest')
        for name in INITIAL_FILES:
            if hashlib.sha256((checkpoint / name).read_bytes()).hexdigest() != manifest['files'][name]['sha256']:
                raise ValueError(f'Artifact checksum mismatch: {checkpoint / name}')


    def load_trainer(code):
        sys.path[:0] = [str(code), str(code / 'scripts')]
        spec = importlib.util.spec_from_file_location('direct_joint_base', code / 'scripts/train_joint_smollm_input.py')
        trainer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(trainer)
        return trainer


    class Model:
        def __init__(self):
            self.values = dict(preference=[0.])

        def state_dict(self):
            return {name: list(value) for name, value in self.values.items()}

        def load_state_dict(self, state):
            self.values = {name: list(value) for name, value in state.items()}


    class PolicyOptimizer:
        def __init__(self):
            self.state = {}

        def state_dict(self):
            return dict(state=dict(self.state))

        def load_state_dict(self, state):
            self.state = dict(state['state'])


    class PolicyState:
        def __init__(self):
            self.model = Model()
            self.optimizer = PolicyOptimizer()
            self.baseline = None
            self.seed_rng = random.Random(45)

        def observe(self, log_prob, reward_bpb):
            advantage = 0. if self.baseline is None else reward_bpb - self.baseline
            self.model.values['preference'][0] += advantage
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


    def draw(policy):
        return dict(seed=policy.seed_rng.getrandbits(64), preference=policy.model.values['preference'][0])


    def verify_optimizer(scorer, optimizer):
        for parameter in scorer.params:
            if parameter not in optimizer.state:
                raise ValueError('AdamW state does not match the student trainable parameters')


    def report(output, stage, step, **fields):
        row = dict(stage=stage, step=step, total=TOTAL_UPDATES, **fields)
        atomic_json(output / 'status.json', row)
        with (output / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\\n')


    def train(args, code):
        output = args.output
        identity = dict(read(Path(__file__).with_name('identity.json')), initial_checkpoint=CHECKPOINT_SHA,
                        initial_student_step=INITIAL_STEP, final_student_step=INITIAL_STEP + TOTAL_UPDATES,
                        smoke=args.smoke)
        config = output / 'run-config.json'
        if args.resume:
            if not config.is_file() or read(config) != identity:
                raise ValueError('Run configuration differs from the original')
        else:
            atomic_json(config, identity)
        latest = max((p for p in output.glob('step-*') if (p / 'state.json').is_file()), default=None)
        state = read(latest / 'state.json') if latest else None
        start = state['step'] if state else 0
        if start >= args.stop_after:
            raise ValueError('The requested update has already been committed')
        report(output, 'Loading Uniform student and optimizer', start)
        trainer = load_trainer(code)
        scorer = JointScorer(trainer, args.inputs, latest or args.checkpoint, read(args.inputs / 'recipe.json'))
        optimizer = trainer.AdamW(trainer.make_optimizer_groups('hn', 0.) + trainer.make_optimizer_groups('lm', 0.),
                                  betas=(.9, .95), eps=1e-8)
        optimizer.load_state_dict(read((latest or args.checkpoint) / 'optimizer.pt'))
        verify_optimizer(scorer, optimizer)
        policy = PolicyState()
        if state:
            policy.restore(state['bandit'])
        for step in range(start + 1, args.stop_after + 1):
            settings = draw(policy)
            advantage = None

            def reward_ready(gap_bpb):
                nonlocal advantage
                advantage = None if args.smoke else policy.observe(None, gap_bpb)

            trained = scorer.update(settings, optimizer, step, reward_callback=reward_ready)
            result = dict(step=step, student_step=INITIAL_STEP + step, settings=settings, sibling=stand_in_sibling.MARK,
                          policy_advantage_bpb=advantage, **trained)
            report(output, 'train', step, result=result)
        if not args.smoke:
            folder = output / f'step-{step:06d}'
            folder.mkdir()
            atomic_json(folder / 'optimizer.pt', optimizer.state_dict())
            atomic_json(folder / 'policy.json', policy.weights_dict())
            atomic_json(folder / 'state.json', dict(step=step, bandit=policy.state_dict()))
        report(output, 'complete' if args.smoke or step == TOTAL_UPDATES else 'stopped', step)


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
        if args.smoke and args.resume:
            parser.error('--smoke needs a fresh output directory')
        if args.smoke:
            args.stop_after = 1
        if not 1 <= args.stop_after <= TOTAL_UPDATES:
            parser.error(f'--stop-after must be between 1 and {TOTAL_UPDATES}')
        verify_inputs(args.inputs, args.checkpoint)
        code = Path(__file__).resolve().parents[1] / 'trainer'
        if args.prepare_only:
            print(json.dumps(dict(stage='ready', checkpoint_sha256=CHECKPOINT_SHA)))
            return
        args.output.mkdir(parents=True, exist_ok=True)
        if not args.resume and any(args.output.iterdir()):
            parser.error('Choose an empty output directory or use --resume')
        try:
            train(args, code)
        except Exception as exc:
            report(args.output, 'failed', 0, error=str(exc))
            raise


    if __name__ == '__main__':
        main()
''').lstrip()

STAND_IN_SCORER = textwrap.dedent('''
    """Stand-in for scripts/online_tokenizer_training.py: the learning-rate call as Online-RL makes it."""


    class JointScorer:
        def __init__(self, trainer, inputs, checkpoint, recipe):
            self.trainer = trainer
            self.params = ['hn.weight', 'hn.bias', 'lm.weight', 'lm.bias']

        def update(self, batch, optimizer, step, reward_callback=None):
            trainer = self.trainer
            hn_lr, lm_lr = trainer.set_learning_rates(optimizer, 20000 + step - 1)
            optimizer.zero_grad(set_to_none=True)
            gap_bpb = (batch['seed'] % 1000) / 10000
            if reward_callback is not None:
                reward_callback(gap_bpb)
            optimizer.step()
            return dict(gap_bpb=gap_bpb, hn_lr=hn_lr, lm_lr=lm_lr)
''').lstrip()

STAND_IN_TRAINER = textwrap.dedent('''
    """Stand-in for the staged trainer: its real learning-rate functions and an AdamW without torch."""
    import math


    def make_optimizer_groups(module, learning_rate):
        return [dict(params=[module + '.weight'], lr=learning_rate, weight_decay=0.01),
                dict(params=[module + '.bias'], lr=learning_rate, weight_decay=0.0)]


    class AdamW:
        def __init__(self, groups, betas, eps):
            self.param_groups = [dict(group, betas=betas, eps=eps) for group in groups]
            self.state = {}

        def names(self):
            return [name for group in self.param_groups for name in group['params']]

        def load_state_dict(self, saved):
            if [len(group['params']) for group in saved['param_groups']] != [len(group['params']) for group in self.param_groups]:
                raise ValueError("loaded state dict contains a parameter group that doesn't match the optimizer's")
            for group, stored in zip(self.param_groups, saved['param_groups']):
                group.update({key: tuple(value) if key == 'betas' else value for key, value in stored.items()
                              if key != 'params'})
            names = self.names()
            self.state = {names[int(index)]: dict(entry) for index, entry in saved['state'].items()}

        def state_dict(self):
            index = {name: number for number, name in enumerate(self.names())}
            return dict(state={str(index[name]): entry for name, entry in self.state.items()},
                        param_groups=[dict({key: value for key, value in group.items() if key != 'params'},
                                           params=[index[name] for name in group['params']])
                                      for group in self.param_groups])

        def zero_grad(self, set_to_none=True):
            pass

        def step(self):
            for name in self.names():
                entry = self.state.setdefault(name, dict(step=0, exp_avg=0., exp_avg_sq=0.))
                entry['step'] += 1
''').lstrip()

STAGING = textwrap.dedent('''
    """Stand-in for scripts/run_raw_bpb_training.py: only what the preflight uses."""
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]


    def source_files():
        return {'scripts/train.py': ROOT / 'runtime' / 'train.py', 'hf_hypernet/model.py': ROOT / 'runtime' / 'model.py'}
''').lstrip()


def optimizer_file(state_step=None):
    groups = [dict(lr=0.0, weight_decay=decay, betas=[0.9, 0.95], eps=1e-8, params=[index])
              for index, decay in enumerate((0.01, 0.0, 0.01, 0.0))]
    state = {} if state_step is None else {str(index): dict(step=state_step, exp_avg=0., exp_avg_sq=0.) for index in range(4)}
    return json.dumps(dict(state=state, param_groups=groups))


def checkpoint_folder(folder, step, optimizer):
    """A start-like folder: the four files the launcher loads and a manifest listing them."""
    contents = {'lm.pt': f'lm at {step}', 'hypernet/config.json': '{"hn_n_extra_tokens": 22}',
                'hypernet/model.safetensors': f'hypernetwork at {step}', 'optimizer.pt': optimizer}
    files = {}
    for name, text in contents.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
        files[name] = dict(bytes=len(text.encode()), sha256=sha256(text.encode()))
    manifest = json.dumps(dict(files=files, kind='full_restart_checkpoint', step=step), indent=2, sort_keys=True) + '\n'
    (folder / 'manifest.json').write_text(manifest)
    return files


class Bench:
    """A stand-in clone, start, Uniform checkpoint and inputs, and a copy of the wrapper pinned to them."""

    def __init__(self, tmp):
        self.tmp = tmp
        scripts = tmp / 'clone' / 'scripts'
        scripts.mkdir(parents=True)
        uniform_files = checkpoint_folder(tmp / 'uniform', 20000, optimizer_file(state_step=20000))
        assert uniform_files
        self.uniform_digest = digest(json.loads((tmp / 'uniform' / 'manifest.json').read_text()))
        self.launcher = scripts / 'run_online_tokenizer_training.py'
        self.launcher.write_text(STAND_IN.replace('UNIFORM_DIGEST', self.uniform_digest))
        (scripts / 'stand_in_sibling.py').write_text(SIBLING)
        for name in REFERENCE['sources']:
            (scripts / name).write_text(f'# stand-in for {name}\n')
        self.scorer = scripts / 'online_tokenizer_training.py'
        self.scorer.write_text(STAND_IN_SCORER)
        trainer = tmp / 'clone' / 'trainer' / 'scripts'
        trainer.mkdir(parents=True)
        (trainer / 'train_joint_smollm_input.py').write_text(
            STAND_IN_TRAINER + '\n\n' + function_source(SCHEDULE_SOURCE, 'zett_main_learning_rate') + '\n\n\n'
            + function_source(TRAINER_SOURCE, 'set_learning_rates') + '\n')
        generator = tmp / 'site' / 'anytok_online'
        generator.mkdir(parents=True)
        (generator / '__init__.py').write_text('from . import anytok_online_native\n')
        (generator / 'anytok_online_native.py').write_text('NATIVE = True\n')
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
                         generator=[sha256(generator / '__init__.py'), sha256(generator / 'anytok_online_native.py')],
                         initial_checkpoint=self.uniform_digest)
        (scripts / 'identity.json').write_text(json.dumps(reference))
        # the start, the inputs and the warm-up
        self.start = tmp / 'start'
        start_files = checkpoint_folder(self.start, 0, optimizer_file())
        start_manifest = (self.start / 'manifest.json').read_bytes()
        self.start_digest = digest(json.loads(start_manifest))
        self.inputs = tmp / 'input'
        (self.inputs / 'warmup').mkdir(parents=True)
        (self.inputs / 'recipe.json').write_text('{}\n')
        (self.inputs / 'warmup' / 'config.json').write_text('{"warm": true}\n')
        (self.inputs / 'warmup' / 'model.safetensors').write_text('warm weights\n')
        # the wrapper's folder: a decoy sibling, the reference, the start manifest and the pinned copies
        home = tmp / 'wrapper'
        home.mkdir()
        (home / 'stand_in_sibling.py').write_text(DECOY)
        (home / 'stand_in_wrapper_only.py').write_text(WRAPPER_ONLY)
        reference_text = json.dumps(reference, indent=2, sort_keys=True) + '\n'
        (home / 'online-run-config.json').write_text(reference_text)
        (home / 'scratch-start-manifest.json').write_bytes(start_manifest)
        source = WRAPPER.read_text()
        replacements = [(f"'{wrapper.LAUNCHER_SHA256}'", f"'{sha256(self.launcher)}'"),
                        (f"'{wrapper.REFERENCE_SHA256}'", f"'{sha256(reference_text.encode())}'"),
                        (f"'{wrapper.START_MANIFEST_SHA256}'", f"'{sha256(start_manifest)}'"),
                        (f"'{wrapper.START_DIGEST}'", f"'{self.start_digest}'")]
        for name, (size, value) in wrapper.START_FILES.items():
            replacements.append((f"({size}, '{value}')", f"({start_files[name]['bytes']}, '{start_files[name]['sha256']}')"))
        for name, (size, value) in wrapper.WARMUP_FILES.items():
            path = self.inputs / name
            replacements.append((f"({size}, '{value}')", f"({path.stat().st_size}, '{sha256(path)}')"))
        for old, new in replacements:
            assert source.count(old) == 1, old
            source = source.replace(old, new)
        self.wrapper = home / 'run_online_from_scratch.py'
        self.wrapper.write_text(source)
        shutil.copy(CHECK, home / 'check_scratch_start.py')
        self.check = home / 'check_scratch_start.py'
        self.reference = reference

    def arguments(self, output, *extra, checkpoint=None):
        return ['--inputs', str(self.inputs), '--checkpoint', str(checkpoint or self.start), '--output', str(output),
                *map(str, extra)]

    def run(self, command, environment=None):
        return subprocess.run([sys.executable, '-B', *map(str, command)], capture_output=True, text=True, cwd=self.tmp,
                              env=dict(os.environ, PYTHONPATH=str(self.tmp / 'site'), **(environment or {})))

    def wrapped(self, output, *extra, policy='none', launcher=None, checkpoint=None):
        options = ['--policy', policy] if policy else []
        return self.run([self.wrapper, '--launcher', launcher or self.launcher, *options,
                         *self.arguments(output, *extra, checkpoint=checkpoint)])

    def plain(self, output, *extra, checkpoint=None):
        return self.run([self.launcher, *self.arguments(output, *extra, checkpoint=checkpoint or self.tmp / 'uniform')])

    def preflight(self, *extra, policy='none', launcher=None):
        return self.run([self.wrapper, '--preflight', '--launcher', launcher or self.launcher, '--policy', policy,
                         *map(str, extra)])


def rows(output):
    return [json.loads(line) for line in (output / 'events.jsonl').read_text().splitlines()]


def trained(output):
    return [row['result'] for row in rows(output) if row['stage'] == 'train']


def listing(folder):
    return {str(path.relative_to(folder)): sha256(path) for path in sorted(folder.rglob('*')) if path.is_file()}


def lines(done):
    return [json.loads(line) for line in done.stdout.splitlines() if line.startswith('{')]


@pytest.mark.parametrize('mode', ['learning', 'none'])
def test_a_fresh_start_a_stop_and_a_resume_in_each_mode(tmp_path, mode):
    bench = Bench(tmp_path)
    schedule, _ = real_learning_rates()
    output = tmp_path / 'run'
    first = bench.wrapped(output, '--stop-after', '60', policy=mode)
    assert first.returncode == 0, first.stderr
    said = lines(first)
    assert said[0] == dict(from_scratch_wrapper=sha256(bench.wrapper), launcher=sha256(bench.launcher),
                           policy_mode=mode, start=bench.start_digest)
    assert said[1] == dict(from_scratch_start=dict(optimizer_state_entries=0, group_sizes=[1, 1, 1, 1]))
    second = bench.wrapped(output, '--resume', '--stop-after', '120', policy=mode)
    assert second.returncode == 0, second.stderr
    assert lines(second)[1] == dict(from_scratch_resume=dict(optimizer_state_entries=4, max_step=60, entries_below=0,
                                                             restart_step=60))
    results = trained(output)
    assert [row['step'] for row in results] == list(range(1, 121))
    assert [row['student_step'] for row in results] == list(range(1, 121))
    assert [(row['hn_lr'], row['lm_lr']) for row in results] == [(schedule(step - 1, 6e-5), schedule(step - 1, 1e-6))
                                                                 for step in range(1, 121)]
    assert results[0]['hn_lr'] == 0.0 and results[-1]['hn_lr'] == pytest.approx(7.14e-7)
    assert {row['sibling'] for row in results} == {'the module next to the launcher'}
    assert json.loads((output / 'status.json').read_text())['stage'] == 'stopped'
    config = json.loads((output / 'run-config.json').read_text())
    assert config['policy_mode'] == mode and config['initial_checkpoint'] == bench.start_digest
    assert (config['initial_student_step'], config['final_student_step']) == (0, 20000)
    saved = json.loads((output / 'step-000120' / 'optimizer.pt').read_text())
    assert {entry['step'] for entry in saved['state'].values()} == {120}
    policy = json.loads((output / 'step-000120' / 'policy.json').read_text())
    advantages = [row['policy_advantage_bpb'] for row in results]
    if mode == 'none':
        assert advantages == [None] * 120 and policy == dict(preference=[0.])
        assert config['policy'] == wrapper.NO_POLICY
    else:
        assert advantages[0] == 0. and all(isinstance(value, float) for value in advantages)
        assert policy['preference'][0] != 0.
        assert config['policy'] == 'direct REINFORCE' and 'policy_update' not in config
    # one uninterrupted run gives the same rows
    whole = bench.wrapped(tmp_path / 'whole', '--stop-after', '120', policy=mode)
    assert whole.returncode == 0, whole.stderr
    assert trained(tmp_path / 'whole') == results


def test_the_two_modes_agree_until_the_learning_policy_first_moves(tmp_path):
    bench = Bench(tmp_path)
    for mode in ('learning', 'none'):
        done = bench.wrapped(tmp_path / mode, '--stop-after', '5', policy=mode)
        assert done.returncode == 0, done.stderr
    learning, frozen = trained(tmp_path / 'learning'), trained(tmp_path / 'none')
    differing = [row['step'] for row, other in zip(learning, frozen) if row['settings'] != other['settings']]
    assert differing[0] == 3
    without = lambda row: {key: value for key, value in row.items() if key != 'policy_advantage_bpb'}
    assert [without(row) for row in learning[:2]] == [without(row) for row in frozen[:2]]
    assert learning[0]['policy_advantage_bpb'] == 0. and learning[1]['policy_advantage_bpb'] != 0.
    seeds = random.Random(45)
    assert [row['settings']['seed'] for row in frozen] == [seeds.getrandbits(64) for _ in range(5)]
    assert [row['settings']['seed'] for row in learning] == [row['settings']['seed'] for row in frozen]


def test_a_recover_with_no_restart_save_starts_again_from_the_start(tmp_path):
    bench = Bench(tmp_path)
    assert bench.wrapped(tmp_path / 'first', '--stop-after', '5', policy='learning').returncode == 0
    (tmp_path / 'again').mkdir()
    shutil.copy(tmp_path / 'first' / 'run-config.json', tmp_path / 'again' / 'run-config.json')
    done = bench.wrapped(tmp_path / 'again', '--resume', '--stop-after', '5', policy='learning')
    assert done.returncode == 0, done.stderr
    assert 'from_scratch_start' in lines(done)[1]
    assert trained(tmp_path / 'again') == trained(tmp_path / 'first')


def test_uniforms_checkpoint_is_refused_and_the_plain_launcher_refuses_the_start(tmp_path):
    bench = Bench(tmp_path)
    refused = bench.wrapped(tmp_path / 'run', '--stop-after', '5', checkpoint=tmp_path / 'uniform')
    assert refused.returncode != 0 and 'Expected the original Uniform 20k checkpoint manifest' in refused.stderr
    assert not (tmp_path / 'run').exists()
    plain = bench.plain(tmp_path / 'plain', '--stop-after', '5', checkpoint=bench.start)
    assert plain.returncode != 0 and 'Expected the original Uniform 20k checkpoint manifest' in plain.stderr
    # the plain launcher from Uniform's step 20,000 works and continues its schedule
    plain = bench.plain(tmp_path / 'plain', '--stop-after', '2')
    assert plain.returncode == 0, plain.stderr
    assert trained(tmp_path / 'plain')[0]['hn_lr'] == pytest.approx(5.959e-5, rel=1e-4)


@pytest.mark.parametrize('flag', ['--resume', '--res'])
def test_the_wrapper_resumes_only_its_own_folders_in_the_same_mode_and_leaves_others_untouched(tmp_path, flag):
    bench = Bench(tmp_path)
    plain = tmp_path / 'plain'
    assert bench.plain(plain, '--stop-after', '5').returncode == 0
    frozen = tmp_path / 'frozen'
    assert bench.wrapped(frozen, '--stop-after', '5', policy='none').returncode == 0
    no_policy_folder = tmp_path / 'no-policy'
    no_policy_folder.mkdir()
    (no_policy_folder / 'run-config.json').write_text(json.dumps(no_policy.to_no_policy(dict(bench.reference), 'w' * 64,
                                                                                        bench.reference)))
    for folder, policy, message in ((plain, 'none', 'not started by the from-scratch wrapper'),
                                    (no_policy_folder, 'none', 'not started by the from-scratch wrapper'),
                                    (frozen, 'learning', 'started with --policy none, not --policy learning')):
        before = listing(folder)
        refused = bench.wrapped(folder, flag, '--stop-after', '10', policy=policy)
        assert refused.returncode != 0 and message in refused.stderr and 'from-scratch wrapper:' in refused.stderr
        assert listing(folder) == before
    # the plain launcher refuses to resume a folder of this wrapper
    refused = bench.plain(frozen, '--resume', '--stop-after', '10')
    assert refused.returncode != 0 and 'Run configuration differs from the original' in refused.stderr
    assert len(trained(frozen)) == 5
    # a config edited by hand is refused by the launcher's own comparison
    config = frozen / 'run-config.json'
    config.write_text(json.dumps(dict(json.loads(config.read_text()), seed=7)))
    refused = bench.wrapped(frozen, '--resume', '--stop-after', '10', policy='none')
    assert refused.returncode != 0 and 'Run configuration differs from the original' in refused.stderr


def test_refusals_before_the_launcher_touches_anything(tmp_path):
    bench = Bench(tmp_path)
    other = bench.launcher.with_name('other_launcher.py')
    other.write_text(STAND_IN + '\n# one more line\n')
    refused = bench.wrapped(tmp_path / 'run', '--stop-after', '5', launcher=other)
    assert refused.returncode != 0 and 'is not the launcher Online-RL used' in refused.stderr
    refused = bench.wrapped(tmp_path / 'run', '--stop-after', '5', policy=None)
    assert refused.returncode == 2 and '--policy' in refused.stderr
    refused = bench.wrapped(tmp_path / 'run', '--stop-after', '5', policy='frozen')
    assert refused.returncode == 2
    refused = bench.wrapped(tmp_path / 'absent', '--resume', '--stop-after', '5')
    assert refused.returncode != 0 and 'Nothing to resume' in refused.stderr
    refused = bench.wrapped(tmp_path / 'run', '--staged', bench.work)
    assert refused.returncode == 2
    assert not (tmp_path / 'run').exists() and not (tmp_path / 'absent').exists()
    # the start inside the output folder, and a step-0 save in the output folder
    inside = tmp_path / 'outer'
    shutil.copytree(bench.start, inside / 'start')
    refused = bench.wrapped(inside, '--stop-after', '5', checkpoint=inside / 'start')
    assert refused.returncode != 0 and 'is inside the output folder' in refused.stderr
    holder = tmp_path / 'holder'
    shutil.copytree(bench.start, holder / 'step-000000')
    before = listing(holder)
    refused = bench.wrapped(holder, '--resume', '--stop-after', '5')
    assert refused.returncode != 0 and 'step-000000 exists' in refused.stderr
    assert listing(holder) == before


@pytest.mark.parametrize('change', ['missing', 'twice', 'shifted'])
def test_a_learning_rate_line_other_than_online_rls_is_refused_before_anything_is_written(tmp_path, change):
    bench = Bench(tmp_path)
    text = bench.scorer.read_text()
    line = '        ' + wrapper.OFFSET_LINE + '\n'
    assert text.count(line) == 1
    text = {'missing': text.replace(line, '        hn_lr, lm_lr = trainer.set_learning_rates(optimizer, step - 1)\n'),
            'twice': text.replace(line, line + line), 'shifted': text.replace('20000 + step - 1', '20001 + step - 1')}[change]
    bench.scorer.write_text(text)
    refused = bench.wrapped(tmp_path / 'run', '--stop-after', '5')
    assert refused.returncode != 0 and 'from-scratch wrapper:' in refused.stderr
    assert ('2 times, not once' if change == 'twice' else '0 times, not once') in refused.stderr
    assert not (tmp_path / 'run').exists()


def test_a_scorer_file_that_is_not_online_rls_is_refused(tmp_path):
    bench = Bench(tmp_path)
    bench.scorer.write_text(bench.scorer.read_text() + '\n# changed\n')
    refused = bench.wrapped(tmp_path / 'run', '--stop-after', '5')
    assert refused.returncode != 0 and 'is not the file Online-RL used' in refused.stderr
    assert not (tmp_path / 'run').exists()


def test_a_run_that_differs_from_online_rl_writes_no_config(tmp_path):
    bench = Bench(tmp_path)
    identity_file = bench.launcher.with_name('identity.json')
    identity_file.write_text(json.dumps(dict(bench.reference, seed=7)))
    refused = bench.wrapped(tmp_path / 'run', '--stop-after', '5')
    assert refused.returncode != 0
    assert 'differ from Online-RL in more than the start and the policy: seed' in refused.stderr
    # the launcher records its failure, as it does for every refusal inside its train(), and trains nothing
    assert not (tmp_path / 'run' / 'run-config.json').exists()
    assert [row['stage'] for row in rows(tmp_path / 'run')] == ['failed']


def test_a_smoke_test_and_a_preparation_pass_through(tmp_path):
    bench = Bench(tmp_path)
    done = bench.wrapped(tmp_path / 'smoke', '--smoke', policy='learning')
    assert done.returncode == 0, done.stderr
    config = json.loads((tmp_path / 'smoke' / 'run-config.json').read_text())
    assert config['smoke'] is True and config['policy_mode'] == 'learning'
    assert trained(tmp_path / 'smoke')[0]['policy_advantage_bpb'] is None
    ready = bench.wrapped(tmp_path / 'never', '--prepare-only')
    assert ready.returncode == 0, ready.stderr
    assert lines(ready)[-1] == dict(stage='ready', checkpoint_sha256=bench.start_digest)
    assert not (tmp_path / 'never').exists()


# ---------------------------------------------------------------------------------------------------------
# The preflight


@pytest.mark.parametrize('mode', ['learning', 'none'])
def test_preflight_passes_prints_the_run_description_and_writes_nothing(tmp_path, mode):
    bench = Bench(tmp_path)
    before = listing(tmp_path)
    done = bench.preflight('--start', bench.start, '--inputs', bench.inputs, '--staged', bench.work, policy=mode)
    assert done.returncode == 0, done.stdout + done.stderr
    answer = json.loads(done.stdout)
    assert answer['preflight'] == 'passed' and answer['problems'] == [] and answer['policy_mode'] == mode
    assert answer['staged_trainer'] == str(bench.staged) and answer['staged_trainer_present'] is True
    expected = answer['expected_run_config']
    assert expected['initial_checkpoint'] == bench.start_digest and expected['smoke'] is False
    assert (expected['initial_student_step'], expected['final_student_step'], expected['policy_mode']) == (0, 20000, mode)
    assert expected['from_scratch_wrapper'] == sha256(bench.wrapper)
    assert expected['policy'] == (wrapper.NO_POLICY if mode == 'none' else 'direct REINFORCE')
    assert listing(tmp_path) == before
    done = bench.preflight('--start', bench.start, '--inputs', bench.inputs, '--staged', tmp_path / 'empty', policy=mode)
    assert done.returncode == 0 and json.loads(done.stdout)['staged_trainer_present'] is False


def test_preflight_names_each_thing_that_differs(tmp_path):
    bench = Bench(tmp_path)

    def problems():
        done = bench.preflight('--start', bench.start, '--inputs', bench.inputs, '--staged', bench.work)
        assert done.returncode == 1, done.stdout + done.stderr
        return ' | '.join(json.loads(done.stdout)['problems'])

    def changed(path, text, message):
        original = path.read_bytes()
        path.write_text(text)
        assert message in problems()
        path.write_bytes(original)

    manifest = bench.start / 'manifest.json'
    changed(manifest, manifest.read_text() + '\n', 'is not byte-equal to scratch-start-manifest.json')
    changed(bench.start / 'lm.pt', 'lm at 1', 'lm.pt does not have the pinned SHA-256')
    changed(bench.start / 'optimizer.pt', optimizer_file(state_step=1), 'optimizer.pt has')
    changed(bench.inputs / 'warmup' / 'model.safetensors', 'warm weights!\n', 'model.safetensors has')
    changed(bench.inputs / 'warmup' / 'config.json', '{"warm": True}\n', 'config.json does not have the pinned SHA-256')
    changed(bench.wrapper.with_name('scratch-start-manifest.json'), '{}', 'is not the published manifest')
    changed(bench.scorer, STAND_IN_SCORER.replace('20000 + step - 1', 'step - 1'), '0 times, not once')
    changed(bench.staged / 'scripts' / 'train.py', '# edited\n', 'were modified: scripts/train.py')
    other_source = next(name for name in sorted(REFERENCE['sources']) if name != 'online_tokenizer_training.py')
    changed(bench.launcher.with_name(other_source), '# edited\n', f'{other_source} next to the launcher is not the file')
    changed(tmp_path / 'site' / 'anytok_online' / 'anytok_online_native.py', 'NATIVE = False\n',
            'the tokenizer generator in this Python environment is not the one Online-RL used')
    changed(bench.runtime / 'train.py', '# another trainer\n', "the trainer's files in the clone are not the ones")
    assert bench.preflight('--start', bench.start, '--inputs', bench.inputs, '--staged', bench.work).returncode == 0
    (bench.inputs / 'warmup' / 'config.json').rename(tmp_path / 'moved-config.json')
    assert 'warmup/config.json is missing' in problems()
    (tmp_path / 'moved-config.json').rename(bench.inputs / 'warmup' / 'config.json')
    other = bench.launcher.with_name('other_launcher.py')
    other.write_text(STAND_IN + '\n# one more line\n')
    done = bench.preflight('--start', bench.start, '--inputs', bench.inputs, launcher=other)
    assert done.returncode == 1 and 'is not the launcher Online-RL used' in done.stdout


def test_preflight_needs_its_options(tmp_path):
    bench = Bench(tmp_path)
    assert bench.preflight('--inputs', bench.inputs).returncode == 2                      # no --start
    assert bench.preflight('--start', bench.start).returncode == 2                        # no --inputs
    assert bench.preflight('--start', bench.start, '--inputs', bench.inputs, '--output', tmp_path).returncode == 2
    environment = {name: value for name, value in os.environ.items() if name != 'PYTHONPATH'}
    done = subprocess.run([sys.executable, '-B', str(bench.wrapper), '--preflight', '--launcher', str(bench.launcher),
                           '--policy', 'none', '--start', str(bench.start), '--inputs', str(bench.inputs)],
                          capture_output=True, text=True, cwd=tmp_path, env=environment)
    assert done.returncode == 1 and 'tokenizer generator cannot be read' in done.stdout


# ---------------------------------------------------------------------------------------------------------
# The start check


def start_check(monkeypatch):
    monkeypatch.syspath_prepend(str(FOLDER))
    monkeypatch.delitem(sys.modules, 'run_online_from_scratch', raising=False)
    return load(CHECK, 'scratch_start_check_under_test')


def test_tensor_and_config_comparisons(monkeypatch):
    check = start_check(monkeypatch)
    equal = lambda left, right: left == right
    assert check.compare_tensors(dict(a=[1], b=[2]), dict(a=[1], b=[2]), equal) == dict(missing=[], extra=[], differing=[])
    assert check.compare_tensors(dict(a=[1], b=[2], c=[3]), dict(a=[1], b=[5], d=[4]), equal) == dict(
        missing=['c'], extra=['d'], differing=['b'])
    assert check.same_tensors(dict(missing=[], extra=[], differing=[]))
    assert not check.same_tensors(dict(missing=[], extra=['x'], differing=[]))
    config = json.loads((NOTES / 'hf-raw-bpb-step-000000-hypernet-config.json').read_text()) \
        if (NOTES / 'hf-raw-bpb-step-000000-hypernet-config.json').is_file() else dict(
            transformers_version='5.15.1', hn_backbone_config=dict(transformers_version='5.15.1', hidden_size=2048),
            hn_n_extra_tokens=22)
    other = json.loads(json.dumps(config))
    other['transformers_version'] = '5.16.0'
    other['hn_backbone_config']['transformers_version'] = '5.16.0'
    assert check.config_differences(config, other) == []
    # Both configs come from from_pretrained on two folders, so the top-level load path always differs
    # (the first rehearsal job stopped on it); a load path one level down is still compared.
    config['_name_or_path'], other['_name_or_path'] = 'input/warmup', 'scratch-start/step-000000/hypernet'
    assert check.config_differences(config, other) == []
    other['hn_n_extra_tokens'] = 1
    other['hn_backbone_config']['hidden_size'] = 1024
    assert check.config_differences(config, other) == ['hn_backbone_config', 'hn_n_extra_tokens']
    other = json.loads(json.dumps(config))
    other['hn_backbone_config']['_name_or_path'] = 'another-model'
    assert check.config_differences(config, other) == ['hn_backbone_config']


def test_the_fallback_rows_and_the_never_trained_tensors(monkeypatch):
    check = start_check(monkeypatch)
    equal = lambda left, right: left == right
    table = [[0.], [.1], [.2]]
    key = check.FALLBACK_KEY
    assert check.fallback_rows({key: table}, {key: [[0.], [.1], [.2]]}, equal) == dict(
        present=True, rows=3, padding_row_equal=True, drawn_rows_equal=True)
    assert check.fallback_rows({key: table}, {key: [[0.], [.1], [.3]]}, equal)['drawn_rows_equal'] is False
    assert check.fallback_rows({key: table}, {key: [[1.], [.1], [.2]]}, equal)['padding_row_equal'] is False
    assert check.fallback_rows({key: table}, {key: table[:2]}, equal)['drawn_rows_equal'] is False
    assert check.fallback_rows({}, {key: table}, equal) == dict(present=False)
    keys = ['model.word_embeddings.weight', 'model.lang_embedding.weight', 'in_scaler.w', 'in_scaler.b', 'scaler.w',
            'scaler.b', 'out_scaler.w', 'model.layers.0.weight', key, 'model.word_embeddings_extra']
    assert check.frozen_keys(keys) == ['in_scaler.b', 'in_scaler.w', 'model.lang_embedding.weight',
                                       'model.word_embeddings.weight', 'scaler.b', 'scaler.w']
    assert check.frozen_problems(check.frozen_keys(keys)) == []
    assert check.frozen_problems(['scaler.w']) == [f'no hypernetwork tensor starts with {prefix}'
                                                   for prefix in check.FROZEN_PREFIXES if prefix != 'scaler.']


def test_the_optimizer_file_must_be_an_empty_fused_adamw(monkeypatch):
    check = start_check(monkeypatch)
    groups = [dict(lr=0.0, weight_decay=decay, betas=(0.9, 0.95), eps=1e-8, fused=True, params=list(range(size)))
              for decay, size in ((0.01, 30), (0.0, 50), (0.01, 200), (0.0, 120))]
    assert check.optimizer_problems(dict(state={}, param_groups=groups)) == ([], [30, 50, 200, 120])
    problems, _ = check.optimizer_problems(dict(state={0: dict(step=1)}, param_groups=groups))
    assert problems == ['it holds state for 1 parameters']
    unfused = [dict(group, fused=None) for group in groups]
    assert 'fused flags' in check.optimizer_problems(dict(state={}, param_groups=unfused))[0][0]
    assert check.optimizer_problems(dict(state={}, param_groups=groups[:3]))[0] == ['it has 3 parameter groups, not 4']
    stepped = [dict(group, lr=1e-9) for group in groups]
    assert 'learning rates' in check.optimizer_problems(dict(state={}, param_groups=stepped))[0][0]


def test_the_report_never_goes_into_a_folder_the_run_uses_or_over_an_older_one(tmp_path, monkeypatch):
    check = start_check(monkeypatch)
    for folder in ('run', 'start'):
        with pytest.raises(check.NotReady, match='would be inside'):
            check.report_path(tmp_path / folder / 'logs' / 'report.json', [tmp_path / 'start', None, tmp_path / 'run'])
    report = tmp_path / 'logs' / 'start-check.json'
    assert check.report_path(report, [tmp_path / 'run']) == report
    report.parent.mkdir()
    report.write_text('{}')
    assert check.report_path(report, [tmp_path / 'run']) == tmp_path / 'logs' / 'start-check-1.json'
    # the staged parent may hold the logs (the batch file's layout); its staged trainer folders may not
    work = tmp_path / 'work'
    assert check.report_path(work / 'logs' / 'start-check-none-run-7.json', [work / 'run'], work) == \
        work / 'logs' / 'start-check-none-run-7.json'
    for inside in (work / '.raw-bpb-code-0123456789abcdef' / 'report.json', work):
        with pytest.raises(check.NotReady, match='inside the staged trainer'):
            check.report_path(inside, [work / 'run'], work)


def test_the_start_check_does_not_run_without_a_staged_trainer(tmp_path):
    bench = Bench(tmp_path)
    report = tmp_path / 'logs' / 'start-check.json'
    done = bench.run([bench.check, '--inputs', bench.inputs, '--checkpoint', bench.start, '--staged', tmp_path / 'empty',
                      '--launcher', bench.launcher, '--report', report, '--run', tmp_path / 'run'])
    assert done.returncode == 3, done.stdout + done.stderr
    written = json.loads(report.read_text())
    assert written['verdict'] == 'not run' and 'does not exist yet' in written['reason']
    assert written['start_digest'] == bench.start_digest
    inside = bench.run([bench.check, '--inputs', bench.inputs, '--checkpoint', bench.start, '--staged', bench.work,
                        '--launcher', bench.launcher, '--report', tmp_path / 'run' / 'report.json', '--run', tmp_path / 'run'])
    assert inside.returncode == 3 and 'would be inside' in inside.stdout and not (tmp_path / 'run').exists()
    inside = bench.run([bench.check, '--inputs', bench.inputs, '--checkpoint', bench.start, '--staged', bench.work,
                        '--launcher', bench.launcher, '--report', bench.staged / 'report.json'])
    assert inside.returncode == 3 and 'inside the staged trainer' in inside.stdout
    assert not (bench.staged / 'report.json').exists()


def test_the_start_check_runs_with_the_batch_files_layout(tmp_path):
    # submit_from_scratch.sh passes --staged W, --run W/scratch-...-run and a report in W/logs
    bench = Bench(tmp_path)
    report = bench.work / 'logs' / 'start-check-none-scratch-none-run-123.json'
    done = bench.run([bench.check, '--inputs', bench.inputs, '--checkpoint', bench.start, '--staged', bench.work,
                      '--launcher', bench.launcher, '--report', report, '--run', bench.work / 'scratch-none-run'])
    assert done.returncode in (0, 1), done.stdout + done.stderr
    written = json.loads(report.read_text())
    assert written['verdict'] != 'not run' and written['staged_trainer'] == str(bench.staged)
    assert not any('scratch-start-manifest' in problem or 'pinned' in problem or 'missing' in problem
                   for problem in written['problems'])


def test_the_start_check_refuses_a_staged_trainer_that_differs_from_the_clones(tmp_path):
    bench = Bench(tmp_path)
    (bench.staged / 'scripts' / 'train.py').write_text('# edited in the staged folder\n')
    report = bench.work / 'logs' / 'start-check.json'
    done = bench.run([bench.check, '--inputs', bench.inputs, '--checkpoint', bench.start, '--staged', bench.work,
                      '--launcher', bench.launcher, '--report', report, '--run', bench.work / 'run'])
    assert done.returncode == 3, done.stdout + done.stderr
    written = json.loads(report.read_text())
    assert written['verdict'] == 'not run' and "differs from the clone's: scripts/train.py" in written['reason']
    (bench.staged / 'scripts' / 'train.py').unlink()
    done = bench.run([bench.check, '--inputs', bench.inputs, '--checkpoint', bench.start, '--staged', bench.work,
                      '--launcher', bench.launcher, '--report', report, '--run', bench.work / 'run'])
    assert done.returncode == 3 and "differs from the clone's: scripts/train.py" in done.stdout


def test_the_start_check_compares_the_pinned_files_before_torch(tmp_path):
    if importlib.util.find_spec('torch') is not None:
        pytest.skip('torch is installed here; this test shows the checks that come before it')
    bench = Bench(tmp_path)

    def check(report):
        done = bench.run([bench.check, '--inputs', bench.inputs, '--checkpoint', bench.start, '--staged', bench.work,
                          '--launcher', bench.launcher, '--report', report])
        return done.returncode, json.loads(report.read_text())

    status, written = check(tmp_path / 'logs' / 'first.json')
    assert status == 1 and written['verdict'] == 'failed' and written['staged_trainer'] == str(bench.staged)
    assert len(written['problems']) == 1 and "No module named 'torch'" in written['problems'][0]
    assert any('rests on provenance' in note for note in written['notes'])
    (bench.inputs / 'warmup' / 'config.json').write_text('{"warm": false}\n')
    (bench.start / 'lm.pt').write_text('lm at 7')
    status, written = check(tmp_path / 'logs' / 'second.json')
    assert status == 1 and not written['notes']
    assert any('lm.pt does not have the pinned SHA-256' in problem for problem in written['problems'])
    assert any('warmup/config.json' in problem for problem in written['problems'])
    for text in map(json.dumps, written.values()):
        assert not re.search(r'\bprov(en|es)\b', text)


# ---------------------------------------------------------------------------------------------------------
# What goes into a public repository


def private_words():
    """The private names to search for. They are never written in this file: they come from the environment
    (ANYTOK_PRIVATE_WORDS, comma-separated, or ANYTOK_PRIVATE_WORDS_FILE, one per line) and from the
    'profiles' lists of the two from-scratch runs' local, git-ignored status.json mirrors under modal_results/."""
    words = [word for word in os.environ.get('ANYTOK_PRIVATE_WORDS', '').split(',')]
    if os.environ.get('ANYTOK_PRIVATE_WORDS_FILE'):
        words += Path(os.environ['ANYTOK_PRIVATE_WORDS_FILE']).read_text().splitlines()
    for mirror in ('online_no_policy_scratch_20k', 'online_regret_scratch_20k'):
        status = ROOT / 'modal_results' / mirror / 'status.json'
        if not status.is_file():
            continue
        try:
            words += [str(name) for name in json.loads(status.read_text()).get('profiles') or []]
        except (OSError, ValueError, AttributeError):
            pass
    return sorted({re.sub(r'[\W_]+', '', word.lower()) for word in words} - {''})


def squeezed(text):
    """Lower case with every separator removed, so a name cut up by quotes, '+' or spaces is still found."""
    return re.sub(r'[\W_]+', '', text.lower())


def test_the_kit_holds_no_private_names():
    words = private_words()
    if not words:
        pytest.skip('no private names supplied (set ANYTOK_PRIVATE_WORDS or ANYTOK_PRIVATE_WORDS_FILE)')
    files = [path for path in sorted(FOLDER.iterdir()) if path.is_file()]
    files += [Path(__file__), ROOT / 'tests' / 'test_online_from_scratch_jobs.py']
    for path in files:
        text = squeezed(path.read_bytes().decode('utf-8', 'replace'))
        for word in words:
            assert word not in text, (path.name, len(word))


def test_the_kit_holds_no_private_strings():
    forbidden = ['/Us' + 'ers/', 'Clau' + 'de', 'Anthro' + 'pic', 'Co-Author' + 'ed']
    files = [path for path in sorted(FOLDER.iterdir()) if path.is_file() and path.suffix in ('.py', '.json', '.sh',
                                                                                              '.sbatch', '.md')]
    files.append(Path(__file__))
    assert {path.name for path in files} >= {'run_online_from_scratch.py', 'check_scratch_start.py',
                                             'online-run-config.json', 'scratch-start-manifest.json'}
    for path in files:
        text = path.read_text()
        for word in forbidden:
            assert word.lower() not in text.lower(), (path.name, word)
        assert not re.search(r'[\w.+-]+@[\w-]+\.[a-z]{2,}', text), path.name
        assert not re.search(r'\$\d', text), path.name
        assert path == Path(__file__) or not re.search(r'\bprov(en|es|ably)\b', text), path.name
