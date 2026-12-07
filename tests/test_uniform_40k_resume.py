"""The Uniform continuation (20,000 to 40,000): resume guard, trainer arguments, pinned code, memory hook,
save manifests and compaction, stop timer, status.json and the evaluation-only check.

No torch here: a stand-in trainer replays the real main()'s order of calls on tiny files.
"""
import ast
import csv
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import signal
import sys
import threading
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / 'hyak/uniform-40k/resume_uniform_40k.py'
ARCHIVE = ROOT / 'modal_results/archive/2026-11-scratch/bf9faff1-uniform-40k'
spec = importlib.util.spec_from_file_location('resume_uniform_40k', WRAPPER)
wrapper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wrapper)

USER = 'alice'
MODAL_MODEL = '/mnt/zett/input/model'
MODAL_WARMUP = '/__modal/volumes/vo-test/input/warmup'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, bytes):
        path.write_bytes(value)
    else:
        path.write_text(value if isinstance(value, str) else json.dumps(value))
    return path


STANDIN_TRAINER = r'''"""Stand-in for train_joint_smollm_input.py: the real main()'s order of calls, without torch."""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import tempfile
import time
from types import SimpleNamespace

import hf_hypernet  # noqa: F401  (must come from the staged tree)


def log(*event):
    with Path(os.environ['STANDIN_LOG']).open('a') as stream:
        stream.write(json.dumps(event) + '\n')


class Weight:
    requires_grad = False

    def detach(self):
        return 'source'


class ZettHypernet:
    def __init__(self):
        self.model = SimpleNamespace(activation_checkpointing=False)
        self.activation_checkpoint_input = False
        self.parameter = SimpleNamespace(requires_grad=True)
        self.rescaler = SimpleNamespace(requires_grad=True)

    def named_parameters(self):
        return [('layer.weight', self.parameter), ('rescaler.weight', self.rescaler)]

    def save_pretrained(self, path, safe_serialization):
        Path(path).mkdir(parents=True)
        (Path(path) / 'config.json').write_text('{"hn_surface_maxlen": 10}')
        (Path(path) / 'model.safetensors').write_text('hypernetwork weights')


class LanguageModel:
    def __init__(self):
        self.weight = Weight()

    def get_input_embeddings(self):
        return SimpleNamespace(weight=self.weight)

    def named_parameters(self):
        return [('w', SimpleNamespace(requires_grad=True))]

    def state_dict(self):
        return {'w': 'language model weights'}


def save(value, path):
    """torch.save: JSON text; STANDIN_KILL_AT_SAVE leaves the staging folder behind as a SIGKILL would."""
    if Path(path).name == 'state.pt' and str(value['step']) == os.environ.get('STANDIN_KILL_AT_SAVE'):
        shutil.copytree(Path(path).parent, Path(path).parent.with_name('.writing-killed'))
        raise RuntimeError('killed while saving')
    Path(path).write_text(json.dumps(value, default=repr, sort_keys=True))


torch = SimpleNamespace(save=save, get_rng_state=lambda: 'cpu rng', version=SimpleNamespace(cuda='13.2'),
                        cuda=SimpleNamespace(max_memory_reserved=lambda: 3 * 2**30, get_rng_state_all=lambda: ['cuda rng'],
                                             is_available=lambda: True, get_device_name=lambda index: 'NVIDIA H200'))


def freeze_rescalers(hn):
    log('freeze')
    hn.rescaler.requires_grad = False


def make_optimizer_groups(module, learning_rate):
    log('groups', type(module).__name__)
    return []


def enable_byte_fallbacks(hn, tokenizer):
    log('fallbacks')
    return 'fallback'


def separate_input_embeddings_and_freeze_output(lm):
    log('separate')


def prime_sampler(sampler, queue_batches):
    log('prime')


def evaluate(lm, hn, source, source_tokenizer, eval_specs, fallback, eval_dir):
    log('evaluate', source, source_tokenizer, fallback, Path(eval_dir).name, len(eval_specs))
    return json.loads(Path(os.environ['STANDIN_EVAL']).read_text())


def check_resume_settings(saved, requested, allow_microbatch_migration, checkpoint_step,
                          allow_min_chars_migration=False):
    log('original_check', checkpoint_step)
    if saved == requested:
        return None
    raise ValueError('Resume settings differ from the original run')


def record(output, event):
    line = json.dumps(event, sort_keys=True)
    print(line, flush=True)
    with (Path(output) / 'events.jsonl').open('a') as handle:
        handle.write(line + '\n')


# REAL_SAVE_FUNCTIONS


def main():
    parser = argparse.ArgumentParser()
    for flag in ('--recipe', '--data-dir', '--data-manifest', '--eval-dir', '--output', '--warmup-checkpoint',
                 '--tokenizer-pool'):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument('--model')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--microbatch-size', type=int)
    parser.add_argument('--max-updates-this-run', type=int)
    parser.add_argument('--stop-at-update', type=int)
    parser.add_argument('--save-every', type=int)
    parser.add_argument('--protected-steps', type=int, nargs='*', default=[])
    parser.add_argument('--eval-every', type=int)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    log('argv', sys.argv)
    log('env', *(os.environ.get(name) for name in ('TOKENIZERS_PARALLELISM', 'HF_HUB_OFFLINE', 'PYTORCH_ALLOC_CONF')))
    if args.stop_at_update and any(step > args.stop_at_update for step in args.protected_steps):
        parser.error('Protected steps must not exceed --stop-at-update')
    if args.max_updates_this_run is not None and args.stop_at_update is not None:
        parser.error('Choose only one update limit')
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    config = json.loads(Path(os.environ['STANDIN_BASE_CONFIG']).read_text())
    config.update(model=args.model, warmup_checkpoint=str(args.warmup_checkpoint.resolve()),
                  protected_steps=sorted(args.protected_steps))
    config_path = args.output / 'run_config.json'
    completed = sorted(p for p in args.output.glob('step-*') if p.is_dir() and (p / 'state.pt').is_file())
    change = check_resume_settings(json.loads(config_path.read_text()), config, False,
                                   int(completed[-1].name.removeprefix('step-')), False)
    if change is not None:
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + '\n')
        record(args.output, change)
    lm = LanguageModel()
    separate_input_embeddings_and_freeze_output(lm)
    hn = ZettHypernet()
    fallback = enable_byte_fallbacks(hn, 'tokenizer')
    freeze_rescalers(hn)
    if os.environ.get('STANDIN_SKIP_FLAGS') != '1':
        hn.model.activation_checkpointing = True
        hn.activation_checkpoint_input = True
    log('flags')
    order = os.environ.get('STANDIN_GROUPS', 'hn,lm')
    modules = dict(hn=hn, lm=lm)
    [make_optimizer_groups(modules[name], 0.0) for name in order.split(',') if name]
    start = json.loads((completed[-1] / 'state.pt').read_text())['step']
    optimizer = SimpleNamespace(state_dict=lambda: {'optimizer': start})
    corpus = SimpleNamespace(state_dict=lambda: {'cursor': 0})
    py_rng, noise_rng = random.Random(42), SimpleNamespace(bit_generator=SimpleNamespace(state={'numpy': 42}))
    prime_sampler(None, [])
    stop = args.stop_at_update or start + args.max_updates_this_run
    delay = float(os.environ.get('STANDIN_SECONDS_PER_UPDATE', '0'))
    for update in range(start, stop):
        time.sleep(delay)
        step = update + 1
        metrics = dict(stage='train', step=step, loss_nats_per_token=2.0, peak_gib=100.0 + step % 7,
                       tokenizer_vocab_size=128000, tokenizer_pool_index=7, seconds=delay)
        record(args.output, metrics)
        if step % args.eval_every == 0 or step == stop or stop_requested:
            record(args.output, dict(stage='eval', step=step, results=[dict(generated_bpb=1.0, canonical_bpb=1.0)]))
        if step % args.save_every == 0 or step == stop or stop_requested:
            save_checkpoint(args.output, step, lm, hn, optimizer, corpus, [], py_rng, noise_rng, metrics,
                            args.protected_steps)
            record(args.output, dict(stage='checkpoint', step=step))
        if stop_requested:
            stop = step
            break
    record(args.output, dict(stage='paused_at', step=stop))
'''

STANDIN_MEMORY = r'''import json
import os
from pathlib import Path

# As the real file: resolved from the staged scripts folder.
from chunked_hypernetwork import recompute  # noqa: F401
from local_memory_variants import apply_variant  # noqa: F401
from lossless_layer_norm import apply_chunked_norm  # noqa: F401


def apply_gpu_memory_fix(hypernetwork, chunk_rows=16384):
    if getattr(hypernetwork, '_pool_gpu_memory_fix', False):
        raise ValueError('GPU memory fix was already installed')
    with Path(os.environ['STANDIN_LOG']).open('a') as stream:
        stream.write(json.dumps(['fix', hypernetwork.model.activation_checkpointing,
                                 hypernetwork.activation_checkpoint_input]) + '\n')
    hypernetwork.model.activation_checkpointing = False
    hypernetwork.activation_checkpoint_input = True
    if os.environ.get('STANDIN_FIX_REPLACES_PARAMETER') == '1':
        hypernetwork.parameter = type(hypernetwork.parameter)(requires_grad=True)
    hypernetwork._pool_gpu_memory_fix = True
'''


TRAINER_SOURCE = (ROOT / 'runtime/anytok_pool_20k/scripts/train_joint_smollm_input.py').read_text()


def real_function(name):
    """The pinned trainer's own source of a function, so the stand-in saves and prunes exactly as it does."""
    node = next(node for node in ast.parse(TRAINER_SOURCE).body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    return ast.get_source_segment(TRAINER_SOURCE, node)


def standin_code(code):
    trainer = STANDIN_TRAINER.replace('# REAL_SAVE_FUNCTIONS', real_function('prune_checkpoints') + '\n\n\n'
                                      + real_function('save_checkpoint'))
    write(code / 'scripts/train_joint_smollm_input.py', trainer)
    write(code / 'scripts/pool_training_memory.py', STANDIN_MEMORY)
    write(code / 'scripts/chunked_hypernetwork.py', 'def recompute(function, *values):\n    return function(*values)\n')
    write(code / 'scripts/local_memory_variants.py', 'def apply_variant(model, name):\n    pass\n')
    write(code / 'scripts/lossless_layer_norm.py', 'def apply_chunked_norm(model, rows):\n    pass\n')
    write(code / 'scripts/lossless_mlp.py', '# stand-in\n')
    write(code / 'hf_hypernet/__init__.py', '')
    write(code / 'rust_utils/target/release/librust_utils.so', b'stand-in library')
    return {p.relative_to(code).as_posix(): digest(p) for p in code.rglob('*') if p.is_file()}


def standin_inputs(inputs):
    for name in ('recipe.json', 'corpus/manifest.json', 'pool/full-results.json', 'pool/plan.json',
                 *wrapper.INPUT_SHA256):
        write(inputs / name, name)
    return {name: digest(inputs / name) for name in wrapper.INPUT_SHA256}


def full_save(run, step, trainer_sha256):
    folder = run / f'step-{step:06d}'
    for name in wrapper.FULL_FILES:
        write(folder / name, json.dumps({'step': step}) if name == 'state.pt' else f'{step}:{name}')
    wrapper.write_manifest(folder, step, trainer_sha256)
    return folder


def modal_config(trainer_sha256):
    return dict(model=MODAL_MODEL, warmup_checkpoint=MODAL_WARMUP, protected_steps=wrapper.SAVED_PROTECTED,
                training_script_sha256=trainer_sha256, seed=42, microbatch_size=32, min_data_chars=32,
                recipe_sha256='b3bc', data_manifest_sha256='363f', pool_plan_sha256='1f5d', pool_size=1000,
                tokenizer_sampling='uniform_with_replacement_per_optimizer_update', main_updates=190000)


@pytest.fixture
def process(monkeypatch):
    """Undo what an in-process trainer leaves behind: imports, sys.path, argv, signal handlers, environment."""
    def forget_trainer_modules():
        for name in [*wrapper.TRAINER_MODULES, *(name for name in sys.modules if name.startswith('hf_hypernet.'))]:
            sys.modules.pop(name, None)

    forget_trainer_modules()
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(sys, 'argv', list(sys.argv))
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    for key, value in dict(USER=USER, SLURM_JOB_ACCOUNT='stf', SLURM_JOB_ID='9001', TOKENIZERS_PARALLELISM='x',
                           HF_HUB_OFFLINE='x', PYTORCH_ALLOC_CONF='x').items():
        monkeypatch.setenv(key, value)
    yield
    for signum, handler in handlers.items():
        signal.signal(signum, handler)
    forget_trainer_modules()


@pytest.fixture
def world(tmp_path, monkeypatch, process):
    """A staged stand-in tree, an input bundle and the run folder as the kit builds it."""
    code_sha256 = standin_code(tmp_path / 'code')
    monkeypatch.setattr(wrapper, 'CODE_SHA256', code_sha256)
    monkeypatch.setattr(wrapper, 'INPUT_SHA256', standin_inputs(tmp_path / 'inputs'))
    run = tmp_path / 'run'
    trainer_sha256 = code_sha256[wrapper.TRAINER]
    full_save(run, 20000, trainer_sha256)
    config = modal_config(trainer_sha256)
    write(run / 'run_config.json', json.dumps(config, indent=2, sort_keys=True) + '\n')
    write(run / 'heldout_tokenizers.json', [[['a', 0.0]], [['b', 0.0]]])
    write(run / 'initial_eval.json', [])
    write(tmp_path / 'base-config.json', config)
    # The kit's run folder holds the published step-20,000 manifest and the source run's files.
    monkeypatch.setattr(wrapper, 'RESTART_20000_MANIFEST_SHA256', digest(run / 'step-020000/manifest.json'))
    monkeypatch.setattr(wrapper, 'SOURCE_RUN_CONFIG_SHA256', digest(run / 'run_config.json'))
    monkeypatch.setattr(wrapper, 'RUN_FILE_SHA256', {name: digest(run / name) for name in wrapper.RUN_FILE_SHA256})
    # The cluster's train environment: the pinned versions (torch with its CUDA label) on this Python.
    versions = dict(wrapper.SOFTWARE_PINS, torch='2.15.0+cu132')
    monkeypatch.setattr(wrapper, 'installed_version', versions.get)
    monkeypatch.setattr(wrapper, 'PYTHON_VERSION', tuple(sys.version_info[:2]))
    monkeypatch.setenv('STANDIN_LOG', str(tmp_path / 'standin.jsonl'))
    monkeypatch.setenv('STANDIN_BASE_CONFIG', str(tmp_path / 'base-config.json'))
    monkeypatch.setenv('STANDIN_EVAL', str(tmp_path / 'eval-results.json'))
    return SimpleNamespace(root=tmp_path, code=tmp_path / 'code', inputs=tmp_path / 'inputs', run=run,
                           log=tmp_path / 'standin.jsonl', trainer_sha256=trainer_sha256)


def call(world, *options):
    return wrapper.main(['--code', str(world.code), '--inputs', str(world.inputs), '--run', str(world.run),
                         *options])


def logged(world):
    return jsonl(world.log) if world.log.exists() else []


# --- The trainer arguments, derived from the Modal launcher's own source -----------------------------------

def modal_launcher_argv():
    """Evaluate the sys.argv list that scripts/modal_anytok_pool_20k.py's train_segment hands the trainer."""
    tree = ast.parse((ROOT / 'scripts/modal_anytok_pool_20k.py').read_text())
    constants = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id in ('FINAL_STEP', 'CHECKPOINT_INTERVAL', 'RESUME_INTERVAL')}
    segment = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'train_segment')
    assignment = next(node for node in ast.walk(segment) if isinstance(node, ast.Assign)
                      and isinstance(node.value, ast.List)
                      and any(isinstance(t, ast.Attribute) and t.attr == 'argv' for t in node.targets))
    appended = [ast.literal_eval(node.args[0]) for node in ast.walk(segment)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'append'
                and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == 'argv']
    namespace = dict(CODE=Path('/CODE'), MOUNT=Path('/MOUNT'), run=Path('/MOUNT/run'), str=str, map=map,
                     range=range, **constants)
    argv = eval(compile(ast.Expression(assignment.value), 'modal_anytok_pool_20k', 'eval'), namespace)
    return argv + appended, constants


def expected_argv(code, inputs, run, stop):
    """The Modal argv with only the allowed differences: locations, protected saves to 40,000, the stop."""
    argv, _ = modal_launcher_argv()
    argv = [item.replace('/MOUNT/input', str(inputs)).replace('/MOUNT/run', str(run)).replace('/CODE', str(code))
            for item in argv]
    first, last = argv.index('--protected-steps') + 1, argv.index('--eval-every')
    argv[first:last] = [str(step) for step in range(500, 40001, 500)]
    at = argv.index('--stop-at-update')
    argv[at:at + 2] = stop
    return argv


def test_the_modal_launcher_is_what_the_wrapper_continues():
    argv, constants = modal_launcher_argv()
    assert constants == dict(FINAL_STEP=20000, CHECKPOINT_INTERVAL=500, RESUME_INTERVAL=2000)
    assert (wrapper.CHECKPOINT_INTERVAL, wrapper.RESUME_INTERVAL) == (500, 2000)
    first, last = argv.index('--protected-steps') + 1, argv.index('--eval-every')
    assert [int(step) for step in argv[first:last]] == wrapper.SAVED_PROTECTED
    assert argv[-1] == '--resume' and argv[argv.index('--stop-at-update') + 1] == '20000'


@pytest.mark.parametrize('stop', [['--stop-at-update', '40000'], ['--max-updates-this-run', '1234']])
def test_trainer_arguments_differ_from_the_modal_launcher_only_where_allowed(stop):
    code, inputs, run = Path('/s/code'), Path('/p/input'), Path('/s/run')
    stop_at = 40000 if stop[0] == '--stop-at-update' else None
    max_updates = None if stop_at else 1234
    assert wrapper.trainer_argv(code, inputs, run, stop_at, max_updates) == expected_argv(code, inputs, run, stop)


# --- The resume guard --------------------------------------------------------------------------------------

def guard_pair():
    saved = modal_config(wrapper.CODE_SHA256[wrapper.TRAINER])
    requested = dict(saved, model=f'/gpfs/projects/stf/{USER}/anytok-data/input/model',
                     warmup_checkpoint=f'/gpfs/projects/stf/{USER}/anytok-data/input/warmup',
                     protected_steps=wrapper.REQUESTED_PROTECTED)
    return saved, requested


def test_guard_accepts_the_move_and_the_longer_protected_list_at_20000(monkeypatch):
    monkeypatch.setenv('USER', USER)
    saved, requested = guard_pair()
    event = wrapper.migration(saved, requested, 20000, wrapper.CODE_SHA256)
    assert (event['stage'], event['step'], event['changed']) == (
        'execution_migration', 20000, ['model', 'protected_steps', 'warmup_checkpoint'])
    assert event['changes']['model'] == dict(before=MODAL_MODEL,
                                             after='/gpfs/projects/stf/<user>/anytok-data/input/model')
    assert event['changes']['warmup_checkpoint']['before'] == MODAL_WARMUP
    assert event['changes']['protected_steps'] == dict(before='500..20000 every 500 (40 saves)',
                                                       after='500..40000 every 500 (80 saves)')
    assert 'B300' in event['reason'] and 'H200' in event['reason'] and '40,000' in event['reason']
    assert event['memory_execution'] == 'optimized' and 'after it set activation_checkpointing' in event['memory_hook']
    assert event['memory_source_sha256'] == {name: wrapper.CODE_SHA256['scripts/' + name]
                                             for name in wrapper.MEMORY_FILES}
    assert event['training_script_sha256'] == wrapper.CODE_SHA256[wrapper.TRAINER]
    assert USER not in json.dumps(event)


@pytest.mark.parametrize('key,value', [('seed', 43), ('microbatch_size', 4), ('min_data_chars', 64),
                                       ('recipe_sha256', 'other'), ('pool_size', 999), ('main_updates', 40000),
                                       ('tokenizer_sampling', 'policy'), ('memory_execution', 'optimized'),
                                       ('pool_size', None)])
def test_guard_refuses_any_other_changed_key(key, value):
    saved, requested = guard_pair()
    if value is None:
        del requested[key]
    else:
        requested[key] = value
    with pytest.raises(ValueError, match='Material training settings changed: ' + key):
        wrapper.migration(saved, requested, 20000, wrapper.CODE_SHA256)


@pytest.mark.parametrize('step', [2000, 19500, 20500, 22000, 40000])
def test_guard_refuses_a_change_at_any_other_restart(step):
    with pytest.raises(ValueError, match='only when resuming the step-20,000 restart'):
        wrapper.migration(*guard_pair(), step, wrapper.CODE_SHA256)


def test_guard_refuses_another_trainer():
    saved, requested = guard_pair()
    for config in (saved, requested):
        changed = dict(config, training_script_sha256='a4bf' * 16)
        pair = (changed, requested) if config is saved else (saved, changed)
        with pytest.raises(ValueError, match='Only the Uniform run with its own trainer'):
            wrapper.migration(*pair, 20000, wrapper.CODE_SHA256)


@pytest.mark.parametrize('key,path', [('model', '/p/input/SmolLM2-1.7B'), ('warmup_checkpoint', '/p/input/step-010000'),
                                      ('model', 7), ('warmup_checkpoint', '/')])
def test_guard_refuses_an_input_whose_folder_was_renamed(key, path):
    saved, requested = guard_pair()
    requested[key] = path
    with pytest.raises(ValueError, match='Input changed beyond its location: ' + key):
        wrapper.migration(saved, requested, 20000, wrapper.CODE_SHA256)


@pytest.mark.parametrize('saved_steps,requested_steps', [
    (range(500, 20001, 500), range(500, 39501, 500)),
    (range(500, 20001, 500), range(500, 40501, 500)),
    (range(500, 20001, 500), range(1000, 40001, 500)),
    (range(500, 20001, 500), range(1000, 40001, 1000)),
    (range(500, 20001, 500), range(500, 20001, 500)),
    (range(500, 19501, 500), range(500, 40001, 500)),
    (range(2000, 20001, 2000), range(500, 40001, 500)),
    (range(500, 40001, 500), range(500, 40001, 500)),
], ids=['short', 'long', 'no-500', 'every-1000', 'unchanged', 'saved-short', 'saved-2000', 'saved-already-40k'])
def test_guard_accepts_only_the_two_exact_protected_lists(saved_steps, requested_steps):
    saved, requested = guard_pair()
    saved['protected_steps'], requested['protected_steps'] = list(saved_steps), list(requested_steps)
    with pytest.raises(ValueError, match='protected saves may only grow'):
        wrapper.migration(saved, requested, 20000, wrapper.CODE_SHA256)


def test_guard_passes_equal_settings_to_the_trainer_and_keeps_the_modal_config_once(tmp_path, monkeypatch):
    monkeypatch.setenv('USER', USER)
    calls = []
    trainer = SimpleNamespace(check_resume_settings=lambda *args: calls.append(args) or None)
    saved, requested = guard_pair()
    original = write(tmp_path / 'run_config.json', json.dumps(saved, indent=2) + '\n').read_bytes()
    wrapper.install_guard(trainer, tmp_path, wrapper.CODE_SHA256)
    assert trainer.check_resume_settings(saved, requested, False, 20000)['stage'] == 'execution_migration'
    assert (tmp_path / 'run_config.modal.json').read_bytes() == original and calls == []
    write(tmp_path / 'run_config.json', json.dumps(requested))  # as the trainer rewrites it
    assert trainer.check_resume_settings(saved, requested, False, 20000)['stage'] == 'execution_migration'
    assert (tmp_path / 'run_config.modal.json').read_bytes() == original
    # A second resume (after a stop past 20,000) finds the rewritten configuration equal to the request.
    assert trainer.check_resume_settings(requested, requested, False, 21500, False) is None
    assert calls == [(requested, requested, False, 21500, False)]
    assert sorted(p.name for p in tmp_path.iterdir()) == ['run_config.json', 'run_config.modal.json']


def test_guard_accepts_the_source_runs_own_saved_configuration():
    saved = read(ARCHIVE / 'uniform20k/run/run_config.json')
    requested = dict(saved, model='/gpfs/projects/stf/<netid>/anytok-data/input/model',
                     warmup_checkpoint='/gpfs/projects/stf/<netid>/anytok-data/input/warmup',
                     protected_steps=wrapper.REQUESTED_PROTECTED)
    assert wrapper.migration(saved, requested, 20000, wrapper.CODE_SHA256)['changed'] == [
        'model', 'protected_steps', 'warmup_checkpoint']


# --- Pinned values against the repository ------------------------------------------------------------------

def test_pinned_code_is_the_source_runs_trainer_helpers_and_the_memory_files():
    base = ROOT / 'runtime/anytok_pool_20k'
    sources = {name: (ROOT / name if name.split('/')[-1] in wrapper.MEMORY_FILES else base / name)
               for name in wrapper.CODE_SHA256}
    assert {name: digest(path) for name, path in sources.items()} == wrapper.CODE_SHA256
    assert {f'hf_hypernet/{p.name}' for p in (base / 'hf_hypernet').glob('*.py')} == {
        name for name in wrapper.CODE_SHA256 if name.startswith('hf_hypernet/')}
    regret = read(ARCHIVE / 'regret40k/metadata/run_config.json')['memory_source_sha256']
    assert regret == {name: wrapper.CODE_SHA256['scripts/' + name] for name in wrapper.MEMORY_FILES}
    published = read(ARCHIVE / 'uniform20k/checkpoints/step-020000/manifest.json')
    assert published['trainer_sha256'] == wrapper.CODE_SHA256[wrapper.TRAINER]
    assert set(published['files']) == set(wrapper.FULL_FILES)


def test_pinned_inputs_and_logged_evaluation_match_the_repository():
    bundle = read(ROOT / 'docs/raw-bpb-handoff/BUNDLE_MANIFEST.json')['files']
    assert wrapper.INPUT_SHA256 == {name: bundle['input/' + name]['sha256'] for name in wrapper.INPUT_SHA256}
    with (ROOT / 'reports/rl-tokenizer-selection-20k/data/training/sanity.csv').open() as stream:
        rows = [row for row in csv.DictReader(stream) if (row['method'], row['step']) == ('uniform', '20000')]
    assert [dict(tokenizer=row['tokenizer'], generated_bpb=float(row['bpb']),
                 canonical_bpb=float(row['canonical_bpb']), examples=int(row['examples']),
                 bytes=int(row['continuation_bytes']), truncated_forms=int(row['truncated_vocabulary_forms']))
            for row in rows] == list(wrapper.LOGGED_EVAL_20000)


# --- Refusals before the trainer is loaded ----------------------------------------------------------------

@pytest.mark.parametrize('change,error', [
    (lambda code: write(code / 'hf_hypernet/__init__.py', '# edited\n'), 'differs from the pinned file: hf_hypernet'),
    (lambda code: (code / 'scripts/lossless_mlp.py').unlink(), 'differs from the pinned file: scripts/lossless_mlp'),
    (lambda code: write(code / 'scripts/torch.py', ''), 'Unexpected module in the staged code: scripts/torch.py'),
    (lambda code: write(code / 'hf_hypernet/extra.py', ''), 'Unexpected module in the staged code: hf_hypernet'),
    (lambda code: write(code / 'numpy.py', ''), 'Unexpected module in the staged code: numpy.py'),
    (lambda code: write(code / 'scripts/x.so', b''), 'Unexpected module in the staged code: scripts/x.so'),
    (lambda code: write(code / 'hf_hypernet/x.pth', ''), 'Unexpected module in the staged code: hf_hypernet/x.pth'),
    (lambda code: write(code / 'scripts/tokenizers.pyc', b''), 'Unexpected module in the staged code: scripts/tok'),
    (lambda code: write(code / 'scripts/transformers/__init__.py', ''), 'Unexpected package in the staged code: '
                                                                         'scripts/transformers'),
], ids=['edited', 'missing', 'shadowing-module', 'extra-helper', 'top-level-module', 'extension', 'path-file',
        'sourceless', 'package'])
def test_a_staged_file_that_differs_stops_everything(world, change, error):
    change(world.code)
    with pytest.raises(ValueError, match=error):
        call(world, '--stop-at-update', '40000')
    assert not world.log.exists()
    status = read(world.run / 'status.json')
    assert (status['state'], status['workers']) == ('failed', []) and error.split(': ')[0] in status['error']


def test_inputs_must_match_the_bundle_and_keep_the_warmup_folder_name(world):
    write(world.inputs / 'model/tokenizer.json', 'other')
    with pytest.raises(ValueError, match='bundle manifest: model/tokenizer.json'):
        call(world, '--stop-at-update', '40000')
    write(world.inputs / 'model/tokenizer.json', 'model/tokenizer.json')
    (world.inputs / 'warmup').rename(world.root / 'step-010000')
    (world.inputs / 'warmup').symlink_to(world.root / 'step-010000')
    with pytest.raises(ValueError, match='must not resolve to a folder of another name'):
        call(world, '--stop-at-update', '40000')
    assert not world.log.exists()


@pytest.mark.parametrize('options', [
    ['--stop-at-update', '30000'], ['--stop-at-update', '40000', '--max-updates-this-run', '10'], [],
    ['--max-updates-this-run', '0'], ['--stop-at-update', '40000', '--stop-after-seconds', '30'],
    ['--mode', 'eval20000', '--eval-tolerance', '0'],
], ids=['other-stop', 'two-stops', 'no-stop', 'zero-updates', 'short-timer', 'zero-tolerance'])
def test_the_command_line_refuses_what_the_trainer_or_the_run_cannot_take(world, options):
    with pytest.raises(SystemExit):
        call(world, *options)
    assert not world.log.exists()


def test_a_short_job_may_not_pass_40000(world):
    with pytest.raises(ValueError, match='would pass 40000'):
        call(world, '--max-updates-this-run', '20001')
    assert not world.log.exists()


def test_the_restart_must_match_its_manifest(world):
    write(world.run / 'step-020000/state.pt', json.dumps({'step': 20001}))
    with pytest.raises(ValueError, match='Restart checksum mismatch: step-020000/state.pt'):
        call(world, '--stop-at-update', '40000')
    (world.run / 'step-020000/manifest.json').unlink()
    with pytest.raises(ValueError, match='has no manifest'):
        call(world, '--stop-at-update', '40000')
    assert not world.log.exists()


# --- Training through the stand-in trainer ----------------------------------------------------------------

def manifest_matches(folder):
    manifest = read(folder / 'manifest.json')
    on_disk = sorted(p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file())
    return on_disk == sorted([*manifest['files'], 'manifest.json']) and all(
        (folder / name).stat().st_size == row['bytes'] and digest(folder / name) == row['sha256']
        for name, row in manifest['files'].items())


def test_a_resume_trains_saves_compacts_and_reports_then_a_second_resume_continues(world, capsys):
    original_config = (world.run / 'run_config.json').read_bytes()
    restart_before = {p.name: p.read_bytes() for p in (world.run / 'step-020000').rglob('*') if p.is_file()}
    assert call(world, '--max-updates-this-run', '2500') == 0
    entries = logged(world)
    assert entries[0] == ['argv', expected_argv(world.code, world.inputs, world.run,
                                                ['--max-updates-this-run', '2500'])]
    events = jsonl(world.run / 'events.jsonl')
    assert [row['stage'] for row in events].count('execution_migration') == 1 and events[0]['step'] == 20000
    assert events[0]['environment'] == dict(wrapper.SOFTWARE_PINS, torch='2.15.0+cu132', torch_cuda='13.2',
                                            gpu='NVIDIA H200', python='.'.join(map(str, sys.version_info[:3])))
    assert 'Dropout masks and kernel numerics' in events[0]['reason']
    assert [row['step'] for row in events if row['stage'] == 'train'] == list(range(20001, 22501))
    assert events[-1] == dict(stage='paused_at', step=22500)
    assert (world.run / 'run_config.modal.json').read_bytes() == original_config
    rewritten = read(world.run / 'run_config.json')
    assert (rewritten['model'], rewritten['protected_steps']) == (str(world.inputs / 'model'),
                                                                  wrapper.REQUESTED_PROTECTED)
    kinds = {p.name: read(p / 'manifest.json')['kind'] for p in sorted(world.run.glob('step-*'))}
    assert kinds == {'step-020000': 'full_restart_checkpoint', 'step-020500': 'weights_only_checkpoint',
                     'step-021000': 'weights_only_checkpoint', 'step-021500': 'weights_only_checkpoint',
                     'step-022000': 'full_restart_checkpoint', 'step-022500': 'full_restart_checkpoint'}
    assert all(manifest_matches(p) for p in world.run.glob('step-*'))
    assert all(read(p / 'manifest.json')['trainer_sha256'] == world.trainer_sha256 for p in world.run.glob('step-*'))
    assert {p.name: p.read_bytes() for p in (world.run / 'step-020000').rglob('*') if p.is_file()} == restart_before
    status = read(world.run / 'status.json')
    assert {key: status[key] for key in ('stage', 'step', 'total', 'platform', 'profiles', 'workers', 'state',
                                         'latest_restart', 'job_start_step', 'completed', 'continuation_completed',
                                         'continuation_total')} == dict(
        stage='stopped', step=22500, total=40000, platform='Tillicum · H200', profiles=['stf'], workers=[],
        state='stopped', latest_restart=22500, job_start_step=20000, completed=22500, continuation_completed=2500,
        continuation_total=20000)
    assert status['environment']['gpu'] == 'NVIDIA H200' and status['memory_fix']['chunk_rows'] == 16384
    assert status['last_update'] == dict(loss_nats_per_token=2.0, peak_gib=100.0 + 22500 % 7,
                                         tokenizer_vocab_size=128000, tokenizer_pool_index=7, seconds=0.0,
                                         peak_reserved_gib=3.0)
    assert status['job_peak'] == dict(peak_gib=dict(gib=106.0, step=20005, vocab_size=128000),
                                      peak_reserved_gib=dict(gib=3.0, step=20001, vocab_size=128000))
    assert 'T' in status['at_utc'] and USER not in (world.run / 'status.json').read_text()
    assert not list(world.run.glob('.*.tmp'))
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{')]
    assert [row['steps'] for row in lines if row['stage'] == 'compacted_checkpoints'] == [[20500], [21000], [21500]]
    assert lines[-1]['stage'] == 'segment_end' and lines[-1]['latest_restart'] == 22500

    world.log.unlink()
    assert call(world, '--max-updates-this-run', '500') == 0
    assert ['original_check', 22500] in logged(world)
    assert [row['stage'] for row in jsonl(world.run / 'events.jsonl')].count('execution_migration') == 1
    assert (world.run / 'run_config.modal.json').read_bytes() == original_config
    assert read(world.run / 'step-022500/manifest.json')['kind'] == 'weights_only_checkpoint'
    assert read(world.run / 'step-022000/manifest.json')['kind'] == 'full_restart_checkpoint'
    assert (read(world.run / 'status.json')['step'], read(world.run / 'status.json')['latest_restart']) == (23000, 23000)


def test_the_memory_fix_runs_once_after_the_checkpoint_flags_and_before_the_restart_is_primed(world, capsys):
    assert call(world, '--max-updates-this-run', '1') == 0
    names = [entry[0] if entry[0] != 'groups' else 'groups:' + entry[1] for entry in logged(world)]
    assert names == ['argv', 'env', 'separate', 'fallbacks', 'freeze', 'flags', 'fix', 'groups:ZettHypernet',
                     'groups:LanguageModel', 'prime']
    assert ['fix', True, True] in logged(world)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{')]
    installed = [row for row in lines if row['stage'] == 'memory_fix_installed']
    assert len(installed) == 1 and {key: installed[0][key] for key in (
        'chunk_rows', 'activation_checkpointing', 'activation_checkpoint_input')} == dict(
        chunk_rows=16384, activation_checkpointing=False, activation_checkpoint_input=True)
    assert read(world.run / 'status.json')['memory_fix']['chunk_rows'] == 16384


@pytest.mark.parametrize('order,error', [
    ('lm,hn', 'built optimizer groups before the hypernetwork'),
    ('hn,hn', 'reached make_optimizer_groups twice'),
    ('lm', 'built optimizer groups before the hypernetwork'),
    ('', 'loaded without the memory execution'),
], ids=['language-model-first', 'hypernetwork-twice', 'no-hypernetwork', 'no-groups'])
@pytest.mark.parametrize('mode', ['train', 'eval20000'])
def test_the_restart_is_never_primed_or_evaluated_without_the_memory_fix(world, monkeypatch, order, error, mode):
    monkeypatch.setenv('STANDIN_GROUPS', order)
    write(world.root / 'eval-results.json', eval_results())
    options = ['--max-updates-this-run', '1'] if mode == 'train' else ['--mode', 'eval20000']
    with pytest.raises(ValueError, match=error):
        call(world, *options)
    assert not {'prime', 'evaluate'} & {entry[0] for entry in logged(world)}
    assert not (world.run / 'step-020001').exists()


@pytest.mark.parametrize('preset,expected', [(None, 'expandable_segments:True'), ('x', 'x')])
def test_the_trainer_runs_offline_with_the_h200_allocator_setting(world, monkeypatch, preset, expected):
    if preset is None:
        monkeypatch.delenv('PYTORCH_ALLOC_CONF')
    assert call(world, '--max-updates-this-run', '1') == 0
    assert ['env', 'false', '1', expected] in logged(world)


@pytest.mark.parametrize('variable,error', [
    ('STANDIN_SKIP_FLAGS', 'before the trainer set its activation-checkpoint flags'),
    ('STANDIN_FIX_REPLACES_PARAMETER', 'changed the hypernetwork parameters'),
])
def test_the_memory_fix_refuses_the_wrong_order_or_new_parameters(world, monkeypatch, variable, error):
    monkeypatch.setenv(variable, '1')
    with pytest.raises(ValueError, match=error):
        call(world, '--max-updates-this-run', '1')
    assert 'prime' not in [entry[0] for entry in logged(world)]
    status = read(world.run / 'status.json')
    assert status['stage'] == 'failed' and error in status['error'] and status['workers'] == []


def test_the_stop_timer_sends_this_process_sigterm(monkeypatch, process):
    sent, done, noted = [], threading.Event(), []
    monkeypatch.setattr(wrapper.os, 'kill', lambda pid, signum: (sent.append((pid, signum)), done.set()))
    signal.signal(signal.SIGTERM, lambda signum, frame: None)
    timer = wrapper.start_stop_timer(0.05, before=lambda: noted.append(len(sent)))
    assert timer.daemon and done.wait(5)
    assert sent == [(os.getpid(), signal.SIGTERM)] and noted == [0]


def test_the_stop_timer_waits_for_the_trainers_handler_and_can_be_cancelled(monkeypatch, process):
    sent, done = [], threading.Event()
    monkeypatch.setattr(wrapper.os, 'kill', lambda pid, signum: (sent.append((pid, signum)), done.set()))
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    timer = wrapper.start_stop_timer(0.01)
    assert not done.wait(0.5) and sent == []  # the default action would kill the job with nothing saved
    signal.signal(signal.SIGTERM, lambda signum, frame: None)
    assert done.wait(5) and sent == [(os.getpid(), signal.SIGTERM)]
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    cancelled = wrapper.start_stop_timer(0.01)
    time.sleep(0.2)
    cancelled.cancel()
    cancelled.join(5)
    assert not cancelled.is_alive() and len(sent) == 1


def test_the_stop_is_counted_from_the_wrappers_start(world, monkeypatch):
    parse, started = wrapper.parse, []

    def parse_earlier(argv=None):
        args = parse(argv)
        args.started -= started[0]  # as if the hash checks had taken this long
        return args

    timers = []
    monkeypatch.setattr(wrapper, 'parse', parse_earlier)
    monkeypatch.setattr(wrapper, 'start_stop_timer', lambda seconds, before=None: timers.append(seconds) or
                        SimpleNamespace(cancel=lambda: None))
    started.append(30)
    assert call(world, '--max-updates-this-run', '1', '--stop-after-seconds', '100') == 0
    assert 69 < timers[0] <= 70
    started[0] = 95
    world.log.unlink()
    with pytest.raises(ValueError, match='s of --stop-after-seconds are left'):
        call(world, '--max-updates-this-run', '1', '--stop-after-seconds', '100')
    assert not world.log.exists() and len(timers) == 1
    assert read(world.run / 'status.json')['state'] == 'failed'


def test_the_stop_timer_ends_a_job_with_a_full_restart_the_next_job_resumes_from(world, monkeypatch):
    monkeypatch.setattr(wrapper, 'MIN_STOP_SECONDS', 0)
    monkeypatch.setenv('STANDIN_SECONDS_PER_UPDATE', '0.01')
    assert call(world, '--stop-at-update', '40000', '--stop-after-seconds', '0.5') == 0
    assert logged(world)[0] == ['argv', expected_argv(world.code, world.inputs, world.run,
                                                      ['--stop-at-update', '40000'])]
    status = read(world.run / 'status.json')
    stopped = status['step']
    assert 20000 < stopped < 20500 and (status['stage'], status['latest_restart']) == ('stopped', stopped)
    assert jsonl(world.run / 'events.jsonl')[-1] == dict(stage='paused_at', step=stopped)
    off_grid = world.run / f'step-{stopped:06d}'
    assert manifest_matches(off_grid) and read(off_grid / 'manifest.json')['kind'] == 'full_restart_checkpoint'

    monkeypatch.setenv('STANDIN_SECONDS_PER_UPDATE', '0')
    assert call(world, '--max-updates-this-run', str(20500 - stopped)) == 0
    assert not off_grid.exists()  # the trainer prunes an unprotected restart before its next save
    assert sorted(p.name for p in world.run.glob('step-*')) == ['step-020000', 'step-020500']
    assert read(world.run / 'status.json')['step'] == 20500


# --- Saves: manifest and compaction -----------------------------------------------------------------------

def test_compaction_keeps_2000_multiples_the_newest_grid_restart_and_everything_up_to_20000(tmp_path):
    for step in (19500, 20000, 20500, 21000, 21500, 22000, 22500):
        full_save(tmp_path, step, 'trainer')
    before = {step: read(tmp_path / f'step-{step:06d}/manifest.json') for step in (20500, 21000, 21500)}
    assert wrapper.compact_grid_checkpoints(tmp_path) == [20500, 21000, 21500]
    for step, manifest in before.items():
        folder = tmp_path / f'step-{step:06d}'
        assert sorted(p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()) == [
            'hypernet/config.json', 'hypernet/model.safetensors', 'lm.pt', 'manifest.json']
        assert read(folder / 'manifest.json') == dict(
            step=step, kind='weights_only_checkpoint', trainer_sha256='trainer',
            files={name: manifest['files'][name] for name in wrapper.WEIGHT_FILES})
        assert manifest_matches(folder)
    for step in (19500, 20000, 22000, 22500):
        assert read(tmp_path / f'step-{step:06d}/manifest.json')['kind'] == 'full_restart_checkpoint'
        assert (tmp_path / f'step-{step:06d}/state.pt').is_file()
    assert wrapper.compact_grid_checkpoints(tmp_path) == []


def test_a_stop_between_saves_does_not_count_as_the_newer_restart(tmp_path):
    for step in (20000, 20500, 21000, 21217):
        full_save(tmp_path, step, 'trainer')
    assert wrapper.compact_grid_checkpoints(tmp_path) == [20500]
    assert (tmp_path / 'step-021000/state.pt').is_file() and (tmp_path / 'step-021217/state.pt').is_file()


def test_compaction_deletes_nothing_when_a_weight_file_differs_from_its_manifest(tmp_path):
    for step in (20500, 21000):
        full_save(tmp_path, step, 'trainer')
    write(tmp_path / 'step-020500/lm.pt', 'damaged')
    with pytest.raises(ValueError, match='Weight checksum mismatch: step-020500/lm.pt'):
        wrapper.compact_grid_checkpoints(tmp_path)
    assert (tmp_path / 'step-020500/optimizer.pt').is_file() and (tmp_path / 'step-020500/state.pt').is_file()
    assert read(tmp_path / 'step-020500/manifest.json')['kind'] == 'full_restart_checkpoint'


def test_a_save_with_unexpected_files_gets_no_manifest(tmp_path):
    folder = full_save(tmp_path, 20500, 'trainer')
    (folder / 'manifest.json').unlink()
    write(folder / 'hypernet/generation_config.json', '{}')
    with pytest.raises(ValueError, match='Unexpected files in a new save'):
        wrapper.write_manifest(folder, 20500, 'trainer')
    assert not (folder / 'manifest.json').exists()


# --- status.json ------------------------------------------------------------------------------------------

def test_status_is_replaced_atomically_with_the_dashboard_fields(tmp_path, monkeypatch):
    monkeypatch.setenv('USER', USER)
    monkeypatch.setenv('SLURM_JOB_ACCOUNT', 'stf')
    monkeypatch.setenv('SLURM_JOB_ID', '9001')
    replaced, real_replace = [], os.replace
    monkeypatch.setattr(wrapper.os, 'replace', lambda source, target: (replaced.append((Path(source), Path(target))),
                                                                       real_replace(source, target)))
    status = wrapper.Status(tmp_path, 20000)
    status.row(dict(stage='train', step=20001, peak_gib=120.5, tokenizer_vocab_size=108000, seconds=4.4))
    row = read(tmp_path / 'status.json')
    assert {key: row[key] for key in ('stage', 'step', 'completed', 'total', 'platform', 'profiles', 'state')} == dict(
        stage='train', step=20001, completed=20001, total=40000, platform='Tillicum · H200', profiles=['stf'],
        state='running')
    assert row['workers'] == [dict(id='9001', profile='stf', platform='Tillicum · H200', state='train',
                                   started_at=row['started_at'], eta_seconds=row['eta_seconds'])]
    assert row['eta_seconds'] > 0 and (row['continuation_completed'], row['continuation_total']) == (1, 20000)
    assert row['last_update']['peak_reserved_gib'] is None and row['at_utc'].endswith('+00:00')
    assert len(replaced) == 1 and replaced[0][1] == tmp_path / 'status.json'
    assert replaced[0][0].parent == tmp_path and replaced[0][0].name.startswith('.status.json.')
    status.row(dict(stage='paused_at', step=40000))
    assert (read(tmp_path / 'status.json')['stage'], read(tmp_path / 'status.json')['workers']) == ('complete', [])
    monkeypatch.delenv('SLURM_JOB_ACCOUNT')
    wrapper.Status(tmp_path, 20000).write('starting')
    assert read(tmp_path / 'status.json')['profiles'] == ['local']
    assert sorted(p.name for p in tmp_path.iterdir()) == ['status.json']


# --- The evaluation-only check ----------------------------------------------------------------------------

def eval_results(offset=0.0, **t2_counts):
    """What the trainer's evaluate() returns for T1 and T2: the logged values moved by `offset`."""
    results = []
    for row in wrapper.LOGGED_EVAL_20000:
        result = dict(generated_bpb=row['generated_bpb'] + offset, canonical_bpb=row['canonical_bpb'] - offset,
                      examples=row['examples'], bytes=row['bytes'], truncated_forms=row['truncated_forms'])
        if row['tokenizer'] == 'T2':
            result.update(t2_counts)
        results.append(result)
    return results


def snapshot(run):
    return {p.relative_to(run).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns, digest(p))
            for p in run.rglob('*') if p.is_file()}


@pytest.mark.parametrize('results,options,code,passed', [
    (eval_results(1e-5), [], 0, True),
    (eval_results(1e-3), [], 1, False),
    (eval_results(1e-3), ['--eval-tolerance', '2e-3'], 0, True),
    (eval_results(0.0, bytes=10611), [], 1, False),
    (eval_results(0.0, truncated_forms=89), [], 1, False),
    (eval_results(0.0, examples=93), [], 1, False),
    (eval_results(0.0)[:1], [], 1, False),
], ids=['within', 'beyond', 'wider-tolerance', 'other-bytes', 'other-truncated', 'other-examples', 'one-tokenizer'])
def test_the_evaluation_only_check_compares_with_the_logged_step_20000_values(world, capsys, results, options,
                                                                              code, passed):
    write(world.root / 'eval-results.json', results)
    before = snapshot(world.run)
    assert call(world, '--mode', 'eval20000', *options) == code
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert (report['stage'], report['step'], report['passed']) == ('eval20000_check', 20000, passed)
    assert [(row['generated_bpb'], row['canonical_bpb']) for row in report['results']] == [
        (row['generated_bpb'], row['canonical_bpb']) for row in results]
    if len(results) == 2:
        assert report['max_abs_difference'] == pytest.approx(abs(results[0]['generated_bpb'] - 1.0489674048491955))
    assert snapshot(world.run) == before
    entries = logged(world)
    names = [entry[0] for entry in entries]
    assert names == ['argv', 'env', 'separate', 'fallbacks', 'freeze', 'flags', 'fix', 'groups', 'groups',
                     'evaluate']
    assert entries[-1] == ['evaluate', 'source', 'tokenizer', 'fallback', 'eval', 2]
    argv = entries[0][1]
    assert argv[argv.index('--output') + 1] != str(world.run) and '--resume' in argv


def test_the_evaluation_only_check_needs_the_step_20000_restart(world):
    write(world.root / 'eval-results.json', eval_results())
    write(world.run / 'step-020000/lm.pt', 'other weights')
    with pytest.raises(ValueError, match='Restart checksum mismatch: step-020000/lm.pt'):
        call(world, '--mode', 'eval20000')
    assert not world.log.exists()


# --- Pins added after review: run files, the published restart, evaluation files, software -----------------

def test_pinned_run_files_restart_manifest_and_software_match_the_repository():
    bundle = read(ROOT / 'docs/raw-bpb-handoff/BUNDLE_MANIFEST.json')['files']
    assert wrapper.SOURCE_RUN_CONFIG_SHA256 == bundle['input/uniform_run_config.json']['sha256']
    assert wrapper.RUN_FILE_SHA256['heldout_tokenizers.json'] == bundle['input/uniform_heldout_tokenizers.json']['sha256']
    assert wrapper.RUN_FILE_SHA256['initial_eval.json'] == digest(ARCHIVE / 'uniform20k/run/initial_eval.json')
    # The Hub's run_config.json is the update-4,088 snapshot, which the guard must not take as the source.
    assert digest(ARCHIVE / 'uniform20k/run/run_config.json') != wrapper.SOURCE_RUN_CONFIG_SHA256
    manifest = ARCHIVE / 'uniform20k/checkpoints/step-020000/manifest.json'
    assert digest(manifest) == wrapper.RESTART_20000_MANIFEST_SHA256
    assert read(manifest)['files']['state.pt'] == dict(
        bytes=5988373, sha256='e607923736c5161554e0c82783ba1b9c6834813fdbb459898f40487e9e956c5a')
    assert {name for name in wrapper.INPUT_SHA256 if name.startswith('eval/')} == {
        name.removeprefix('input/') for name in bundle if name.startswith('input/eval/')}
    requirements = dict(line.split('==') for line in
                        (ROOT / 'docs/raw-bpb-handoff/requirements.txt').read_text().split())
    assert wrapper.SOFTWARE_PINS == {name: version for name, version in requirements.items()
                                     if name != 'huggingface_hub'}
    launcher = (ROOT / 'scripts/modal_anytok_pool_20k.py').read_text()
    assert dict(re.findall(r'"([a-z_]+)==([0-9.]+)"', launcher)) == wrapper.SOFTWARE_PINS
    assert f'add_python="{".".join(map(str, wrapper.PYTHON_VERSION))}"' in launcher


def test_the_trainers_configuration_keys_are_the_source_runs():
    """The guard compares whole configurations; the real main() must build the key set the source run saved."""
    main = next(node for node in ast.parse(TRAINER_SOURCE).body if isinstance(node, ast.FunctionDef)
                and node.name == 'main')
    literal = next(node.value for node in ast.walk(main) if isinstance(node, ast.Assign)
                   and [getattr(t, 'id', None) for t in node.targets] == ['config'] and isinstance(node.value, ast.Dict))
    keys = {ast.literal_eval(key) for key in literal.keys} | {'protected_steps'}
    assert keys == set(read(ARCHIVE / 'uniform20k/run/run_config.json'))


@pytest.mark.parametrize('name,error', [
    ('run_config.json', "run_config.json is not the source run's step-20,000 configuration"),
    ('heldout_tokenizers.json', "Run file differs from the source run's: heldout_tokenizers.json"),
    ('initial_eval.json', "Run file differs from the source run's: initial_eval.json"),
])
@pytest.mark.parametrize('mode', ['train', 'eval20000'])
def test_the_run_files_must_be_the_source_runs(world, name, error, mode):
    write(world.run / name, (world.run / name).read_text() + ' ')
    options = ['--max-updates-this-run', '1'] if mode == 'train' else ['--mode', 'eval20000']
    with pytest.raises(ValueError, match=re.escape(error)):
        call(world, *options)
    assert not world.log.exists()
    if mode == 'train':
        assert read(world.run / 'status.json')['state'] == 'failed'
    else:  # the evaluation-only check writes nothing into the run folder
        assert not (world.run / 'status.json').exists()


def test_after_the_first_resume_the_kept_modal_configuration_is_the_one_checked(world):
    assert call(world, '--max-updates-this-run', '1') == 0
    write(world.run / 'run_config.modal.json', (world.run / 'run_config.modal.json').read_text() + ' ')
    with pytest.raises(ValueError, match="run_config.modal.json is not the source run's"):
        call(world, '--max-updates-this-run', '1')


@pytest.mark.parametrize('change,error', [
    (lambda inputs: write(inputs / 'eval/web-en.jsonl.gz', 'other'), 'bundle manifest: eval/web-en.jsonl.gz'),
    (lambda inputs: (inputs / 'eval/code.jsonl.gz').unlink(), 'bundle manifest: eval/code.jsonl.gz'),
    (lambda inputs: write(inputs / 'eval/web-xx.jsonl.gz', 'new'), 'Unexpected evaluation file: eval/web-xx'),
], ids=['changed', 'missing', 'extra'])
def test_every_evaluation_file_is_pinned(world, change, error):
    change(world.inputs)
    with pytest.raises(ValueError, match=error):
        call(world, '--mode', 'eval20000')
    assert not world.log.exists()


@pytest.mark.parametrize('versions,python,error', [
    (dict(transformers='5.16.0'), None, 'transformers 5.16.0 \\(pinned 5.15.1\\)'),
    (dict(accelerate=None), None, 'accelerate None \\(pinned 1.14.0\\)'),
    (dict(torch='2.15.1+cu132'), None, 'torch 2.15.1'),
    ({}, (3, 11), 'Python .* \\(pinned 3.11\\)'),
], ids=['transformers', 'missing', 'torch', 'python'])
def test_the_software_must_be_the_source_runs(world, monkeypatch, versions, python, error):
    found = dict(wrapper.SOFTWARE_PINS, **versions)
    monkeypatch.setattr(wrapper, 'installed_version', found.get)
    if python:
        monkeypatch.setattr(wrapper, 'PYTHON_VERSION', python)
        monkeypatch.setattr(wrapper.sys, 'version_info', (3, 12, 1))
    with pytest.raises(ValueError, match="environment differs from the source run's image: " + error):
        call(world, '--max-updates-this-run', '1')
    assert not world.log.exists()


def test_the_step_20000_restart_must_carry_the_published_manifest(world):
    manifest = world.run / 'step-020000/manifest.json'
    write(manifest, json.dumps(read(manifest)))  # the same content, other bytes
    for options in (['--max-updates-this-run', '1'], ['--mode', 'eval20000']):
        with pytest.raises(ValueError, match='not the published step-20,000 manifest'):
            call(world, *options)
    assert not world.log.exists()


def test_a_module_imported_from_outside_the_staged_code_is_refused(world):
    outside = write(world.root / 'elsewhere/hf_hypernet/__init__.py', '')
    spec = importlib.util.spec_from_file_location('hf_hypernet', outside)
    sys.modules['hf_hypernet'] = importlib.util.module_from_spec(spec)
    with pytest.raises(ValueError, match='hf_hypernet was imported from outside the staged code'):
        call(world, '--max-updates-this-run', '1')
    assert 'prime' not in [entry[0] for entry in logged(world)]


# --- Guard and stop limits at a restart after 20,000 ------------------------------------------------------

def test_the_installed_guard_refuses_a_changed_configuration_at_a_later_restart(tmp_path):
    trainer = SimpleNamespace(check_resume_settings=lambda *args: None)
    saved, requested = guard_pair()
    write(tmp_path / 'run_config.json', json.dumps(saved))
    wrapper.install_guard(trainer, tmp_path, wrapper.CODE_SHA256)
    with pytest.raises(ValueError, match='only when resuming the step-20,000 restart'):
        trainer.check_resume_settings(saved, requested, False, 20500)
    assert not (tmp_path / 'run_config.modal.json').exists()


class Loaded(Exception):
    pass


def test_a_short_job_from_a_later_restart_may_end_exactly_at_40000(world, monkeypatch):
    full_save(world.run, 22000, world.trainer_sha256)
    monkeypatch.setattr(wrapper, 'load_trainer', lambda code: (_ for _ in ()).throw(Loaded()))
    with pytest.raises(Loaded):
        call(world, '--max-updates-this-run', '18000')
    with pytest.raises(ValueError, match='18001 updates from 22000 would pass 40000'):
        call(world, '--max-updates-this-run', '18001')


def test_the_restart_must_lie_between_20000_and_39999(world):
    full_save(world.run, 40000, world.trainer_sha256)
    with pytest.raises(ValueError, match='newest full restart is at 40000, outside 20000..39999'):
        call(world, '--max-updates-this-run', '1')


def test_a_restart_with_an_extra_file_is_refused(world):
    full_save(world.run, 20500, world.trainer_sha256)
    write(world.run / 'step-020500/hypernet/generation_config.json', '{}')
    with pytest.raises(ValueError, match='Unexpected files in the restart: step-020500'):
        call(world, '--max-updates-this-run', '1')
    assert not world.log.exists()


# --- Pre-flight: what a killed job leaves behind ------------------------------------------------------------

def kinds(run):
    return {step_name.name: (read(step_name / 'manifest.json')['kind'][:4] if (step_name / 'manifest.json').exists()
                             else 'none', (step_name / 'state.pt').is_file())
            for step_name in sorted(run.glob('step-*'))}


def resumed_from(capsys):
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{')]
    return ([row['step'] for row in lines if row['stage'] == 'verified_restart'],
            [row for row in lines if row['stage'] == 'preflight_repairs'])


def first_resume(world):
    """The first job's guard record, as every later job finds it."""
    assert call(world, '--max-updates-this-run', '500') == 0
    world.log.unlink()


def test_a_save_killed_before_its_manifest_is_adopted(world, capsys):
    first_resume(world)
    folder = full_save(world.run, 21000, world.trainer_sha256)
    (folder / 'manifest.json').unlink()
    capsys.readouterr()
    assert call(world, '--max-updates-this-run', '1') == 0
    verified, repairs = resumed_from(capsys)
    assert verified == [21000] and repairs[0]['adopted'] == 21000
    assert read(folder / 'manifest.json')['kind'] == 'full_restart_checkpoint' and manifest_matches(folder)


@pytest.mark.parametrize('damage,error', [
    (lambda folder: (folder / 'optimizer.pt').unlink(), 'not a whole save'),
    (lambda folder: write(folder / 'extra.bin', 'x'), 'not a whole save'),
], ids=['missing-file', 'extra-file'])
def test_a_save_without_manifest_that_is_not_whole_is_refused_with_the_remedy(world, damage, error):
    first_resume(world)
    folder = full_save(world.run, 21000, world.trainer_sha256)
    (folder / 'manifest.json').unlink()
    damage(folder)
    with pytest.raises(ValueError, match=error + '.*the next job resumes from step-020500'):
        call(world, '--max-updates-this-run', '1')
    assert not (folder / 'manifest.json').exists() and not world.log.exists()


def test_a_save_without_manifest_is_not_adopted_before_the_guard_kept_the_modal_configuration(world):
    folder = full_save(world.run, 20500, world.trainer_sha256)
    (folder / 'manifest.json').unlink()
    with pytest.raises(ValueError, match='nothing proves this continuation wrote it.*resumes from step-020000'):
        call(world, '--max-updates-this-run', '1')


def test_an_interrupted_compaction_and_deletion_and_staging_leftovers_are_finished(world, capsys):
    first_resume(world)
    full_save(world.run, 21000, world.trainer_sha256)
    full_save(world.run, 21500, world.trainer_sha256)
    # Compaction of 21000 killed after its manifest was rewritten, before both files were removed.
    manifest = read(world.run / 'step-021000/manifest.json')
    manifest.update(kind='weights_only_checkpoint', files={name: manifest['files'][name] for name in wrapper.WEIGHT_FILES})
    write(world.run / 'step-021000/manifest.json', json.dumps(manifest))
    # The trainer's prune of an off-grid restart killed half way, and a save killed before its rename.
    write(world.run / 'step-021237/lm.pt', 'remainder')
    write(world.run / '.writing-abc123/lm.pt', 'partial')
    write(world.run / 'step-021500/.manifest.json.77.1.tmp', '{')
    capsys.readouterr()
    assert call(world, '--max-updates-this-run', '1') == 0
    verified, repairs = resumed_from(capsys)
    assert verified == [21500]
    assert {key: repairs[0][key] for key in ('removed_staging', 'removed_temporaries', 'finished_compactions',
                                             'finished_deletions')} == dict(
        removed_staging=['.writing-abc123'], removed_temporaries=['step-021500/.manifest.json.77.1.tmp'],
        finished_compactions=[21000], finished_deletions=[21237])
    assert kinds(world.run)['step-021000'] == ('weig', False) and manifest_matches(world.run / 'step-021000')
    assert not (world.run / 'step-021237').exists() and not list(world.run.glob('.writing-*'))


def test_step_folders_newer_than_the_restart_are_moved_out_of_the_run_folder(world, capsys):
    # What a quarantined newer restart leaves above the restart: a weights-only grid folder.
    full_save(world.run, 20500, world.trainer_sha256)
    manifest = read(world.run / 'step-020500/manifest.json')
    manifest.update(kind='weights_only_checkpoint', files={name: manifest['files'][name] for name in wrapper.WEIGHT_FILES})
    write(world.run / 'step-020500/manifest.json', json.dumps(manifest))
    for name in ('optimizer.pt', 'state.pt'):
        (world.run / 'step-020500' / name).unlink()
    capsys.readouterr()
    assert call(world, '--max-updates-this-run', '1') == 0
    verified, repairs = resumed_from(capsys)
    assert verified == [20000] and repairs[0]['moved_aside'] == [20500]
    moved = list((world.root / 'run.interrupted').glob('*/step-020500'))
    assert len(moved) == 1 and manifest_matches(moved[0])
    assert sorted(p.name for p in world.run.glob('step-*')) == ['step-020000', 'step-020001']


@pytest.mark.parametrize('name', ['step-021500.bad', 'step-21500', 'step-021500-old'])
def test_an_odd_step_entry_stops_the_job_before_anything_changes(world, name):
    write(world.run / '.writing-abc/lm.pt', 'partial')
    write(world.run / name / 'lm.pt', 'x')
    with pytest.raises(ValueError, match=f'Unexpected entry {re.escape(name)} in the run folder'):
        call(world, '--max-updates-this-run', '1')
    assert (world.run / '.writing-abc').exists() and not world.log.exists()


@pytest.mark.parametrize('fails_early', [False, True], ids=['at-the-preflight', 'before-it'])
def test_a_second_job_leaves_a_live_jobs_folder_and_status_alone(world, fails_early):
    import fcntl
    live = write(world.run / 'status.json', dict(state='running', step=21234)).read_bytes()
    if fails_early:
        write(world.code / 'scripts/torch.py', '')
    with (world.run / '.run.lock').open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(world.run / '.writing-live/lm.pt', 'a save in progress')
        with pytest.raises((RuntimeError, ValueError), match='Unexpected module' if fails_early else
                           'Another process is training in this run folder'):
            call(world, '--max-updates-this-run', '1')
    assert (world.run / '.writing-live/lm.pt').exists() and (world.run / 'status.json').read_bytes() == live


def test_the_trainers_own_lock_refusal_leaves_the_status_alone(tmp_path):
    status = wrapper.Status(tmp_path, 21000)
    wrapper.report_failure(tmp_path, RuntimeError('Another process is already training in this output directory'),
                           status)
    assert not (tmp_path / 'status.json').exists()
    wrapper.report_failure(tmp_path, RuntimeError('CUDA out of memory'), status)
    assert read(tmp_path / 'status.json')['state'] == 'failed'


def test_a_kill_during_the_first_grid_save_after_an_off_grid_stop_falls_back_to_the_last_grid_restart(
        world, monkeypatch, capsys):
    assert call(world, '--max-updates-this-run', '1637') == 0  # stops off the grid at 21637
    assert kinds(world.run) == {'step-020000': ('full', True), 'step-020500': ('weig', False),
                                'step-021000': ('weig', False), 'step-021500': ('full', True),
                                'step-021637': ('full', True)}
    monkeypatch.setenv('STANDIN_KILL_AT_SAVE', '22000')
    with pytest.raises(RuntimeError, match='killed while saving'):
        call(world, '--max-updates-this-run', '363')
    # The trainer pruned 21637 before writing 22000; the grid restart 21500 is still whole.
    assert kinds(world.run) == {'step-020000': ('full', True), 'step-020500': ('weig', False),
                                'step-021000': ('weig', False), 'step-021500': ('full', True)}
    assert (world.run / '.writing-killed').is_dir() and read(world.run / 'status.json')['state'] == 'failed'
    monkeypatch.delenv('STANDIN_KILL_AT_SAVE')
    capsys.readouterr()
    assert call(world, '--max-updates-this-run', '500') == 0
    verified, repairs = resumed_from(capsys)
    assert verified == [21500] and repairs[0]['removed_staging'] == ['.writing-killed']
    assert kinds(world.run)['step-022000'] == ('full', True) and read(world.run / 'status.json')['step'] == 22000


# --- Saves: durability and parallel hashing ------------------------------------------------------------------

def test_a_new_save_is_hashed_in_parallel_and_made_durable_before_compaction(tmp_path, monkeypatch):
    folder = full_save(tmp_path, 20500, 'trainer')
    assert wrapper.hash_files(folder, wrapper.FULL_FILES) == {name: digest(folder / name) for name in wrapper.FULL_FILES}
    calls = []
    monkeypatch.setattr(wrapper, 'fsync_folder', lambda path: calls.append(('fsync', path.name,
                                                                            (path / 'manifest.json').exists())))
    monkeypatch.setattr(wrapper, 'compact_grid_checkpoints', lambda run: calls.append(('compact', run.name)) or [])

    def save(output, step, *rest, **options):
        for name in wrapper.FULL_FILES:
            write(Path(output) / f'step-{step:06d}' / name, f'{step}:{name}')

    trainer = SimpleNamespace(save_checkpoint=save)
    wrapper.install_saves(trainer, 'trainer')
    trainer.save_checkpoint(tmp_path, 21000)
    assert calls == [('fsync', 'step-021000', True), ('compact', tmp_path.name)]


def test_fsync_folder_syncs_a_save_without_changing_it(tmp_path):
    folder = full_save(tmp_path, 20500, 'trainer')
    before = snapshot(folder)
    wrapper.fsync_folder(folder)
    assert snapshot(folder) == before


# --- status.json is monitoring only ---------------------------------------------------------------------------

def test_a_non_finite_evaluation_still_gives_a_valid_status(tmp_path):
    status = wrapper.Status(tmp_path, 20000)
    status.row(dict(stage='eval', step=20500, results=[dict(generated_bpb=float('nan'), canonical_bpb=float('inf'))]))
    assert read(tmp_path / 'status.json')['last_eval'] == dict(step=20500, results=[
        dict(generated_bpb=None, canonical_bpb=None)])


def test_a_status_failure_never_stops_training(world, monkeypatch, capsys):
    def broken(self, event):
        raise OSError('disk quota exceeded')

    monkeypatch.setattr(wrapper.Status, 'row', broken)
    assert call(world, '--max-updates-this-run', '500') == 0
    assert jsonl(world.run / 'events.jsonl')[-1] == dict(stage='paused_at', step=20500)
    assert 'status_write_failed' in capsys.readouterr().out


def test_the_restart_is_the_newest_folder_with_state_pt(tmp_path):
    full_save(tmp_path, 20000, 'trainer')
    full_save(tmp_path, 20500, 'trainer')
    (tmp_path / 'step-020500/state.pt').unlink()
    assert wrapper.newest_full_restart(tmp_path).name == 'step-020000'
    assert wrapper.newest_full_restart(tmp_path / 'empty') is None
