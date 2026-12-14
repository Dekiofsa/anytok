"""Run the online tokenizer training from scratch for 20,000 updates, with or without its learning policy.

Online-RL started from Uniform's step 20,000 and trained 20,000 more updates on tokenizers built on the fly
from a learning policy's proposals. This wrapper runs the same launcher, unchanged, from the start every
from-scratch run of this project used: the pretrained SmolLM2, the identity-warmed hypernetwork and a fresh
AdamW whose learning-rate schedule runs positions 0 to 19,999 (the published raw-bpb-rl-20k step-000000).

    python /path/to/run_online_from_scratch.py --launcher CLONE/scripts/run_online_tokenizer_training.py \
        --policy learning|none --inputs INPUT --checkpoint START --output RUN [--stop-after N] [--resume]

--policy learning keeps the launcher's learning policy (Online-RL from scratch); --policy none replaces its
update with nothing (the policy keeps its starting parameters, as in the no-policy run). The two runs differ
in that option only. Every other argument goes to the launcher unchanged. None of its files is edited. These
names in the loaded launcher module are replaced before its main() runs:

* CHECKPOINT_SHA becomes the digest of the start's manifest.json and INITIAL_STEP becomes 0, so the launcher
  verifies the start's files and labels its rows with the update count.
* load_trainer shifts the trainer's set_learning_rates: the launcher asks for position 20,000 + update - 1;
  the trainer is given update - 1. Every call is checked inside the update, before any gradient: the
  position, the rates against the trainer's own schedule and this file's closed form, 0.0 at update 1, and
  the four optimizer groups' rates.
* verify_optimizer accepts the start's empty AdamW at a fresh start and, on a resume, runs the launcher's own
  check and then wants every step counter at or below the restart's update, with the highest equal to it.
* JointScorer becomes a subclass that knows whether the launcher started from the start or from a restart
  save, refuses to train before the optimizer was checked, and wants exactly one learning-rate call per
  update whose rates are the ones the update reports.
* atomic_json and read are wrapped for run-config.json. The launcher's description of the run must equal
  Online-RL's saved one (online-run-config.json next to this file) except for the start (initial_checkpoint,
  initial_student_step, final_student_step) and, with --policy none, the policy. Fields recording the start,
  the learning-rate positions, the mode and this file's hash are added. On --resume the stored file is turned
  back before the launcher compares it, so its own check still guards every other field.
* atomic_json also writes status.json, which the launcher rewrites at every update, over the existing file:
  the same bytes, written from its start and cut to their length, with no temporary file. On the cluster's
  scratch filesystem making a new file could stall for tens of seconds while an overwrite took milliseconds.
  The first write (no status.json yet) and any OSError go to the launcher's writer; so do all other files.
* with --policy none only: PolicyState becomes a subclass whose observe() does nothing (copied from the
  no-policy wrapper).

Before the launcher touches the output folder, this wrapper refuses: another launcher; a changed reference;
an online_tokenizer_training.py that does not set the learning rate with the one line it undoes; a start
folder inside the output folder; an output folder holding a step-000000; and a --resume of a folder this
wrapper version did not start with the same --policy.

To compare everything that can be compared before a job is submitted (no torch):

    python /path/to/run_online_from_scratch.py --preflight --launcher CLONE/scripts/... --policy MODE \
        --start START --inputs INPUT [--staged PARENT]

It checks the launcher, its six source files, the tokenizer generator and the trainer's files (as the
no-policy preflight does), the learning-rate line, the start's manifest (byte for byte) and its four files,
and the two warm-up files, then prints the run description the job would write.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
# Online-RL's own run-config.json (the completed run of 2026-11-30), byte for byte.
REFERENCE = HERE / 'online-run-config.json'
REFERENCE_SHA256 = '735c0a17321d2de9d093cfd40e5959155f3f93839611d4e80f1a0c8b6ba1e6b8'
# scripts/run_online_tokenizer_training.py as Online-RL used it (upstream 384350b plus the gap-reward patch).
LAUNCHER_SHA256 = 'bec4c5926daf66d8d6de297004fc375de4c927c009e7196246363bb1ddfe129e'
CONFIG_NAME = 'run-config.json'
STATUS_NAME = 'status.json'
LEARNING_POLICY = 'direct REINFORCE'
NO_POLICY = 'none: the tokenizer policy keeps its starting parameters and is never updated'
POLICY_UPDATE = ('never: PolicyState.observe is replaced by a function that does nothing '
                 '(no baseline, no gradient, no optimizer step)')
POLICY_MODES = ('learning', 'none')

# The start: Hugging Face Dekiofsa/RLtokenizers, raw-bpb-rl-20k/step-000000, the step-0 full restart the
# raw-BPB trainer wrote before its first update. Its manifest.json, byte for byte, is next to this file.
START_MANIFEST = HERE / 'scratch-start-manifest.json'
START_MANIFEST_SHA256 = '143b853f8c72bfaa8f52b2ef23613924435a8b6399af6474174652277a2bb3c3'
# sha256 of json.dumps(manifest, sort_keys=True), the launcher's digest of a checkpoint manifest
START_DIGEST = 'ef61582a643cbbaac76bd7e422767d4a7be67eacffc3261283127c3a423e09e0'
# name: (bytes, sha256) of the four files the launcher loads from the start
START_FILES = {
    'lm.pt': (7248239832, 'd6cc1e7e0b33e10b3bcfc7f141d161ac62bd4277c9da4326d5c16b0e3c8620a1'),
    'hypernet/config.json': (2382, '22cb4f86771ec9ca181ff9b32017981707d08f7848f6923f91028c708aca2c8d'),
    'hypernet/model.safetensors': (1376918848, 'dd5d0a82a00126e1a59dc6e909a059736484f867d848984447c836967277ae2d'),
    'optimizer.pt': (2553, '525c42c0a3559a9da24729769acb4242b68c16d7bdb5f0abf14dc9883a740ffc'),
}
# The identity-warmed hypernetwork in the inputs, as docs/raw-bpb-handoff/BUNDLE_MANIFEST.json lists it.
WARMUP_FILES = {
    'warmup/config.json': (2051, '864a608717ca78bb73b059caa5bf47cb4ceb00a3a94cc4e406a57cd8601f4cb8'),
    'warmup/model.safetensors': (1376746800, 'a41fb71cadc201ae6bbdfa5baf5abb225f58da1b7a8f4b9fc70b7575f2b0647b'),
}

TOTAL_UPDATES = 20000
# online_tokenizer_training.py asks for position 20000 + step - 1 (Online-RL continued Uniform's schedule).
OFFSET = 20000
OFFSET_LINE = 'hn_lr, lm_lr = trainer.set_learning_rates(optimizer, 20000 + step - 1)'
HN_PEAK, LM_PEAK = 6e-5, 1e-6
MAIN_UPDATES, RAMP_UPDATES = 190_000, 10_000
RELATIVE_TOLERANCE = 1e-12
GROUP_WEIGHT_DECAY = [0.01, 0.0, 0.01, 0.0]
BETAS, EPS = (0.9, 0.95), 1e-8

START = 'from scratch: pretrained SmolLM2, identity-warmed hypernetwork, empty AdamW (raw-bpb-rl-20k step-000000)'
LEARNING_RATE_POSITIONS = 'update - 1: positions 0 to 19,999 of the 190,000-update schedule'
ADDED_FIELDS = ('start', 'learning_rate_positions', 'policy_mode', 'from_scratch_wrapper', 'online_run_config',
                'policy_update')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def manifest_digest(value):
    """The launcher's digest of a checkpoint manifest (online_reward_scoring.digest)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_reference():
    """Online-RL's saved configuration, checked against its pinned hash."""
    if file_sha256(REFERENCE) != REFERENCE_SHA256:
        raise ValueError(f'{REFERENCE} is not Online-RL\'s run-config.json')
    reference = json.loads(REFERENCE.read_text())
    if reference.get('policy') != LEARNING_POLICY or reference.get('launcher') != LAUNCHER_SHA256:
        raise ValueError(f'{REFERENCE} does not describe the launcher this wrapper was written for')
    return reference


# ---------------------------------------------------------------------------------------------------------
# The run's description


def expected_identity(reference, smoke):
    """What the launcher, with the start's names replaced, must describe: Online-RL's run but for the start."""
    return dict(reference, initial_checkpoint=START_DIGEST, initial_student_step=0,
                final_student_step=TOTAL_UPDATES, smoke=smoke)


def to_from_scratch(identity, wrapper_sha, reference, mode):
    """The launcher's description of this run, with the start, the mode and this wrapper recorded.

    It must first equal Online-RL's description in every field except the three that name the start
    (`smoke` may differ), so that the only differences are the start and, with mode none, the policy.
    """
    if mode not in POLICY_MODES:
        raise ValueError(f'Unknown policy mode {mode!r}')
    if not isinstance(identity, dict):
        raise ValueError('The launcher\'s description of the run is not a dictionary')
    expected = expected_identity(reference, identity.get('smoke'))
    if identity != expected or not isinstance(identity.get('smoke'), bool):
        differing = sorted(key for key in set(identity) | set(expected)
                           if key not in identity or key not in expected or identity[key] != expected[key]
                           or (key == 'smoke' and not isinstance(identity[key], bool)))
        raise ValueError('This run would differ from Online-RL in more than the start and the policy: '
                         + ', '.join(differing))
    written = dict(identity, start=START, learning_rate_positions=LEARNING_RATE_POSITIONS, policy_mode=mode,
                   from_scratch_wrapper=wrapper_sha, online_run_config=REFERENCE_SHA256)
    if mode == 'none':
        written.update(policy=NO_POLICY, policy_update=POLICY_UPDATE)
    return written


def from_from_scratch(stored, wrapper_sha, mode):
    """Turn a stored run-config.json of this wrapper back into what the launcher compares on --resume."""
    if (not isinstance(stored, dict) or stored.get('start') != START
            or stored.get('learning_rate_positions') != LEARNING_RATE_POSITIONS
            or stored.get('online_run_config') != REFERENCE_SHA256 or 'from_scratch_wrapper' not in stored):
        raise ValueError('This folder was not started by the from-scratch wrapper: its run-config.json does not say so')
    if stored.get('policy_mode') != mode:
        raise ValueError(f'This folder was started with --policy {stored.get("policy_mode")}, not --policy {mode}')
    policy, update = (NO_POLICY, POLICY_UPDATE) if mode == 'none' else (LEARNING_POLICY, None)
    if stored.get('policy') != policy or ('policy_update' in stored) != (mode == 'none') \
            or stored.get('policy_update') != update:
        raise ValueError(f'The run-config.json\'s policy fields do not say --policy {mode}')
    if stored['from_scratch_wrapper'] != wrapper_sha:
        raise ValueError('This folder was started by a different version of the from-scratch wrapper')
    plain = {key: value for key, value in stored.items() if key not in ADDED_FIELDS}
    plain['policy'] = LEARNING_POLICY
    return plain


# ---------------------------------------------------------------------------------------------------------
# The policy that never learns (mode none). Copied from hyak/online-no-policy/run_online_no_policy.py; a test
# keeps the copy identical.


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


# ---------------------------------------------------------------------------------------------------------
# The learning rate, the optimizer and the scorer


def schedule(position, peak):
    """The trainer's zett_main_learning_rate (190,000 updates, 10,000-update ramp, floor 10%), written out."""
    if not 0 <= position <= MAIN_UPDATES:
        raise ValueError(f'Learning-rate position {position} is outside the schedule')
    if position < RAMP_UPDATES:
        return peak * position / RAMP_UPDATES
    fraction = (position - RAMP_UPDATES) / (MAIN_UPDATES - RAMP_UPDATES)
    return peak * (0.1 + 0.9 * (1.0 + math.cos(math.pi * fraction)) / 2.0)


def nearly(value, expected):
    return value == expected or abs(value - expected) <= RELATIVE_TOLERANCE * max(abs(value), abs(expected))


class RunState:
    """What the replaced names share during one launcher run."""

    def __init__(self, mode, checkpoint, output, resume):
        self.mode = mode
        self.checkpoint = Path(checkpoint).resolve() if checkpoint is not None else None
        self.output = Path(output).resolve() if output is not None else None
        self.resume = bool(resume)
        self.kind = None                # 'fresh' (from the start) or 'resume' (from a restart save)
        self.resume_step = None
        self.step = None
        self.lr_calls = 0
        self.applied = None
        self.optimizer_checked = False
        self.trainer_patched = False


def shift_learning_rates(trainer, run):
    """Give the trainer's set_learning_rates position update - 1 where the launcher asks for 20000 + update - 1."""
    original = getattr(trainer, 'set_learning_rates', None)
    reference = getattr(trainer, 'zett_main_learning_rate', None)
    if not callable(original) or not callable(reference):
        raise ValueError('The trainer has no set_learning_rates or zett_main_learning_rate')
    if getattr(original, 'from_scratch_run', None) is not None:
        raise ValueError('The trainer\'s learning rates are already shifted')

    def set_learning_rates(optimizer, position):
        update = position - OFFSET + 1
        if run.step is None or update != run.step or not 1 <= update <= TOTAL_UPDATES:
            raise ValueError(f'Learning-rate position {position} is not {OFFSET} + update - 1 for update {run.step}, '
                             'so the shift to update - 1 would be wrong')
        if run.lr_calls:
            raise ValueError(f'A second learning-rate call in update {update}')
        position = update - 1
        rates = original(optimizer, position)
        hn_lr, lm_lr = rates
        if (hn_lr, lm_lr) != (reference(position, HN_PEAK), reference(position, LM_PEAK)):
            raise ValueError(f'The trainer set {rates} at update {update}, not its own schedule at position {position}')
        if update == 1 and (hn_lr, lm_lr) != (0.0, 0.0):
            raise ValueError(f'The trainer set {rates} at update 1, not (0.0, 0.0)')
        if not (nearly(hn_lr, schedule(position, HN_PEAK)) and nearly(lm_lr, schedule(position, LM_PEAK))):
            raise ValueError(f'The trainer\'s schedule gives {rates} at position {position}, not the from-scratch '
                             'schedule (peaks 6e-5 and 1e-6, 10,000-update ramp, 190,000 updates)')
        groups = [group['lr'] for group in optimizer.param_groups]
        if groups != [hn_lr, hn_lr, lm_lr, lm_lr]:
            raise ValueError(f'The optimizer\'s learning rates are {groups} at update {update}, '
                             f'not [{hn_lr}, {hn_lr}, {lm_lr}, {lm_lr}]')
        run.lr_calls += 1
        run.applied = (hn_lr, lm_lr)
        return rates

    set_learning_rates.from_scratch_run = run
    set_learning_rates.original = original
    trainer.set_learning_rates = set_learning_rates
    run.trainer_patched = True
    return trainer


def fresh_optimizer_problems(state, groups, fused=None):
    """Why an AdamW state is not the start's empty one; `fused` is checked when given."""
    problems = []
    if len(state):
        problems.append(f'it holds state for {len(state)} parameters')
    if len(groups) != 4:
        return problems + [f'it has {len(groups)} parameter groups, not 4']
    if [group['lr'] for group in groups] != [0.0] * 4:
        problems.append(f'its learning rates are {[group["lr"] for group in groups]}, not 0.0')
    if [group['weight_decay'] for group in groups] != GROUP_WEIGHT_DECAY:
        problems.append(f'its weight decays are {[group["weight_decay"] for group in groups]}, not {GROUP_WEIGHT_DECAY}')
    if [tuple(group['betas']) for group in groups] != [BETAS] * 4:
        problems.append(f'its betas are {[tuple(group["betas"]) for group in groups]}, not {BETAS}')
    if [group['eps'] for group in groups] != [EPS] * 4:
        problems.append(f'its eps values are {[group["eps"] for group in groups]}, not {EPS}')
    if fused is not None and [group.get('fused') for group in groups] != [fused] * 4:
        problems.append(f'its fused flags are {[group.get("fused") for group in groups]}, not {fused}')
    return problems


def step_counters(state, restart_step):
    """Problems with the per-parameter step counters of a restart save's AdamW, and a summary of them."""
    counters = [int(float(entry['step'])) for entry in state.values() if 'step' in entry]
    summary = dict(optimizer_state_entries=len(state), max_step=max(counters, default=None),
                   entries_below=sum(1 for counter in counters if counter < restart_step), restart_step=restart_step)
    if not counters:
        return [f'the optimizer has no step counters at the restart from update {restart_step}'], summary
    if max(counters) != restart_step:
        return [f'the optimizer\'s step counters reach {max(counters)}, not the restart\'s update {restart_step} '
                '(a state that continued Uniform\'s would be 20,000 higher)'], summary
    return [], summary


def classify(run, checkpoint):
    """Fresh (the launcher loads the start) or resume (it loads a restart save in the output folder)."""
    path = Path(checkpoint).resolve()
    if run.checkpoint is not None and path == run.checkpoint:
        run.kind, run.resume_step = 'fresh', None
        return
    match = re.fullmatch(r'step-(\d{6})', path.name)
    if run.output is None or path.parent != run.output or not match or int(match.group(1)) < 1:
        raise ValueError(f'The launcher loads {path}, which is neither the start given as --checkpoint nor a '
                         'restart save step-NNNNNN in the output folder')
    run.kind, run.resume_step = 'resume', int(match.group(1))


def write_status(path, value, write_json):
    """Write status.json over the existing file, byte for byte what the launcher's atomic_json writes, without
    making a new file. With no file yet, or on any OSError, the launcher's own writer `write_json` does it."""
    try:
        with Path(path).open('r+b') as stream:          # no O_CREAT, no truncation on open
            stream.write((json.dumps(value, indent=2, sort_keys=True) + '\n').encode())
            stream.truncate()                           # cut what is left of a longer previous text
    except OSError:
        return write_json(path, value)


REQUIRED_NAMES = ('PolicyState', 'JointScorer', 'atomic_json', 'read', 'load_trainer', 'verify_optimizer', 'main',
                  'CHECKPOINT_SHA', 'INITIAL_STEP', 'TOTAL_UPDATES')


def patch(module, mode, run, wrapper_sha, reference):
    """Replace the start's names, the learning-rate position, the optimizer check, the scorer, the two
    run-config.json accessors and the status.json writer in the loaded launcher; with mode none also the
    policy's learning step."""
    if mode not in POLICY_MODES:
        raise ValueError(f'Unknown policy mode {mode!r}')
    for name in REQUIRED_NAMES:
        if not hasattr(module, name):
            raise ValueError(f'The launcher has no {name}')
    if (module.CHECKPOINT_SHA != reference['initial_checkpoint']
            or module.INITIAL_STEP != reference['initial_student_step'] or module.TOTAL_UPDATES != TOTAL_UPDATES):
        raise ValueError('The launcher does not start from Uniform\'s step 20,000 the way Online-RL did')
    write_json, read_json = module.atomic_json, module.read
    load_original, verify_original, base = module.load_trainer, module.verify_optimizer, module.JointScorer

    def atomic_json(path, value):
        if Path(path).name == STATUS_NAME:
            return write_status(path, value, write_json)
        if Path(path).name == CONFIG_NAME:
            value = to_from_scratch(value, wrapper_sha, reference, mode)
        return write_json(path, value)

    def read(path):
        value = read_json(path)
        return from_from_scratch(value, wrapper_sha, mode) if Path(path).name == CONFIG_NAME else value

    def load_trainer(code):
        return shift_learning_rates(load_original(code), run)

    def verify_optimizer(scorer, optimizer):
        if run.kind == 'fresh':
            problems = fresh_optimizer_problems(optimizer.state, optimizer.param_groups)
            if problems:
                raise ValueError('The start\'s optimizer is not an empty AdamW: ' + '; '.join(problems))
            sizes = [len(group['params']) for group in optimizer.param_groups]
            print(json.dumps(dict(from_scratch_start=dict(optimizer_state_entries=0, group_sizes=sizes))), flush=True)
        elif run.kind == 'resume':
            verify_original(scorer, optimizer)
            problems, summary = step_counters(optimizer.state, run.resume_step)
            if problems:
                raise ValueError('The restart\'s optimizer is not this run\'s: ' + '; '.join(problems))
            print(json.dumps(dict(from_scratch_resume=summary)), flush=True)
        else:
            raise ValueError('The optimizer was checked before the scorer knew whether this is a fresh start or a resume')
        run.optimizer_checked = True

    class FromScratchScorer(base):

        def __init__(self, trainer, inputs, checkpoint, recipe):
            classify(run, checkpoint)
            if not run.trainer_patched or getattr(trainer.set_learning_rates, 'from_scratch_run', None) is not run:
                raise ValueError('The trainer\'s learning rates were not shifted to positions update - 1')
            super().__init__(trainer, inputs, checkpoint, recipe)

        def update(self, batch, optimizer, step, reward_callback=None):
            if not run.optimizer_checked:
                raise ValueError('An update was asked for before the optimizer was checked')
            run.step, run.lr_calls, run.applied = step, 0, None
            result = super().update(batch, optimizer, step, reward_callback=reward_callback)
            if run.lr_calls != 1:
                raise ValueError(f'Update {step} set the learning rates {run.lr_calls} times through the shifted '
                                 'function, not once')
            if (result['hn_lr'], result['lm_lr']) != run.applied:
                raise ValueError(f'Update {step} reports the rates {(result["hn_lr"], result["lm_lr"])}, not the '
                                 f'ones it set, {run.applied}')
            return result

    module.CHECKPOINT_SHA = START_DIGEST
    module.INITIAL_STEP = 0
    module.load_trainer, module.verify_optimizer, module.JointScorer = load_trainer, verify_optimizer, FromScratchScorer
    module.atomic_json, module.read = atomic_json, read
    if mode == 'none':
        module.PolicyState = make_no_policy_state(module.PolicyState)
    return run


# ---------------------------------------------------------------------------------------------------------
# Loading the launcher and the checks before it runs


def load_launcher(path):
    """Load the launcher as a module without running its main(), with its own folder first on the path."""
    path = Path(path).resolve()
    if file_sha256(path) != LAUNCHER_SHA256:
        raise ValueError(f'{path} is not the launcher Online-RL used')
    # A plain launcher run has the launcher's folder first on the import path and this folder nowhere.
    sys.path[:] = [entry for entry in sys.path if Path(entry or '.').resolve() != HERE]
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('run_online_tokenizer_training', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def offset_problems(launcher, reference):
    """The learning-rate line this wrapper undoes must be in online_tokenizer_training.py exactly once."""
    source = Path(launcher).resolve().with_name('online_tokenizer_training.py')
    if not source.is_file():
        return [f'{source} does not exist']
    count = sum(1 for line in source.read_text().splitlines() if line.strip() == OFFSET_LINE)
    problems = [] if count == 1 else [f'{source} sets the learning rate with "{OFFSET_LINE}" {count} times, not once']
    if file_sha256(source) != reference['sources']['online_tokenizer_training.py']:
        problems.append(f'{source} is not the file Online-RL used')
    return problems


def file_problems(folder, table):
    problems = []
    for name, (size, expected) in sorted(table.items()):
        path = Path(folder) / name
        if not path.is_file():
            problems.append(f'{path} is missing')
        elif path.stat().st_size != size:
            problems.append(f'{path} has {path.stat().st_size} bytes, not {size}')
        elif file_sha256(path) != expected:
            problems.append(f'{path} does not have the pinned SHA-256')
    return problems


def start_manifest_problems(start):
    """The start's manifest.json must be the published one, byte for byte, and list the pinned files."""
    if not START_MANIFEST.is_file() or file_sha256(START_MANIFEST) != START_MANIFEST_SHA256:
        return [f'{START_MANIFEST} is not the published manifest of raw-bpb-rl-20k/step-000000']
    pinned = START_MANIFEST.read_bytes()
    listed = json.loads(pinned)
    problems = []
    if manifest_digest(listed) != START_DIGEST:
        problems.append(f'{START_MANIFEST} does not have the digest {START_DIGEST}')
    if {name: (listed['files'][name]['bytes'], listed['files'][name]['sha256']) for name in START_FILES
            if name in listed['files']} != START_FILES:
        problems.append(f'{START_MANIFEST} does not list the pinned start files')
    manifest = Path(start) / 'manifest.json'
    if not manifest.is_file():
        problems.append(f'{manifest} is missing')
    elif manifest.read_bytes() != pinned:
        problems.append(f'{manifest} is not byte-equal to {START_MANIFEST.name}')
    return problems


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


def preflight(launcher, staged_parent, reference, start, inputs):
    """Everything that can be compared before a job exists. Returns the problems and where the staged
    trainer is (None when it cannot be named)."""
    problems = []
    staged_folder = None
    launcher = Path(launcher).resolve()
    if not launcher.is_file() or file_sha256(launcher) != LAUNCHER_SHA256:
        problems.append(f'{launcher} is not the launcher Online-RL used')
    for name, expected in sorted(reference['sources'].items()):
        source = launcher.with_name(name)
        if not source.is_file() or file_sha256(source) != expected:
            problems.append(f'{name} next to the launcher is not the file Online-RL used')
    problems += [problem for problem in offset_problems(launcher, reference) if 'is not the file' not in problem]
    try:
        import anytok_online
        generator = [file_sha256(anytok_online.__file__), file_sha256(anytok_online.anytok_online_native.__file__)]
    except Exception as exc:
        problems.append(f'the tokenizer generator cannot be read in this Python environment: {exc}')
    else:
        if generator != reference['generator']:
            problems.append('the tokenizer generator in this Python environment is not the one Online-RL used')
    try:
        hashes, folder, manifest = trainer_manifest(launcher)
    except Exception as exc:
        problems.append(f'the trainer\'s files cannot be read through run_raw_bpb_training.py: {exc}')
    else:
        if manifest != reference['trainer']:
            problems.append('the trainer\'s files in the clone are not the ones Online-RL used')
        elif staged_parent is not None:
            # prepare_code() reuses this folder and refuses to start when a file in it was modified
            staged = Path(staged_parent) / folder
            staged_folder = staged
            changed = sorted(name for name, expected in hashes.items()
                             if (staged / name).is_file() and file_sha256(staged / name) != expected)
            if changed:
                problems.append(f'staged trainer files in {staged} were modified: ' + ', '.join(changed[:5]))
    problems += start_manifest_problems(start)
    problems += file_problems(start, START_FILES)
    problems += file_problems(inputs, WARMUP_FILES)
    return problems, staged_folder


def require_resumable(output, wrapper_sha, mode):
    """Refuse a --resume of a folder this wrapper did not start with this mode, before the launcher writes there."""
    if output is None:
        raise ValueError('--resume needs --output')
    config = Path(output) / CONFIG_NAME
    if not config.is_file():
        raise ValueError(f'Nothing to resume: {config} does not exist')
    from_from_scratch(json.loads(config.read_text()), wrapper_sha, mode)


def refuse_before_launch(seen, launcher, wrapper_sha, mode, reference):
    """The refusals that need no launcher: each one leaves the output folder as it is."""
    problems = offset_problems(launcher, reference)
    if problems:
        raise ValueError('; '.join(problems))
    if seen.checkpoint is not None and seen.output is not None:
        checkpoint, output = Path(seen.checkpoint).resolve(), Path(seen.output).resolve()
        if checkpoint == output or output in checkpoint.parents:
            raise ValueError(f'The start {checkpoint} is inside the output folder {output}')
    if seen.output is not None and (Path(seen.output) / 'step-000000').exists():
        raise ValueError(f'{Path(seen.output) / "step-000000"} exists; the launcher would take a step-0 save in '
                         'the output folder for a restart')
    if seen.resume:
        require_resumable(seen.output, wrapper_sha, mode)


def peek_arguments(rest):
    """The launcher's own options, read the way its parser reads them (it accepts unambiguous prefixes)."""
    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument('--inputs', type=Path)
    peek.add_argument('--checkpoint', type=Path)
    peek.add_argument('--output', type=Path)
    peek.add_argument('--stop-after', type=int)
    peek.add_argument('--resume', action='store_true')
    peek.add_argument('--prepare-only', action='store_true')
    peek.add_argument('--smoke', action='store_true')
    seen, _ = peek.parse_known_args(rest)
    return seen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument('--launcher', type=Path, required=True,
                        help='scripts/run_online_tokenizer_training.py in the clone Online-RL used')
    parser.add_argument('--policy', choices=POLICY_MODES, required=True,
                        help='learning: the launcher\'s policy learns (Online-RL); none: it never learns')
    parser.add_argument('--preflight', action='store_true',
                        help='compare everything that can be compared before a job, print the run description, exit')
    parser.add_argument('--start', type=Path, help='with --preflight: the start folder (raw-bpb-rl-20k step-000000)')
    parser.add_argument('--staged', type=Path, help='with --preflight: the folder that holds the staged trainer')
    own, rest = parser.parse_known_args(argv)
    wrapper_sha = file_sha256(__file__)
    if own.preflight:
        more = argparse.ArgumentParser(prog=f'{parser.prog} --preflight', allow_abbrev=False)
        more.add_argument('--inputs', type=Path, required=True, help='the inputs folder (holds warmup/)')
        inputs = more.parse_args(rest).inputs
        if own.start is None:
            parser.error('--preflight needs --start')
        expected = None
        try:
            reference = load_reference()
            problems, staged = preflight(own.launcher, own.staged, reference, own.start, inputs)
            expected = to_from_scratch(expected_identity(reference, False), wrapper_sha, reference, own.policy)
        except (ValueError, OSError, KeyError) as exc:
            problems, staged = [str(exc)], None
        print(json.dumps(dict(preflight='failed' if problems else 'passed', problems=problems, policy_mode=own.policy,
                              staged_trainer=str(staged) if staged else None,
                              staged_trainer_present=bool(staged and staged.is_dir()),
                              expected_run_config=expected), indent=2, sort_keys=True))
        raise SystemExit(1 if problems else 0)
    if own.start is not None or own.staged is not None:
        parser.error('--start and --staged go with --preflight')
    seen = peek_arguments(rest)
    try:
        reference = load_reference()
        refuse_before_launch(seen, own.launcher, wrapper_sha, own.policy, reference)
        module = load_launcher(own.launcher)
        patch(module, own.policy, RunState(own.policy, seen.checkpoint, seen.output, seen.resume), wrapper_sha,
              reference)
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f'from-scratch wrapper: {exc}') from exc
    print(json.dumps(dict(from_scratch_wrapper=wrapper_sha, launcher=LAUNCHER_SHA256, policy_mode=own.policy,
                          start=START_DIGEST)), flush=True)
    sys.argv = [str(Path(own.launcher).resolve()), *rest]
    module.main()


if __name__ == '__main__':
    main()
