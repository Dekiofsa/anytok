"""Online-RL with its policy paid a stored tuning regret of the pick's kind instead of the gap.

Online-RL started from Uniform's step 20,000 and trained 20,000 more updates on tokenizers built on the fly
from a learning policy's proposals; the policy was paid the gap between transferred and own-tokenizer bits
per byte. This wrapper runs the same launcher, unchanged and hash-checked, with the same start, text stream,
seeds, learning-rate positions (20,000 to 39,999) and policy. Only the number handed to the policy differs:
the stored regret of the pick's fine kind (tuning_regret.py), measured on the tokenizer just picked when the
refresh rule says so, before the run's own update.

    python run_online_tuning_regret.py --launcher CLONE/scripts/run_online_tokenizer_training.py \
        --text-state UNIFORM_STEP_20000_STATE_PT (--job-limit-seconds S | --stop-before-seconds N) \
        [--pilot-check PILOT_UNITS] --inputs INPUT --checkpoint UNIFORM_STEP_20000 --output RUN \
        [--stop-after N] [--resume] [--smoke]

Every option after the wrapper's own goes to the launcher unchanged. These names of the loaded launcher
module are replaced before its main() runs; nothing else, and no file, is changed:

* JointScorer: a subclass. prepare() keeps what the text guard needs (the batch's digest, its bucket names,
  the run's corpus reader). update() first proves the launcher's worker is idle and the book is in step,
  holds the time guard, checks the run's own text and seeds against Online-RL's (TextGuard), works out the
  pick's fine kind and, when the refresh rule says so, measures it: the tokenizer is rebuilt from its
  settings and compared with the trained one, measure.py tunes the hypernetwork as a throwaway copy on the
  second text stream (original code path, language model frozen, 10 steps, on to 25 when the drop at 10 is
  under 0.001 BPB), and the restore is proved bit for bit. Only then does the launcher's own update run;
  the reward callback it calls with the gap hands the policy the kind's stored value instead. measure.py
  reaches the launcher's update through a facade, never this subclass, so a measurement cannot recurse.
* PolicyState: a subclass whose observe() refuses any number but the very float the book paid, then runs
  the launcher's own observe; state_dict() adds the book (table, second text stream, replicas) to the
  bandit state in state.pt, and restore() reads it back and refuses a state without it or out of step.
* atomic_json and read: run-config.json gets the added fields of tuning_regret.added_fields and the reward
  replaced; on --resume it is turned back before the launcher compares it. status.json is written over the
  existing file (the from-scratch kit's in-place write); every other file goes to the launcher's writer.

The time guard: --job-limit-seconds S stops the job itself, through the launcher's own SIGUSR1 handler, once
the wrapper has run for S minus a reserve (900 s for limits up to an hour, 1,500 s above), so the launcher
writes a full save at the update it is on and reports 'stopped'. --stop-before-seconds N sets the moment
directly (the rehearsal's guard test).

--pilot-check FOLDER (fresh start only): before update 1 is trained, measure the pilot's tokenizers
u00813-O and u00166-R (FOLDER/<id>/seed-1.json, pinned) with the pilot's dropout seeds and its first tuning
batches at the pilot's learning-rate positions, and compare the values with the pilot's recorded ones.

Before the launcher touches the output folder, this wrapper refuses: another launcher; a kit file that is
not its pinned copy; a start folder inside the output folder; and a --resume of a folder this wrapper and
module version did not start.

Lines printed for job scripts and checkers (one JSON object per line):
    {"tuning_regret_wrapper": ...}         at start: the hashes of this file, the module, the launcher, the
                                           measuring code, and the time guard's moment
    {"tuning_regret_text": ...}            the second text stream's digests, checked (held-back, banks, first 220)
    {"tuning_regret_start": ...}           fresh or resume, and the restart's update
    {"tuning_regret_book": ...}            on a resume: the book restored through the restart's update
    {"tuning_regret_pilot_check": ...}     with --pilot-check: readings, stops and problems per tokenizer
    {"tuning_regret_measurement": ...}     one per measurement: update, kind, reason, stop, stored value, the
                                           buckets that had wrapped when its tuning text was drawn
    {"tuning_regret_time_guard": ...}      once, when the guard stops the job
    {"tuning_regret_status": ...}          "created" (first status write), "in place" (first overwrite),
                                           "fallback" with the error (an overwrite that failed)
Exit codes: 0 the launcher completed or stopped (and a passed preflight); 1 a refusal before the launcher
ran ("tuning-regret wrapper: ..." on stderr), a failed preflight, or a failure inside the launcher (it
reports 'failed' and re-raises); 2 a wrong command line.

To compare everything that can be compared before a job is submitted (no torch, a login node):

    python run_online_tuning_regret.py --preflight --launcher CLONE/scripts/... --text-state FILE \
        --inputs INPUT [--online-events ONLINE_RL_EVENTS] [--pilot-check PILOT_UNITS] [--staged PARENT]
"""

import argparse
import copy
import hashlib
import importlib
import importlib.util
from itertools import chain
import json
import os
from pathlib import Path
import random
import re
import signal
import sys
import time
import types


WRAPPER_STARTED = time.monotonic()
HERE = Path(__file__).resolve().parent
MODULE = HERE / 'tuning_regret.py'


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tr = _load_module(MODULE, 'tuning_regret')

# scripts/run_online_tokenizer_training.py as Online-RL used it (upstream 384350b plus the gap-reward patch).
LAUNCHER_SHA256 = 'bec4c5926daf66d8d6de297004fc375de4c927c009e7196246363bb1ddfe129e'
# Byte copies next to this file; their pins are tuning_regret.py's.
REFERENCE = HERE / 'online-run-config.json'           # Online-RL's run-config.json
ONLINE_TEXT = HERE / 'online-rl-text.json'            # Online-RL's [raw batch, rejected, tokenizer] per update
MEASURE = HERE / 'measure.py'                         # hyak/cheap-regret/measure.py
TUNE_PROBE = HERE / 'tune_probe.py'                   # hyak/paired-pilot/tune_probe.py
CONFIG_NAME = 'run-config.json'
STATUS_NAME = 'status.json'
LEARNING_POLICY = 'direct REINFORCE'
# The pilot's unit files the value check reads (units/uniform20k/<id>/seed-1.json), pinned.
PILOT_UNIT_SHA256 = {'u00813-O': 'b5eab93b5afb3c754a9a5e8a99ca5d8909f5de9571e4a5aebff7d49f32ae110a',
                     'u00166-R': '90232cc1bee56ce03f74bbbd9ea8569ce21faf25b140b4811dc89f4c449270cc'}
PILOT_UNIT_FILE = 'seed-1.json'
REQUIRED_NAMES = ('PolicyState', 'JointScorer', 'SharedBatch', 'atomic_json', 'read', 'main', 'TOTAL_UPDATES',
                  'INITIAL_STEP', 'CHECKPOINT_SHA', 'MILESTONES', 'WEIGHT_SAVE_EVERY')
# Keys of a launcher training row besides batch[-1] and the update's own result
LAUNCHER_ROW_KEYS = ('step', 'student_step', 'raw_batch_sha256', 'rejected_settings', 'policy_advantage_bpb',
                     'train_allocated_gib', 'train_reserved_gib', 'preparation_seconds', 'preparation_wait_seconds',
                     'policy_seconds', 'training_seconds', 'step_seconds')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def say(**fields):
    print(json.dumps(fields, allow_nan=False, sort_keys=True), flush=True)


# ---------------------------------------------------------------------------------------------------------
# The kit's pinned files


def load_reference():
    """Online-RL's saved configuration, checked against its pinned hash."""
    if file_sha256(REFERENCE) != tr.ONLINE_RUN_CONFIG_SHA256:
        raise ValueError(f'{REFERENCE.name} is not Online-RL\'s run-config.json')
    reference = json.loads(REFERENCE.read_text())
    if (reference.get('policy') != LEARNING_POLICY or reference.get('launcher') != LAUNCHER_SHA256
            or reference.get('reward') != tr.ONLINE_REWARD):
        raise ValueError(f'{REFERENCE.name} does not describe the launcher this wrapper was written for')
    return reference


def load_online_text():
    """Online-RL's text per update 1..20,000: [raw_batch_sha256, rejected_examples, tokenizer_sha256]."""
    table = json.loads(ONLINE_TEXT.read_text())
    if (not isinstance(table, list) or len(table) != tr.TOTAL_UPDATES
            or tr.content_digest(table) != tr.ONLINE_RL_TEXT_SHA256
            or tr.content_digest([row[0] for row in table]) != tr.ONLINE_RL_RAW_SHA256):
        raise ValueError(f'{ONLINE_TEXT.name} is not Online-RL\'s text table')
    return table


def load_pinned(path, expected, name):
    """A kit file loaded by its path (never through sys.path) after its hash is checked."""
    if not Path(path).is_file() or file_sha256(path) != expected:
        raise ValueError(f'{Path(path).name} in the kit folder is not the pinned copy')
    return _load_module(path, name)


def kit_pin_problems():
    problems = []
    for path, expected in ((MEASURE, tr.MEASURE_SHA256), (TUNE_PROBE, tr.TUNE_PROBE_SHA256)):
        if not path.is_file() or file_sha256(path) != expected:
            problems.append(f'{path.name} in the kit folder is not the pinned copy')
    return problems


def text_state_problems(path):
    path = Path(path)
    if not path.is_file():
        return [f'the text state {path} is missing']
    if path.stat().st_size != tr.START_STATE_BYTES:
        return [f'the text state {path} has {path.stat().st_size} bytes, not {tr.START_STATE_BYTES}']
    if file_sha256(path) != tr.START_STATE_SHA256:
        return [f'the text state {path} does not have the pinned SHA-256']
    return []


def pilot_unit_problems(folder, pins=None):
    pins = PILOT_UNIT_SHA256 if pins is None else pins
    problems = []
    for name, expected in sorted(pins.items()):
        path = Path(folder) / name / PILOT_UNIT_FILE
        if not path.is_file() or file_sha256(path) != expected:
            problems.append(f'{path} is not the pilot\'s unit file')
    return problems


# ---------------------------------------------------------------------------------------------------------
# The tensor operations of the restore proof and the rebuild check. Only this class imports torch.


class TorchOps:
    """What the wrapper does with tensors: copies, bitwise comparisons and exact integer checksums."""

    SLICE = 1 << 24

    def __init__(self):
        import numpy
        import torch
        self.torch, self.numpy = torch, numpy

    def load_state(self, path):
        return self.torch.load(path, map_location='cpu', weights_only=True)

    def is_tensor(self, value):
        return self.torch.is_tensor(value)

    def cpu_copy(self, tensor):
        return tensor.detach().to('cpu', copy=True)

    def equal_copy(self, saved, tensor):
        tensor = tensor.detach()
        return (saved.shape == tensor.shape and saved.dtype == tensor.dtype
                and bool(self.torch.equal(saved.to(tensor.device), tensor)))

    def pointer(self, tensor):
        return int(tensor.data_ptr())

    def same_values(self, tensor, array):
        """The batch's tensor against the rebuilt numpy array, as the launcher's to_device converts it."""
        other = self.torch.as_tensor(array, device=tensor.device, dtype=tensor.dtype)
        return tensor.shape == other.shape and bool(self.torch.equal(tensor, other))

    def to_device(self, forms, priors, like):
        return (self.torch.as_tensor(forms, device=like.device, dtype=self.torch.long),
                self.torch.as_tensor(priors, device=like.device))

    def _checksum(self, tensor):
        """Two exact sums of the raw bits, read as integers: the plain sum and the sum weighted by
        1 + (index mod 31). Products stay under 2^36 and slice sums under 2^61; int64 wraps modulo 2^64 when
        slices are added, which keeps every single change visible in the plain sum."""
        torch = self.torch
        flat = tensor.detach().reshape(-1).contiguous()
        width = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int32}[flat.element_size()]
        bits = flat.view(width)
        total = torch.zeros(2, dtype=torch.int64, device=flat.device)
        for start in range(0, bits.numel(), self.SLICE):
            part = bits[start:start + self.SLICE].to(torch.int64)
            weight = torch.arange(start, start + part.numel(), device=part.device, dtype=torch.int64)
            weight = weight.remainder(31).add(1)
            total[0] += part.sum()
            total[1] += (part * weight).sum()
            del part, weight
        return total

    def checksums(self, tensors):
        torch = self.torch
        if not tensors:
            return []
        with torch.no_grad():
            sums = torch.stack([self._checksum(tensor) for tensor in tensors])
        return [tuple(int(value) for value in row) for row in sums.cpu().tolist()]

    def random_streams(self):
        torch = self.torch
        return torch.get_rng_state(), (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])

    def same_streams(self, first, second):
        torch = self.torch
        return (bool(torch.equal(first[0], second[0])) and len(first[1]) == len(second[1])
                and all(bool(torch.equal(a, b)) for a, b in zip(first[1], second[1])))

    def numpy_state(self):
        return self.numpy.random.get_state()

    def same_numpy(self, first, second):
        return (first[0] == second[0] and bool(self.numpy.array_equal(first[1], second[1]))
                and tuple(first[2:]) == tuple(second[2:]))

    def after_measurement(self):
        """So that the row's train_*_gib are the update's own (the measurement's peak is in its record)."""
        self.torch.cuda.empty_cache()
        self.torch.cuda.reset_peak_memory_stats()


make_ops = TorchOps


# ---------------------------------------------------------------------------------------------------------
# What the replaced names share during one launcher run


class Run:
    """The run's options, the book and its text, and the measurement. One per launcher run."""

    def __init__(self, *, reference, online_text, wrapper_sha, module_sha, text_state=None, guard_seconds=None,
                 checkpoint=None, output=None, resume=False, smoke=False, pilot_units=None, measure=None, probe=None,
                 scoring=None, ops=None, clock=None, started=None, send_stop=None, pilot_pins=None):
        self.reference, self.online_text = reference, online_text
        self.wrapper_sha, self.module_sha = wrapper_sha, module_sha
        self.text_state = None if text_state is None else Path(text_state)
        self.guard_seconds = guard_seconds
        self.checkpoint = Path(checkpoint).resolve() if checkpoint is not None else None
        self.output = Path(output).resolve() if output is not None else None
        self.resume, self.smoke = bool(resume), bool(smoke)
        self.pilot_units = None if pilot_units is None else Path(pilot_units)
        self.pilot_pins = PILOT_UNIT_SHA256 if pilot_pins is None else pilot_pins
        self.measure_code, self.probe, self.scoring, self._ops = measure, probe, scoring, ops
        self.clock = clock or time.monotonic
        self.started = WRAPPER_STARTED if started is None else started
        self.send_stop = send_stop or (lambda: os.kill(os.getpid(), signal.SIGUSR1))
        self.kind = self.resume_step = None
        self.book = self.stream = self.evaluation = self.pilot_batches = None
        self.policy = self.scorer = None
        self.shared_batch = self.base_update = None
        self.guard_fired = False
        self.pilot_done = False
        self.status_said = set()

    @property
    def ops(self):
        if self._ops is None:
            self._ops = make_ops()
        return self._ops

    # -- the start
    def classify(self, checkpoint):
        """Fresh (the launcher loads the given --checkpoint) or resume (a restart save in the output folder)."""
        path = Path(checkpoint).resolve()
        if self.checkpoint is not None and path == self.checkpoint:
            self.kind, self.resume_step = 'fresh', None
        else:
            match = re.fullmatch(r'step-(\d{6})', path.name)
            if self.output is None or path.parent != self.output or not match or int(match.group(1)) < 1:
                raise ValueError(f'The launcher loads {path}, which is neither the start given as --checkpoint nor a '
                                 'restart save step-NNNNNN in the output folder')
            self.kind, self.resume_step = 'resume', int(match.group(1))
        say(tuning_regret_start=dict(kind=self.kind, resume_step=self.resume_step))

    def load_text_state(self):
        if self.text_state is None:
            raise ValueError('The run needs --text-state (Uniform\'s step-20,000 state.pt)')
        problems = text_state_problems(self.text_state)
        if problems:
            raise ValueError('; '.join(problems))
        state = self.ops.load_state(self.text_state)
        if not isinstance(state, dict) or state.get('step') != tr.INITIAL_STEP or 'corpus' not in state:
            raise ValueError(f'The text state is not a state of Uniform\'s step {tr.INITIAL_STEP}')
        return state

    def open_text(self, trainer, inputs, text_state):
        """The held-back text and the tuning stream from Uniform's step-20,000 text position, checked against
        the pilot's digests; a scratch copy proves the first 220 tuning batches are the pilot's."""
        inputs = Path(inputs)
        recipe, corpus_dir = inputs / 'recipe.json', inputs / 'corpus'
        start = copy.deepcopy(text_state['corpus'])

        def open_corpus(state):
            return trainer.BalancedTextStream(recipe, corpus_dir, copy.deepcopy(state))

        parts = dict(shared_batch=self.shared_batch, frozen=self.probe.FrozenShared, view_class=self.probe.BucketView)
        evaluation, stream, digests = tr.open_second_stream(open_corpus(start), open_corpus=open_corpus,
                                                            check_digests=True, **parts)
        _, scratch, _ = tr.open_second_stream(open_corpus(start), check_digests=True, **parts)
        try:
            first = scratch.pilot_digest()
        finally:
            scratch.corpus.close()
        if first != tr.FIRST_220_TUNING_SHA256:
            raise ValueError('tuning regret: the first 220 tuning batches are not the pilot\'s seed-1 batches')
        if self.pilot_units is not None:
            _, scratch, _ = tr.open_second_stream(open_corpus(start), check_digests=True, **parts)
            try:
                self.pilot_batches = scratch.hand_out(0)
            finally:
                scratch.corpus.close()
        corpus = stream.corpus
        guard = tr.TextGuard(corpus.names, corpus.weights, self.online_text, start_cursors=start['cursors'],
                             view_names=stream.view.names)
        self.evaluation, self.stream = evaluation, stream
        self.book = tr.RegretBook(guard, stream)
        say(tuning_regret_text=dict(digests, first_220_tuning_sha256=first, excluded_buckets=stream.excluded,
                                    tuning_buckets=list(stream.view.names), checked=True))

    def register_policy(self, policy):
        if self.book is None:
            raise ValueError('tuning regret: the policy was made before the scorer opened the book')
        if self.policy is not None:
            raise ValueError('tuning regret: a second policy was made in one run')
        self.policy = policy

    def restore_book(self, state):
        if self.kind != 'resume':
            raise ValueError('tuning regret: a saved book was restored although the run starts fresh')
        self.book.restore(state)
        self.book.in_step(self.resume_step)
        say(tuning_regret_book=dict(restored_through=self.book.through_update, measurements=self.book.measurements,
                                    kinds=len(self.book.table), tuning_cursor=self.book.tuning['cursor']))

    # -- the time guard
    def time_guard(self, step):
        if self.guard_seconds is None or self.guard_fired:
            return
        elapsed = self.clock() - self.started
        if elapsed > self.guard_seconds:
            self.guard_fired = True
            say(tuning_regret_time_guard=dict(update=step, elapsed=round(elapsed, 1), stop_before=self.guard_seconds))
            self.send_stop()

    # -- one update
    def update(self, scorer, batch, optimizer, step, reward_callback):
        if scorer.in_measurement:
            raise ValueError('tuning regret: the run\'s update was entered during a measurement (recursion)')
        if reward_callback is None:
            raise ValueError('tuning regret: the launcher gave no reward callback, so the pay could not reach the policy')
        book = self.book
        book.ready_for(step)
        self.time_guard(step)
        if scorer.preparing:
            raise ValueError('tuning regret: the launcher\'s worker is still preparing text; no measurement may run')
        prepared, scorer.prepared = scorer.prepared, None
        metrics = batch[-1]
        if (prepared is None or prepared['settings'] is not metrics['settings']
                or prepared['tokenizer_sha256'] != metrics['tokenizer_sha256']):
            raise ValueError(f'tuning regret: the prepared text of update {step} is not the batch being trained')
        corpus = prepared['corpus']
        if self.pilot_units is not None and not self.pilot_done:
            self.pilot_check(scorer, optimizer, step, corpus)
        book.begin(step)
        # Every regret_text field is fixed here, before the launcher's update starts the next preparation.
        book.check_text(step, bucket_names=prepared['bucket_names'], seed=metrics['settings']['seed'],
                        raw_batch_sha256=prepared['raw_batch_sha256'], tokenizer_sha256=metrics['tokenizer_sha256'],
                        rejected_examples=metrics['rejected_examples'],
                        run_corpus_state=copy.deepcopy(corpus.state_dict()), smoke=self.smoke)
        kind = tr.row_kind(metrics)
        reason = book.due(kind, step)
        if reason is not None:
            record = self.measure_pick(scorer, batch, optimizer, step, kind, corpus)
            book.store(kind, step, record)
            say(tuning_regret_measurement=dict(update=step, kind=kind, reason=reason, stopped_at=record['stopped_at'],
                                               value_bpb=record['value_bpb'], capped=record['capped'],
                                               vocab_size=record['vocab_size'],
                                               wrapped_buckets=record['tuning']['wrapped_buckets'],
                                               seconds=round(tr.measurement_seconds(record), 1)))
        pay = book.pay(kind, step)
        called = []

        def pay_instead(gap_bpb):
            called.append(gap_bpb)
            reward_callback(pay)

        result = self.base_update(scorer, batch, optimizer, step, reward_callback=pay_instead)
        if len(called) != 1 or called[0] != result['gap_bpb']:
            raise ValueError(f'tuning regret: update {step} called the reward callback {len(called)} times, or with '
                             'another number than its gap')
        fields = book.finish(step, smoke=self.smoke)
        clashes = sorted(set(fields) & (set(result) | set(metrics) | set(LAUNCHER_ROW_KEYS)))
        if clashes:
            raise ValueError('tuning regret: the row fields would repeat a launcher key: ' + ', '.join(clashes))
        return dict(result, **fields)

    # -- the measurement
    def measure_pick(self, scorer, batch, optimizer, step, kind, corpus):
        examples, controls, forms, priors, metrics = batch
        began = time.monotonic()
        before = self.open_proof(scorer, optimizer, corpus)
        rebuilt = self.measure_code.build_tokenizer(scorer, scorer.trainer, scorer.canonical, metrics['settings'])
        rebuild = dict(sha_equal=rebuilt['sha256'] == metrics['tokenizer_sha256'],
                       forms_equal=self.ops.same_values(forms, rebuilt['forms']),
                       priors_equal=self.ops.same_values(priors, rebuilt['priors']),
                       quotas_equal=rebuilt['quotas'] == dict(metrics['actual_quotas']),
                       used_bytes_equal=rebuilt['used_bytes'] == metrics['used_bytes'],
                       truncated_equal=rebuilt['truncated'] == int(metrics['truncated_forms']))
        if not all(rebuild.values()):
            raise ValueError(f'tuning regret: the tokenizer rebuilt from the settings of update {step} is not the '
                             'trained one: ' + ', '.join(name for name, same in rebuild.items() if not same))
        native = rebuilt['native']
        del rebuilt
        rebuild_seconds = time.monotonic() - began
        handed = self.stream.hand_out(step)
        result, proof, counted, side = self.measured(scorer, native, forms, priors, handed, optimizer, before=before,
                                                     student_step=step - 1, seed=tr.dropout_seed(step), corpus=corpus,
                                                     what=f'update {step}')
        tuning = self.stream.consume(step, result['steps'][-1]['batch'] + 1, result['stopped_at'])
        extra = dict(tokenizer_sha256=metrics['tokenizer_sha256'], vocab_size=int(metrics['settings']['vocab_size']),
                     base_updates=counted, held_back_paired_sha256=side['held_back_paired_sha256'], rebuild=rebuild,
                     proof=proof, wrapper_seconds=dict(all=time.monotonic() - began, rebuild=rebuild_seconds,
                                                       proof=proof['seconds']))
        record = tr.measurement_record(result, update=step, kind=kind, tuning=tuning, extra=extra)
        self.ops.after_measurement()
        return record

    def pairing(self, scorer):
        """The two closures measure.py pairs text with (hyak/cheap-regret/first_test.py make_context's), and a
        side record of the held-back proofs' digest."""
        scoring, trainer, canonical = self.scoring, scorer.trainer, scorer.canonical
        side = {}

        def make_batch(native, shared, forms, priors):
            examples, controls, proofs, rejected, prefix_bytes = scoring.paired_batch(trainer, canonical, native, shared)
            metrics = dict(valid_examples=len(examples), rejected_examples=rejected,
                           scored_bytes=sum(r[2] for r in examples), scored_tokens=sum(len(r[1]) for r in examples),
                           total_prefix_bytes=sum(prefix_bytes),
                           maximum_positions=max(r['maximum_positions'] for r in proofs),
                           paired_batch_sha256=scoring.digest(proofs))
            return examples, controls, forms, priors, metrics

        def pair_evaluation(native):
            examples, proofs, replaced = [], [], 0
            for shared in self.evaluation:
                found, _, found_proofs, rejected, _ = scoring.paired_batch(trainer, canonical, native, shared)
                examples += found
                proofs += found_proofs
                replaced += rejected
            side['held_back_paired_sha256'] = scoring.digest(proofs)
            return examples, [example[2] for example in examples], replaced

        return make_batch, pair_evaluation, side

    def measured(self, scorer, native, forms, priors, tuning, optimizer, *, before, student_step, seed, corpus, what):
        """measure.measure through the facade, with the restore proved against `before` (open_proof's state);
        (result, proof, base updates, side)."""
        make_batch, pair_evaluation, side = self.pairing(scorer)
        base_update, counted = self.base_update, [0]

        def tuning_update(batch, optimizer, step, reward_callback=None):
            if not scorer.in_measurement or reward_callback is not None:
                raise ValueError('tuning regret: a tuning step outside a measurement, or with a reward')
            counted[0] += 1
            return base_update(scorer, batch, optimizer, step)

        facade = types.SimpleNamespace(source=scorer.source, hn=scorer.hn, lm=scorer.lm, inference=scorer.inference,
                                       update=tuning_update)
        lm_parameters = [p for p in scorer.lm.parameters() if p.requires_grad]
        error = result = None
        scorer.in_measurement = True
        try:
            result = self.measure_code.measure(
                facade, scorer.trainer, {'native': native}, forms, priors, make_batch=make_batch,
                pair_evaluation=pair_evaluation, tuning=tuning, student_optimizer=optimizer, student_step=student_step,
                seed=seed, lm_parameters=lm_parameters, readouts=tr.READOUTS, stop_drop=tr.STOP_DROP_BPB, skip=None,
                keep_losses=False, fused=True)
        except Exception as exc:              # the restore is proved first; the error is raised below
            error = exc
        finally:
            scorer.in_measurement = False
        problems, proof = self.proof_after(before, scorer, optimizer, corpus)
        if problems:
            failed = f' (the measurement itself failed: {type(error).__name__}: {error})' if error else ''
            raise ValueError(f'tuning regret: {", ".join(problems)} not restored after the measurement at {what}'
                             + failed) from error
        if error is not None:
            raise ValueError(f'tuning regret: the measurement at {what} failed: {type(error).__name__}: {error}') \
                from error
        if counted[0] != result['stopped_at']:
            raise ValueError(f'tuning regret: the measurement at {what} ran the launcher\'s update {counted[0]} times '
                             f'for {result["stopped_at"]} tuning steps')
        if 'held_back_paired_sha256' not in side:
            raise ValueError(f'tuning regret: the held-back text was not paired in the measurement at {what}')
        return result, proof, counted[0], side

    # -- the restore proof
    @staticmethod
    def _hn_tensors(scorer):
        return list(scorer.hn.named_parameters()) + list(scorer.hn.named_buffers())

    def _summed(self, scorer, optimizer):
        """The run optimizer's tensors (moments and step counters of every group), then the language model's
        parameters and buffers and the source embeddings; and how many of them are the optimizer's."""
        moments = []
        for group in optimizer.param_groups:
            for parameter in group['params']:
                entry = optimizer.state.get(parameter) or {}
                moments += [entry[key] for key in sorted(entry) if self.ops.is_tensor(entry[key])]
        language = [t for _, t in chain(scorer.lm.named_parameters(), scorer.lm.named_buffers())] + [scorer.source]
        return moments + language, len(moments)

    def _plain(self, optimizer):
        groups = [{key: value for key, value in group.items() if key != 'params'} for group in optimizer.param_groups]
        values = [[index, key, entry[key]] for index, parameter in
                  enumerate(p for group in optimizer.param_groups for p in group['params'])
                  for entry in [optimizer.state.get(parameter) or {}] for key in sorted(entry)
                  if not self.ops.is_tensor(entry[key])]
        return copy.deepcopy(groups), copy.deepcopy(values)

    @staticmethod
    def _gradients_none(scorer):
        return all(p.grad is None for p in chain(scorer.hn.parameters(), scorer.lm.parameters()))

    def open_proof(self, scorer, optimizer, corpus):
        """Put both models in training mode, then record what the restore proof compares with (proof_before).

        from_pretrained leaves the launcher's freshly loaded models in eval mode, and every measurement ends with
        both in training mode (JointScorer.inference() restores training on exit), so the modes are set first;
        the launcher's update puts both in training mode before anything else, so the run is unchanged. Called
        before the tokenizer is rebuilt, so that the rebuild is inside the proof's window."""
        scorer.hn.train()
        scorer.lm.train()
        return self.proof_before(scorer, optimizer, corpus)

    def proof_before(self, scorer, optimizer, corpus):
        began = time.monotonic()
        ops = self.ops
        hn = self._hn_tensors(scorer)
        tensors, moments = self._summed(scorer, optimizer)
        state = dict(names=[name for name, _ in hn], weights=[ops.cpu_copy(t) for _, t in hn],
                     identity=[(id(p), ops.pointer(p)) for p in scorer.params], sums=ops.checksums(tensors),
                     moments=moments, plain=self._plain(optimizer), gradients=self._gradients_none(scorer),
                     streams=ops.random_streams(), python=random.getstate(), numpy=ops.numpy_state(),
                     seeds=None if self.policy is None else self.policy.seed_rng.getstate(),
                     corpus=None if corpus is None else copy.deepcopy(corpus.state_dict()),
                     modes=(scorer.hn.training, scorer.lm.training))
        state['seconds'] = time.monotonic() - began
        return state

    def proof_after(self, before, scorer, optimizer, corpus):
        """(problems, summary): everything the measurement could touch, against the state before it."""
        began = time.monotonic()
        ops = self.ops
        hn = self._hn_tensors(scorer)
        tensors, moments = self._summed(scorer, optimizer)
        sums = ops.checksums(tensors)
        checks = dict(
            weights_equal=[name for name, _ in hn] == before['names'] and all(
                ops.equal_copy(saved, tensor) for saved, (_, tensor) in zip(before['weights'], hn)),
            identity_equal=[(id(p), ops.pointer(p)) for p in scorer.params] == before['identity'],
            moments_equal=moments == before['moments'] and sums[:moments] == before['sums'][:moments],
            language_model_equal=sums[moments:] == before['sums'][moments:],
            optimizer_settings_equal=self._plain(optimizer) == before['plain'],
            gradients_none=before['gradients'] and self._gradients_none(scorer),
            torch_random_equal=ops.same_streams(before['streams'], ops.random_streams()),
            python_random_equal=random.getstate() == before['python'],
            numpy_random_equal=ops.same_numpy(before['numpy'], ops.numpy_state()),
            seed_stream_equal=before['seeds'] == (None if self.policy is None else self.policy.seed_rng.getstate()),
            run_text_equal=before['corpus'] == (None if corpus is None else corpus.state_dict()),
            modes_equal=(scorer.hn.training, scorer.lm.training) == before['modes'])
        names = dict(weights_equal='the hypernetwork\'s parameters or buffers',
                     identity_equal='the identity of the trained tensors',
                     moments_equal='the run optimizer\'s moments', language_model_equal='the language model',
                     optimizer_settings_equal='the run optimizer\'s settings or learning rates',
                     gradients_none='the gradients (all None)', torch_random_equal='the torch random streams',
                     python_random_equal='Python\'s random stream', numpy_random_equal='NumPy\'s random stream',
                     seed_stream_equal='the policy\'s seed stream', run_text_equal='the run\'s own text stream',
                     modes_equal='the train/eval modes')
        problems = [names[key] for key, same in checks.items() if not same]
        summary = dict(checks, passed=not problems, tensors=len(before['names']), checksummed=len(sums),
                       before_sha256=tr.content_digest([list(pair) for pair in before['sums']]),
                       after_sha256=tr.content_digest([list(pair) for pair in sums]),
                       seconds=before['seconds'] + time.monotonic() - began)
        return problems, summary

    # -- the value check against the pilot (D7)
    def pilot_check(self, scorer, optimizer, step, corpus):
        if step != 1 or self.kind != 'fresh':
            raise ValueError('tuning regret: the pilot check runs before update 1 of a fresh start only')
        problems = pilot_unit_problems(self.pilot_units, self.pilot_pins)
        if problems:
            raise ValueError('; '.join(problems))
        found, failed = {}, []
        for name in sorted(self.pilot_pins):
            pilot = tr.pilot_reference(json.loads((self.pilot_units / name / PILOT_UNIT_FILE).read_text()))
            before = self.open_proof(scorer, optimizer, corpus)
            rebuilt = self.measure_code.build_tokenizer(scorer, scorer.trainer, scorer.canonical, pilot['settings'])
            if rebuilt['sha256'] != pilot['tokenizer_sha256']:
                raise ValueError(f'tuning regret: the pilot\'s tokenizer {name} was not rebuilt from its settings')
            forms, priors = self.ops.to_device(rebuilt['forms'], rebuilt['priors'], scorer.source)
            result, proof, counted, _ = self.measured(scorer, rebuilt['native'], forms, priors, self.pilot_batches,
                                                      optimizer, before=before, student_step=0,
                                                      seed=pilot['dropout_seed'], corpus=corpus,
                                                      what=f'the pilot check of {name}')
            del rebuilt, forms, priors
            self.ops.after_measurement()
            problems = tr.pilot_value_problems(result, pilot)
            found[name] = dict(stopped_at=result['stopped_at'], readings_bpb=result['readings'],
                               pilot_readings_bpb={k: pilot['readings'][k] for k in result['readings']},
                               differences=tr.pilot_differences(result, pilot), base_updates=counted,
                               proof=proof['passed'], problems=problems)
            failed += [f'{name}: {problem}' for problem in problems]
        self.pilot_done = True
        say(tuning_regret_pilot_check=dict(found, passed=not failed))
        if failed:
            raise ValueError('tuning regret: the measured values are not the pilot\'s: ' + '; '.join(failed))


# ---------------------------------------------------------------------------------------------------------
# The replaced names


def write_status(path, value, write_json, said):
    """Write status.json over the existing file, byte for byte what the launcher's atomic_json writes, without
    making a new file (adapted from the from-scratch wrapper's write_status: the same in-place write, with
    separate branches for a missing file and another OSError and the tuning_regret_status lines added). With no
    file yet, or on any OSError, the launcher's own writer `write_json` does it."""
    try:
        with Path(path).open('r+b') as stream:          # no O_CREAT, no truncation on open
            stream.write((json.dumps(value, indent=2, sort_keys=True) + '\n').encode())
            stream.truncate()                           # cut what is left of a longer previous text
    except FileNotFoundError:
        if 'created' not in said:
            said.add('created')
            say(tuning_regret_status='created')
        return write_json(path, value)
    except OSError as exc:
        say(tuning_regret_status='fallback', error=f'{type(exc).__name__}: {exc}')
        return write_json(path, value)
    if 'in place' not in said:
        said.add('in place')
        say(tuning_regret_status='in place')
    return None


def make_scorer(base, run):
    """A subclass of the launcher's JointScorer that measures and pays (see the module's docstring)."""

    class TuningRegretScorer(base):

        def __init__(self, trainer, inputs, checkpoint, recipe):
            self.in_measurement = False
            self.preparing = False
            self.prepared = None
            run.classify(checkpoint)
            text_state = run.load_text_state()
            super().__init__(trainer, inputs, checkpoint, recipe)
            if run.scoring is None:
                run.scoring = importlib.import_module('online_reward_scoring')
            run.open_text(trainer, inputs, text_state)
            run.scorer = self

        def prepare(self, settings, shared):
            self.preparing = True
            try:
                result = super().prepare(settings, shared)
                # Only a tokenizer the generator accepted reaches this line; the main thread reads it after the
                # launcher took the worker's result.
                self.prepared = dict(raw_batch_sha256=shared.sha256, bucket_names=[name for name, _ in shared.windows],
                                     tokenizer_sha256=result[-1]['tokenizer_sha256'], settings=result[-1]['settings'],
                                     corpus=shared.corpus)
                return result
            finally:
                self.preparing = False

        def update(self, batch, optimizer, step, reward_callback=None):
            return run.update(self, batch, optimizer, step, reward_callback)

    return TuningRegretScorer


def make_policy_state(base, run):
    """A subclass of the launcher's PolicyState: the launcher's policy, paid only what the book pays."""

    class RegretPolicyState(base):

        def __init__(self):
            super().__init__()
            run.register_policy(self)

        def observe(self, log_prob, reward_bpb):
            run.book.take_pay(reward_bpb)
            return super().observe(log_prob, reward_bpb)

        def state_dict(self):
            return dict(super().state_dict(), regret=run.book.state_dict())

        def restore(self, state):
            if 'regret' not in state:
                raise ValueError('tuning regret: the saved policy state has no tuning-regret book')
            super().restore(state)
            run.restore_book(state['regret'])

    return RegretPolicyState


def patch(module, run):
    """Replace the scorer, the policy, the two run-config.json accessors and the status.json writer."""
    for name in REQUIRED_NAMES:
        if not hasattr(module, name):
            raise ValueError(f'The launcher has no {name}')
    reference = run.reference
    if (module.TOTAL_UPDATES != tr.TOTAL_UPDATES or module.INITIAL_STEP != tr.INITIAL_STEP
            or module.CHECKPOINT_SHA != reference['initial_checkpoint']
            or list(module.MILESTONES) != reference['milestones'] or module.WEIGHT_SAVE_EVERY != reference['weights_every']):
        raise ValueError('The launcher does not run Online-RL\'s 20,000 updates from Uniform\'s step 20,000')
    write_json, read_json = module.atomic_json, module.read
    base_scorer, base_policy = module.JointScorer, module.PolicyState
    if not callable(getattr(base_scorer, 'update', None)):
        raise ValueError('The launcher\'s JointScorer has no update')
    run.shared_batch, run.base_update = module.SharedBatch, base_scorer.update

    def atomic_json(path, value):
        if Path(path).name == STATUS_NAME:
            return write_status(path, value, write_json, run.status_said)
        if Path(path).name == CONFIG_NAME:
            value = tr.to_tuning_regret(value, reference, run.wrapper_sha, run.module_sha)
        return write_json(path, value)

    def read(path):
        value = read_json(path)
        if Path(path).name == CONFIG_NAME:
            return tr.from_tuning_regret(value, run.wrapper_sha, run.module_sha)
        return value

    module.JointScorer = make_scorer(base_scorer, run)
    module.PolicyState = make_policy_state(base_policy, run)
    module.atomic_json, module.read = atomic_json, read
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


def trainer_manifest(launcher):
    """The trainer's files as the launcher's prepare_code() would stage them: their hashes, the name of the
    staged folder, and the hash of the manifest it writes there (the `trainer` field of the run's description).
    Copied from the from-scratch wrapper."""
    spec = importlib.util.spec_from_file_location('run_raw_bpb_training_for_preflight',
                                                  launcher.with_name('run_raw_bpb_training.py'))
    staging = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(staging)
    hashes = {name: file_sha256(source) for name, source in sorted(staging.source_files().items())}
    revision = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    manifest = json.dumps(hashes, indent=2, sort_keys=True) + '\n'
    return hashes, '.raw-bpb-code-' + revision[:16], hashlib.sha256(manifest.encode()).hexdigest()


def online_events_problems(events, online_text):
    """The kind test on Online-RL's published log and the text table's equality with it."""
    rows = tr.training_rows(events)
    table = tr.online_rl_text(rows)
    problems = [] if table == online_text else [f'{ONLINE_TEXT.name} is not the columns of {events}']
    kinds = [tr.row_kind(rows[update]) for update in range(1, tr.TOTAL_UPDATES + 1)]
    if len(set(kinds)) != tr.ONLINE_RL_KINDS or tr.content_digest(kinds) != tr.ONLINE_RL_KINDS_SHA256:
        problems.append(f'the fine kinds of {events} are not the {tr.ONLINE_RL_KINDS} pinned ones')
    measured = [update for update, _ in tr.measured_updates(kinds)]
    if len(measured) != tr.ONLINE_RL_MEASURED or tr.content_digest(measured) != tr.ONLINE_RL_MEASURED_SHA256:
        problems.append(f'the refresh rule on {events} does not measure the {tr.ONLINE_RL_MEASURED} pinned updates')
    return problems, dict(kinds=len(set(kinds)), measured=len(measured))


def preflight(launcher, staged_parent, reference, inputs, text_state, online_events=None, pilot_units=None):
    """Everything that can be compared before a job exists. Returns (problems, staged folder or None, summary)."""
    problems, staged_folder, summary = [], None, {}
    launcher = Path(launcher).resolve()
    if not launcher.is_file() or file_sha256(launcher) != LAUNCHER_SHA256:
        problems.append(f'{launcher} is not the launcher Online-RL used')
    for name, expected in sorted(reference['sources'].items()):
        source = launcher.with_name(name)
        if not source.is_file() or file_sha256(source) != expected:
            problems.append(f'{name} next to the launcher is not the file Online-RL used')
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
    problems += kit_pin_problems()
    try:
        online_text = load_online_text()
    except (ValueError, OSError) as exc:
        problems.append(str(exc))
        online_text = None
    problems += text_state_problems(text_state)
    for path in (Path(inputs) / 'recipe.json', Path(inputs) / 'corpus'):
        if not path.exists():
            problems.append(f'{path} is missing')
    if online_events is not None and online_text is not None:
        try:
            found, summary = online_events_problems(online_events, online_text)
        except (ValueError, OSError, KeyError, TypeError, ZeroDivisionError) as exc:
            found = [f'{online_events} cannot be read as Online-RL\'s log: {exc}']
        problems += found
    if pilot_units is not None:
        problems += pilot_unit_problems(pilot_units)
    return problems, staged_folder, summary


def require_resumable(output, wrapper_sha, module_sha):
    """Refuse a --resume of a folder this wrapper and module did not start, before the launcher writes there."""
    if output is None:
        raise ValueError('--resume needs --output')
    config = Path(output) / CONFIG_NAME
    if not config.is_file():
        raise ValueError(f'Nothing to resume: {config} does not exist')
    tr.from_tuning_regret(json.loads(config.read_text()), wrapper_sha, module_sha)


def refuse_before_launch(seen, wrapper_sha, module_sha):
    """The refusals that need no launcher: each one leaves the output folder as it is."""
    if seen.checkpoint is not None and seen.output is not None:
        checkpoint, output = Path(seen.checkpoint).resolve(), Path(seen.output).resolve()
        if checkpoint == output or output in checkpoint.parents:
            raise ValueError(f'The start {checkpoint} is inside the output folder {output}')
    if seen.resume:
        require_resumable(seen.output, wrapper_sha, module_sha)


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


def guard_seconds(job_limit, stop_before):
    """When the time guard stops the job, in seconds after the wrapper started (None: no guard)."""
    if job_limit is not None and stop_before is not None:
        raise ValueError('Give --job-limit-seconds or --stop-before-seconds, not both')
    if job_limit is not None:
        return tr.time_guard_seconds(job_limit)
    if stop_before is not None:
        if stop_before < 0:
            raise ValueError('--stop-before-seconds must not be negative')
        return stop_before
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument('--launcher', type=Path, required=True,
                        help='scripts/run_online_tokenizer_training.py in the clone Online-RL used')
    parser.add_argument('--text-state', type=Path,
                        help='Uniform\'s step-20,000 state.pt: the second text stream starts at its text position')
    parser.add_argument('--job-limit-seconds', type=int,
                        help='the job\'s time limit; the wrapper stops the job itself a reserve before it')
    parser.add_argument('--stop-before-seconds', type=int,
                        help='stop the job itself this many seconds after the wrapper started (the guard test)')
    parser.add_argument('--pilot-check', type=Path, metavar='PILOT_UNITS',
                        help='before update 1, compare measured values with the pilot\'s (fresh start only)')
    parser.add_argument('--preflight', action='store_true',
                        help='compare everything that can be compared before a job, print the run description, exit')
    parser.add_argument('--online-events', type=Path, help='with --preflight: Online-RL\'s events.jsonl')
    parser.add_argument('--staged', type=Path, help='with --preflight: the folder that holds the staged trainer')
    own, rest = parser.parse_known_args(argv)
    wrapper_sha, module_sha = file_sha256(__file__), file_sha256(MODULE)
    if own.text_state is None:
        parser.error('--text-state is required')
    if own.preflight:
        more = argparse.ArgumentParser(prog=f'{parser.prog} --preflight', allow_abbrev=False)
        more.add_argument('--inputs', type=Path, required=True, help='the inputs folder')
        inputs = more.parse_args(rest).inputs
        expected, staged, summary = None, None, {}
        try:
            reference = load_reference()
            problems, staged, summary = preflight(own.launcher, own.staged, reference, inputs, own.text_state,
                                                  own.online_events, own.pilot_check)
            expected = tr.to_tuning_regret(dict(reference, smoke=False), reference, wrapper_sha, module_sha)
        except (ValueError, OSError, KeyError) as exc:
            problems = [str(exc)]
        print(json.dumps(dict(preflight='failed' if problems else 'passed', problems=problems,
                              staged_trainer=str(staged) if staged else None,
                              staged_trainer_present=bool(staged and staged.is_dir()), online_events=summary,
                              expected_run_config=expected), indent=2, sort_keys=True))
        raise SystemExit(1 if problems else 0)
    if own.online_events is not None or own.staged is not None:
        parser.error('--online-events and --staged go with --preflight')
    seen = peek_arguments(rest)
    try:
        seconds = guard_seconds(own.job_limit_seconds, own.stop_before_seconds)
    except ValueError as exc:
        parser.error(str(exc))
    if seconds is None and not seen.prepare_only:
        parser.error('a training run needs --job-limit-seconds or --stop-before-seconds')
    if own.pilot_check is not None and seen.resume:
        parser.error('--pilot-check goes with a fresh start only')
    try:
        reference = load_reference()
        online_text = load_online_text()
        measure = load_pinned(MEASURE, tr.MEASURE_SHA256, 'tuning_regret_measure')
        probe = load_pinned(TUNE_PROBE, tr.TUNE_PROBE_SHA256, 'tuning_regret_text')
        if own.pilot_check is not None:
            problems = pilot_unit_problems(own.pilot_check)
            if problems:
                raise ValueError('; '.join(problems))
        refuse_before_launch(seen, wrapper_sha, module_sha)
        module = load_launcher(own.launcher)
        run = Run(reference=reference, online_text=online_text, wrapper_sha=wrapper_sha, module_sha=module_sha,
                  text_state=own.text_state, guard_seconds=seconds, checkpoint=seen.checkpoint, output=seen.output,
                  resume=seen.resume, smoke=seen.smoke, pilot_units=own.pilot_check, measure=measure, probe=probe)
        patch(module, run)
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f'tuning-regret wrapper: {exc}') from exc
    say(tuning_regret_wrapper=wrapper_sha, tuning_regret_module=module_sha, launcher=LAUNCHER_SHA256,
        measure=tr.MEASURE_SHA256, tune_probe=tr.TUNE_PROBE_SHA256, time_guard_seconds=seconds,
        pilot_check=own.pilot_check is not None)
    sys.argv = [str(Path(own.launcher).resolve()), *rest]
    module.main()


if __name__ == '__main__':
    main()
