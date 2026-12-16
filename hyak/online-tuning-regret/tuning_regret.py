"""The torch-free core of the tuning-regret run: Online-RL with the policy paid a stored regret per kind.

The run is Online-RL (same launcher, start at Uniform's step 20,000, same text stream, learning-rate
positions 20,000 to 39,999, 20,000 updates, the chooser untouched) except for the number the chooser is
paid. Online-RL paid the gap between transferred and own-tokenizer bits per byte. This run pays a stored
REGRET of the proposed tokenizer's kind: how much a throwaway copy of the hypernetwork improves on the
tokenizer after a few tuning steps with the language model frozen (held-back loss before minus after).

Everything here can be decided without a GPU, and nothing here imports torch:

* fine_kind: the kind of a tokenizer, exactly as the cost replay (replay.py) computed it;
* the refresh rule: a kind is measured again, on the tokenizer just picked, when it is new, after 50
  picks, or when its value is older than 500 updates (2,000 after update 4,000); every pick is paid its
  kind's stored value, never anything else;
* stored_value: the pay. A measurement that stopped at 10 tuning steps stores the drop at 10; one that
  went on to 25 stores min(drop at 25, 0.001 BPB), so it is never paid more than one that stopped;
* measurement_record and record_problems: what a measured row records, and every check of it;
* RegretBook: the table per kind, the counters, the pay handed to the policy, the row fields, the state
  that goes into state.pt and comes back on a resume, and the check that it is in step with the update;
* TextGuard: replicas of the run's own random streams (bucket names, generator seeds) and the comparison
  of the run's text with Online-RL's up to the first update where they may legitimately part;
* TuningStream and open_second_stream: the second text stream (held-back text and tuning text) started
  at Uniform's step-20,000 text position. A bucket whose unread text runs out starts over, as the text
  stream itself does; nothing is dropped or discarded, and each measurement records which buckets had
  wrapped when its text was drawn;
* the pinned digests, the run-config fields this run adds and their comparison on a resume;
* replay_rows: the whole bookkeeping replayed from a run's rows, for the run checker;
* pilot_reference, pilot_value_problems and pilot_differences: the rehearsal's check of measured values
  against the pilot, and how far off they are.

The classes the text stream needs (the corpus reader, SharedBatch, BucketView, FrozenShared) are passed in
by the caller; this module never imports them.
"""

import copy
import hashlib
import inspect
import json
import math
import random


# ---------------------------------------------------------------------------------------------------------
# Constants

VERSION = 1
TOTAL_UPDATES = 20000
INITIAL_STEP = 20000                 # Uniform's step the run starts from; update u trains student step 20,000 + u

# The refresh rule (fine kinds, 50 picks, age 500 through update 4,000 and 2,000 after it)
REFRESH_PICKS = 50
AGE_EARLY = 500
AGE_LATE = 2000
AGE_BOUNDARY = 4000                  # updates 1..4,000 use AGE_EARLY

# One measurement: the hypernetwork's original code path, language model frozen
READOUTS = (10, 25)
STOP_DROP_BPB = 0.001                # go on to 25 when the drop at 10 is under this; the pay is capped at it
HELD_BACK_EXAMPLES = 2048
TUNING_EXAMPLES_PER_STEP = 128
SPARE_TUNING_BATCHES = 10
TUNING_BATCHES_PER_MEASUREMENT = READOUTS[-1] + SPARE_TUNING_BATCHES
DROPOUT_SEED_BASE = 3_000_000        # the tuning's dropout seed at update u is 3,000,000 + u
HN_PEAK = 6e-5
MAIN_UPDATES, RAMP_UPDATES = 190_000, 10_000
LEARNING_RATE_RELATIVE = 1e-12
REQUIRED_EXTRA = ('tokenizer_sha256', 'vocab_size', 'base_updates', 'held_back_paired_sha256', 'rebuild', 'proof')

# The second text stream (the pilot's: hyak/paired-pilot/tune_probe.py build_text, seed 1 continued)
EXCLUDED_BUCKETS = ('wiki-ja', 'wiki-zh')    # no unread text left at Uniform's step 20,000
BANK_PER_BUCKET = 64
EVALUATION_BATCHES = 16
EVALUATION_SEED = 9002
TUNING_SEED = 9101
OFFSET_STEP = 7
WINDOW_CHARS, WINDOW_KEEP = 2048, 512
PILOT_TUNING_BATCHES = 220
START_STATE_BYTES = 5988373
START_STATE_SHA256 = 'e607923736c5161554e0c82783ba1b9c6834813fdbb459898f40487e9e956c5a'
EVALUATION_SHA256 = '0bb85e0d03ecc8ebfa1c10214733c047c02a22c3c92ac4ef33f2f6dbb405a926'
BANK_SHA256 = ('75821c0fc810ea545a43748886e06d5ffc49cd8f91c15439bbe930f649b9d3ef',
               '59cdbd21238c001b2713b6f095ef6965a711bb077701eadd9838aa6f0ccd9ae4')
FIRST_220_TUNING_SHA256 = '21f6ba20fe0b79022ea2e2b0557f1d20ba64eca5c6f7ac041f65f2467b0b50e4'

# The run's own random streams (the launcher's), replicated by TextGuard
RUN_DATA_SEED = 42                   # Random(42): 128 bucket names per update
GENERATION_SEED = 45                 # Random(45): one 64-bit generator seed per proposal
SMOKE_SEED = 71                      # the launcher's --smoke settings use this seed and draw none
BATCH_SIZE = 128

# Pins
REPLAY_SHA256 = '41b386d5608a76b804b3304b2e7ecb73551198577530ccafc3625b60fb266479'
MEASURE_SHA256 = '59a2f30782b53035d3cb7fb4f24db5743b8c043ce5e00217c8cde189916a8759'
TUNE_PROBE_SHA256 = '6e53f609df9b76c22198002971213f633046d53bab968f252274525671214814'
ONLINE_RUN_CONFIG_SHA256 = '735c0a17321d2de9d093cfd40e5959155f3f93839611d4e80f1a0c8b6ba1e6b8'
# sha256 of inspect.getsource(fine_kind); a test keeps it equal
FINE_KIND_SHA256 = 'f37ef8922ad406b9cab66b15eff26bb5777ba606f08fe217724404445b38a885'
# Online-RL's published log (modal_results/online_tokenizer_regret_20k/events.jsonl), last row per update.
# content_digest of the 20,000 kinds in update order, and of the updates the refresh rule measures.
ONLINE_RL_KINDS = 79
ONLINE_RL_KINDS_SHA256 = 'f970ec39f9bc761d7a728a491a2801aa6121997c006ad33a107d078bbe74fdca'
ONLINE_RL_MEASURED = 852
ONLINE_RL_MEASURED_BY = {4000: 293, 8000: 431}
ONLINE_RL_MEASURED_SHA256 = '029381c30d87a0ff3831d16f4fa4f3a3142aa4f17be0b3d9c3d75d8934fb10b9'
# content_digest of [raw_batch_sha256, rejected_examples, tokenizer_sha256] per update 1..20,000, and of the
# first column alone (the from-scratch checker's RAW_BATCHES_DIGEST)
ONLINE_RL_TEXT_SHA256 = '1334ac5cd30c3b7e64a51478ebde40f48cc36a4c71f9feee1de63dbdff3abe34'
ONLINE_RL_RAW_SHA256 = 'f182182cb91ce67fd25e2769623769f81a4c6ded3454426ce77e61eb6d937d3e'

# The time guard's reserve: a job with a limit of an hour or less keeps 900 s, longer jobs 1,500 s. The guard
# is read at the start of an update, so after a just-missed reading the reserve holds two measurements (about
# 180 s each at 128,000 entries and 25 steps), two updates, a milestone check and the full save.
GUARD_RESERVE_SHORT, GUARD_RESERVE_LONG, GUARD_SHORT_LIMIT = 900, 1500, 3600

# The rehearsal's check against the pilot. first_test.py reproduced the pilot to the last bit on this cluster
# (0.0 apart from the pilot and between two runs; other dropout masks moved the steps by 2.8e-3 of themselves):
# reading 0 and step 1's loss must equal the pilot's exactly, later readings and step losses within the bounds
# below. The looser bounds of the design (5e-5 BPB, 1e-5 relative) are only reported, as a guide to how far off
# a failed check is.
PILOT_READING_TOLERANCE_BPB = 1e-9
PILOT_STEP_RELATIVE = 1e-9
PILOT_LOOSE_READING_BPB = 5e-5
PILOT_LOOSE_STEP_RELATIVE = 1e-5
PILOT_SEED_BASE = 100_000            # the pilot's dropout seed: 100,000 x seed + the tokenizer's update


# ---------------------------------------------------------------------------------------------------------
# Small helpers


def content_digest(value):
    """sha256 of json.dumps(value, sort_keys=True): the digest every pin of this kit uses."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def batches_sha256(batches):
    """The pilot's digest of a list of FrozenShared batches (tune_probe.py: evaluation_sha256, tuning_sha256)."""
    return hashlib.sha256(''.join(batch.digest() for batch in batches).encode()).hexdigest()


def bank_sha256(bank):
    """The pilot's digest of a replacement bank (tune_probe.py: bank_sha256)."""
    return hashlib.sha256(json.dumps(sorted(bank.items())).encode()).hexdigest()


def zett_learning_rate(position, peak=HN_PEAK):
    """The trainer's zett_main_learning_rate (runtime/anytok_pool_20k/hf_hypernet/joint_training.py)."""
    if not 0 <= position <= MAIN_UPDATES or not 0 < RAMP_UPDATES < MAIN_UPDATES:
        raise ValueError('Update or schedule length is out of range')
    if position < RAMP_UPDATES:
        return peak * position / RAMP_UPDATES
    fraction = (position - RAMP_UPDATES) / (MAIN_UPDATES - RAMP_UPDATES)
    return peak * (0.1 + 0.9 * (1.0 + math.cos(math.pi * fraction)) / 2.0)


def tuning_learning_rate(update, step):
    """The hypernetwork's learning rate at tuning step `step` (1-based) of the measurement at `update`.

    The wrapper passes student_step = update - 1, measure.py calls the upstream update with step
    update - 1 + step, and the upstream update sets position 20,000 + that - 1.
    """
    return zett_learning_rate(INITIAL_STEP + update + step - 2)


def dropout_seed(update):
    return DROPOUT_SEED_BASE + update


def time_guard_seconds(limit_seconds):
    """Seconds after the wrapper's start at which it stops itself, for a job of this limit."""
    reserve = GUARD_RESERVE_SHORT if limit_seconds <= GUARD_SHORT_LIMIT else GUARD_RESERVE_LONG
    if limit_seconds - reserve <= 0:
        raise ValueError(f'A job limit of {limit_seconds} s leaves no time before the reserve of {reserve} s')
    return limit_seconds - reserve


def _close(value, expected, relative):
    return abs(value - expected) <= relative * abs(expected)


def _finite_problems(value, where='record'):
    """Every number of a JSON-like value must be finite (rows are written with allow_nan=False)."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return []
    if isinstance(value, float):
        return [] if math.isfinite(value) else [f'{where} is not finite']
    if isinstance(value, dict):
        return [p for key, item in value.items() for p in _finite_problems(item, f'{where}.{key}')]
    if isinstance(value, (list, tuple)):
        return [p for index, item in enumerate(value) for p in _finite_problems(item, f'{where}[{index}]')]
    return [f'{where} has the type {type(value).__name__}']


def weights_only_problems(value, where='state'):
    """Types torch.load(weights_only=True) reads back without any class: dict, list, tuple, str, int, float,
    bool, None. Dictionary keys must be str or int."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return []
    if isinstance(value, dict):
        problems = [f'{where} has a key of type {type(key).__name__}' for key in value if not isinstance(key, (str, int))]
        return problems + [p for key, item in value.items() for p in weights_only_problems(item, f'{where}.{key}')]
    if isinstance(value, (list, tuple)):
        return [p for index, item in enumerate(value) for p in weights_only_problems(item, f'{where}[{index}]')]
    return [f'{where} has the type {type(value).__name__}']


def _random_state(state):
    """A Random.getstate() value that may have come back with lists in place of tuples."""
    version, internal, gauss = state
    return version, tuple(internal), gauss


# ---------------------------------------------------------------------------------------------------------
# The kind of a tokenizer


def fine_kind(settings, actual_quotas, used_bytes):
    """The pick's fine kind: replay.py's lines 10-30 with the broad ("coarse") kind left out.

    Domain = bucket name before "-", bytes summed; a script is missing when its web and wiki buckets hold
    under 0.001 of the used bytes. One web or wiki domain: its top language when it holds at least 90% of
    the used bytes, else mixed with the number of missing scripts; one other domain: its name; several
    domains: multi with the number of missing scripts. Then "|" and the splitting rule. Inputs are the
    row's settings, actual_quotas and used_bytes; vocabulary size is not part of a kind.
    """
    s = settings; q = actual_quotas; used = used_bytes
    dom = {}
    for name, b in q.items():
        base = name.split('-')[0]
        dom[base] = dom.get(base, 0) + b
    live = sorted(k for k, v in dom.items() if v > 0)
    script_share = {l: (q.get('web-' + l, 0) + q.get('wiki-' + l, 0)) / used for l in ('ar', 'hi', 'ja', 'zh')}
    missing = sum(v < 0.001 for v in script_share.values())
    if len(live) == 1 and live[0] in ('web', 'wiki'):
        langs = {n.split('-')[1]: b for n, b in q.items() if n.startswith(live[0] + '-') and b > 0}
        top = max(langs, key=langs.get)
        fine = f'{live[0]}:{top}' if langs[top] / used >= 0.9 else f'{live[0]}:mixed:{min(missing, 9) if missing == 0 else ("1-2" if missing <= 2 else missing)}'
    elif len(live) == 1:
        fine = live[0]
    else:
        fine = 'multi:' + ('0' if missing == 0 else '1-2' if missing <= 2 else str(missing))
    return fine + '|' + s['pretokenizer']


def row_kind(result):
    """fine_kind of a training row (the launcher's result dict, or batch[-1])."""
    return fine_kind(result['settings'], result['actual_quotas'], result['used_bytes'])


def fine_kind_sha256():
    return hashlib.sha256(inspect.getsource(fine_kind).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------------------
# The refresh rule and the pay


def age_limit(update):
    return AGE_EARLY if update <= AGE_BOUNDARY else AGE_LATE


def refresh_reason(entry, update):
    """Why the pick at `update` must be measured: 'new', 'picks', 'age', or None (pay the stored value).

    `entry` is the kind's table entry (None when the kind has none). replay.py's rule with t = update - 1:
    `k not in last or paid[k] >= 50 or t - last[k] > age(t)`; the order only names the reason.
    """
    if entry is None:
        return 'new'
    if entry['picks'] >= REFRESH_PICKS:
        return 'picks'
    if update - entry['measured_update'] > age_limit(update):
        return 'age'
    return None


def measured_updates(kinds):
    """[(update, reason)] the refresh rule measures for a sequence of kinds (update 1 first)."""
    table, measured = {}, []
    for update, kind in enumerate(kinds, 1):
        reason = refresh_reason(table.get(kind), update)
        if reason:
            table[kind] = dict(measured_update=update, picks=0)
            measured.append((update, reason))
        table[kind]['picks'] += 1
    return measured


def stored_value(drops, stopped_at):
    """The value a measurement stores and every later pick of its kind is paid, in BPB: (value, capped).

    Stopped at 10 (the drop at 10 reached 0.001 BPB): the drop at 10. Went on to 25: min(drop at 25,
    0.001 BPB). A negative drop stays negative. `capped` is True when the cap lowered the drop at 25.
    Raises when the stop does not follow measure.py's rule (stop at 10 exactly when the drop is >= 0.001).
    """
    first, last = READOUTS
    if not isinstance(drops, dict) or str(first) not in drops:
        raise ValueError('The measurement has no drop at 10 steps')
    early = drops[str(first)]
    if stopped_at == first:
        if not early >= STOP_DROP_BPB:
            raise ValueError(f'The measurement stopped at {first} steps with a drop under {STOP_DROP_BPB} BPB')
        return early, False
    if stopped_at == last:
        if early >= STOP_DROP_BPB:
            raise ValueError(f'The measurement went on to {last} steps although the drop at {first} reached '
                             f'{STOP_DROP_BPB} BPB')
        if str(last) not in drops:
            raise ValueError(f'The measurement has no drop at {last} steps')
        late = drops[str(last)]
        return min(late, STOP_DROP_BPB), late > STOP_DROP_BPB
    raise ValueError(f'The measurement stopped at {stopped_at!r} steps, not at one of {READOUTS}')


# ---------------------------------------------------------------------------------------------------------
# What a measured row records


def measurement_record(result, *, update, kind, tuning, extra):
    """The row's regret_measurement from measure.measure's result, checked.

    result   measure.measure(...)'s dict (readings, drops, stopped_at, steps, seconds, examples,
             rejected_examples, scored_bytes, skipped_tuning_batches, unused_text_error, copied_gib, memory)
    tuning   TuningStream.consume's record for this measurement
    extra    the wrapper's own fields; must hold REQUIRED_EXTRA: tokenizer_sha256, vocab_size,
             base_updates (calls of the base update), held_back_paired_sha256, rebuild (dict of booleans),
             proof (dict with passed=True); may hold more (e.g. wrapper_seconds) but no key of the record
    Raises ValueError listing every problem.
    """
    stopped_at = result['stopped_at']
    drops = dict(result['drops'])
    value, capped = stored_value(drops, stopped_at)
    record = dict(update=update, kind=kind, stopped_at=stopped_at, readings_bpb=dict(result['readings']),
                  drops_bpb=drops, drop_10_bpb=drops.get('10'), drop_25_bpb=drops.get('25'),
                  value_bpb=value, capped=capped, examples=result['examples'],
                  held_back_replaced=result['rejected_examples'], scored_bytes=result['scored_bytes'],
                  skipped_tuning_batches=result['skipped_tuning_batches'],
                  unused_text_error=result['unused_text_error'], copied_gib=result.get('copied_gib'),
                  memory=dict(result.get('memory') or {}), seconds=copy.deepcopy(result['seconds']),
                  steps=[dict(step) for step in result['steps']], dropout_seed=dropout_seed(update),
                  tuning=dict(tuning))
    clashes = sorted(set(extra) & set(record))
    if clashes:
        raise ValueError('The wrapper\'s fields would replace measured ones: ' + ', '.join(clashes))
    record.update(copy.deepcopy(extra))
    problems = record_problems(record, update, kind)
    if problems:
        raise ValueError(f'tuning regret: the measurement at update {update} is not usable: ' + '; '.join(problems))
    return record


def record_problems(record, update, kind=None):
    """Every way a measured row's regret_measurement breaks the rules (empty when it is right)."""
    if not isinstance(record, dict):
        return ['there is no measurement record']
    problems = []
    if record.get('update') != update:
        problems.append(f'the record is of update {record.get("update")!r}')
    if kind is not None and record.get('kind') != kind:
        problems.append(f'the record is of kind {record.get("kind")!r}, not {kind!r}')
    stopped_at = record.get('stopped_at')
    if stopped_at not in READOUTS:
        return problems + [f'stopped at {stopped_at!r} steps']
    readouts = [str(r) for r in READOUTS if r <= stopped_at]
    readings, drops = record.get('readings_bpb'), record.get('drops_bpb')
    if not isinstance(readings, dict) or sorted(readings) != sorted(['0'] + readouts):
        return problems + [f'the readings are not those of steps 0 and {", ".join(readouts)}']
    if not isinstance(drops, dict) or sorted(drops) != sorted(readouts):
        return problems + [f'the drops are not those of steps {", ".join(readouts)}']
    numbers = list(readings.values()) + list(drops.values())
    if not all(isinstance(v, float) and math.isfinite(v) for v in numbers):
        return problems + ['a reading or a drop is not a finite float']
    for key in readouts:
        if drops[key] != readings['0'] - readings[key]:
            problems.append(f'the drop at {key} is not the reading before minus the reading after')
    try:
        value, capped = stored_value(drops, stopped_at)
    except ValueError as exc:
        problems.append(str(exc))
    else:
        if record.get('value_bpb') != value or type(record.get('value_bpb')) is not type(value):
            problems.append(f'the stored value {record.get("value_bpb")!r} is not {value!r}')
        if record.get('capped') is not capped:
            problems.append('the record says the cap applied when it did not, or the other way round')
    if record.get('drop_10_bpb') != drops.get('10') or record.get('drop_25_bpb') != drops.get('25'):
        problems.append('drop_10_bpb or drop_25_bpb differs from the drops')
    if record.get('examples') != HELD_BACK_EXAMPLES:
        problems.append(f'{record.get("examples")!r} held-back examples, not {HELD_BACK_EXAMPLES}')
    if record.get('dropout_seed') != dropout_seed(update):
        problems.append(f'the dropout seed is {record.get("dropout_seed")!r}, not {dropout_seed(update)}')
    if stopped_at == READOUTS[-1] and record.get('unused_text_error') is not None:
        problems.append('a measurement that went on to 25 steps reports a text error')
    steps = record.get('steps')
    steps_right = isinstance(steps, list) and len(steps) == stopped_at
    if not steps_right:
        problems.append(f'{len(steps) if isinstance(steps, list) else "no"} tuning steps, not {stopped_at}')
        steps = []
    last_batch = -1
    for index, step in enumerate(steps, 1):
        if not isinstance(step, dict):
            problems.append(f'tuning step {index} is not a record')
            steps_right = False
            continue
        if step.get('step') != index:
            problems.append(f'tuning step {index} is numbered {step.get("step")!r}')
        batch = step.get('batch')
        if not isinstance(batch, int) or isinstance(batch, bool) or batch <= last_batch:
            problems.append(f'tuning step {index} used batch {batch!r} after batch {last_batch}')
            steps_right = False
        else:
            last_batch = batch
        rate = step.get('hn_lr')
        if not isinstance(rate, float) or not _close(rate, tuning_learning_rate(update, index), LEARNING_RATE_RELATIVE):
            problems.append(f'tuning step {index} used the learning rate {rate!r}, not that of position '
                            f'{INITIAL_STEP + update + index - 2}')
    tuning = record.get('tuning')
    if not isinstance(tuning, dict):
        problems.append('there is no tuning-text record')
    elif steps_right:
        used = last_batch + 1
        if tuning.get('used') != used:
            problems.append(f'the tuning text says {tuning.get("used")!r} batches were used, the steps say {used}')
        if tuning.get('skipped') != used - stopped_at:
            problems.append('the tuning text\'s skipped count is not the used batches minus the steps')
        if tuning.get('handed') != TUNING_BATCHES_PER_MEASUREMENT or not 0 < used <= TUNING_BATCHES_PER_MEASUREMENT:
            problems.append(f'{tuning.get("handed")!r} tuning batches were handed out, {used} used')
        first, drawn, carry = tuning.get('first'), tuning.get('drawn'), tuning.get('carry')
        if not all(isinstance(v, int) and v >= 0 for v in (first, drawn, carry)) \
                or drawn != first + used + carry or carry != TUNING_BATCHES_PER_MEASUREMENT - used:
            problems.append('the tuning text\'s positions do not add up (drawn = first + used + carry)')
        if not isinstance(tuning.get('sha256'), str) or not isinstance(tuning.get('wrapped_buckets'), list):
            problems.append('the tuning text has no digest or no list of wrapped buckets')
    for key in REQUIRED_EXTRA:
        if key not in record:
            problems.append(f'the record has no {key}')
    if 'base_updates' in record and record['base_updates'] != stopped_at:
        problems.append(f'the base update ran {record["base_updates"]!r} times for {stopped_at} tuning steps')
    if 'proof' in record and not (isinstance(record['proof'], dict) and record['proof'].get('passed') is True):
        problems.append('the restore proof did not pass')
    if 'rebuild' in record and not (isinstance(record['rebuild'], dict) and record['rebuild']
                                    and all(v is True for v in record['rebuild'].values())):
        problems.append('the rebuilt tokenizer is not the trained one')
    if 'vocab_size' in record and (not isinstance(record['vocab_size'], int) or record['vocab_size'] <= 0):
        problems.append('the vocabulary size is not a positive number')
    return problems + _finite_problems(record)


# ---------------------------------------------------------------------------------------------------------
# The run's own text and seeds against Online-RL's


def horizon_reached(tokenizer_sha256, rejected_examples, online_entry):
    """True at the first update where the run's text may part from Online-RL's after this update: the
    tokenizer differs and either run replaced a window (replacements move a bucket's cursor)."""
    return tokenizer_sha256 != online_entry[2] and (rejected_examples > 0 or online_entry[1] > 0)


class TextGuard:
    """Replicas of the launcher's data stream Random(42) and seed stream Random(45), and Online-RL's text.

    names, weights      the corpus buckets and their weights, in the launcher's order (corpus.names, .weights)
    online_text         Online-RL's [raw_batch_sha256, rejected_examples, tokenizer_sha256] per update 1..
    start_cursors       the second stream's start cursors (Uniform's step-20,000 text position), or None
    view_names          the second stream's buckets (for the lead of its start over the run's stream)
    """

    def __init__(self, names, weights, online_text, start_cursors=None, view_names=()):
        self.names, self.weights = list(names), list(weights)
        self.online_text = online_text
        self.start_cursors = None if start_cursors is None else dict(start_cursors)
        self.view_names = list(view_names)
        self.data = random.Random(RUN_DATA_SEED)
        self.seeds = random.Random(GENERATION_SEED)
        self.horizon = None

    def check(self, update, *, bucket_names, seed, raw_batch_sha256, tokenizer_sha256, rejected_examples,
              run_corpus_state=None, smoke=False):
        """The regret_text fields of `update`, computed before the run's update; raises on a broken rule.

        Every update: the 128 bucket names equal the replica's draw, the generator seed equals the replica's
        next 64 bits (in smoke: the launcher's fixed seed 71, and the replica does not move). While no
        horizon is set (the horizon's own update included): the raw text batch equals Online-RL's.
        """
        expected = self.data.choices(self.names, weights=self.weights, k=BATCH_SIZE)
        if list(bucket_names) != expected:
            raise ValueError(f'tuning regret: the bucket names of update {update} are not the run\'s own draw: '
                             'something else used the launcher\'s data stream')
        wanted = SMOKE_SEED if smoke else self.seeds.getrandbits(64)
        if seed != wanted:
            raise ValueError(f'tuning regret: the generator seed of update {update} is {seed!r}, not {wanted}: '
                             'something else used the policy\'s seed stream')
        if not 1 <= update <= len(self.online_text):
            raise ValueError(f'tuning regret: Online-RL has no text batch for update {update}')
        online = self.online_text[update - 1]
        raw_equal = raw_batch_sha256 == online[0]
        if self.horizon is None and not raw_equal:
            raise ValueError(f'tuning regret: the text batch of update {update} differs from Online-RL\'s before '
                             'the two runs could have parted')
        if self.horizon is None and horizon_reached(tokenizer_sha256, rejected_examples, online):
            self.horizon = update
        lead = bucket = None
        if self.start_cursors is not None and run_corpus_state is not None:
            for name in self.view_names:
                if run_corpus_state['epochs'][name] == 0:
                    gap = self.start_cursors[name] - run_corpus_state['cursors'][name]
                    if lead is None or gap < lead:
                        lead, bucket = gap, name
        return dict(raw_equal_online=raw_equal, horizon=self.horizon, names_equal=True, seed_equal=True,
                    run_lead_bytes=lead, run_lead_bucket=bucket)

    def state_dict(self):
        return dict(replicas=dict(data=self.data.getstate(), seeds=self.seeds.getstate()), horizon=self.horizon)

    def restore(self, state):
        self.data.setstate(_random_state(state['replicas']['data']))
        self.seeds.setstate(_random_state(state['replicas']['seeds']))
        self.horizon = state['horizon']


def text_horizon(rows, online_text):
    """The horizon recomputed from a run's rows and Online-RL's table (None when not reached)."""
    for result in rows:
        update = result['step']
        if horizon_reached(result['tokenizer_sha256'], result['rejected_examples'], online_text[update - 1]):
            return update
    return None


# ---------------------------------------------------------------------------------------------------------
# The second text stream


class TuningStream:
    """The tuning text: one fixed sequence of FrozenShared batches drawn after the held-back text.

    Batch k (k = 0, 1, ...) is SharedBatch(view, Random(9101)) wrapped as FrozenShared(windows, tuning bank,
    7 x (17 + k)), so the first 220 are the pilot's seed-1 tuning batches. A measurement is handed the carry
    (batches drawn earlier and not used) followed by new draws, 35 in all; it uses the first `used` of them
    and the rest are the next carry. Consecutive measurements therefore read consecutive, never overlapping
    runs of the sequence. When a bucket's unread text runs out the corpus reader starts it over from its
    file start, as the run's own stream does: no batch is discarded and no bucket leaves. `wrapped` records,
    per bucket, the first batch position (and update) drawn after its wrap.
    """

    def __init__(self, corpus, *, bank, shared_batch, frozen, view_class, excluded=EXCLUDED_BUCKETS,
                 open_corpus=None, start_epochs=None):
        self.corpus = corpus
        self.bank = bank
        self.shared_batch, self.frozen, self.view_class = shared_batch, frozen, view_class
        self.excluded = sorted(excluded)
        self.view = view_class(corpus, self.excluded)
        self.open_corpus = open_corpus
        self.start_epochs = dict(corpus.epochs if start_epochs is None else start_epochs)
        self.rng = random.Random(TUNING_SEED)
        self.drawn = 0
        self.cursor = 0
        self.carry = []
        self.wrapped = {}
        self.last_record = None
        self.scratch = False
        self._handed = None

    @staticmethod
    def offset(position):
        return OFFSET_STEP * (EVALUATION_BATCHES + position + 1)

    def _draw(self, update):
        shared = self.shared_batch(self.view, self.rng)
        batch = self.frozen(list(shared.windows), self.bank, self.offset(self.drawn))
        for name in self.view.names:
            if self.corpus.epochs[name] != self.start_epochs[name] and name not in self.wrapped:
                self.wrapped[name] = [self.drawn, update]
        self.drawn += 1
        return batch

    def hand_out(self, update, count=TUNING_BATCHES_PER_MEASUREMENT):
        """The batches for the measurement at `update`: the carry, then new draws, `count` in all."""
        if self.scratch:
            raise ValueError('This tuning stream was used for the pilot\'s digest only')
        if self._handed is not None:
            raise ValueError('tuning regret: tuning batches were handed out twice without being consumed')
        if len(self.carry) > count:
            raise ValueError('tuning regret: the carry is longer than one measurement\'s batches')
        while len(self.carry) < count:
            self.carry.append(self._draw(update))
        self._handed = (update, list(self.carry))
        return list(self.carry)

    def consume(self, update, used, stopped_at):
        """Record that the measurement at `update` used the first `used` batches handed out; the tuning record."""
        if self._handed is None or self._handed[0] != update:
            raise ValueError(f'tuning regret: no tuning batches were handed out for update {update}')
        handed = self._handed[1]
        if not 0 < stopped_at <= used <= len(handed):
            raise ValueError(f'tuning regret: {used} of {len(handed)} tuning batches used for {stopped_at} steps')
        first = self.cursor
        self.carry = handed[used:]
        self.cursor += used
        self._handed = None
        self.check()
        self.last_record = dict(
            first=first, used=used, skipped=used - stopped_at, handed=len(handed), drawn=self.drawn,
            carry=len(self.carry), sha256=batches_sha256(handed[:used]),
            wrapped_buckets=sorted(name for name, (position, _) in self.wrapped.items() if position < first + used))
        return dict(self.last_record)

    def check(self):
        if self.drawn != self.cursor + len(self.carry):
            raise ValueError('tuning regret: drawn tuning batches != used + carried')
        if [batch.offset for batch in self.carry] != [self.offset(self.cursor + i) for i in range(len(self.carry))]:
            raise ValueError('tuning regret: the carried tuning batches are not the next ones of the sequence')

    def pilot_digest(self, batches=PILOT_TUNING_BATCHES):
        """Draw the first `batches` of a fresh stream and return the pilot's digest of them. The stream is
        a scratch copy afterwards and refuses any other use."""
        if self.drawn or self.cursor or self.scratch:
            raise ValueError('The pilot\'s digest needs a fresh tuning stream')
        self.scratch = True
        return batches_sha256([self._draw(0) for _ in range(batches)])

    def state_dict(self):
        if self._handed is not None or self.scratch:
            raise ValueError('tuning regret: the tuning stream cannot be saved in the middle of a measurement')
        self.check()
        return dict(corpus=copy.deepcopy(self.corpus.state_dict()), rng=self.rng.getstate(), drawn=self.drawn,
                    cursor=self.cursor, carry=[[[list(window) for window in batch.windows], batch.offset]
                                               for batch in self.carry],
                    wrapped={name: list(value) for name, value in self.wrapped.items()},
                    start_epochs=dict(self.start_epochs), excluded=list(self.excluded))

    def restore(self, state):
        """Reopen the corpus at the saved position (open_corpus(state)) and take the saved draws and carry."""
        if self.open_corpus is None:
            raise ValueError('tuning regret: this tuning stream cannot reopen its corpus')
        if sorted(state['excluded']) != self.excluded or state['start_epochs'] != self.start_epochs:
            raise ValueError('tuning regret: the saved tuning stream started from another text position')
        corpus = self.open_corpus(copy.deepcopy(state['corpus']))
        if corpus.state_dict() != state['corpus']:
            raise ValueError('tuning regret: the reopened corpus is not at the saved position')
        self.corpus.close()
        self.corpus = corpus
        self.view = self.view_class(corpus, self.excluded)
        self.rng.setstate(_random_state(state['rng']))
        self.drawn, self.cursor = state['drawn'], state['cursor']
        self.carry = [self.frozen([tuple(window) for window in windows], self.bank, offset)
                      for windows, offset in state['carry']]
        self.wrapped = {name: list(value) for name, value in state['wrapped'].items()}
        self.last_record, self._handed = None, None
        self.check()


def open_second_stream(corpus, *, shared_batch, frozen, view_class, open_corpus=None, check_digests=True):
    """Draw the held-back text and the tuning bank from `corpus` (at Uniform's step-20,000 text position),
    exactly as the pilot's build_text did; return (evaluation batches, TuningStream, digests).

    The buckets that had already wrapped at the start must be exactly wiki-ja and wiki-zh; no bucket may wrap
    while the held-back text and the banks are drawn. With check_digests the pilot's evaluation and bank
    digests must be reproduced.
    """
    excluded = sorted(name for name in corpus.names if corpus.epochs[name] > 0)
    if excluded != sorted(EXCLUDED_BUCKETS):
        raise ValueError(f'tuning regret: the buckets without unread text are {excluded}, not {list(EXCLUDED_BUCKETS)}')
    start_epochs = dict(corpus.epochs)
    view = view_class(corpus, excluded)

    def draw_bank():
        return {name: [corpus.next_text(name, chars=WINDOW_CHARS)[:WINDOW_KEEP] for _ in range(BANK_PER_BUCKET)]
                for name in view.names}

    evaluation_bank = draw_bank()
    rng = random.Random(EVALUATION_SEED)
    evaluation = [frozen(list(shared_batch(view, rng).windows), evaluation_bank, OFFSET_STEP * counter)
                  for counter in range(1, EVALUATION_BATCHES + 1)]
    tuning_bank = draw_bank()
    if dict(corpus.epochs) != start_epochs:
        raise ValueError('tuning regret: a bucket wrapped while the held-back text was drawn')
    stream = TuningStream(corpus, bank=tuning_bank, shared_batch=shared_batch, frozen=frozen, view_class=view_class,
                          excluded=excluded, open_corpus=open_corpus, start_epochs=start_epochs)
    digests = dict(evaluation_sha256=batches_sha256(evaluation),
                   bank_sha256=[bank_sha256(evaluation_bank), bank_sha256(tuning_bank)])
    if check_digests and (digests['evaluation_sha256'] != EVALUATION_SHA256
                          or tuple(digests['bank_sha256']) != BANK_SHA256):
        raise ValueError('tuning regret: the held-back text or the replacement banks are not the pilot\'s')
    return evaluation, stream, digests


# ---------------------------------------------------------------------------------------------------------
# The book


ROW_KEYS = ('regret_kind', 'regret_pay_bpb', 'regret_measured', 'regret_reason', 'regret_value_update',
            'regret_value_age', 'regret_picks', 'regret_kinds_known', 'regret_measurements', 'regret_seconds',
            'regret_measurement', 'regret_text')


class RegretBook:
    """The table of stored regrets per fine kind, the pay, and everything a resume needs.

    One update u, in this order (the wrapper's TuningRegretScorer.update):
        book.begin(u)                       refuses unless u is the next update (in step with the run)
        book.check_text(u, ...)             with a guard: the regret_text fields, before the run's update
        reason = book.due(kind, u)          'new' | 'picks' | 'age' | None
        if reason: book.store(kind, u, measurement_record(...))
        pay = book.pay(kind, u)             the stored value; also book.pending_pay
        ... the launcher's update, whose callback hands `pay` to the policy, whose observe calls
        book.take_pay(reward)               refuses any number but this very float
        fields = book.finish(u, smoke)      the row's regret_* fields; through_update becomes u

    table[kind] = dict(value_bpb, capped, stopped_at, drop_10_bpb, drop_25_bpb, measured_update, picks,
    measurements, tokenizer_sha256, vocab_size); picks counts the picks paid from this value, the measured
    one included.
    """

    def __init__(self, guard=None, stream=None):
        self.guard, self.stream = guard, stream
        self.through_update = 0
        self.measurements = 0
        self.table = {}
        self.tuning = dict(cursor=0, drawn=0)
        self.pending_pay = None
        self.last_row = None
        self._open = None

    # -- in step with the run
    def ready_for(self, update):
        if self._open is not None:
            raise ValueError(f'tuning regret: update {self._open["update"]} is still open in the book')
        if update != self.through_update + 1:
            raise ValueError(f'tuning regret: the book is through update {self.through_update}, so it cannot '
                             f'pay update {update}')
        return True

    def in_step(self, step):
        """Refuses unless the book is through exactly `step` (the restart's step after a resume)."""
        if self._open is not None or self.through_update != step:
            raise ValueError(f'tuning regret: the book is through update {self.through_update}, the run restarts '
                             f'after update {step}')

    def begin(self, update):
        self.ready_for(update)
        self._open = dict(update=update, kind=None, reason=None, text=None, record=None, paid=None)

    def _current(self, update, stage):
        if self._open is None or self._open['update'] != update:
            raise ValueError(f'tuning regret: {stage} for update {update}, which is not open in the book')
        return self._open

    def check_text(self, update, **fields):
        current = self._current(update, 'text check')
        if self.guard is None or current['text'] is not None or current['kind'] is not None:
            raise ValueError('tuning regret: the text check runs once per update, before the kind is due')
        current['text'] = self.guard.check(update, **fields)
        return dict(current['text'])

    def due(self, kind, update):
        current = self._current(update, 'due')
        if current['kind'] is not None:
            raise ValueError('tuning regret: the kind of this update was already decided')
        if self.guard is not None and current['text'] is None:
            raise ValueError('tuning regret: the text check must come first')
        current['kind'] = kind
        current['reason'] = refresh_reason(self.table.get(kind), update)
        return current['reason']

    def store(self, kind, update, record):
        current = self._current(update, 'store')
        if current['kind'] != kind or current['reason'] is None or current['record'] is not None:
            raise ValueError(f'tuning regret: no measurement of {kind!r} is due at update {update}')
        problems = record_problems(record, update, kind)
        if problems:
            raise ValueError(f'tuning regret: the measurement at update {update} is not usable: ' + '; '.join(problems))
        tuning = record['tuning']
        if tuning['first'] != self.tuning['cursor'] or tuning['drawn'] < self.tuning['drawn']:
            raise ValueError(f'tuning regret: the measurement at update {update} did not read the next tuning text')
        if self.stream is not None and (self.stream._handed is not None or self.stream.last_record != tuning):
            raise ValueError('tuning regret: the tuning record is not the tuning stream\'s')
        record = copy.deepcopy(record)
        previous = self.table.get(kind)
        self.table[kind] = dict(value_bpb=record['value_bpb'], capped=record['capped'],
                                stopped_at=record['stopped_at'], drop_10_bpb=record['drop_10_bpb'],
                                drop_25_bpb=record['drop_25_bpb'], measured_update=update, picks=0,
                                measurements=(previous['measurements'] if previous else 0) + 1,
                                tokenizer_sha256=record['tokenizer_sha256'], vocab_size=record['vocab_size'])
        self.measurements += 1
        self.tuning = dict(cursor=tuning['first'] + tuning['used'], drawn=tuning['drawn'])
        current['record'] = record

    def pay(self, kind, update):
        """The kind's stored value (a float in BPB). Never paid without a stored value: refuses an unknown
        kind and a pick whose due measurement was not stored."""
        current = self._current(update, 'pay')
        if current['kind'] != kind:
            raise ValueError(f'tuning regret: the pick of update {update} is not of kind {kind!r}')
        if current['paid'] is not None:
            raise ValueError(f'tuning regret: update {update} was already paid')
        if current['reason'] is not None and current['record'] is None:
            raise ValueError(f'tuning regret: the measurement due at update {update} was not stored; the pick is '
                             'never paid anything in its place')
        entry = self.table.get(kind)
        if entry is None:
            raise ValueError(f'tuning regret: no stored value for {kind!r}')
        entry['picks'] += 1
        current['paid'] = entry['value_bpb']
        self.pending_pay = current['paid']
        return current['paid']

    def take_pay(self, reward):
        """The policy's observe: refuses any reward but the very float this book handed out, then clears it."""
        if self.pending_pay is None or reward is not self.pending_pay:
            raise ValueError('tuning regret: the policy was handed a number the book did not pay')
        self.pending_pay = None

    def finish(self, update, smoke=False):
        """Close the update; returns the row's regret_* fields (also kept as last_row)."""
        current = self._current(update, 'finish')
        if current['paid'] is None:
            raise ValueError(f'tuning regret: update {update} was not paid')
        if self.guard is not None and current['text'] is None:
            raise ValueError(f'tuning regret: update {update} had no text check')
        if smoke:
            if self.pending_pay is not current['paid']:
                raise ValueError('tuning regret: the smoke update\'s pay is not the one handed out')
            self.pending_pay = None
        elif self.pending_pay is not None:
            raise ValueError(f'tuning regret: the policy never took the pay of update {update}')
        kind, record = current['kind'], current['record']
        entry = self.table[kind]
        row = dict(regret_kind=kind, regret_pay_bpb=current['paid'], regret_measured=current['reason'] is not None,
                   regret_reason=current['reason'], regret_value_update=entry['measured_update'],
                   regret_value_age=update - entry['measured_update'], regret_picks=entry['picks'],
                   regret_kinds_known=len(self.table), regret_measurements=self.measurements,
                   regret_seconds=measurement_seconds(record), regret_measurement=record)
        if self.guard is not None:
            row['regret_text'] = current['text']
        self.through_update = update
        self._open = None
        self.last_row = row
        return copy.deepcopy(row)

    def row_fields(self, update):
        if self.last_row is None or self.through_update != update or self._open is not None:
            raise ValueError(f'tuning regret: update {update} is not the last finished update')
        return copy.deepcopy(self.last_row)

    # -- state.pt
    def state_dict(self):
        """Side-effect free; weights_only types only; no path."""
        if self._open is not None or self.pending_pay is not None:
            raise ValueError('tuning regret: the book cannot be saved in the middle of an update')
        state = dict(version=VERSION, through_update=self.through_update, measurements=self.measurements,
                     table=copy.deepcopy(self.table), tuning=dict(self.tuning),
                     stream=None if self.stream is None else self.stream.state_dict(),
                     replicas=None, horizon=None)
        if self.guard is not None:
            state.update(self.guard.state_dict())
        problems = weights_only_problems(state)
        if problems:
            raise ValueError('tuning regret: the book\'s state holds ' + '; '.join(problems[:3]))
        return state

    def restore(self, state):
        if not isinstance(state, dict) or state.get('version') != VERSION:
            raise ValueError('tuning regret: the saved state has no tuning-regret book of this version')
        if (state['stream'] is None) != (self.stream is None) or (state['replicas'] is None) != (self.guard is None):
            raise ValueError('tuning regret: the saved book was kept with another text stream or guard')
        if self._open is not None or self.pending_pay is not None:
            raise ValueError('tuning regret: the book cannot be restored in the middle of an update')
        if self.stream is not None:
            self.stream.restore(state['stream'])
            if (self.stream.cursor, self.stream.drawn) != (state['tuning']['cursor'], state['tuning']['drawn']):
                raise ValueError('tuning regret: the saved book and its tuning stream are not in step')
        if self.guard is not None:
            self.guard.restore(dict(replicas=state['replicas'], horizon=state['horizon']))
        self.through_update = state['through_update']
        self.measurements = state['measurements']
        self.table = copy.deepcopy(state['table'])
        self.tuning = dict(state['tuning'])
        self.last_row = None


def measurement_seconds(record):
    """regret_seconds: the wrapper's whole measurement time when it gave one, else measure.py's total."""
    if record is None:
        return 0.0
    whole = (record.get('wrapper_seconds') or {}).get('all')
    return float(whole if whole is not None else record['seconds']['total'])


# ---------------------------------------------------------------------------------------------------------
# Reading Online-RL's log and replaying a run's rows


def training_rows(path):
    """update -> training result of a launcher events.jsonl; the last row of an update wins (as after a
    resume's rollback)."""
    rows = {}
    with open(path) as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get('stage') == 'train':
                    rows[row['step']] = row['result']
    return rows


def online_rl_text(rows, total=TOTAL_UPDATES):
    """[[raw_batch_sha256, rejected_examples, tokenizer_sha256]] for updates 1..total of a reference log."""
    missing = [update for update in range(1, total + 1) if update not in rows]
    if missing:
        raise ValueError(f'The reference log has no row for update {missing[0]}')
    return [[rows[u]['raw_batch_sha256'], rows[u]['rejected_examples'], rows[u]['tokenizer_sha256']]
            for u in range(1, total + 1)]


REPLAYED_KEYS = ('regret_pay_bpb', 'regret_value_update', 'regret_value_age', 'regret_picks', 'regret_kinds_known',
                 'regret_measurements')


def replay_rows(rows, *, online_text=None, smoke=False):
    """Replay the bookkeeping from a run's training rows (results of updates 1..N in order, one per update).

    Recomputes each kind from the row's settings, the refresh decision, the stored value of each measured
    row (from its drops, under every rule of record_problems), the pay and the counters, and the tuning
    text's positions (contiguous from 0), and compares them with the row. With online_text also the
    horizon and raw_equal_online. Returns dict(problems, through_update, measured=[(update, reason)],
    kinds, horizon, state) where state is the replayed book's state_dict() (no stream, no guard).
    """
    problems, kinds, measured = [], [], []
    book = RegretBook()
    horizon = None
    for index, row in enumerate(rows, 1):
        update = row.get('step')
        if update != index:
            problems.append(f'row {index} is of update {update!r}')
            break
        try:
            kind = row_kind(row)
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            problems.append(f'update {update}: no kind can be computed ({exc})')
            break
        kinds.append(kind)
        if row.get('regret_kind') != kind:
            problems.append(f'update {update}: logged kind {row.get("regret_kind")!r}, replayed {kind!r}')
        book.begin(update)
        reason = book.due(kind, update)
        if row.get('regret_reason') != reason or row.get('regret_measured') is not (reason is not None):
            problems.append(f'update {update}: logged measured={row.get("regret_measured")!r} '
                            f'reason={row.get("regret_reason")!r}, replayed {reason!r}')
        if reason is not None:
            measured.append((update, reason))
            try:
                book.store(kind, update, row.get('regret_measurement'))
            except (ValueError, KeyError, TypeError) as exc:
                problems.append(f'update {update}: {exc}')
                break
        elif row.get('regret_measurement') is not None:
            problems.append(f'update {update}: a measurement was logged although none was due')
        paid = book.pay(kind, update)
        if not smoke:
            book.take_pay(paid)
        fields = book.finish(update, smoke=smoke)
        for key in REPLAYED_KEYS:
            if row.get(key) != fields[key] or type(row.get(key)) is not type(fields[key]):
                problems.append(f'update {update}: logged {key} {row.get(key)!r}, replayed {fields[key]!r}')
        expected_seconds = fields['regret_seconds']
        if row.get('regret_seconds') != expected_seconds:
            problems.append(f'update {update}: regret_seconds {row.get("regret_seconds")!r}, the record says '
                            f'{expected_seconds!r}')
        text = row.get('regret_text')
        if not isinstance(text, dict) or text.get('names_equal') is not True or text.get('seed_equal') is not True:
            problems.append(f'update {update}: the bucket-name or seed check is not recorded as passed')
        elif online_text is not None:
            online = online_text[update - 1]
            raw_equal = row.get('raw_batch_sha256') == online[0]
            if horizon is None and not raw_equal:
                problems.append(f'update {update}: the text differs from Online-RL\'s before the horizon')
            if horizon is None and horizon_reached(row.get('tokenizer_sha256'), row.get('rejected_examples', 0), online):
                horizon = update
            if text.get('raw_equal_online') is not raw_equal or text.get('horizon') != horizon:
                problems.append(f'update {update}: logged raw_equal_online {text.get("raw_equal_online")!r} and '
                                f'horizon {text.get("horizon")!r}, replayed {raw_equal!r} and {horizon!r}')
    state = book.state_dict() if book._open is None and book.pending_pay is None else None
    return dict(problems=problems, through_update=book.through_update, measured=measured, kinds=kinds,
                horizon=horizon, state=state)


# ---------------------------------------------------------------------------------------------------------
# The run's description (run-config.json)


ONLINE_REWARD = ('paired gap: dropout-on training-pass transferred BPB minus pre-update no-gradient canonical BPB '
                 'on the same batch')
REWARD = ('stored regret of the pick\'s fine kind, in BPB: held-back BPB before minus after tuning a throwaway copy '
          'of the hypernetwork (language model frozen) for 10 steps, or 25 when the drop at 10 is under 0.001 BPB; '
          'after 25 steps at most 0.001 BPB; positive means still learnable; paid through the launcher\'s reward '
          'callback')


def added_fields(wrapper_sha256, module_sha256):
    """The fields this run adds to the launcher's description; every value but the two file hashes is a
    constant of this module."""
    return dict(
        regret_reward_replaces=ONLINE_REWARD,
        online_run_config=ONLINE_RUN_CONFIG_SHA256,
        tuning_regret_wrapper=wrapper_sha256,
        tuning_regret_module=module_sha256,
        regret_measure_code={'measure.py': MEASURE_SHA256, 'tune_probe.py': TUNE_PROBE_SHA256},
        regret_kind=dict(definition='fine', source=f'replay.py {REPLAY_SHA256}, lines 10-30 without the broad kind',
                         function_sha256=FINE_KIND_SHA256, online_rl_kinds=ONLINE_RL_KINDS),
        regret_refresh=dict(picks=REFRESH_PICKS, age_through_update_4000=AGE_EARLY, age_after_update_4000=AGE_LATE,
                            rule='measure the pick, on its own tokenizer, when its kind is new, has been paid 50 '
                                 'times since its last measurement, or its value is older than the age limit; every '
                                 'pick is paid its kind\'s stored value; never paid anything in place of a '
                                 'measurement'),
        regret_measurement=dict(readouts=list(READOUTS), stop_drop_bpb=STOP_DROP_BPB,
                                held_back_examples=HELD_BACK_EXAMPLES, tuning_examples_per_step=TUNING_EXAMPLES_PER_STEP,
                                tuning_batches_per_measurement=TUNING_BATCHES_PER_MEASUREMENT,
                                hypernetwork_code_path='original (no padding skip)', language_model='frozen',
                                tuning_learning_rate_position='20000 + (u - 1) + i - 1 for tuning step i of update u',
                                dropout_seed=f'{DROPOUT_SEED_BASE} + u',
                                throwaway_adamw='fused, betas (0.9, 0.95), eps 1e-8, clones of the run\'s '
                                                'hypernetwork moments',
                                restore_proof='bitwise, over named_parameters() and named_buffers(), after every '
                                              'measurement',
                                on_failure='the job fails; the pick is never paid anything else'),
        regret_pay=dict(stopped_at_10='the drop at 10 steps', went_on_to_25='min(drop at 25 steps, 0.001 BPB)',
                        negative='kept', cap_bpb=STOP_DROP_BPB),
        regret_text=dict(start_state_sha256=START_STATE_SHA256, start_state_bytes=START_STATE_BYTES,
                         excluded_buckets=list(EXCLUDED_BUCKETS), bank_per_bucket=BANK_PER_BUCKET,
                         evaluation_batches=EVALUATION_BATCHES, evaluation_seed=EVALUATION_SEED,
                         tuning_seed=TUNING_SEED, evaluation_sha256=EVALUATION_SHA256, bank_sha256=list(BANK_SHA256),
                         first_220_tuning_sha256=FIRST_220_TUNING_SHA256,
                         on_wrap='the bucket starts over from its file start, as the text stream does; no bucket is '
                                 'dropped and no batch discarded; each measurement records the buckets that had '
                                 'wrapped'),
        online_rl_text=ONLINE_RL_TEXT_SHA256,
    )


ADDED_FIELDS = tuple(added_fields('', ''))


def to_tuning_regret(identity, reference, wrapper_sha256, module_sha256):
    """The launcher's description of this run as run-config.json records it.

    The launcher's identity must equal Online-RL's saved one in every field (`smoke` aside, a bool), so the
    written file differs from Online-RL's in `reward` and the added fields only.
    """
    if not isinstance(identity, dict) or not isinstance(identity.get('smoke'), bool):
        raise ValueError('The launcher\'s description of the run is not one with a boolean smoke field')
    if reference.get('reward') != ONLINE_REWARD:
        raise ValueError('The reference is not Online-RL\'s description: its reward differs')
    expected = dict(reference, smoke=identity['smoke'])
    if identity != expected:
        differing = sorted(key for key in set(identity) | set(expected) if identity.get(key) != expected.get(key)
                           or (key in identity) != (key in expected))
        raise ValueError('This run would differ from Online-RL in more than the pay: ' + ', '.join(differing))
    return dict(identity, reward=REWARD, **added_fields(wrapper_sha256, module_sha256))


def from_tuning_regret(stored, wrapper_sha256, module_sha256):
    """Turn a stored run-config.json of this run back into what the launcher compares on --resume.

    Refuses unless every added field equals this module's constants and the two running files' hashes."""
    if not isinstance(stored, dict) or stored.get('reward') != REWARD or 'regret_reward_replaces' not in stored:
        raise ValueError('This folder was not started by the tuning-regret wrapper: its run-config.json does not say so')
    expected = added_fields(wrapper_sha256, module_sha256)
    differing = [key for key in ADDED_FIELDS if key not in stored or stored[key] != expected[key]]
    if differing:
        raise ValueError('This folder was started with another tuning-regret wrapper, module or setting: '
                         + ', '.join(differing))
    plain = {key: value for key, value in stored.items() if key not in ADDED_FIELDS}
    plain['reward'] = stored['regret_reward_replaces']
    return plain


# ---------------------------------------------------------------------------------------------------------
# The rehearsal's value check against the pilot


def pilot_reference(unit, steps=READOUTS[-1]):
    """The parts of a pilot unit file (units/uniform20k/<id>/seed-1.json) the value check needs."""
    meta = unit['unit']
    if meta['checkpoint'] != 'uniform20k' or meta['base_step'] != 0:
        raise ValueError('The value check uses the pilot\'s units at Uniform\'s step 20,000')
    return dict(tokenizer=meta['tokenizer'], update=meta['update'], seed=meta['seed'],
                dropout_seed=PILOT_SEED_BASE * meta['seed'] + meta['update'], settings=unit['settings'],
                tokenizer_sha256=unit['tokenizer_sha256'], vocab_size=unit['vocab_size'],
                examples=unit['evaluation']['examples'],
                readings={key: unit['readings'][key]['eval_bpb'] for key in ['0'] + [str(r) for r in READOUTS]},
                steps=[dict(step=s['step'], batch=s['batch'], hn_lr=s['hn_lr'], transferred_nats=s['transferred_nats'])
                       for s in unit['steps'][:steps]])


def pilot_value_problems(result, pilot):
    """measure.measure's result on a pilot tokenizer (student_step 0, the pilot's dropout seed, the pilot's
    seed-1 tuning batches, the pilot's held-back text) against the pilot's own numbers.

    Fails on a wrong optimizer or moments (step losses from step 2), a wrong learning-rate position (the
    rates), a before-reading taken after tuning (reading 0), an ignored dropout seed (step 1's loss) and on
    a stop that the pilot's readings would not have made.
    """
    problems = []
    expected_stop = READOUTS[0] if pilot['readings']['0'] - pilot['readings'][str(READOUTS[0])] >= STOP_DROP_BPB \
        else READOUTS[-1]
    if result['stopped_at'] != expected_stop:
        problems.append(f'stopped at {result["stopped_at"]} steps, the pilot\'s readings stop at {expected_stop}')
    if result['examples'] != pilot['examples']:
        problems.append(f'{result["examples"]} held-back examples, the pilot read {pilot["examples"]}')
    for key, value in result['readings'].items():
        bound = 0.0 if key == '0' else PILOT_READING_TOLERANCE_BPB
        if key not in pilot['readings'] or abs(value - pilot['readings'][key]) > bound:
            problems.append(f'the reading at step {key} is {value!r}, the pilot read {pilot["readings"].get(key)!r}')
    if len(result['steps']) > len(pilot['steps']):
        problems.append('more tuning steps than the pilot recorded')
    for mine, theirs in zip(result['steps'], pilot['steps']):
        index = theirs['step']
        if mine['step'] != index or mine['batch'] != theirs['batch']:
            problems.append(f'tuning step {index} used batch {mine["batch"]!r}, the pilot used {theirs["batch"]!r}')
        if not _close(mine['hn_lr'], theirs['hn_lr'], LEARNING_RATE_RELATIVE) \
                or not _close(mine['hn_lr'], tuning_learning_rate(1, index), LEARNING_RATE_RELATIVE):
            problems.append(f'tuning step {index} used the learning rate {mine["hn_lr"]!r}, the pilot '
                            f'{theirs["hn_lr"]!r}')
        bound = 0.0 if index == 1 else PILOT_STEP_RELATIVE
        if not _close(mine['transferred_nats'], theirs['transferred_nats'], bound):
            problems.append(f'tuning step {index}\'s loss is {mine["transferred_nats"]!r}, the pilot\'s '
                            f'{theirs["transferred_nats"]!r}')
    return problems


def pilot_differences(result, pilot):
    """How far the measured values are from the pilot's (reported with the check, judged by
    pilot_value_problems): the largest reading difference in BPB, the largest relative step-loss difference,
    and whether both are within the design's looser bounds."""
    readings = [abs(value - pilot['readings'][key]) for key, value in result['readings'].items()
                if key in pilot['readings']]
    steps = [abs(mine['transferred_nats'] - theirs['transferred_nats']) / abs(theirs['transferred_nats'])
             for mine, theirs in zip(result['steps'], pilot['steps']) if theirs['transferred_nats']]
    largest_reading, largest_step = max(readings, default=0.0), max(steps, default=0.0)
    return dict(largest_reading_bpb=largest_reading, largest_step_relative=largest_step,
                within_loose_bounds=largest_reading <= PILOT_LOOSE_READING_BPB
                and largest_step <= PILOT_LOOSE_STEP_RELATIVE)
