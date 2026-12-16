"""Check a tuning-regret run's folder (smoke, rehearsal or run) against what the run must look like.

    python check_tuning_regret_run.py --run RUN --expect-last N --online-events ONLINE_RL/events.jsonl \
        [--smoke] [--replay CLONE/scripts/run_online_tokenizer_training.py] [--weights]

N is the update the folder should have reached: a rehearsal's last stop, a run job's stop point or 20000 (1 with
--smoke). Online-RL's log may be any copy (the cluster's, the Mac mirror): it is accepted only if its text
batches, its learning rates, its first two proposals and update 1's forward numbers have the pinned digests
(sha256 of json.dumps(list, sort_keys=True)). The run's own text is compared with the kit's online-rl-text.json
(pinned by tuning_regret.py).

Hard checks (exit status 1 if one fails):
* config: run-config.json was written by the wrapper and module next to this file, its added fields are their
  constants, and turned back it equals Online-RL's saved configuration (smoke true only with --smoke);
* progress: exactly one training row for every update from 1 to N, in order, labelled student_step = 20,000 +
  update; no "failed" row after the last start; every start at update 0 or at a full save (on or off the
  500 grid); status.json "stopped" at N, or "complete" at 20,000 (and at 1 with --smoke);
* learning rates: every row's (hn_lr, lm_lr) is the schedule at position 20,000 + update - 1 within 1e-12
  relative and exactly Online-RL's at the same update; every tuning step i of the measurement at u used
  position 20,000 + u + i - 2 (tuning_regret.record_problems);
* seeds and proposals: the generator's seed is the next draw of Random(45) at every update (71 in smoke); the
  14 proposal fields of updates 1 and 2 equal Online-RL's; the forward numbers of update 1 (gap, raw and
  canonical BPB, transferred and canonical nats) equal Online-RL's exactly, since the measurement before it must
  leave the run's own update as it was (update 2's are reported); the policy advantage is 0.0 at update 1 and a
  number at every later update (none in smoke);
* the bookkeeping, replayed from the rows alone with tuning_regret.replay_rows: every pick's kind is
  fine_kind of its settings, quotas and used bytes; a measurement was made at exactly the updates the refresh
  rule (decision D1) names, for the reason it names, and at no other; every measured row follows measure.py's
  stop (10 steps exactly when the drop at 10 reached 0.001 BPB), its drops are the readings' differences, and
  its stored value is the pay rule of decision D3 (the drop at 10, or min(drop at 25, 0.001 BPB)); every
  row's pay is exactly the stored value of its kind at that update and its counters are the replay's; the
  tuning text of the measurements is contiguous from batch 0; the bucket-name and seed checks passed at every
  update; the text equals Online-RL's up to the horizon recomputed from both logs, which equals the logged one;
* the restore proofs: every measured row has a proof with every check true and equal before and after
  checksum digests, a rebuild with every check true, and as many base updates as tuning steps;
* the wrap record (decision D4): every measurement records the buckets that had wrapped when its text was
  drawn; the list only grows and never names wiki-ja or wiki-zh;
* saves: a step folder every 500 updates up to N, a full save at every multiple of 2,000, at every stop and
  at N, and one milestone check per milestone up to N on the tokenizer with the highest gap so far;
* with --weights (needs torch): every full save's state.pt is the state after its update and its book
  (bandit['regret']) equals the replay of the rows up to there: table, counters, tuning cursor and draws,
  horizon; its data replica equals the launcher's saved data stream, its seed replica the saved seed stream and
  Random(45) after that many draws; its tuning stream's carry, excluded buckets and wrap positions agree with the
  rows, and its wrap record names exactly the buckets whose epochs its saved corpus reader shows moved since the
  start (each wrap at a batch already drawn); every optimizer.pt's step counters reach 20,000 + its update and none
  is above;
* with --replay (needs torch): the launcher's own PolicyState and propose, run through every logged update with
  the logged rejections and the logged pays as the rewards, draw every logged proposal and give every logged
  policy advantage; with --weights every saved policy and reward baseline equals the replayed one. A difference
  in the last bits only (the replay runs on another machine's CPU) is reported, not judged, as in the
  from-scratch checker.

Reported: measurements by reason, by stop and by vocabulary band, capped and negative values, the time per
measurement by band, the peak memory of measurements and of updates, the spread of re-measured values within a
kind, measurements lost in superseded/, stops off the 500 grid (time guard), each job's pace from the rows'
at_utc, the horizon, the first text batch that differs after it and the smallest lead of the second text
stream over the run's own.
"""

import argparse
import hashlib
from datetime import datetime
import importlib.util
import json
import math
from pathlib import Path
import random
import sys


HERE = Path(__file__).resolve().parent


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wrapper = _load(HERE / 'run_online_tuning_regret.py', 'tuning_regret_wrapper_for_check')
tr = wrapper.tr

# Content digests of Online-RL's published log (modal_results/online_tokenizer_regret_20k/events.jsonl, last row
# per update), recomputed on 2026-12-13:
ONLINE_RAW_BATCHES_DIGEST = tr.ONLINE_RL_RAW_SHA256                  # raw_batch_sha256 at updates 1..20000
ONLINE_LEARNING_RATES_DIGEST = 'd88b6aecc0dc5ad37e36b9a5a7d54d7cf322cacb7b4dc9c392ed3feb7ba309f0'   # [hn_lr, lm_lr]
ONLINE_FIRST_PROPOSALS_DIGEST = '41f4ac3d6fbe2e8b2bfc94a7a5ef2470d9f7374fb1c29d7a7e1993d6977d62aa'  # updates 1 and 2
ONLINE_FIRST_FORWARD_DIGEST = '3f05a7d995a652a066ee7c410be8c604e877b83340674f7cdfc6a35549e689dd'    # update 1
PROPOSAL_FIELDS = ('settings', 'rejected_settings', 'tokenizer_sha256', 'raw_batch_sha256', 'paired_batch_sha256',
                   'actual_quotas', 'used_bytes', 'valid_examples', 'rejected_examples', 'scored_bytes',
                   'scored_tokens', 'truncated_forms', 'maximum_positions', 'total_prefix_bytes')
# The forward numbers of an update. Update 1 trains Online-RL's batch with Online-RL's tokenizer, weights and random
# streams after a measurement that must leave all of them as they were, so these equal Online-RL's exactly (the
# forward pass repeats to the last bit: first_test.py next_update, 0.0 apart after a measurement). Update 2 starts
# from weights one update on, and the update's backward is not bit-repeatable (first_test.py: weights 1e-7 apart
# between two plain updates), so update 2's numbers are only reported.
FORWARD_FIELDS = ('gap_bpb', 'raw_bpb', 'canonical_bpb', 'transferred_nats', 'canonical_nats')
FIRST_UPDATES = (1, 2)
LM_PEAK = 1e-6
PROOF_CHECKS = ('weights_equal', 'identity_equal', 'moments_equal', 'language_model_equal', 'optimizer_settings_equal',
                'gradients_none', 'torch_random_equal', 'python_random_equal', 'numpy_random_equal', 'seed_stream_equal',
                'run_text_equal', 'modes_equal')
REBUILD_CHECKS = ('sha_equal', 'forms_equal', 'priors_equal', 'quotas_equal', 'used_bytes_equal', 'truncated_equal')
BANDS = ((32000, 64000), (64000, 96000), (96000, 128001))
REPLAY_TOLERANCE = 1e-12
LAST_BITS = 1e-9


def content_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def proposal(row):
    return {field: row.get(field) for field in PROPOSAL_FIELDS}


def forward(row):
    return {field: row.get(field) for field in FORWARD_FIELDS}


def first(items):
    return items[0] if items else None


# ---------------------------------------------------------------------------------------------------------
# The logs


def read_log(path):
    """The training rows as (update, result, at_utc) in file order, and the other rows as (stage, update, row)."""
    training, stages = [], []
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get('stage') == 'train':
                    training.append((row['step'], row['result'], row.get('at_utc')))
                else:
                    stages.append((row.get('stage'), row.get('step'), row))
    return training, stages


def load_online(path, failures):
    """Online-RL's training rows by update, only if the content this check uses has the pinned digests."""
    try:
        rows = tr.training_rows(path)
    except (OSError, ValueError, KeyError) as exc:
        failures.append(f'Online-RL\'s log {path} cannot be read: {exc}')
        return None
    everything = range(1, tr.TOTAL_UPDATES + 1)
    wanted = ((everything, lambda row: row['raw_batch_sha256'], ONLINE_RAW_BATCHES_DIGEST, 'text batches'),
              (everything, lambda row: [row['hn_lr'], row['lm_lr']], ONLINE_LEARNING_RATES_DIGEST, 'learning rates'),
              (FIRST_UPDATES, proposal, ONLINE_FIRST_PROPOSALS_DIGEST, 'proposals of updates 1 and 2'),
              ((1,), forward, ONLINE_FIRST_FORWARD_DIGEST, 'forward numbers of update 1'))
    wrong = []
    for updates, extract, expected, label in wanted:
        try:
            if any(update not in rows for update in updates) or \
                    content_digest([extract(rows[update]) for update in updates]) != expected:
                wrong.append(label)
        except (KeyError, TypeError):
            wrong.append(label)
    if wrong:
        failures.append(f'{path} is not Online-RL\'s log: its {", ".join(wrong)} do not have the pinned digest')
        return None
    return rows


# ---------------------------------------------------------------------------------------------------------
# Config, progress, learning rates, seeds and proposals


def check_config(run, reference, smoke, failures):
    try:
        stored = json.loads((run / wrapper.CONFIG_NAME).read_text())
        plain = tr.from_tuning_regret(stored, wrapper.file_sha256(wrapper.__file__), wrapper.file_sha256(wrapper.MODULE))
    except (OSError, ValueError) as exc:
        failures.append(f'run-config.json: {exc}')
        return {}
    if plain != dict(reference, smoke=plain.get('smoke')):
        failures.append('run-config.json differs from Online-RL\'s in more than the pay')
    if plain.get('smoke') is not smoke:
        failures.append(f'run-config.json says smoke {plain.get("smoke")!r}, not {smoke}')
    return dict(wrapper=stored['tuning_regret_wrapper'], module=stored['tuning_regret_module'], smoke=plain.get('smoke'),
                reward=stored['reward'])


def check_progress(run, training, stages, expect_last, smoke, failures):
    """One row per update from 1 to the expected last one, a clean end, and starts only at full saves."""
    steps = [step for step, _, _ in training]
    if steps != list(range(1, len(steps) + 1)):
        position = next(index for index, step in enumerate(steps) if step != index + 1)
        failures.append(f'the training rows are not updates 1, 2, 3, ... in order: row {position + 1} is update {steps[position]}')
    if not steps or steps[-1] != expect_last:
        failures.append(f'the last training row is update {steps[-1] if steps else None}, not {expect_last}')
    labels = [step for step, result, _ in training if result.get('student_step') != tr.INITIAL_STEP + step]
    if labels:
        failures.append(f'{len(labels)} rows have a student_step other than 20,000 + their update, the first is update {labels[0]}')
    last_start = max((index for index, (stage, _, _) in enumerate(stages) if str(stage).startswith('Loading')), default=-1)
    failed = [row for stage, _, row in stages[last_start + 1:] if stage == 'failed']
    recovered = [row.get('error') for stage, _, row in stages[:last_start + 1] if stage == 'failed']
    if failed:
        failures.append(f'the log has {len(failed)} "failed" rows after its last start, the first says: {failed[0].get("error")}')
    for stage, step, _ in stages:
        if str(stage).startswith('Loading') and step != 0 and not (run / f'step-{step:06d}' / 'state.pt').is_file():
            failures.append(f'a job started at update {step}, where there is no full save')
    stops = sorted({step for stage, step, _ in stages if stage == 'stopped' and isinstance(step, int)})
    summary = dict(training_rows=len(steps), starts=sum(str(stage).startswith('Loading') for stage, _, _ in stages),
                   stops=stops, stops_off_the_500_grid=[step for step in stops if step % 500],
                   failed_jobs_recovered_from=recovered, superseded_folder=(run / 'superseded').exists())
    try:
        status = json.loads((run / 'status.json').read_text())
    except (OSError, ValueError) as exc:
        failures.append(f'status.json: {exc}')
        return summary
    wanted = 'complete' if smoke or expect_last == tr.TOTAL_UPDATES else 'stopped'
    if status.get('stage') != wanted or status.get('step') != expect_last:
        failures.append(f'status.json says {status.get("stage")!r} at update {status.get("step")}, not {wanted!r} at {expect_last}')
    summary['status'] = status.get('stage')
    return summary


def check_learning_rates(rows, online, failures):
    """Every update's rates against the schedule at position 20,000 + update - 1 and against Online-RL's log."""
    off_schedule, off_log, exact, largest = [], [], 0, 0.
    for step, row in sorted(rows.items()):
        position = tr.INITIAL_STEP + step - 1
        expected = (tr.zett_learning_rate(position, tr.HN_PEAK), tr.zett_learning_rate(position, LM_PEAK))
        rates = (row.get('hn_lr'), row.get('lm_lr'))
        if not all(isinstance(rate, float) for rate in rates):
            off_schedule.append(step)
            continue
        if rates == expected:
            exact += 1
        else:
            largest = max([largest] + [abs(left - right) / max(abs(left), abs(right))
                                       for left, right in zip(rates, expected) if left != right])
        if not all(abs(left - right) <= REPLAY_TOLERANCE * abs(right) for left, right in zip(rates, expected)):
            off_schedule.append(step)
        if online is not None and (step not in online or list(rates) != [online[step]['hn_lr'], online[step]['lm_lr']]):
            off_log.append(step)
    if off_schedule:
        failures.append(f'the learning rates of {len(off_schedule)} updates are not the schedule at position 20,000 + '
                        f'update - 1, the first is update {off_schedule[0]}')
    if off_log:
        failures.append(f'the learning rates of {len(off_log)} updates differ from Online-RL\'s, the first is update {off_log[0]}')
    return dict(equal_to_the_closed_form_exactly=exact, largest_relative_difference_from_the_closed_form=largest,
                equal_to_online_rl=online is not None and not off_log)


def check_proposals(rows, online, smoke, failures):
    """The generator's seeds, the first two proposals and the policy advantages."""
    seeds = random.Random(tr.GENERATION_SEED)
    expected_seeds = {step: (tr.SMOKE_SEED if smoke else seeds.getrandbits(64)) for step in range(1, max(rows, default=0) + 1)}
    wrong_seeds = [step for step in sorted(rows) if (rows[step].get('settings') or {}).get('seed') != expected_seeds[step]]
    if wrong_seeds:
        failures.append(f'the generator seed is not the next draw of Random(45) at {len(wrong_seeds)} updates, the first '
                        f'is update {wrong_seeds[0]}' if not smoke else 'the smoke update\'s generator seed is not 71')
    advantages = {step: row.get('policy_advantage_bpb') for step, row in sorted(rows.items())}
    summary = {}
    if smoke:
        if any(value is not None for value in advantages.values()):
            failures.append('a smoke row has a policy advantage')
        return summary
    if 1 in advantages and advantages[1] != 0.0:
        failures.append(f'the policy advantage at update 1 is {advantages[1]!r}, not 0.0')
    empty = [step for step, value in advantages.items() if step > 1 and not (isinstance(value, float) and math.isfinite(value))]
    if empty:
        failures.append(f'{len(empty)} rows after update 1 have no policy advantage, the first is update {empty[0]}')
    if online is not None:
        for step in FIRST_UPDATES:
            if step not in rows:
                continue
            if proposal(rows[step]) != proposal(online[step]):
                fields = [field for field in PROPOSAL_FIELDS if rows[step].get(field) != online[step].get(field)]
                failures.append(f'update {step}: {", ".join(fields)} differs from Online-RL\'s')
        if 1 in rows and forward(rows[1]) != forward(online[1]):
            fields = [field for field in FORWARD_FIELDS if rows[1].get(field) != online[1].get(field)]
            failures.append(f'update 1: {", ".join(fields)} differs from Online-RL\'s (the measurement before it must '
                            'leave the run\'s own update as it was)')
        if 2 in rows:
            summary['update_2_forward_largest_relative_difference'] = max(
                (abs(rows[2][field] - online[2][field]) / max(abs(online[2][field]), 1e-300)
                 for field in FORWARD_FIELDS if isinstance(rows[2].get(field), float)
                 and isinstance(online[2].get(field), float)), default=None)
        differing = [step for step in sorted(rows) if step in online and rows[step].get('settings') != online[step]['settings']]
        summary['first_proposal_that_differs_from_online_rl'] = first(differing)
    return summary


# ---------------------------------------------------------------------------------------------------------
# The bookkeeping, the proofs and the wrap record


def check_book(ordered, online_text, smoke, failures):
    """The whole bookkeeping replayed from the rows (tuning_regret.replay_rows) and the refresh rule on its own."""
    replayed = tr.replay_rows(ordered, online_text=online_text, smoke=smoke)
    failures.extend(f'bookkeeping: {problem}' for problem in replayed['problems'])
    measured = [update for update, _ in replayed['measured']]
    if not replayed['problems'] and measured != [update for update, _ in tr.measured_updates(replayed['kinds'])]:
        failures.append('the measured updates are not those the refresh rule names for the logged kinds')
    reasons = {}
    for _, reason in replayed['measured']:
        reasons[reason] = reasons.get(reason, 0) + 1
    texts = [row.get('regret_text') or {} for row in ordered]
    leads = [(text.get('run_lead_bytes'), row['step'], text.get('run_lead_bucket')) for row, text in zip(ordered, texts)
             if isinstance(text.get('run_lead_bytes'), int)]
    horizon = replayed['horizon']
    after = [row['step'] for row, text in zip(ordered, texts) if text.get('raw_equal_online') is False]
    smallest = min(leads) if leads else None
    return replayed, dict(
        through_update=replayed['through_update'], measurements=len(measured), by_reason=reasons,
        kinds=len(set(replayed['kinds'])), horizon=horizon, first_text_batch_that_differs_from_online_rl=first(after),
        smallest_lead_of_the_second_stream=None if smallest is None else dict(bytes=smallest[0], update=smallest[1],
                                                                                bucket=smallest[2]))


def measured_rows(ordered):
    return [row for row in ordered if row.get('regret_measured') and isinstance(row.get('regret_measurement'), dict)]


def check_proofs(ordered, failures):
    """Every measured row's restore proof, rebuild check and base-update count."""
    broken = {}

    def note(what, update):
        broken.setdefault(what, []).append(update)

    for row in measured_rows(ordered):
        record, update = row['regret_measurement'], row['step']
        proof, rebuild = record.get('proof'), record.get('rebuild')
        if not isinstance(proof, dict) or proof.get('passed') is not True or any(proof.get(key) is not True for key in PROOF_CHECKS):
            note('a restore proof with a check that is not true', update)
        elif not (isinstance(proof.get('before_sha256'), str) and len(proof['before_sha256']) == 64
                  and proof['before_sha256'] == proof.get('after_sha256')):
            note('a restore proof whose checksums before and after differ', update)
        elif not (isinstance(proof.get('tensors'), int) and proof['tensors'] > 0
                  and isinstance(proof.get('checksummed'), int) and proof['checksummed'] > 0):
            note('a restore proof that compared no tensors', update)
        if not isinstance(rebuild, dict) or any(rebuild.get(key) is not True for key in REBUILD_CHECKS):
            note('a rebuilt tokenizer that is not the trained one', update)
        if record.get('base_updates') != record.get('stopped_at'):
            note('a measurement whose base updates are not its tuning steps', update)
        if not isinstance(record.get('held_back_paired_sha256'), str):
            note('a measurement with no held-back digest', update)
    for what, updates in broken.items():
        failures.append(f'{len(updates)} measured rows have {what}, the first is update {updates[0]}')
    return dict(measured_rows_with_a_passed_proof=len(measured_rows(ordered)) - len(
        {update for updates in broken.values() for update in updates}))


def check_wraps(ordered, failures):
    """The wrap record of decision D4: each measurement's wrapped buckets, a list that only grows."""
    previous, first_seen, problems = set(), {}, []
    for row in measured_rows(ordered):
        listed = (row['regret_measurement'].get('tuning') or {}).get('wrapped_buckets')
        if not isinstance(listed, list) or listed != sorted(set(listed)):
            problems.append(f'update {row["step"]}: no sorted list of wrapped buckets')
            continue
        now = set(listed)
        if not previous <= now:
            problems.append(f'update {row["step"]}: {", ".join(sorted(previous - now))} wrapped earlier but is not listed')
        if now & set(tr.EXCLUDED_BUCKETS):
            problems.append(f'update {row["step"]}: lists a bucket left out of the tuning text')
        for bucket in sorted(now - previous):
            first_seen[bucket] = row['step']
        previous |= now
    if problems:
        failures.append(f'the wrap record is wrong at {len(problems)} measurements, the first: {problems[0]}')
    return dict(first_measurement_after_each_wrap=first_seen)


def wrap_problems(ordered, upto, wrapped):
    """A saved tuning stream's wrap positions against the measured rows up to its update."""
    problems = []
    for row in measured_rows(ordered):
        if row['step'] > upto:
            break
        tuning = row['regret_measurement'].get('tuning') or {}
        end = (tuning.get('first') or 0) + (tuning.get('used') or 0)
        expected = sorted(name for name, (position, _) in wrapped.items() if position < end)
        if tuning.get('wrapped_buckets') != expected:
            problems.append(f'update {row["step"]} lists {tuning.get("wrapped_buckets")}, the save\'s wrap positions say {expected}')
    return problems


def saved_wrap_problems(stream, step):
    """A saved tuning stream's wrap record against its own corpus reader (decision D4): the buckets of the tuning
    text whose epochs moved since the start are exactly the wrapped ones, no left-out bucket moved, and every wrap
    is at a batch already drawn, at an update up to the save's. So a run whose buckets wrapped while its record
    stayed empty fails here, not only a record that disagrees with itself."""
    epochs, start = (stream.get('corpus') or {}).get('epochs'), stream.get('start_epochs')
    if not isinstance(epochs, dict) or not isinstance(start, dict) or not epochs or set(epochs) != set(start):
        return ['the saved tuning stream has no readable epochs of its corpus reader and its start']
    excluded, wrapped, drawn = set(stream.get('excluded') or []), stream.get('wrapped') or {}, stream.get('drawn')
    moved = sorted(name for name in epochs if name not in excluded and epochs[name] != start[name])
    problems = []
    if sorted(wrapped) != moved:
        problems.append(f'its corpus reader shows {moved} wrapped since the start, its wrap record names {sorted(wrapped)}')
    if any(epochs[name] != start[name] for name in excluded if name in epochs):
        problems.append('a bucket left out of the tuning text was read')
    for name, place in sorted(wrapped.items()):
        if not (isinstance(place, (list, tuple)) and len(place) == 2 and all(isinstance(v, int) for v in place)
                and isinstance(drawn, int) and 0 <= place[0] < drawn and 1 <= place[1] <= step):
            problems.append(f'the wrap of {name} at {place} is not at a batch already drawn by update {step}')
    return problems


# ---------------------------------------------------------------------------------------------------------
# Saves


def check_saves(run, rows, expect_last, stops, reference, smoke, failures):
    """The step folders of the save schedule and one milestone check per milestone on the right tokenizer."""
    if smoke:
        if list(run.glob('step-*')):
            failures.append('the smoke folder holds a step folder')
        wanted = [1]
    else:
        weights, full = reference['weights_every'], reference['full_restart_every']
        stopped = {step for step in stops if step <= expect_last} | {expect_last}
        for step in sorted({*range(weights, expect_last + 1, weights), *stopped}):
            folder = run / f'step-{step:06d}'
            needed = ['manifest.json', 'policy.pt', 'lm.pt'] + (
                ['state.pt', 'optimizer.pt'] if step % full == 0 or step in stopped else [])
            missing = [name for name in needed if not (folder / name).is_file()]
            if missing:
                failures.append(f'{folder.name} lacks {", ".join(missing)}')
        wanted = [prefix for prefix in reference['milestones'] if prefix <= expect_last]
    try:
        milestones = json.loads((run / 'milestones.json').read_text()) if wanted or (run / 'milestones.json').exists() else []
    except (OSError, ValueError) as exc:
        failures.append(f'milestones.json: {exc}')
        return dict(step_folders=len(list(run.glob('step-*'))))
    if [entry.get('prefix') for entry in milestones] != wanted:
        failures.append(f'milestones.json holds the checks {[entry.get("prefix") for entry in milestones]}, not {wanted}')
    for entry in milestones:
        prefix = entry.get('prefix')
        seen = [(rows[step]['gap_bpb'], -step) for step in rows if isinstance(prefix, int) and step <= prefix]
        if seen and (entry.get('winner') or {}).get('step') != -max(seen)[1]:
            failures.append(f'the check at {prefix} is not on the tokenizer with the highest gap up to there')
        if isinstance(prefix, int) and entry.get('student_step') != tr.INITIAL_STEP + prefix:
            failures.append(f'the check at {prefix} is labelled student_step {entry.get("student_step")}, not {tr.INITIAL_STEP + prefix}')
    return dict(step_folders=len(list(run.glob('step-*'))), milestone_checks=len(milestones))


def counter_problems(state, step):
    """The joint AdamW's per-parameter step counters in an optimizer.pt: Uniform's continue, so the largest is
    20,000 + the save's update and none is above it."""
    target = tr.INITIAL_STEP + step
    counters = [float(entry['step']) for entry in state.values() if isinstance(entry, dict) and 'step' in entry]
    problems = []
    if not counters:
        problems.append('the optimizer state has no step counters')
    elif max(counters) != target:
        problems.append(f'the optimizer\'s step counters reach {max(counters):.0f}, not 20,000 + its update ({target})')
    return problems, dict(entries=len(counters), below=sum(value < target for value in counters))


def check_saved_states(run, ordered, online_text, load, failures):
    """Every full save's book, replicas, tuning stream and optimizer counters against the rows.
    `load(path, mmap)` reads a torch file."""
    checked = dict(full_saves=0, optimizer_files=0, counters_below_the_update=0)
    for folder in sorted(path for path in run.glob('step-*') if path.is_dir()):
        step = int(folder.name.removeprefix('step-'))
        try:
            if (folder / 'state.pt').is_file():
                state = load(folder / 'state.pt', False)
                if state['step'] != step:
                    failures.append(f'{folder.name}: state.pt is the state after update {state["step"]}')
                bandit = state['bandit']
                book = bandit.get('regret')
                if not isinstance(book, dict):
                    failures.append(f'{folder.name}: the full save has no tuning-regret book')
                    continue
                replayed = tr.replay_rows([row for row in ordered if row['step'] <= step], online_text=online_text)
                mine = replayed['state'] or {}
                for key in ('version', 'through_update', 'measurements', 'table', 'tuning'):
                    if book.get(key) != mine.get(key):
                        failures.append(f'{folder.name}: the saved book\'s {key} is not the replay of the rows up to update {step}')
                if book.get('through_update') != step:
                    failures.append(f'{folder.name}: the saved book is through update {book.get("through_update")}')
                if book.get('horizon') != replayed['horizon']:
                    failures.append(f'{folder.name}: the saved horizon {book.get("horizon")!r} is not {replayed["horizon"]!r}')
                replicas = book.get('replicas') or {}
                seeds = random.Random(tr.GENERATION_SEED)
                for _ in range(step):
                    seeds.getrandbits(64)
                try:
                    if tr._random_state(replicas['data']) != tr._random_state(state['python_rng']):
                        failures.append(f'{folder.name}: the bucket-name replica is not the launcher\'s data stream')
                    if not tr._random_state(replicas['seeds']) == tr._random_state(bandit['seed_rng']) == seeds.getstate():
                        failures.append(f'{folder.name}: the seed replica is not the policy\'s seed stream {step} draws '
                                        'from its start')
                except (KeyError, TypeError, ValueError):
                    failures.append(f'{folder.name}: the saved book has no readable replicas')
                stream = book.get('stream') or {}
                tuning = book.get('tuning') or {}
                if (stream.get('cursor'), stream.get('drawn')) != (tuning.get('cursor'), tuning.get('drawn')) or \
                        len(stream.get('carry') or []) != (stream.get('drawn') or 0) - (stream.get('cursor') or 0):
                    failures.append(f'{folder.name}: the saved tuning stream is not in step with its book')
                if sorted(stream.get('excluded') or []) != sorted(tr.EXCLUDED_BUCKETS):
                    failures.append(f'{folder.name}: the saved tuning stream leaves out {stream.get("excluded")}')
                problems = saved_wrap_problems(stream, step) + wrap_problems(ordered, step, stream.get('wrapped') or {})
                if problems:
                    failures.append(f'{folder.name}: {problems[0]}')
                checked['full_saves'] += 1
            if (folder / 'optimizer.pt').is_file():
                optimizer = load(folder / 'optimizer.pt', True)
                problems, counters = counter_problems(optimizer['state'], step)
                failures.extend(f'{folder.name}: {problem}' for problem in problems)
                checked['optimizer_files'] += 1
                checked['counters_below_the_update'] += counters['below']
        except Exception as exc:
            failures.append(f'{folder.name}: cannot be read ({type(exc).__name__}: {exc})')
    if not checked['full_saves']:
        failures.append('no full save to check')
    return checked


def check_weights(run, ordered, online_text, failures):
    import torch

    load = lambda path, mmap: torch.load(path, map_location='cpu', weights_only=True, mmap=mmap)
    return check_saved_states(run, ordered, online_text, load, failures)


# ---------------------------------------------------------------------------------------------------------
# The replay of every proposal through the launcher's own PolicyState and propose, paid the logged pays
# (adapted from the from-scratch checker, hyak/online-from-scratch/check_from_scratch_run.py: ReplayScorer,
# same_number and saved_policy_check are unchanged, ReplayDifference and draw_difference differ in their
# docstrings only; replay, judge_replay and check_replay drop its policy modes (no no-policy subclass) and observe
# the logged pay regret_pay_bpb instead of the gap)


class ReplayDifference(Exception):
    """A replayed draw, advantage or saved policy is not the logged one. kind: 'discrete', 'continuous' (`size`
    relative to the larger of 1 and the value), 'reward' or 'structure'."""

    def __init__(self, kind, what, size=None):
        super().__init__(what)
        self.kind, self.what, self.size = kind, what, size


def draw_difference(drawn, logged, within=None):
    """None when a replayed draw is the logged one (the seed, the vocabulary size, the splitting rule and every
    name exactly, every share within REPLAY_TOLERANCE); otherwise (kind, what differs, size)."""
    if drawn.get('seed') != logged.get('seed'):
        return 'discrete', f'seed is {drawn.get("seed")!r}, the log has {logged.get("seed")!r}', None
    left_mix, right_mix = drawn.get('language_mix') or {}, logged.get('language_mix') or {}
    pairs = [('mixture', drawn.get('mixture') or {}, logged.get('mixture') or {})]
    if list(left_mix) == list(right_mix):
        pairs += [(f'language_mix[{domain}]', left_mix[domain], right_mix[domain]) for domain in left_mix]
    largest = None
    for label, left, right in pairs:
        if list(left) != list(right):
            other = ('discrete', f'{label} names {list(left)}, the log has {list(right)}', None)
            break
        for name in left:
            difference = abs(left[name] - right[name])
            if not difference <= REPLAY_TOLERANCE:
                size = difference / max(1., abs(left[name]), abs(right[name]))
                size = size if size == size else math.inf
                if largest is None or size > largest[2]:
                    largest = ('continuous', f'{label}[{name}] differs from the log by {difference:.3g}', size)
            elif difference and within is not None:
                within.append(difference)
    else:
        if list(left_mix) != list(right_mix):
            other = ('discrete', f'language_mix covers {list(left_mix)}, the log has {list(right_mix)}', None)
        else:
            other = next((('discrete', f'{name} is {drawn.get(name)!r}, the log has {logged.get(name)!r}', None)
                          for name in ('vocab_size', 'pretokenizer') if drawn.get(name) != logged.get(name)), None)
    return largest or other


class ReplayScorer:
    """Stands in for the launcher's scorer in propose(): each draw is compared with the next logged one, and the
    logged rejections are replayed with their logged reasons."""

    def __init__(self, logged, reasons, within=None):
        self.logged, self.reasons, self.calls, self.within = logged, reasons, 0, within

    def prepare(self, settings, shared):
        index = self.calls
        self.calls += 1
        if index >= len(self.logged):
            raise ReplayDifference('discrete', f'the launcher drew more than the {len(self.logged)} logged proposals')
        difference = draw_difference(settings, self.logged[index], self.within)
        if difference:
            raise ReplayDifference(*difference)
        if index < len(self.reasons):
            raise ValueError(self.reasons[index])
        return None


def same_number(left, right):
    return left == right or abs(left - right) <= REPLAY_TOLERANCE * max(1., abs(left), abs(right))


def replay(module, training, action_seed, saved=None):
    """Run the launcher's PolicyState and propose through the logged updates in order, observing each logged pay
    (regret_pay_bpb) as the launcher does before it draws the next proposal. `saved(step, policy)` may compare a
    save with the replayed policy. Returns the number of draws, the first difference and the largest share
    difference within the tolerance before it, or raises ValueError for a rejection the launcher would not retry."""
    import numpy

    policy = module.PolicyState()
    action_rng = numpy.random.default_rng(action_seed)
    draws, within = 0, None
    for step, result in training:
        rejected = result.get('rejected_settings') or []
        found, difference = [], None
        scorer = ReplayScorer([*(entry['settings'] for entry in rejected), result['settings']],
                              [entry.get('reason', '') for entry in rejected], found)
        try:
            try:
                _, log_prob, _ = module.propose(scorer, policy, action_rng, None)
            except ValueError as exc:
                raise ValueError(f'update {step}: the logged rejection "{exc}" is not one the launcher retries') from exc
            if scorer.calls != len(scorer.logged):
                raise ReplayDifference('discrete', f'the launcher accepted draw {scorer.calls} of the update, the log has '
                                                   f'{len(scorer.logged)} draws')
            advantage = policy.observe(log_prob, result['regret_pay_bpb'])
            logged = result.get('policy_advantage_bpb')
            if (advantage is None) != (logged is None) or (advantage is not None and not same_number(float(advantage), logged)):
                raise ReplayDifference('reward', f'the policy advantage is {advantage!r}, the log has {logged!r}')
            if saved is not None:
                saved(step, policy)
        except ReplayDifference as exc:
            difference = dict(update=step, kind=exc.kind, what=exc.what, size=exc.size)
        if found and (within is None or max(found) > within['largest']):
            within = dict(largest=max(found), update=step)
        if difference:
            return dict(replayed_draws=draws + scorer.calls, replayed_updates=step - 1, within_tolerance_before=within,
                        first_difference=difference)
        draws += scorer.calls
    return dict(replayed_draws=draws, replayed_updates=len(training), within_tolerance_before=within,
                first_difference=None)


def saved_policy_check(run, load, tensors_differ):
    """saved(step, policy) for replay(): the step folder's policy.pt, and the baseline in its state.pt, against
    the replayed policy after that update."""
    checked = dict(saved_policies_compared=0)

    def saved(step, policy):
        folder = run / f'step-{step:06d}'
        if not (folder / 'policy.pt').is_file():
            return
        stored, current = load(folder / 'policy.pt'), policy.weights_dict()
        if list(stored) != list(current):
            raise ReplayDifference('structure', f'{folder.name}: the saved policy has the tensors {list(stored)}')
        sizes = {name: tensors_differ(stored[name], current[name]) for name in current}
        moved = [name for name, size in sizes.items() if not size <= REPLAY_TOLERANCE]
        if moved:
            raise ReplayDifference('continuous', f'{folder.name}: the saved policy differs from the replayed one in '
                                                 + ', '.join(moved), max(sizes[name] for name in moved))
        if (folder / 'state.pt').is_file():
            baseline = load(folder / 'state.pt')['bandit']['baseline']
            if (baseline is None) != (policy.baseline is None) or (
                    baseline is not None and not same_number(float(baseline), float(policy.baseline))):
                raise ReplayDifference('reward', f'{folder.name}: the saved reward baseline {baseline!r} is not the '
                                                 f'replayed {policy.baseline!r}')
        checked['saved_policies_compared'] += 1

    return saved, checked


def judge_replay(summary, failures, reported):
    """A last-bit difference is reported (a share or a saved parameter within LAST_BITS, or a discrete choice
    after an earlier share differed within the tolerance); every other difference fails."""
    difference = summary.get('first_difference')
    if not difference:
        return
    message = (f'update {difference["update"]}: the replay of the policy differs from the log ({difference["kind"]}): '
               f'{difference["what"]}')
    within = summary.get('within_tolerance_before')
    last_bits = ((difference['kind'] == 'continuous' and difference.get('size') is not None and difference['size'] <= LAST_BITS)
                 or (difference['kind'] == 'discrete' and within is not None))
    if last_bits and difference['kind'] == 'discrete':
        message += (f' (after earlier shares differed within {REPLAY_TOLERANCE:g}, by up to {within["largest"]:.3g} '
                    f'at update {within["update"]})')
    (reported if last_bits else failures).append(message)


def check_replay(launcher, training, run, reference, weights, failures, reported):
    import torch

    torch.set_num_threads(1)
    try:
        module = wrapper.load_launcher(launcher)
    except (ValueError, OSError) as exc:
        failures.append(f'the replay cannot load the launcher: {exc}')
        return dict(replayed_draws=0)

    def load(path):
        return torch.load(path, map_location='cpu', weights_only=True)

    def differ(left, right):
        if left.shape != right.shape:
            return math.inf
        if left.numel() == 0:
            return 0.
        left, right = left.double(), right.double()
        scale = torch.maximum(torch.maximum(left.abs(), right.abs()), torch.ones_like(left))
        size = float(((left - right).abs() / scale).max())
        return size if size == size else math.inf

    saved, checked = saved_policy_check(run, load, differ) if weights else (None, {})
    try:
        summary = replay(module, training, reference['action_seed'], saved)
    except ValueError as exc:
        failures.append(str(exc))
        return dict(replayed_draws=None)
    summary.update(checked, torch=torch.__version__)
    judge_replay(summary, failures, reported)
    return summary


# ---------------------------------------------------------------------------------------------------------
# What is reported


def band(vocabulary):
    for low, high in BANDS:
        if low <= vocabulary < high:
            return f'{low // 1000}k-{min(high, 128000) // 1000}k'
    return 'other'


def at_seconds(text):
    try:
        return datetime.fromisoformat(text).timestamp()
    except (TypeError, ValueError):
        return None


def report(run, training, stages, ordered):
    """Numbers for the person in charge; nothing here is judged."""
    measured = measured_rows(ordered)
    by_stop, by_band, seconds, capped, negative = {}, {}, {}, 0, 0
    allocated = reserved = 0.
    per_kind = {}
    for row in measured:
        record = row['regret_measurement']
        by_stop[str(record.get('stopped_at'))] = by_stop.get(str(record.get('stopped_at')), 0) + 1
        name = band(record.get('vocab_size') or 0)
        by_band[name] = by_band.get(name, 0) + 1
        seconds.setdefault(name, []).append(row.get('regret_seconds') or 0.)
        capped += record.get('capped') is True
        negative += isinstance(record.get('value_bpb'), float) and record['value_bpb'] < 0
        memory = record.get('memory') or {}
        allocated = max(allocated, float(memory.get('allocated_gib') or 0.))
        reserved = max(reserved, float(memory.get('reserved_gib') or 0.))
        per_kind.setdefault(row['regret_kind'], []).append((record.get('value_bpb'), record.get('vocab_size')))
    spread = {kind: dict(measurements=len(values), smallest_bpb=min(v for v, _ in values), largest_bpb=max(v for v, _ in values),
                         vocabularies=sorted({size for _, size in values}))
              for kind, values in per_kind.items() if len(values) > 1}
    widest = max(spread.items(), key=lambda item: item[1]['largest_bpb'] - item[1]['smallest_bpb'], default=None)
    lost = 0
    for path in sorted((run / 'superseded').glob('after-*/events.jsonl')) if (run / 'superseded').is_dir() else []:
        try:
            restart = int(path.parent.name.split('-')[1])
            lost += sum(1 for step, result, _ in read_log(path)[0] if step > restart and result.get('regret_measured'))
        except (OSError, ValueError, KeyError, IndexError):
            pass
    jobs = []
    starts = [row.get('at_utc') for stage, _, row in stages if str(stage).startswith('Loading')]
    marks = sorted(at_seconds(text) for text in starts if at_seconds(text) is not None)
    segments = {}
    for step, _, at in training:
        moment = at_seconds(at)
        if moment is None:
            continue
        job = sum(moment >= mark for mark in marks)
        segments.setdefault(job, []).append((moment, step))
    for job, points in sorted(segments.items()):
        if len(points) > 1:
            (t0, s0), (t1, s1) = points[0], points[-1]
            jobs.append(dict(first_update=s0, last_update=s1, seconds_per_update=round((t1 - t0) / max(1, s1 - s0), 2)))
    updates = [row.get('train_reserved_gib') for row in ordered if isinstance(row.get('train_reserved_gib'), float)]
    return dict(measurements_by_stop=by_stop, measurements_by_vocabulary=by_band,
                mean_seconds_per_measurement_by_vocabulary={name: round(sum(v) / len(v), 1) for name, v in seconds.items()},
                capped_values=capped, negative_values=negative,
                peak_measurement_gib=dict(allocated=round(allocated, 2), reserved=round(reserved, 2)),
                peak_update_reserved_gib=round(max(updates), 2) if updates else None,
                kinds_measured_more_than_once=len(spread),
                widest_spread_within_a_kind=None if widest is None else dict(kind=widest[0], **widest[1]),
                measurements_lost_in_superseded=lost, pace_per_job=jobs)


# ---------------------------------------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument('--run', type=Path, required=True, help='the run\'s output folder')
    parser.add_argument('--expect-last', type=int, required=True, help='the update the folder should have reached')
    parser.add_argument('--online-events', type=Path, required=True, help='Online-RL\'s events.jsonl')
    parser.add_argument('--smoke', action='store_true', help='the folder is the smoke job\'s (one update, no saves)')
    parser.add_argument('--replay', type=Path, metavar='LAUNCHER',
                        help='scripts/run_online_tokenizer_training.py of the clone: replay every proposal (needs torch)')
    parser.add_argument('--weights', action='store_true', help='also load every full save (needs torch)')
    args = parser.parse_args(argv)
    if args.smoke and args.expect_last != 1:
        parser.error('--smoke goes with --expect-last 1')
    failures, reported = [], []
    reference = wrapper.load_reference()
    try:
        online_text = wrapper.load_online_text()
    except (ValueError, OSError) as exc:
        failures.append(str(exc))
        online_text = None
    online = load_online(args.online_events, failures)
    summary = dict(run=str(args.run), expected_last_update=args.expect_last, smoke=args.smoke,
                   config=check_config(args.run, reference, args.smoke, failures))
    try:
        training, stages = read_log(args.run / 'events.jsonl')
    except (OSError, ValueError, KeyError) as exc:
        failures.append(f'the run\'s log cannot be read: {exc}')
        training = None
    if training is not None:
        rows = {step: result for step, result, _ in training}
        ordered = [dict(result, step=step) for step, result, _ in training]
        summary['progress'] = check_progress(args.run, training, stages, args.expect_last, args.smoke, failures)
        summary['learning_rates'] = check_learning_rates(rows, online, failures)
        summary['proposals'] = check_proposals(rows, online, args.smoke, failures)
        replayed, summary['book'] = check_book(ordered, online_text, args.smoke, failures)
        summary['proofs'] = check_proofs(ordered, failures)
        summary['wraps'] = check_wraps(ordered, failures)
        summary['saves'] = check_saves(args.run, rows, args.expect_last, summary['progress']['stops'], reference,
                                       args.smoke, failures)
        summary['reported'] = report(args.run, training, stages, ordered)
        if args.weights and not args.smoke:
            summary['weights'] = check_weights(args.run, ordered, online_text, failures)
        if args.replay and not args.smoke:
            summary['replay'] = check_replay(args.replay, [(step, result) for step, result, _ in training], args.run,
                                             reference, args.weights, failures, reported)
    summary['checks_not_run'] = [name for name, ran in (
        ('replay of every proposal (--replay)', args.replay and not args.smoke),
        ('full saves, replicas and optimizer counters (--weights)', args.weights and not args.smoke)) if not ran]
    summary['reported_not_judged'] = reported
    summary['failures'] = failures
    summary['passed'] = not failures
    print(json.dumps(summary, indent=2, default=str))
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
