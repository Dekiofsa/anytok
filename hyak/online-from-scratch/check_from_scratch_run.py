"""Check a from-scratch run's folder (rehearsal or run) against what such a run must look like.

    python check_from_scratch_run.py --run RUN --policy learning|none --expect-last N \
        --online-events ONLINE_RL/events.jsonl [--no-policy-events NO_POLICY_RUN/events.jsonl] \
        [--lr-events RAW_BPB_RUN/events.jsonl] [--partner OTHER_RUN] \
        [--replay CLONE/scripts/run_online_tokenizer_training.py] [--weights]

N is the update the folder should have reached: 60 or 120 for a rehearsal, a stop point or 20000 for a run.
--no-policy-events is needed with --policy none. The three reference logs may be any copy (the cluster's, the
Mac mirror, the masked one on Hugging Face): each is accepted only if the content this check uses has the
pinned digest (sha256 of json.dumps(list, sort_keys=True)), so a damaged or other log is refused.

Hard checks (exit status 1 if one fails):
* run-config.json was written by the from-scratch wrapper with this --policy and, turned back, equals
  Online-RL's saved configuration apart from the start (and, with --policy none, the policy);
* the log has exactly one training row for every update from 1 to N, in order, labelled student_step = update,
  and no "failed" row after the last start; status.json says "stopped" at N (or "complete" at 20000); every
  start or resume began at update 0 or at a full save;
* learning rates: every row's (hn_lr, lm_lr) is the schedule at position update - 1 (within 1e-12 relative of
  the closed form, (0.0, 0.0) at update 1) and, with --lr-events, exactly the raw-BPB run's at the same update;
* the generator's seed is the next draw of random.Random(45) at every update;
* --policy none: every policy advantage is empty, every text batch equals Online-RL's, and the 14 proposal
  fields (settings, rejected draws, tokenizer, text and paired batches, quotas, counts) equal the no-policy
  run's at every update;
* --policy learning: the 14 proposal fields of updates 1 and 2 equal Online-RL's, the policy advantage is 0.0 at
  update 1 and a number at every later update;
* with --partner (the other mode's folder): updates 1 and 2 of the two runs have the same 14 proposal fields
  and the same raw, own-tokenizer and gap BPB, lexical loss and gradient norm within --tolerance;
* the step folders of the save schedule exist, and milestones.json holds one check per milestone up to N, each
  on the tokenizer with the highest gap so far and labelled student_step = its update;
* with --replay (needs torch, so on the cluster): the launcher's own PolicyState and propose, run through every
  logged update with the logged rejections and rewards, draw every logged proposal (the seed, the vocabulary
  size, the splitting rule and the domain names exactly, the shares within 1e-12) and give the logged policy
  advantage (within 1e-12 relative; for --policy learning see below for the draws);
* with --weights (needs torch): every full save's optimizer.pt has per-parameter step counters reaching the
  folder's update and none above it (a state that continued Uniform's would be 20,000 higher); every full
  save's generator seed stream is that many draws from its start; --policy none: every saved policy is at its
  start (all zero), with no reward baseline and no optimizer state; --policy learning: every full save's policy
  has moved and has a baseline and optimizer state, and with --replay every saved policy equals the replayed one
  (see below) and every saved baseline the replayed one within 1e-12 relative.

Reported, not judged, for --policy learning only (decision D4): a text batch that differs from Online-RL's
(the learning policy's tokenizers could change a replacement window), and a replay that differs only in the last
bits (the replay runs on another machine's CPU): a share or a saved policy parameter off by more than 1e-12 but
at most 1e-9 (relative to the larger of 1 and the value), or a discrete choice that differs after some earlier
share already differed within 1e-12. Each is reported with the first update where it differs and the replay
stops there. For --policy learning these still fail: a policy advantage or a saved reward baseline that is not
the replayed one (both are plain float arithmetic on the logged rewards, the same on every machine), a larger
continuous difference, a discrete difference with no earlier share difference, and a saved policy with other
tensors. For --policy none every replay difference is a failure.
Also reported: where the proposals first differ from Online-RL's, and the mix of the accepted proposals.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run_online_from_scratch as wrapper  # noqa: E402  (the wrapper next to this file: the pinned values)


# Content digests, sha256 of json.dumps(value, sort_keys=True), recomputed from the logs on 2026-12-12:
# Online-RL's raw_batch_sha256 at updates 1..20000 (the no-policy run's are the same list)
RAW_BATCHES_DIGEST = 'f182182cb91ce67fd25e2769623769f81a4c6ded3454426ce77e61eb6d937d3e'
# the no-policy run's 14 proposal fields at updates 1..20000
NO_POLICY_PROPOSALS_DIGEST = '06843b9680f7000945e4e64552ac979b05e56e564b23bdce8e00328e4781d844'
# Online-RL's 14 proposal fields at updates 1 and 2 (equal to the no-policy run's)
ONLINE_FIRST_PROPOSALS_DIGEST = '41f4ac3d6fbe2e8b2bfc94a7a5ef2470d9f7374fb1c29d7a7e1993d6977d62aa'
# the raw-BPB run's [hn_lr, lm_lr] at updates 1..20000 (its last row per update)
LEARNING_RATES_DIGEST = '7c4b52efa4ccf7e83579da31c4fc2d64fdbf877fd73d1e83675757ded0c58f6e'
PROPOSAL_FIELDS = ('settings', 'rejected_settings', 'tokenizer_sha256', 'raw_batch_sha256', 'paired_batch_sha256',
                   'actual_quotas', 'used_bytes', 'valid_examples', 'rejected_examples', 'scored_bytes',
                   'scored_tokens', 'truncated_forms', 'maximum_positions', 'total_prefix_bytes')
FIRST_UPDATES = (1, 2)
PAIRED_NUMBERS = ('raw_bpb', 'canonical_bpb', 'gap_bpb', 'lexical_loss', 'gradient_norm')
REPLAY_TOLERANCE = 1e-12
LAST_BITS = 1e-9      # --policy learning: a continuous replay difference up to this size is reported, not judged
DOMAINS = 9


def content_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def proposal(row):
    return {field: row.get(field) for field in PROPOSAL_FIELDS}


def read_log(path):
    """The training rows as (update, result) in file order, and the other rows as (stage, update, row)."""
    training, stages = [], []
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get('stage') == 'train':
                    training.append((row['step'], row['result']))
                else:
                    stages.append((row.get('stage'), row.get('step'), row))
    return training, stages


def reference_rows(path):
    """update -> training row of a reference log (the launcher's nested rows or the raw-BPB run's flat ones);
    the last row of an update wins, as after a resume."""
    rows = {}
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get('stage') == 'train':
                    rows[row['step']] = row.get('result', row)
    return rows


def pinned(rows, updates, extract, expected):
    """The digest of extract(row) over the updates, or None when an update is missing."""
    if rows is None or any(update not in rows for update in updates):
        return None
    try:
        return content_digest([extract(rows[update]) for update in updates]) == expected
    except (KeyError, TypeError):
        return False


def load_references(args, failures):
    """The three reference logs, each only if its content has the pinned digest."""
    everything = range(1, wrapper.TOTAL_UPDATES + 1)
    references, summary = {}, {}
    wanted = [('online', args.online_events, [
                  (everything, lambda row: row['raw_batch_sha256'], RAW_BATCHES_DIGEST, 'text batches'),
                  (FIRST_UPDATES, proposal, ONLINE_FIRST_PROPOSALS_DIGEST, 'proposals of updates 1 and 2')]),
              ('no_policy', args.no_policy_events, [
                  (everything, proposal, NO_POLICY_PROPOSALS_DIGEST, 'proposals')]),
              ('learning_rates', args.lr_events, [
                  (everything, lambda row: [row['hn_lr'], row['lm_lr']], LEARNING_RATES_DIGEST, 'learning rates')])]
    for name, path, digests in wanted:
        references[name] = None
        if path is None:
            continue
        try:
            rows = reference_rows(path)
        except (OSError, ValueError, KeyError) as exc:
            failures.append(f'the reference log {path} cannot be read: {exc}')
            continue
        wrong = [label for updates, extract, expected, label in digests if not pinned(rows, updates, extract, expected)]
        if wrong:
            failures.append(f'{path} is not the reference this check pins: its {", ".join(wrong)} do not have the '
                            'pinned digest')
            continue
        references[name] = rows
        summary[name] = str(path)
    if references['learning_rates'] is not None:
        references['learning_rates'] = {update: [row['hn_lr'], row['lm_lr']]
                                        for update, row in references['learning_rates'].items()}
    return references, summary


def check_config(run, reference, mode, failures):
    try:
        stored = json.loads((run / wrapper.CONFIG_NAME).read_text())
        plain = wrapper.from_from_scratch(stored, stored.get('from_scratch_wrapper') if isinstance(stored, dict) else None,
                                          mode)
    except (OSError, ValueError) as exc:
        failures.append(f'run-config.json: {exc}')
        return {}
    if plain != wrapper.expected_identity(reference, plain.get('smoke')):
        failures.append('run-config.json differs from Online-RL\'s in more than the start and the policy')
    if plain.get('smoke') is not False:
        failures.append('run-config.json is a smoke test\'s')
    return dict(policy_mode=stored['policy_mode'], policy=stored['policy'], wrapper=stored['from_scratch_wrapper'],
                written_by_this_wrapper=stored['from_scratch_wrapper'] == wrapper.file_sha256(wrapper.__file__))


def check_progress(run, training, stages, expect_last, failures):
    """One row per update from 1 to the expected last one, a clean end, and starts only at full saves."""
    steps = [step for step, _ in training]
    if steps != list(range(1, len(steps) + 1)):
        position = next(index for index, step in enumerate(steps) if step != index + 1)
        failures.append(f'the training rows are not updates 1, 2, 3, ... in order: row {position + 1} is update {steps[position]}')
    if not steps or steps[-1] != expect_last:
        failures.append(f'the last training row is update {steps[-1] if steps else None}, not {expect_last}')
    labels = [step for step, result in training if result.get('student_step') != step]
    if labels:
        failures.append(f'{len(labels)} rows have a student_step other than their update, the first is update {labels[0]}')
    last_start = max((index for index, (stage, _, _) in enumerate(stages) if str(stage).startswith('Loading')), default=-1)
    failed = [row for stage, _, row in stages[last_start + 1:] if stage == 'failed']
    recovered = [row.get('error') for stage, _, row in stages[:last_start + 1] if stage == 'failed']
    if failed:
        failures.append(f'the log has {len(failed)} "failed" rows after its last start, the first says: {failed[0].get("error")}')
    for stage, step, _ in stages:
        if str(stage).startswith('Loading') and step != 0 and not (run / f'step-{step:06d}' / 'state.pt').is_file():
            failures.append(f'a job started at update {step}, where there is no full save')
    try:
        status = json.loads((run / 'status.json').read_text())
    except (OSError, ValueError) as exc:
        failures.append(f'status.json: {exc}')
        return dict(training_rows=len(steps), failed_jobs_recovered_from=recovered)
    wanted = 'complete' if expect_last == wrapper.TOTAL_UPDATES else 'stopped'
    if status.get('stage') != wanted or status.get('step') != expect_last:
        failures.append(f'status.json says {status.get("stage")!r} at update {status.get("step")}, not {wanted!r} at {expect_last}')
    return dict(training_rows=len(steps), status=status.get('stage'), starts=sum(str(stage).startswith('Loading') for stage, _, _ in stages),
                failed_jobs_recovered_from=recovered, superseded_folder=(run / 'superseded').exists())


def check_learning_rates(rows, logged_rates, failures):
    """Every update's rates against the schedule at position update - 1 and against the raw-BPB run's log."""
    off_schedule, off_log, exact, largest = [], [], 0, 0.
    for step, row in sorted(rows.items()):
        expected = (wrapper.schedule(step - 1, wrapper.HN_PEAK), wrapper.schedule(step - 1, wrapper.LM_PEAK))
        rates = (row.get('hn_lr'), row.get('lm_lr'))
        if not all(isinstance(rate, float) for rate in rates):
            off_schedule.append(step)
            continue
        if rates == expected:
            exact += 1
        else:
            largest = max([largest] + [abs(left - right) / max(abs(left), abs(right))
                                       for left, right in zip(rates, expected) if left != right])
        if (step == 1 and rates != (0.0, 0.0)) or not all(map(wrapper.nearly, rates, expected)):
            off_schedule.append(step)
        if logged_rates is not None and list(rates) != logged_rates.get(step):
            off_log.append(step)
    if off_schedule:
        failures.append(f'the learning rates of {len(off_schedule)} updates are not the schedule at position update - 1, '
                        f'the first is update {off_schedule[0]}')
    if off_log:
        failures.append(f'the learning rates of {len(off_log)} updates differ from the raw-BPB run\'s, the first is '
                        f'update {off_log[0]}')
    return dict(equal_to_the_closed_form_exactly=exact, largest_relative_difference_from_the_closed_form=largest,
                compared_with_the_raw_bpb_log=logged_rates is not None)


def check_text(rows, online, mode, failures, reported):
    """The text batch of every update against Online-RL's."""
    if online is None:
        return dict(compared=False)
    common = [step for step in sorted(rows) if step in online]
    if len(common) != len(rows):
        failures.append(f'Online-RL\'s log has no row for {len(rows) - len(common)} of this run\'s updates')
    differing = [step for step in common if rows[step].get('raw_batch_sha256') != online[step]['raw_batch_sha256']]
    if differing:
        message = f'the text batch differs from Online-RL\'s at {len(differing)} updates, the first is update {differing[0]}'
        (failures if mode == 'none' else reported).append(message)
    return dict(compared=True, text_batches_equal_to_online_rl=len(common) - len(differing),
                first_text_batch_that_differs=differing[0] if differing else None)


def check_rows(rows, mode, online, no_policy, generation_seed, failures):
    """The proposals and the policy advantages against what the mode means."""
    seeds = random.Random(generation_seed)
    expected_seeds = {step: seeds.getrandbits(64) for step in range(1, max(rows, default=0) + 1)}
    wrong_seeds = [step for step in sorted(rows) if rows[step].get('settings', {}).get('seed') != expected_seeds[step]]
    if wrong_seeds:
        failures.append(f'the generator seed is not the next draw of Random({generation_seed}) at {len(wrong_seeds)} '
                        f'updates, the first is update {wrong_seeds[0]}')
    summary = {}
    advantages = {step: row.get('policy_advantage_bpb') for step, row in sorted(rows.items())}
    if mode == 'none':
        learned = [step for step, value in advantages.items() if value is not None]
        if learned:
            failures.append(f'{len(learned)} rows have a policy advantage, the first is update {learned[0]}')
        if no_policy is not None:
            differing = [step for step in sorted(rows) if step not in no_policy or proposal(rows[step]) != proposal(no_policy[step])]
            if differing:
                failures.append(f'the proposal differs from the no-policy run\'s at {len(differing)} updates, the first '
                                f'is update {differing[0]}')
            summary['proposals_equal_to_the_no_policy_run'] = len(rows) - len(differing)
    else:
        if 1 in advantages and advantages[1] != 0.0:
            failures.append(f'the policy advantage at update 1 is {advantages[1]!r}, not 0.0')
        empty = [step for step, value in advantages.items() if step > 1 and not (
            isinstance(value, float) and math.isfinite(value))]
        if empty:
            failures.append(f'{len(empty)} rows after update 1 have no policy advantage, the first is update {empty[0]}')
        for step in FIRST_UPDATES:
            if online is None:
                break
            if step not in rows or step not in online:
                failures.append(f'update {step} cannot be compared with Online-RL\'s')
            elif proposal(rows[step]) != proposal(online[step]):
                fields = [field for field in PROPOSAL_FIELDS if rows[step].get(field) != online[step].get(field)]
                failures.append(f'update {step}: {", ".join(fields)} differs from Online-RL\'s')
    if online is not None:
        differing = [step for step in sorted(rows) if step in online and rows[step].get('settings') != online[step]['settings']]
        summary['first_proposal_that_differs_from_online_rl'] = differing[0] if differing else None
    settings = [row['settings'] for _, row in sorted(rows.items()) if isinstance(row.get('settings'), dict)]
    if settings:
        summary.update(
            accepted_proposals_with_all_nine_domains=sum(len(row.get('mixture', {})) == DOMAINS for row in settings) / len(settings),
            mean_vocabulary=sum(row.get('vocab_size', 0) for row in settings) / len(settings),
            splitting_rules={name: sum(row.get('pretokenizer') == name for row in settings) / len(settings)
                             for name in sorted({str(row.get('pretokenizer')) for row in settings})},
            rejected_draws=sum(len(row.get('rejected_settings') or []) for row in rows.values()))
    return summary


def check_partner(rows, partner, mode, tolerance, failures):
    """Updates 1 and 2 of this run and of the other mode's run: nothing differs before the policy first moves."""
    other = 'learning' if mode == 'none' else 'none'
    try:
        stored = json.loads((partner / wrapper.CONFIG_NAME).read_text())
        partner_rows = dict(read_log(partner / 'events.jsonl')[0])
    except (OSError, ValueError, KeyError) as exc:
        failures.append(f'the partner folder {partner} cannot be read: {exc}')
        return {}
    if not isinstance(stored, dict) or stored.get('policy_mode') != other:
        failures.append(f'the partner folder {partner} was not started with --policy {other}')
    largest = 0.
    for step in FIRST_UPDATES:
        if step not in rows or step not in partner_rows:
            failures.append(f'update {step} cannot be compared with the partner run\'s')
            continue
        fields = [field for field in PROPOSAL_FIELDS if rows[step].get(field) != partner_rows[step].get(field)]
        if fields:
            failures.append(f'update {step}: {", ".join(fields)} differs from the partner run\'s')
        for field in PAIRED_NUMBERS:
            try:
                difference = abs(rows[step][field] - partner_rows[step][field])
            except (KeyError, TypeError):
                failures.append(f'update {step}: {field} cannot be compared with the partner run\'s')
                continue
            largest = max(largest, difference)
            if difference > tolerance:
                failures.append(f'update {step}: {field} differs from the partner run\'s by {difference:.3g}')
    return dict(partner=str(partner), largest_difference_in_updates_1_and_2=largest)


def check_saves(run, rows, expect_last, reference, failures):
    """The step folders of the save schedule, and one milestone check per milestone on the right tokenizer."""
    weights, full = reference['weights_every'], reference['full_restart_every']
    for step in sorted({*range(weights, expect_last + 1, weights), expect_last}):
        folder = run / f'step-{step:06d}'
        needed = ['manifest.json', 'policy.pt'] + (['state.pt', 'optimizer.pt'] if step % full == 0 or step == expect_last else [])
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
        seen = [(rows[step]['gap_bpb'], -step) for step in rows if step <= prefix] if isinstance(prefix, int) else []
        if seen and entry.get('winner', {}).get('step') != -max(seen)[1]:
            failures.append(f'the check at {prefix} is not on the tokenizer with the highest gap up to there')
        if entry.get('student_step') != prefix:
            failures.append(f'the check at {prefix} is labelled student_step {entry.get("student_step")}, not {prefix}')
    return dict(step_folders=len(list(run.glob('step-*'))), milestone_checks=len(milestones))


# ---------------------------------------------------------------------------------------------------------
# The replay of every proposal through the launcher's own PolicyState and propose


class ReplayDifference(Exception):
    """A replayed draw, advantage or saved policy is not the logged one. kind: 'discrete' (a choice), 'continuous'
    (a share or a saved parameter, `size` the difference relative to the larger of 1 and the value), 'reward' (an
    advantage or a saved baseline) or 'structure' (a saved policy with other tensors)."""

    def __init__(self, kind, what, size=None):
        super().__init__(what)
        self.kind, self.what, self.size = kind, what, size


def draw_difference(drawn, logged, within=None):
    """None when a replayed draw is the logged one: the seed, the vocabulary size, the splitting rule and every
    name exactly, every share within REPLAY_TOLERANCE. Otherwise (kind, what differs, size) for the first
    difference in the order the launcher draws: the seed, then the mixtures (names, then shares), then the
    vocabulary size and the splitting rule. A difference in the shares is the largest of the draw's shares up to
    the first other difference, so a draw with shares far off is never only a flipped choice. A share that differs
    within the tolerance is appended to `within` as its difference."""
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


def replay(module, training, mode, action_seed, saved=None):
    """Run the launcher's PolicyState (with --policy none the wrapper's subclass) and propose through the logged
    updates in order, observing each logged reward as the launcher does before it draws the next proposal.
    `saved(step, policy)` may compare a save with the replayed policy. Returns the number of draws, the first
    difference, and the largest share difference within the tolerance before it (with its update; the draws of
    the differing update up to the difference included), or raises ValueError when the log holds a rejection the launcher would not have retried."""
    import numpy

    base = module.PolicyState
    policy = (base if mode == 'learning' else wrapper.make_no_policy_state(base))()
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
            advantage = policy.observe(log_prob, result['gap_bpb'])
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


def check_replay(launcher, training, mode, run, reference, weights, failures, reported):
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
        """The largest difference relative to the larger of 1 and the value (infinite for another shape)."""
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
        summary = replay(module, training, mode, reference['action_seed'], saved)
    except ValueError as exc:
        failures.append(str(exc))
        return dict(replayed_draws=None)
    summary.update(checked, torch=torch.__version__)
    judge_replay(summary, mode, failures, reported)
    return summary


def judge_replay(summary, mode, failures, reported):
    """--policy none: every difference fails. --policy learning: a last-bit difference is reported (a share or a
    saved parameter within LAST_BITS, or a discrete choice after an earlier share differed within the tolerance,
    the draw's own shares all within the tolerance); every other difference fails."""
    difference = summary.get('first_difference')
    if not difference:
        return
    message = (f'update {difference["update"]}: the replay of the {"starting" if mode == "none" else "learning"} '
               f'policy differs from the log ({difference["kind"]}): {difference["what"]}')
    within = summary.get('within_tolerance_before')
    last_bits = mode == 'learning' and (
        (difference['kind'] == 'continuous' and difference.get('size') is not None and difference['size'] <= LAST_BITS)
        or (difference['kind'] == 'discrete' and within is not None))
    if last_bits and difference['kind'] == 'discrete':
        message += (f' (after earlier shares differed within {REPLAY_TOLERANCE:g}, by up to {within["largest"]:.3g} '
                    f'at update {within["update"]})')
    (reported if last_bits else failures).append(message)


# ---------------------------------------------------------------------------------------------------------
# The saves


def check_saved_states(run, mode, generation_seed, load, nonzero, failures):
    """Every step folder's policy, and every full save's policy state, seed stream and optimizer counters.
    `load(path, mmap)` reads a torch file; `nonzero(tensor)` says whether a tensor has a value other than 0."""
    checked = dict(policy_files=0, full_saves=0, optimizer_files=0, counters_below_the_update=0)
    for folder in sorted(path for path in run.glob('step-*') if path.is_dir()):
        step = int(folder.name.removeprefix('step-'))
        try:
            policy = load(folder / 'policy.pt', False)
            if not policy:
                failures.append(f'{folder.name}: the saved policy is empty')
            elif mode == 'none' and any(nonzero(value) for value in policy.values()):
                failures.append(f'{folder.name}: the saved policy is not at its start')
            checked['policy_files'] += 1
            if (folder / 'state.pt').is_file():
                state = load(folder / 'state.pt', False)
                bandit = state['bandit']
                if state['step'] != step:
                    failures.append(f'{folder.name}: state.pt is the state after update {state["step"]}')
                moved = any(nonzero(value) for value in bandit['model'].values())
                if mode == 'none':
                    if not bandit['model'] or moved:
                        failures.append(f'{folder.name}: the policy in the full save is not at its start')
                    if bandit['baseline'] is not None or bandit['optimizer']['state']:
                        failures.append(f'{folder.name}: the full save holds a baseline or optimizer state for the policy')
                elif step >= 2 and (not moved or bandit['baseline'] is None or not bandit['optimizer']['state']):
                    failures.append(f'{folder.name}: the learning policy in the full save has not moved, or has no '
                                    'baseline or optimizer state')
                seeds = random.Random(generation_seed)
                for _ in range(step):
                    seeds.getrandbits(64)
                version, internal, gauss = bandit['seed_rng']
                if (version, tuple(internal), gauss) != seeds.getstate():
                    failures.append(f'{folder.name}: the generator\'s seed stream is not {step} draws from its start')
                checked['full_saves'] += 1
            if (folder / 'optimizer.pt').is_file():
                optimizer = load(folder / 'optimizer.pt', True)
                problems, counters = wrapper.step_counters(optimizer['state'], step)
                failures.extend(f'{folder.name}: {problem}' for problem in problems)
                checked['optimizer_files'] += 1
                checked['counters_below_the_update'] += counters['entries_below']
        except Exception as exc:
            failures.append(f'{folder.name}: cannot be read ({type(exc).__name__}: {exc})')
    if not checked['policy_files']:
        failures.append('no step folder to check')
    return checked


def check_weights(run, mode, generation_seed, failures):
    import torch

    load = lambda path, mmap: torch.load(path, map_location='cpu', weights_only=True, mmap=mmap)
    return check_saved_states(run, mode, generation_seed, load, lambda tensor: bool(tensor.ne(0).any()), failures)


# ---------------------------------------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument('--run', type=Path, required=True, help='the run\'s output folder')
    parser.add_argument('--policy', choices=wrapper.POLICY_MODES, required=True, help='the mode the run was started with')
    parser.add_argument('--expect-last', type=int, required=True, help='the update the folder should have reached')
    parser.add_argument('--online-events', type=Path, required=True, help='Online-RL\'s events.jsonl')
    parser.add_argument('--no-policy-events', type=Path, help='the no-policy run\'s events.jsonl (needed with --policy none)')
    parser.add_argument('--lr-events', type=Path, help='the raw-BPB run\'s events.jsonl: compare the learning rates exactly')
    parser.add_argument('--partner', type=Path, help='the other mode\'s output folder: compare updates 1 and 2')
    parser.add_argument('--tolerance', type=float, default=1e-6, help='largest allowed difference of the partner\'s numbers')
    parser.add_argument('--replay', type=Path, metavar='LAUNCHER',
                        help='scripts/run_online_tokenizer_training.py of the clone: replay every proposal (needs torch)')
    parser.add_argument('--weights', action='store_true', help='also load every save (needs torch)')
    args = parser.parse_args(argv)
    if args.policy == 'none' and args.no_policy_events is None:
        parser.error('--policy none needs --no-policy-events')
    failures, reported = [], []
    reference = wrapper.load_reference()
    references, used = load_references(args, failures)
    summary = dict(run=str(args.run), policy=args.policy, expected_last_update=args.expect_last, references=used,
                   config=check_config(args.run, reference, args.policy, failures))
    try:
        training, stages = read_log(args.run / 'events.jsonl')
    except (OSError, ValueError, KeyError) as exc:
        failures.append(f'the run\'s log cannot be read: {exc}')
        training = None
    if training is not None:
        rows = dict(training)
        summary['progress'] = check_progress(args.run, training, stages, args.expect_last, failures)
        summary['learning_rates'] = check_learning_rates(rows, references['learning_rates'], failures)
        summary['text'] = check_text(rows, references['online'], args.policy, failures, reported)
        summary['log'] = check_rows(rows, args.policy, references['online'], references['no_policy'],
                                    reference['generation_seed'], failures)
        if args.partner:
            summary['partner'] = check_partner(rows, args.partner, args.policy, args.tolerance, failures)
        summary['saves'] = check_saves(args.run, rows, args.expect_last, reference, failures)
    if args.weights:
        summary['weights'] = check_weights(args.run, args.policy, reference['generation_seed'], failures)
    if args.replay and training is not None:
        summary['replay'] = check_replay(args.replay, training, args.policy, args.run, reference, args.weights,
                                         failures, reported)
    summary['checks_not_run'] = [name for name, ran in (
        ('exact comparison with the raw-BPB run\'s learning rates (--lr-events)', args.lr_events),
        ('updates 1 and 2 against the other mode\'s run (--partner)', args.partner),
        ('replay of every proposal (--replay)', args.replay),
        ('saved policies, seed streams and optimizer counters (--weights)', args.weights)) if not ran]
    summary['reported_not_judged'] = reported
    summary['failures'] = failures
    summary['passed'] = not failures
    print(json.dumps(summary, indent=2))
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
