"""Check a no-policy run's folder against what such a run must look like, and against the online run's log.

    python check_no_policy_run.py --run RUN_FOLDER --online-events ONLINE_RUN/events.jsonl --expect-last N \
        [--replay-with CLONE/scripts/direct_tokenizer_policy.py] [--weights]

N is the update the folder should have reached: 60 or 120 for the rehearsal, a stop point or 20000 for the run.
Hard checks (exit status 1 if one fails):
* run-config.json says the policy never learns and, turned back, equals the online run's saved configuration;
* the log has exactly one training row for every update from 1 to N, in order, and no "failed" row after the
  last start (one before it is a job that failed and was recovered: reported, not judged); status.json says
  "stopped" at N (or "complete" at 20000); every start or resume began at update 0 or at a full save;
* every row's policy advantage is empty, and the generator's seed equals the online run's at every update;
* updates 1 and 2 equal the online run's: the same proposal, tokenizer and text batch, and the same raw BPB,
  own-tokenizer BPB and gap. (The online run's policy first changed after update 2, so until then the two runs
  must do the same thing.)
* the step folders of the save schedule exist, and milestones.json holds one check per milestone up to N, each
  on the tokenizer with the highest gap so far;
* with --replay-with (needs torch, so on the cluster): every proposal in the log, the rejected draws included,
  is the next draw of the policy at its starting parameters from the run's own random stream. This is the
  proof, from the log alone, that the policy never moved and that the stream survived every resume. The replay
  is exact to the last bit, so run it on the cluster's login node, where it reproduced the online run's first
  two proposals on 2026-12-09; a mismatch already at the run's first draw means the arithmetic differs on the
  machine that replays, not that the policy moved.
* with --weights (needs torch): the saved policy is exactly zero in every step folder, and each full save holds
  no reward baseline and no optimizer state for the policy, and the generator's seed stream at the right place.

Reported, not judged: where the proposals and the text batches first differ from the online run's, and the mix
of the accepted proposals (the starting policy mixes all nine domains in 77.8% of its draws, picks each
splitting rule one time in three and draws vocabulary sizes evenly from 32,000 to 128,000).
"""

import argparse
import importlib.util
import json
from pathlib import Path
import random
import sys

import run_online_no_policy as wrapper


SAME_UPDATES = (1, 2)
SAME_FIELDS = ('settings', 'tokenizer_sha256', 'raw_batch_sha256', 'paired_batch_sha256')
SAME_NUMBERS = ('raw_bpb', 'canonical_bpb', 'gap_bpb')
DOMAINS = 9
SHARE_TOLERANCE = 1e-9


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


def check_config(run, reference, failures):
    try:
        stored = json.loads((run / wrapper.CONFIG_NAME).read_text())
        plain = wrapper.from_no_policy(stored, stored.get('no_policy_wrapper') if isinstance(stored, dict) else None)
    except (OSError, ValueError) as exc:
        failures.append(f'run-config.json: {exc}')
        return {}
    if plain != dict(reference, smoke=plain.get('smoke')):
        failures.append('run-config.json differs from the online run\'s in more than the policy')
    if plain.get('smoke') is not False:
        failures.append('run-config.json is a smoke test\'s')
    return dict(policy=stored['policy'], wrapper=stored['no_policy_wrapper'],
                written_by_this_wrapper=stored['no_policy_wrapper'] == wrapper.file_sha256(wrapper.__file__))


def check_progress(run, training, stages, expect_last, reference, failures):
    """One row per update from 1 to the expected last one, a clean end, and starts only at full saves."""
    total = reference['final_student_step'] - reference['initial_student_step']
    steps = [step for step, _ in training]
    if steps != list(range(1, len(steps) + 1)):
        position = next(index for index, step in enumerate(steps) if step != index + 1)
        failures.append(f'the training rows are not updates 1, 2, 3, ... in order: row {position + 1} is update {steps[position]}')
    if not steps or steps[-1] != expect_last:
        failures.append(f'the last training row is update {steps[-1] if steps else None}, not {expect_last}')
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
    wanted = 'complete' if expect_last == total else 'stopped'
    if status.get('stage') != wanted or status.get('step') != expect_last:
        failures.append(f'status.json says {status.get("stage")!r} at update {status.get("step")}, not {wanted!r} at {expect_last}')
    return dict(training_rows=len(steps), status=status.get('stage'), starts=sum(str(stage).startswith('Loading') for stage, _, _ in stages),
                failed_jobs_recovered_from=recovered, superseded_folder=(run / 'superseded').exists())


def check_rows(rows, online, tolerance, failures):
    """The rows against what no learning means and against the online run's rows. rows and online map update to result."""
    learned = [step for step, row in sorted(rows.items()) if row.get('policy_advantage_bpb') is not None]
    if learned:
        failures.append(f'{len(learned)} rows have a policy advantage, the first is update {learned[0]}')
    common = [step for step in sorted(rows) if step in online]
    if len(common) != len(rows):
        failures.append(f'the online log has no row for {len(rows) - len(common)} of this run\'s updates')
    seeds = [step for step in common if rows[step]['settings']['seed'] != online[step]['settings']['seed']]
    if seeds:
        failures.append(f'the generator seed differs from the online run\'s at {len(seeds)} updates, the first is {seeds[0]}')
    largest = 0.
    for step in SAME_UPDATES:
        if step not in rows or step not in online:
            failures.append(f'update {step} cannot be compared with the online run\'s')
            continue
        for field in SAME_FIELDS:
            if rows[step].get(field) != online[step].get(field):
                failures.append(f'update {step}: {field} differs from the online run\'s')
        for field in SAME_NUMBERS:
            difference = abs(rows[step][field] - online[step][field])
            largest = max(largest, difference)
            if difference > tolerance:
                failures.append(f'update {step}: {field} differs from the online run\'s by {difference:.3g}')
    if not rows:
        return {}
    proposals = [step for step in common if rows[step]['settings'] != online[step]['settings']]
    batches = [step for step in common if rows[step]['raw_batch_sha256'] != online[step]['raw_batch_sha256']]
    settings = [rows[step]['settings'] for step in sorted(rows)]
    return dict(
        largest_difference_in_updates_1_and_2=largest,
        first_proposal_that_differs_from_online=proposals[0] if proposals else None,
        text_batches_equal_to_online=len(common) - len(batches),
        first_text_batch_that_differs_from_online=batches[0] if batches else None,
        accepted_proposals_with_all_nine_domains=sum(len(row['mixture']) == DOMAINS for row in settings) / len(settings),
        mean_vocabulary=sum(row['vocab_size'] for row in settings) / len(settings),
        splitting_rules={name: sum(row['pretokenizer'] == name for row in settings) / len(settings)
                         for name in sorted({row['pretokenizer'] for row in settings})},
        rejected_draws=sum(len(rows[step].get('rejected_settings') or []) for step in rows))


def check_saves(run, rows, expect_last, reference, failures):
    """The step folders of the save schedule, and one milestone check per milestone on the right tokenizer."""
    weights, full = reference['weights_every'], reference['full_restart_every']
    for step in sorted({*range(weights, expect_last + 1, weights), expect_last}):
        folder = run / f'step-{step:06d}'
        needed = ['manifest.json', 'policy.pt'] + (['state.pt'] if step % full == 0 or step == expect_last else [])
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
    return dict(step_folders=len(list(run.glob('step-*'))), milestone_checks=len(milestones))


def same_proposal(drawn, logged):
    def same_shares(left, right):
        return list(left) == list(right) and all(abs(left[name] - right[name]) <= SHARE_TOLERANCE for name in left)
    return (drawn['vocab_size'] == logged.get('vocab_size') and drawn['pretokenizer'] == logged.get('pretokenizer')
            and same_shares(drawn['mixture'], logged.get('mixture', {}))
            and list(drawn['language_mix']) == list(logged.get('language_mix', {}))
            and all(same_shares(drawn['language_mix'][name], logged['language_mix'][name]) for name in drawn['language_mix']))


def check_replay(policy_file, training, reference, failures):
    """Every logged proposal must be the next draw of the policy at its start, from numpy's default_rng(43)."""
    import numpy
    if wrapper.file_sha256(policy_file) != reference['sources'].get(Path(policy_file).name):
        failures.append(f'{policy_file} is not the policy file the online run used')
        return dict(replayed_draws=0)
    spec = importlib.util.spec_from_file_location('direct_tokenizer_policy_for_replay', policy_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    policy, stream, draws = module.TokenizerPolicy(), numpy.random.default_rng(reference['action_seed']), 0
    for step, result in training:
        for logged in [*(rejected['settings'] for rejected in result.get('rejected_settings') or []), result['settings']]:
            drawn, _ = policy.draw(stream)
            draws += 1
            if not same_proposal(drawn, logged):
                failures.append(f'update {step}: a proposal is not the starting policy\'s next draw (draw {draws} of the run)')
                return dict(replayed_draws=draws)
    return dict(replayed_draws=draws)


def check_weights(run, failures):
    import torch
    checked = dict(policy_files=0, full_saves=0)
    for folder in sorted(run.glob('step-*')):
        step = int(folder.name.removeprefix('step-'))
        try:
            policy = torch.load(folder / 'policy.pt', map_location='cpu', weights_only=True)
            if not policy or any(bool(value.ne(0).any()) for value in policy.values()):
                failures.append(f'{folder.name}: the saved policy is not at its start')
            checked['policy_files'] += 1
            if (folder / 'state.pt').is_file():
                bandit = torch.load(folder / 'state.pt', map_location='cpu', weights_only=True)['bandit']
                if not bandit['model'] or any(bool(value.ne(0).any()) for value in bandit['model'].values()):
                    failures.append(f'{folder.name}: the policy in the full save is not at its start')
                if bandit['baseline'] is not None or bandit['optimizer']['state']:
                    failures.append(f'{folder.name}: the full save holds a baseline or optimizer state for the policy')
                seeds = random.Random(45)
                for _ in range(step):
                    seeds.getrandbits(64)
                version, internal, gauss = bandit['seed_rng']
                if (version, tuple(internal), gauss) != seeds.getstate():
                    failures.append(f'{folder.name}: the generator\'s seed stream is not {step} draws from its start')
                checked['full_saves'] += 1
        except Exception as exc:
            failures.append(f'{folder.name}: cannot be read ({exc})')
    if not checked['policy_files']:
        failures.append('no step folder to check')
    return checked


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True, help='the no-policy run\'s output folder')
    parser.add_argument('--online-events', type=Path, required=True, help='the online run\'s events.jsonl')
    parser.add_argument('--expect-last', type=int, required=True, help='the update the folder should have reached')
    parser.add_argument('--tolerance', type=float, default=1e-6, help='largest allowed BPB difference in updates 1 and 2')
    parser.add_argument('--replay-with', type=Path, help='direct_tokenizer_policy.py of the clone: replay every proposal (needs torch)')
    parser.add_argument('--weights', action='store_true', help='also load every saved policy (needs torch)')
    args = parser.parse_args(argv)
    failures = []
    reference = wrapper.load_reference()
    summary = dict(run=str(args.run), expected_last_update=args.expect_last, config=check_config(args.run, reference, failures))
    try:
        training, stages = read_log(args.run / 'events.jsonl')
        online = dict(read_log(args.online_events)[0])
    except (OSError, ValueError, KeyError) as exc:
        failures.append(f'a log cannot be read: {exc}')
        training = None
    if training is not None:
        rows = dict(training)
        summary['progress'] = check_progress(args.run, training, stages, args.expect_last, reference, failures)
        summary['log'] = check_rows(rows, online, args.tolerance, failures)
        summary['saves'] = check_saves(args.run, rows, args.expect_last, reference, failures)
        if args.replay_with:
            summary['replay'] = check_replay(args.replay_with, training, reference, failures)
    if args.weights:
        summary['weights'] = check_weights(args.run, failures)
    summary['checks_not_run'] = [name for name, ran in (('replay of every proposal (--replay-with)', args.replay_with),
                                                        ('saved policies (--weights)', args.weights)) if not ran]
    summary['failures'] = failures
    summary['passed'] = not failures
    print(json.dumps(summary, indent=2))
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
