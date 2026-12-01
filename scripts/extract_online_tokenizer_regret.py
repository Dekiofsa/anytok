"""Extract the report inputs of the online tokenizer run with the gap reward from its copied records.

The run took five Slurm jobs. The first (536061) was killed at its 24-hour limit after update 19,187; four jobs with a
one-hour limit continued from the full restart at 18,000 and finished updates 18,001-20,000. The first resume moved
the first pass's saves after 18,000 and its whole log into superseded/ in the run folder, so updates 18,001-19,187
were trained twice. This script reads the completed run's records, the first pass's records as copied before the
resume, and what the cluster kept of the first pass (all local, no network), checks that they agree, and writes
compact, privacy-clean files to reports/online-tokenizer-regret-20k/data/:

  updates.csv.gz             the completed run's updates 1-20,000, one row each: the proposed settings (domain shares,
                             web and Wikipedia language shares, vocabulary size, splitting rule), the reward parts and the
                             policy's advantage
  first_pass_updates.csv.gz  the first pass's updates 18,001-19,187, the same columns
  first_pass.json            the rest of the first pass's tail: its log, how it compares with the completed run, its
                             rejected draws, held-out check, last status, saved policies and its two weights-only saves
  rejected.json              the infeasible proposals that were drawn before an update's accepted one (completed run)
  milestones.json            the held-out checks (winner tokenizer, per-domain BPB, tokens per prefix byte)
  policy.json                the policy's 80 saved parameters at every save of the completed run
  checkpoints.csv            every step folder's manifest, and its upload receipt when one matches it
  receipts.json              the upload receipts, each named by its place in the repository
  jobs.json                  the Slurm jobs of the experiment and the account's usage reports
  pilot.json                 the write-up's frozen direct-policy search and dropout check (384350b, docs/)
  source.json                hashes of the inputs, the reward patch, the run settings, how the first job ended, the
                             five training jobs and the completion

The cluster account name is replaced by <user> wherever it appears, and nothing is written if a private string
(an account or local user name, a local or unmasked cluster path, an email address or a token) survives. The same
inputs give the same bytes: JSON with sorted keys, gzip with mtime 0.

  .venv/bin/python -B -E -s scripts/extract_online_tokenizer_regret.py --run RUN --receipts RECEIPTS \\
      --manifests MANIFESTS --setup SETUP --sacct SACCT [SACCT ...] --scontrol [SCONTROL ...] --hyakusage HYAKUSAGE \\
      --preliminary PRELIMINARY --first-pass FIRST_PASS --archived ARCHIVED --tail-receipts TAIL_RECEIPTS
"""
import argparse
import csv
import gzip
import getpass
import hashlib
import io
import json
import math
import os
from datetime import datetime, timedelta
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/online-tokenizer-regret-20k/data'
TOTAL = 20000
EVERY, FULL_EVERY = 500, 2000
REPO, FOLDER = 'Dekiofsa/RLtokenizers', 'online-regret-20k'
DOMAINS = ('web', 'wikipedia', 'code', 'papers', 'math', 'qa', 'books', 'medical', 'legal')
LANGUAGES = ('en', 'es', 'fr', 'ru', 'zh', 'ja', 'ar', 'hi')
SPLITS = ('regex', 'line256', 'no-regex')
PATCH_SHA256 = 'fbf6ec2a8c3d026b358327659a7e8532ce97a8dcc09685ca2c0f7f8f3202306a'
USD_PER_GPU_HOUR = 0.90
# The run's Slurm jobs in order: the first was killed at its time limit, the other four resumed from a full restart.
RUN_JOBS = ('536061', '545539', '545655', '545788', '545935')
# The experiment's other Slurm jobs (sacct -P: one row per job, and its batch step for the end state), by job id. The
# rehearsal step counts are those of their run folders. The run jobs' labels are computed from the log.
JOBS = {'535394': 'Smoke test of 384350b (one update)',
        '535395': 'Rehearsal of 384350b, part 1 (to update 101)',
        '535396': 'Rehearsal of 384350b, part 2 (to update 410)',
        '535993': 'Smoke test with the gap reward (one update)',
        '535994': 'Rehearsal with the gap reward, part 1 (to update 60)',
        '535995': 'Rehearsal with the gap reward, part 2 (to update 120)'}
# Fixed facts of the run that the copied files do not hold, from the submit record and the run's handoff notes.
PROVENANCE = dict(
    code=dict(repository='qingy1337/anytok', branch='online-tokenizer-training-20k', commit='384350b',
              patched_files=4, patch_sha256=PATCH_SHA256),
    start=dict(repository='qingy2024/anytok-pool-smollm2-20k', revision='6043d83785fd40293bef0a94d588f525f153ec2f',
               folder='checkpoints/step-020000', run='Uniform 20k'),
    inputs=dict(repository='cminst/anytok-training-inputs', revision='c2421b0c046967a7eb05fa628546c5058f69d035'))
# How the first job ended. The launcher asks Slurm for SIGUSR1 five minutes before the limit (#SBATCH
# --signal=B:USR1@300); it then finishes the update, writes a full restart and reports "stopped". The limit and the
# time the signal was due follow from sacct (start + time limit); the time the same signal was sent by hand (scancel
# --batch --signal=USR1, cluster time, UTC-8) was recorded when it was sent and is in none of the copied files.
RECORDED_ENDING = dict(stop_signal='SIGUSR1', signal_lead_seconds=300, signal_sent_by_hand='2026-11-28T21:58:09')
# The resume helper as run passes the launcher's --stop-after only when the update to stop after is not the last planned
# one (setup/resume-candidate/resume_regret_run.sh). The submit record logs the helper's argument, not the job's flags;
# the flag a job was given is read from its SubmitLine where its scontrol text is given (--scontrol), and follows this
# rule otherwise.
HELPER = 'resume-candidate/resume_regret_run.sh'
HELPER_STOP_RULE = re.compile(r'\[ "\$STOP" = "(\d+)" \] \|\| SBATCH_ARGS\+=\(--stop-after "\$STOP"\)')
RECORD_FILES = ('events.jsonl', 'milestones.json', 'run-config.json', 'status.json')
CHECKPOINT_FIELDS = ['step', 'kind', 'files', 'bytes', 'manifest_sha256', 'published', 'commit', 'verified_at_utc', 'job']
WEIGHT_FILES = frozenset({'hypernet/config.json', 'hypernet/model.safetensors', 'lm.pt', 'policy.pt'})
RESTART_FILES = frozenset({'optimizer.pt', 'state.pt'})
PACKAGES = ('torch', 'transformers', 'tokenizers', 'numpy', 'huggingface_hub', 'safetensors', 'accelerate')
FIELDS = ['gap_bpb', 'transferred_nats', 'canonical_nats', 'scored_bytes', 'scored_tokens', 'total_prefix_bytes',
          'maximum_positions', 'rejected_examples', 'truncated_forms', 'lexical_loss', 'policy_advantage_bpb']
START_STAGE = 'Loading Uniform student and optimizer'
END_STAGES = ('stopped', 'complete')
# Logged fields left out when the two passes are compared: clock times and durations, GPU memory, and the job's name.
TIMING_FIELDS = ('at_utc', 'eta_seconds', 'step_seconds', 'training_seconds', 'preparation_seconds',
                 'preparation_wait_seconds', 'policy_seconds')
MEMORY_FIELDS = ('train_allocated_gib', 'train_reserved_gib')
JOB_FIELDS = ('workers',)
# Groups of compared fields. The training pass scores the batch with the proposed tokenizer and takes the gradient;
# the own-tokenizer pass scores it with the model's own tokenizer, without a gradient; the gap is their difference.
FIELD_GROUPS = dict(
    training_pass=('transferred_nats', 'training_loss_nats', 'raw_bpb', 'gradient_norm', 'lexical_loss'),
    own_tokenizer_pass=('canonical_nats', 'canonical_bpb'),
    reward=('gap_bpb', 'policy_advantage_bpb'),
    reward_parts=('gap_bpb', 'raw_bpb', 'canonical_bpb', 'transferred_nats', 'canonical_nats'),
    settings=('settings',), chosen=('settings.chosen',), seed=('settings.seed',), tokenizer=('tokenizer_sha256',),
    text_batch=('raw_batch_sha256',), paired_batch=('paired_batch_sha256',), rejected_draws=('rejected_settings',))


def columns():
    """The updates.csv.gz header: settings first, then the logged result fields."""
    return (['step', 'pretokenizer', 'vocab_size'] + [f'd_{name}' for name in DOMAINS]
            + [f'web_{name}' for name in LANGUAGES] + [f'wiki_{name}' for name in LANGUAGES]
            + FIELDS + ['rejected_draws', 'step_seconds'])


def settings_row(settings):
    """The policy's draw as flat columns; a domain or language that was not drawn is left empty."""
    if settings['pretokenizer'] not in SPLITS or not 32000 <= settings['vocab_size'] <= 128000:
        raise ValueError('Unexpected splitting rule or vocabulary size')
    mixture, languages = settings['mixture'], settings.get('language_mix', {})
    if not mixture or set(mixture) - set(DOMAINS) or set(languages) - {'web', 'wikipedia'}:
        raise ValueError('Unexpected domains')
    if set(languages) != {name for name in ('web', 'wikipedia') if name in mixture}:
        raise ValueError('Language shares must be drawn exactly for web and Wikipedia when they are chosen')
    row = dict(pretokenizer=settings['pretokenizer'], vocab_size=settings['vocab_size'])
    row.update({f'd_{name}': mixture.get(name, '') for name in DOMAINS})
    for prefix, domain in (('web', 'web'), ('wiki', 'wikipedia')):
        shares = languages.get(domain, {})
        if set(shares) - set(LANGUAGES):
            raise ValueError('Unexpected language')
        row.update({f'{prefix}_{name}': shares.get(name, '') for name in LANGUAGES})
    return row


def draw(settings):
    """A rejected draw: the settings the policy proposed, without the tokenizer seed."""
    return dict(mixture=settings['mixture'], language_mix=settings.get('language_mix', {}),
                vocab_size=settings['vocab_size'], pretokenizer=settings['pretokenizer'])


def train_rows(events):
    """Updates 1..N once each and in order, with the invariants the report relies on."""
    train = [row for row in events if row.get('stage') == 'train']
    if not train or [row['step'] for row in train] != list(range(1, len(train) + 1)):
        raise ValueError('Train rows are not updates 1..N once each and in order')
    ln2 = math.log(2)
    for row in train:
        r = row['result']
        scale = r['scored_bytes'] * ln2
        if (r['step'] != row['step'] or r['student_step'] != 20000 + row['step'] or r['valid_examples'] != 128
                or r['maximum_positions'] > 128 or r['training_loss_nats'] != r['transferred_nats']
                or abs(r['raw_bpb'] - r['transferred_nats'] / scale) > 1e-12
                or abs(r['canonical_bpb'] - r['canonical_nats'] / scale) > 1e-12
                or abs(r['gap_bpb'] - (r['raw_bpb'] - r['canonical_bpb'])) > 1e-12):
            raise ValueError(f'Training invariant fails at update {row["step"]}')
    return train


def update_rows(train):
    out = []
    for row in train:
        r = row['result']
        item = dict(step=row['step'], **settings_row(r['settings']), **{key: r[key] for key in FIELDS})
        item.update(rejected_draws=len(r['rejected_settings']), step_seconds=round(r['step_seconds'], 3))
        out.append(item)
    return out


def rejected_draws(train):
    out = [dict(step=row['step'], reason=item['reason'], settings=draw(item['settings']))
           for row in train for item in row['result']['rejected_settings']]
    for item in out:
        settings_row(item['settings'])
    return out


def baseline_check(train):
    """The logged advantage is the gap minus the EMA (0.99) baseline of the earlier gaps; 0 at update 1."""
    baseline, worst = None, 0.
    for row in train:
        r = row['result']
        expected = 0. if baseline is None else r['gap_bpb'] - baseline
        worst = max(worst, abs(expected - r['policy_advantage_bpb']))
        baseline = r['gap_bpb'] if baseline is None else .99 * baseline + .01 * r['gap_bpb']
    if worst > 1e-12:
        raise ValueError('The logged advantages are not gap minus the EMA baseline')
    return dict(max_abs_difference=worst, final_baseline=baseline)


def train_checks(train):
    return dict(updates=len(train), first=train[0]['step'], last=train[-1]['step'], valid_examples=128,
                maximum_positions=max(row['result']['maximum_positions'] for row in train),
                rejected_draws=sum(len(row['result']['rejected_settings']) for row in train),
                advantage=baseline_check(train), bpb_equals_nats_over_scored_bytes=True)


def milestone_rows(milestones, train):
    out = []
    for entry in sorted(milestones, key=lambda item: item['prefix']):
        winner, heldout = entry['winner'], entry['heldout']
        logged = train[winner['step'] - 1]['result']
        best = max(row['result']['gap_bpb'] for row in train[:entry['prefix']])
        if (logged['tokenizer_sha256'] != winner['tokenizer_sha256'] or logged['gap_bpb'] != winner['gap_bpb']
                or best != winner['gap_bpb'] or heldout['tokenizer_sha256'] != winner['tokenizer_sha256']
                or len(heldout['losses_nats']) != 156):
            raise ValueError(f'Milestone {entry["prefix"]} does not score the highest-gap update so far')
        out.append(dict(prefix=entry['prefix'], student_step=entry['student_step'],
                        winner=dict({key: winner[key] for key in ('step', 'gap_bpb', 'raw_bpb', 'canonical_bpb',
                                                                  'scored_bytes', 'tokenizer_sha256')},
                                    settings=dict(draw(winner['settings']), seed=winner['settings']['seed'])),
                        heldout=dict(passages=len(heldout['losses_nats']), domain_bpb=heldout['domain_bpb'],
                                     tokens_per_prefix_byte=heldout['tokens_per_prefix_byte']),
                        heldout_canonical_bpb=entry['heldout_canonical_bpb'], heldout_raw_bpb=entry['heldout_raw_bpb'],
                        heldout_gap_bpb=entry['heldout_gap_bpb'], heldout_domain_gaps=entry['heldout_domain_gaps']))
    return out


def policy_values(snapshot):
    names = {'vocab_preferences': 2, 'split_logits': 3}
    for prefix, size in (('domains', 9), ('web', 8), ('wikipedia', 8)):
        names.update({f'{prefix}.{part}': size for part in ('source_preferences', 'size_preferences',
                                                             'relative_share_shapes')})
    if set(snapshot) != set(names) or any(snapshot[name]['shape'] != [size] or len(snapshot[name]['values']) != size
                                          for name, size in names.items()):
        raise ValueError('A policy snapshot does not hold the 80 parameters of TokenizerPolicy')
    return {name: [float(value) for value in snapshot[name]['values']] for name in sorted(names)}


def policy(raw, steps):
    """The saved policies of the step folders (and, when asked, of the one unfinished save)."""
    snapshots = {int(step): policy_values(values) for step, values in raw['snapshots'].items()}
    if sorted(snapshots) != steps or raw.get('errors'):
        raise ValueError('Expected one policy snapshot per step folder and no read errors')
    unfinished = list(raw.get('unfinished_save', {}).values())
    if len(unfinished) > 1:
        raise ValueError('More than one unfinished save')
    return dict(snapshots={str(step): snapshots[step] for step in steps},
                unfinished_save=policy_values(unfinished[0]) if unfinished else None)


def manifest_kind(step, stops):
    """A full restart every FULL_EVERY updates and at every update a job was told to stop after; weights otherwise."""
    return 'full_restart_checkpoint' if step % FULL_EVERY == 0 or step in stops else 'weights_only_checkpoint'


def manifest_row(step, data, stops):
    """A step folder's manifest: its kind as the manifest states it, which must be the kind the schedule gives."""
    manifest, digest = json.loads(data), hashlib.sha256(data).hexdigest()
    kind = manifest_kind(step, stops)
    expected = WEIGHT_FILES | (RESTART_FILES if kind == 'full_restart_checkpoint' else frozenset())
    if manifest['step'] != step or manifest['kind'] != kind or set(manifest['files']) != expected:
        raise ValueError(f'Step {step}: unexpected manifest')
    return dict(step=step, kind=manifest['kind'], files=len(manifest['files']),
                bytes=sum(entry['bytes'] for entry in manifest['files'].values()), manifest_sha256=digest)


def receipt_matches(receipt, step, data):
    """A step receipt names this folder's manifest and every file in it, at its own place in the repository."""
    manifest, digest = json.loads(data), hashlib.sha256(data).hexdigest()
    prefix = receipt['path_in_repo']
    uploaded = {path[len(prefix) + 1:]: entry for path, entry in receipt['files'].items() if path.startswith(prefix + '/')}
    return (receipt['step'] == step and receipt['kind'] == manifest['kind'] and receipt['manifest_sha256'] == digest
            and receipt['repo'] == REPO and receipt['item'] == f'step-{step:06d}'
            and prefix.startswith(FOLDER + '/') and prefix.rsplit('/', 1)[-1] == f'step-{step:06d}'
            and len(uploaded) == len(receipt['files']) and uploaded == manifest['files'])


def checkpoint_rows(manifests, receipts, last, stops=()):
    """Each step folder's manifest, with its upload receipt when one exists; a receipt must match its manifest."""
    steps = list(range(EVERY, last // EVERY * EVERY + 1, EVERY))
    if sorted(manifests) != steps:
        raise ValueError(f'Expected a manifest for every {EVERY} updates up to {steps[-1]:,}')
    stray = sorted(set(receipts) - set(steps))
    if stray:
        raise ValueError(f'Upload receipts for steps without a step folder: {stray}')
    rows = []
    for step in steps:
        row = dict(manifest_row(step, manifests[step], set(stops)), published='no', commit='', verified_at_utc='')
        receipt = receipts.get(step)
        if receipt:
            if receipt['path_in_repo'] != f'{FOLDER}/step-{step:06d}' or not receipt_matches(receipt, step, manifests[step]):
                raise ValueError(f'Step {step}: the upload receipt differs from the manifest')
            row.update(published='yes', commit=receipt['commit'], verified_at_utc=receipt['verified_at_utc'])
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------------- receipts


def receipt_files(receipt):
    """A receipt's files as {path in the repository: {bytes, sha256}} (a plain list of paths gives empty entries)."""
    files = receipt.get('files') or {}
    return {path: dict(entry) for path, entry in files.items()} if isinstance(files, dict) else {path: {} for path in files}


def read_receipts(folders):
    """Every receipt in the folders, once: a receipt found in two folders must be the same bytes in both."""
    found = {}
    for folder in folders:
        for path in sorted(Path(folder).glob('*.json')):
            data = path.read_bytes()
            receipt = json.loads(data)
            if not receipt.get('commit') or not receipt.get('verified_at_utc') or not receipt.get('path_in_repo'):
                raise ValueError(f'{path.name} is not an upload receipt (no commit, verification time or place)')
            key = (receipt['item'], receipt['path_in_repo'], receipt['commit'])
            if key in found and found[key] != receipt:
                raise ValueError(f'Two different receipts for {key}')
            found[key] = receipt
    return [found[key] for key in sorted(found)]


def receipt_kind(receipt):
    item, place, files = str(receipt['item']), receipt['path_in_repo'], receipt_files(receipt)
    if receipt.get('repo') != REPO:
        raise ValueError(f'Receipt {item} names another repository')
    if re.fullmatch(r'step-\d{6}', item):
        return 'step'
    if re.fullmatch(r'root-readme-[0-9a-f]{12}', item):
        if place != 'README.md' or list(files) != ['README.md']:
            raise ValueError(f'Receipt {item} is not the repository\'s root README')
        return 'root README'
    if not (place == FOLDER or place.startswith(FOLDER + '/')) or any(not path.startswith(place + '/') for path in files):
        raise ValueError(f'Receipt {item} names files outside {FOLDER}/ or outside its own place')
    if re.fullmatch(r'records-[a-z]+-\d{6}', item):
        return 'records'
    if re.fullmatch(r'extra-[0-9a-f]{12}', item):
        return 'extra'
    raise ValueError(f'Unknown receipt {item}')


def replacements(receipts):
    """For each receipt, the later receipts (by verification time) that name one of its files again: those paths now
    hold the later receipt's file, and this receipt's file remains only in the repository's history."""
    named = {}
    for receipt in receipts:
        for path in receipt_files(receipt):
            named.setdefault(path, []).append(receipt)
    out = {}
    for receipt in receipts:
        later = {}
        for path in receipt_files(receipt):
            for other in named[path]:
                if other['verified_at_utc'] > receipt['verified_at_utc']:
                    later.setdefault((other['item'], other['path_in_repo'], other['commit']), []).append(path)
        out[id(receipt)] = dict(
            replaced_files=sorted({path for paths in later.values() for path in paths}),
            replaced_by=[dict(item=item, path_in_repo=place, commit=commit) for item, place, commit in sorted(later)])
    return out


def step_receipt_row(receipt, replaced):
    return dict(item=receipt['item'], step=receipt['step'], kind=receipt['kind'], commit=receipt['commit'],
                files=len(receipt['files']), bytes=sum(entry['bytes'] for entry in receipt['files'].values()),
                manifest_sha256=receipt['manifest_sha256'], verified_at_utc=receipt['verified_at_utc'],
                path_in_repo=receipt['path_in_repo'], note=receipt.get('note'), **replaced)


def receipt_summary(receipts, final_manifests, first_manifests, copies):
    """Sort the receipts: the completed run's step folders (matched to its manifests by checksum), the first pass's two
    weights-only saves (matched to the archived manifests), and the rest (record files, texts, root README), each with
    the place it names. Record receipts are compared file by file with the copies of the pass they belong to."""
    final_by_digest = {hashlib.sha256(data).hexdigest(): step for step, data in final_manifests.items()}
    first_by_digest = {hashlib.sha256(data).hexdigest(): step for step, data in first_manifests.items()}
    replaced = replacements(receipts)
    final_steps, first_steps, others = {}, [], []
    for receipt in receipts:
        kind = receipt_kind(receipt)
        if kind == 'step':
            digest = receipt['manifest_sha256']
            if digest in final_by_digest and receipt_matches(receipt, final_by_digest[digest],
                                                             final_manifests[final_by_digest[digest]]):
                step = final_by_digest[digest]
                if receipt['path_in_repo'] != f'{FOLDER}/step-{step:06d}' or step in final_steps:
                    raise ValueError(f'Step {step}: a second receipt, or one at another place')
                final_steps[step] = receipt
            elif digest in first_by_digest and receipt_matches(receipt, first_by_digest[digest],
                                                               first_manifests[first_by_digest[digest]]):
                first_steps.append(receipt)
            else:
                raise ValueError(f'Receipt {receipt["item"]} at {receipt["path_in_repo"]} matches no step folder\'s manifest')
            continue
        files = receipt_files(receipt)
        item = dict(item=receipt['item'], kind=kind, commit=receipt['commit'], verified_at_utc=receipt['verified_at_utc'],
                    path_in_repo=receipt['path_in_repo'], stage=receipt.get('stage'), step=receipt.get('step'),
                    note=receipt.get('note'), files=sorted(files), pass_=None, same_as_copy={}, **replaced[id(receipt)])
        if kind == 'records':
            names = {path[len(receipt['path_in_repo']) + 1:]: entry for path, entry in files.items()}
            if sorted(names) != sorted(RECORD_FILES):
                raise ValueError(f'Receipt {receipt["item"]} does not name the four record files')
            matched = [name for name, copy in copies.items()
                       if all(entry.get('sha256') == hashlib.sha256(copy['files'][file]).hexdigest()
                              and entry.get('bytes') == len(copy['files'][file]) for file, entry in names.items())
                       and (receipt.get('stage'), receipt.get('step')) == copy['status']]
            if len(matched) != 1:
                raise ValueError(f'Receipt {receipt["item"]} at {receipt["path_in_repo"]} matches neither pass\'s records')
            item.update(pass_=matched[0], same_as_copy={file: True for file in sorted(names)})
        others.append(item)
    others = [{('pass' if key == 'pass_' else key): value for key, value in item.items()} for item in others]
    return final_steps, sorted(first_steps, key=lambda r: (r['step'], r['verified_at_utc'])), dict(
        repo=REPO, folder=FOLDER,
        checkpoints=[step_receipt_row(final_steps[step], replaced[id(final_steps[step])]) for step in sorted(final_steps)],
        first_pass_checkpoints=[step_receipt_row(receipt, replaced[id(receipt)])
                                for receipt in sorted(first_steps, key=lambda r: (r['step'], r['verified_at_utc']))],
        other_items=sorted(others, key=lambda item: (item['verified_at_utc'], item['item'], item['path_in_repo'])))


# ---------------------------------------------------------------------------------------------------- Slurm


def seconds(text):
    """Slurm elapsed time, [D-]HH:MM:SS."""
    days, _, rest = text.rpartition('-')
    hours, minutes, secs = (int(part) for part in rest.split(':'))
    return (int(days) if days else 0) * 86400 + hours * 3600 + minutes * 60 + secs


def sacct_rows(paths):
    rows = {}
    for path in paths:
        header, *body = [line.split('|') for line in Path(path).read_text().splitlines() if line.strip()]
        for line in body:
            rows[line[0]] = dict(zip(header, line))
    return rows


def jobs(paths, hyakusage, hyakusage_before=None):
    """The experiment's jobs from sacct -P rows (job rows, and the batch step for the end state), costed at $0.90 per
    GPU-hour, and the account's usage reports. The Slurm account name is not kept. The run jobs' labels are added once
    the log has been read."""
    table = sacct_rows(paths)
    if sorted(job for job in table if '.' not in job) != sorted(list(JOBS) + list(RUN_JOBS)):
        raise ValueError('The sacct files must hold exactly the experiment\'s jobs')
    out = []
    for job in list(JOBS) + list(RUN_JOBS):
        row = table[job]
        gpus = int(re.search(r'gres/gpu=(\d+)', row.get('AllocTRES') or row['ReqTRES']).group(1))
        elapsed = int(row['ElapsedRaw']) if row.get('ElapsedRaw') else seconds(row['Elapsed'])
        if elapsed != seconds(row['Elapsed']):
            raise ValueError(f'Job {job}: Elapsed and ElapsedRaw disagree')
        hours = elapsed * gpus / 3600
        item = dict(job=job, name=row['JobName'], part=JOBS.get(job, ''), state=row['State'], exit=row['ExitCode'],
                    elapsed=row['Elapsed'], elapsed_seconds=elapsed, start=row['Start'], end=row['End'],
                    node=row['NodeList'], gpus=gpus, gpu_hours=hours, cost_usd=hours * USD_PER_GPU_HOUR)
        if job in RUN_JOBS:
            item['run_job'] = RUN_JOBS.index(job) + 1
        for key, name in (('QOS', 'qos'), ('Partition', 'partition'), ('Submit', 'submit'), ('Timelimit', 'timelimit')):
            if row.get(key):
                item[name] = row[key]
        tres = row.get('AllocTRES') or row['ReqTRES']
        item['allocation'] = dict(re.findall(r'(cpu|mem|gres/gpu:h200)=([^,]+)', tres))
        batch = table.get(job + '.batch')
        if batch:
            item['batch'] = dict(state=batch['State'], exit=batch['ExitCode'], end=batch['End'])
        out.append(item)
    total = lambda rows: dict(jobs=len(rows), gpu_hours=sum(row['gpu_hours'] for row in rows),
                              cost_usd=sum(row['cost_usd'] for row in rows))
    run = [row for row in out if row['job'] in RUN_JOBS]
    return dict(source='sacct -P (job rows; batch step for the end state)', usd_per_gpu_hour=USD_PER_GPU_HOUR, jobs=out,
                total=total(out), run_total=total(run), resume_total=total(run[1:]),
                hyakusage=usage(hyakusage) if hyakusage else None,
                hyakusage_before_resume=usage(hyakusage_before) if hyakusage_before else None)


def usage(path):
    """The account's hyakusage rows for this experiment's user: the billing cycle's usage and the budget's use. Neither
    the user's nor the account's name is kept."""
    text = Path(path).read_text()
    section = text.split('Usage Report for Account stf:', 1)[1].split('Usage Report for Account', 1)[0]
    period = re.search(r'Usage User Breakdown \((\d{4}-\d\d-\d\d) to (\d{4}-\d\d-\d\d)\)', section)
    cells = [[cell.strip() for cell in line.strip('│ ').split('│')] for line in section.splitlines() if line.startswith('│')]
    usage_rows = [row for row in cells if len(row) == 5 and row[1].isdigit() and re.search(r'\$\d', row[4])]
    if len(usage_rows) != 1:
        raise ValueError('Expected one user row in the stf usage breakdown')
    _, count, excess, gpu_hours, cost = usage_rows[0]
    out = dict(period=list(period.groups()), jobs=int(count), excess_cpu_hours=float(excess),
               billable_gpu_hours=float(gpu_hours), cost_usd=float(cost.lstrip('$')))
    budgets = [row for row in cells if len(row) == 6 and re.fullmatch(r'[\d.]+ / [\d.]+', row[1])]
    if budgets:
        if len(budgets) != 1:
            raise ValueError('Expected one budget row in the stf usage report')
        used, limit = (float(value) for value in budgets[0][1].split(' / '))
        out['budget'] = dict(used_usd=used, budget_usd=limit, type=budgets[0][3], end=budgets[0][4])
    return out


def utc_offset(jobs_data, events):
    """sacct prints cluster time; the run's first log row (written at start-up) gives its offset from UTC."""
    run = next(row for row in jobs_data['jobs'] if row['job'] == RUN_JOBS[0])
    first = utc(events[0])
    difference = (datetime.fromisoformat(run['start']) - first).total_seconds()
    hours = round(difference / 3600)
    if abs(difference - 3600 * hours) > 300:
        raise ValueError('The run\'s first log row is not near its job start')
    return hours


def utc(row_or_text):
    """A log time (ISO, with an offset or Z) as naive UTC."""
    text = row_or_text['at_utc'] if isinstance(row_or_text, dict) else row_or_text
    moment = datetime.fromisoformat(text.replace('Z', '+00:00'))
    return (moment - moment.utcoffset()).replace(tzinfo=None) if moment.utcoffset() else moment.replace(tzinfo=None)


def stamp(moment):
    return moment.isoformat(timespec='seconds')


# ---------------------------------------------------------------------------------------------------- the run folder


def listing(text):
    """The run folder's ls -l --full-time listing: name -> size, whether a folder, owner and modification time (cluster
    time) per subfolder."""
    sections, current, headers = {}, '.', []
    for line in text.splitlines():
        if line.endswith(':') and line.startswith('/'):
            current = line[:-1]
            headers.append(current)
            continue
        parts = line.split()
        if len(parts) >= 9 and re.fullmatch(r'[dl-][rwxst-]{9}\.?', parts[0]):
            name = ' '.join(parts[8:])
            if name not in ('.', '..'):
                sections.setdefault(current, {})[name] = dict(bytes=int(parts[4]), folder=parts[0].startswith('d'),
                                                              owner=parts[2], modified=f'{parts[5]}T{parts[6][:8]}')
    if headers:
        base = min(headers, key=len).rsplit('/', 1)[0]
        sections = {('.' if key == '.' else key[len(base) + 1:]): value for key, value in sections.items()}
    return sections


def unfinished_save(sections, manifests, at_or_below):
    """The partly written save that the kill left behind: its files and sizes, against the newest full restart at or
    below the killed job's last update."""
    folders = [name for name, entry in sections['.'].items() if entry['folder'] and name.startswith('.writing-')]
    if len(folders) != 1:
        raise ValueError('Expected one unfinished save in the run folder')
    name = folders[0]
    files = {key: entry['bytes'] for key, entry in sections.get(name, {}).items() if not entry['folder']}
    files.update({f'hypernet/{key}': entry['bytes'] for key, entry in sections.get(f'{name}/hypernet', {}).items()})
    full = [step for step, data in manifests.items()
            if step <= at_or_below and json.loads(data)['kind'] == 'full_restart_checkpoint']
    last_full = max(full, default=None)
    reference = ({key: entry['bytes'] for key, entry in json.loads(manifests[last_full])['files'].items()}
                 if last_full else {})
    return dict(files=dict(sorted(files.items())), manifest='manifest.json' in files, compared_with=last_full,
                same_size=sorted(key for key in files if reference.get(key) == files[key]),
                different_size=sorted(key for key in files if key in reference and reference[key] != files[key]),
                missing=sorted(set(reference) - set(files)))


def packages(text):
    found = {}
    for line in text.splitlines():
        name, _, version = line.partition('==')
        if name in PACKAGES:
            found[name] = version
        elif line.startswith('anytok-online-unigram @'):
            wheel = re.search(r'/([^/#]+\.whl)#sha256=([0-9a-f]{64})', line)
            found['anytok-online-unigram'] = dict(wheel=wheel.group(1), sha256=wheel.group(2))
    return dict(sorted(found.items()))


def patch_facts(patch, sums):
    """The reward patch: its checksum, the files it changes and the rehearsal result it gives as the reason."""
    digest = hashlib.sha256(patch).hexdigest()
    if digest != PATCH_SHA256:
        raise ValueError('The reward patch is not the one the run was started with')
    text = patch.decode()
    files = re.findall(r'^diff --git a/(\S+) b/', text, re.M)
    added = ' '.join(line[1:].strip() for line in text.splitlines() if line.startswith('+') and not line.startswith('+++'))
    found = re.search(r'a (\d+)-update rehearsal of (\w+) on Tillicum.*?correlation of ([0-9.]+): (\d+)% of its variance',
                      added)
    if not found:
        raise ValueError('The patch no longer states the rehearsal result')
    checks = dict(line.split()[::-1] for line in sums.decode().splitlines() if line.strip())
    if sorted(checks) != sorted(files):
        raise ValueError('online-regret.sha256 does not cover the patched files')
    return dict(sha256=digest, files=files, patched_file_sha256=checks,
                rehearsal=dict(updates=int(found.group(1)), commit=found.group(2),
                               raw_bpb_canonical_correlation=float(found.group(3)),
                               variance_share_percent=int(found.group(4))))


def file_record(name, data):
    return dict(name=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def lines(data):
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


def read_run(run):
    """A copied run folder: its records, checked against the cluster's checksum and size of events.jsonl."""
    raw = {name: (run / name).read_bytes() for name in ('events.jsonl', 'milestones.json', 'status.json',
                                                         'run-config.json', 'listing.txt', 'policy-snapshots.json')}
    for name, expected in (('events.sha256', hashlib.sha256(raw['events.jsonl']).hexdigest()),
                           ('events.bytes', str(len(raw['events.jsonl'])))):
        if (run / name).is_file() and (run / name).read_text().split()[0] != expected:
            raise ValueError(f'{run.name}/events.jsonl differs from the cluster copy\'s {name}')
    sections = listing(raw['listing.txt'].decode())
    for name in RECORD_FILES:
        if sections['.'][name]['bytes'] != len(raw[name]):
            raise ValueError(f'The copied {name} differs in size from the run folder\'s')
    return raw, lines(raw['events.jsonl']), sections


def read_manifests(folder):
    return {int(path.parent.name.removeprefix('step-')): path.read_bytes()
            for path in sorted(Path(folder).glob('step-*/manifest.json'))}


def step_folders(sections, name='.'):
    return sorted(key for key, entry in sections.get(name, {}).items() if entry['folder'] and key.startswith('step-'))


# ---------------------------------------------------------------------------------------------------- log structure


def row_job(row):
    """The Slurm job a log row names (the start row holds its worker list as text, the train rows as a list)."""
    workers = row.get('workers')
    ids = (re.findall(r"'id': '([^']+)'", workers) if isinstance(workers, str)
           else [worker['id'] for worker in workers or []])
    return ids[0] if len(ids) == 1 else None


def log_parts(events):
    """The log split at its start rows: each part's start row, train rows and end row ('stopped' or 'complete'). Each
    part must start where the previous one's updates end, log its updates in order and end at its last update."""
    parts = []
    for row in events:
        stage = row.get('stage')
        if stage == START_STAGE:
            parts.append(dict(start=row, train=[], end=None))
        elif not parts:
            raise ValueError('The log does not begin with a start row')
        elif parts[-1]['end'] is not None:
            raise ValueError(f'A {stage!r} row follows the end row at update {parts[-1]["end"]["step"]}')
        elif stage == 'train':
            parts[-1]['train'].append(row)
        elif stage in END_STAGES:
            parts[-1]['end'] = row
        else:
            raise ValueError(f'Unexpected stage {stage!r} in the log')
    step = 0
    for part in parts:
        job, steps = row_job(part['start']), [row['step'] for row in part['train']]
        if part['start']['step'] != step or steps != list(range(step + 1, step + 1 + len(steps))):
            raise ValueError(f'The part that starts at update {part["start"]["step"]} does not continue the log')
        if not job or any(row_job(row) != job for row in part['train']):
            raise ValueError(f'The rows after the start row at update {part["start"]["step"]} name another job')
        step = steps[-1] if steps else step
        if part['end'] is not None and (part['end']['step'] != step or part['end'].get('workers')):
            raise ValueError(f'The end row at update {part["end"]["step"]} is not at the part\'s last update')
        part['job'] = job
    return parts


def completed_log(events, status):
    """The completed run's log: updates 1..TOTAL once each, a start row per job, a 'stopped' row for every job but the
    last, and a 'complete' row as its last row, equal to status.json."""
    parts = log_parts(events)
    if [part['job'] for part in parts] != list(RUN_JOBS):
        raise ValueError('The log\'s start rows do not name the run\'s jobs in order')
    if (len(parts) != len(RUN_JOBS) or parts[0]['end'] is not None
            or [part['end']['stage'] for part in parts[1:]] != ['stopped'] * (len(parts) - 2) + ['complete']):
        raise ValueError('Expected the first job without an end row, then a "stopped" row per job and "complete" last')
    if (events[-1].get('stage') != 'complete' or events[-1]['step'] != TOTAL or status != events[-1]
            or status['total'] != TOTAL):
        raise ValueError('The last log row is not the "complete" row at the last planned update, or status.json differs')
    return parts


# ---------------------------------------------------------------------------------------------------- the two passes


def compared_fields(row):
    """A train row's logged fields, leaving out timing, memory and the job's name; the settings also by part, and the
    chosen domains and languages (the proposal's kind) on their own."""
    out = {f'row.{key}': value for key, value in row.items() if key not in ('result',) + TIMING_FIELDS + JOB_FIELDS}
    out.update({key: value for key, value in row['result'].items() if key not in TIMING_FIELDS + MEMORY_FIELDS})
    settings = row['result']['settings']
    out.update({f'settings.{key}': value for key, value in settings.items()})
    out['settings.chosen'] = [sorted(settings['mixture']),
                              {domain: sorted(shares) for domain, shares in sorted(settings.get('language_mix', {}).items())}]
    # its parts: the chosen domains, and the chosen web and Wikipedia languages
    out['settings.chosen_domains'] = sorted(settings['mixture'])
    for domain, name in (('web', 'web'), ('wikipedia', 'wikipedia')):
        out[f'settings.chosen_{name}_languages'] = sorted(settings.get('language_mix', {}).get(domain, {}))
    return out


def compare_passes(final_train, first_train, start):
    """The updates after start that both logs hold, compared field by field from the raw rows."""
    common = list(range(start + 1, min(len(final_train), len(first_train)) + 1))
    first_difference, equal = {}, []
    for step in common:
        a, b = compared_fields(final_train[step - 1]), compared_fields(first_train[step - 1])
        if set(a) != set(b):
            raise ValueError(f'The two passes log different fields at update {step}')
        differing = {name for name in a if a[name] != b[name]}
        for name in a:
            first_difference.setdefault(name, None)
            if name in differing and first_difference[name] is None:
                first_difference[name] = step
        equal.append(differing)
    identical = [not differing for differing in equal]
    leading = next((index for index, same in enumerate(identical) if not same), len(common))
    groups = {group: [name for name in names if name in first_difference] for group, names in FIELD_GROUPS.items()}
    if any(len(names) != len(FIELD_GROUPS[group]) for group, names in groups.items()):
        raise ValueError('A compared field is missing from the log')
    first_by_group = {group: min((first_difference[name] for name in names if first_difference[name]), default=None)
                      for group, names in groups.items()}
    equal_on = {group: sum(1 for differing in equal if not differing & set(names)) for group, names in groups.items()}
    at = common[leading] if leading < len(common) else None
    values = {}
    if at:
        a, b = final_train[at - 1]['result'], first_train[at - 1]['result']
        for name in sorted({name for names in (FIELD_GROUPS['training_pass'], FIELD_GROUPS['own_tokenizer_pass'],
                                               FIELD_GROUPS['reward']) for name in names}):
            values[name] = dict(final=a[name], first_pass=b[name], equal=a[name] == b[name],
                                relative_difference=abs(a[name] - b[name]) / abs(b[name]) if b[name] else None)
    return dict(
        common_updates=dict(first=common[0], last=common[-1], count=len(common)),
        left_out=dict(timing=list(TIMING_FIELDS), memory=list(MEMORY_FIELDS), job=list(JOB_FIELDS)),
        identical_through=common[leading - 1] if leading else None, identical_leading_updates=leading,
        identical_updates=sum(identical), first_difference=at,
        first_difference_by_group=first_by_group, field_groups={group: list(names) for group, names in FIELD_GROUPS.items()},
        first_difference_by_field=dict(sorted(first_difference.items())),
        never_different=sorted(name for name, step in first_difference.items() if step is None),
        equal_on=equal_on, at_first_difference=values,
        settings_equal_updates=[step for step, differing in zip(common, equal) if not differing & set(groups['settings'])],
        tokenizer_equal_updates=[step for step, differing in zip(common, equal) if not differing & set(groups['tokenizer'])])


# ---------------------------------------------------------------------------------------------------- privacy


def account_names(texts, extra=()):
    """Account and user names that must not be written: the run folder's owner, the user part of cluster paths,
    the Slurm user id, the local user, and any given on the command line."""
    names = set(extra)
    for text in texts:
        names.update(re.findall(r'/gpfs/(?:scrubbed|projects/[\w.-]+)/([\w.-]+)/', text))
        names.update(re.findall(r'UserId=([\w.-]+)\(', text))
        names.update(re.findall(r'^[dl-][rwxst-]{9}\.?\s+\d+\s+([\w.-]+)\s', text, re.M))
        names.update(re.findall(r'/(?:Users|home)/([\w.-]+)/', text))
    for local in (getpass.getuser(), Path.home().name):
        names.add(local)
    names.discard('<user>')
    return sorted(name for name in names if len(name) > 2 and name not in ('stf', 'all', 'root'))


def mask(value, names):
    """Every account name in every string of value replaced with <user>."""
    if isinstance(value, str):
        for name in names:
            value = re.sub(r'(?<![A-Za-z0-9])' + re.escape(name) + r'(?![A-Za-z0-9])', '<user>', value)
        return value
    if isinstance(value, dict):
        return {mask(key, names): mask(item, names) for key, item in value.items()}
    if isinstance(value, list):
        return [mask(item, names) for item in value]
    return value


def private_hits(text, names):
    """Private strings in text: account names, local or unmasked cluster paths, email addresses and tokens."""
    patterns = [r'(?<![\w.~-])/(?:Users|home|private|tmp|var|root|mnt|scratch)/', r'/gpfs/(?![\w./-]*<user>)',
                r'(?<![\w.])~/', r'[\w.+-]+@[\w-]+(?:\.[\w-]+)+', r'\bhf_[A-Za-z0-9]{30,}']
    patterns += [r'(?<![A-Za-z0-9])' + re.escape(name) + r'(?![A-Za-z0-9])' for name in names]
    return sorted({match.group(0) for pattern in patterns for match in re.finditer(pattern, text, re.I)})


def refuse_private(outputs, names):
    """Raise, before anything is written, if any output still holds a private string."""
    found = {}
    for name, data in outputs.items():
        text = gzip.decompress(data).decode() if name.endswith('.gz') else data.decode()
        hits = private_hits(text, names)
        if hits:
            found[name] = hits
    if found:
        raise ValueError('Private strings would be written (nothing was written): '
                         + '; '.join(f'{name}: {len(hits)} kinds' for name, hits in sorted(found.items())))


# ---------------------------------------------------------------------------------------------------- output


def csv_bytes(rows, header=None, compress=False):
    """Rows as CSV with full-precision numbers; compressed with gzip mtime 0 so equal rows give equal bytes."""
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=header or list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    data = stream.getvalue().encode()
    return gzip.compress(data, compresslevel=9, mtime=0) if compress else data


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + '\n').encode()


def write(out, outputs):
    out.mkdir(parents=True, exist_ok=True)
    for name, data in sorted(outputs.items()):
        temporary = out / (name + '.tmp')
        temporary.write_bytes(data)
        temporary.replace(out / name)


def text_lines(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# ---------------------------------------------------------------------------------------------------- build


def first_job_ending(job, first_events, first_train, first_status, first_sections, first_manifests, resumes, offset,
                     submission, still_there):
    """How the first job ended, from the first pass's own records (its log, status and run folder listing)."""
    end = datetime.fromisoformat(job['end'])
    limit = datetime.fromisoformat(job['start']) + timedelta(seconds=seconds(job['timelimit']))
    stamps = [(row['step'], utc(row) + offset) for row in first_train]
    last = first_train[-1]['step']
    if first_status != first_events[-1] or first_status['stage'] != 'train' or first_status['step'] != last:
        raise ValueError('The first pass\'s status.json is not its last log row, a train row at its last update')
    before = [row for row in resumes if utc(row['at_utc']) + offset < end]
    times = [utc(row['at_utc']) + offset for row in before]
    return dict(
        RECORDED_ENDING, job=job['job'], limit=stamp(limit),
        signal_due=stamp(limit - timedelta(seconds=RECORDED_ENDING['signal_lead_seconds'])),
        seconds_past_limit=int((end - limit).total_seconds()),
        status_stage=first_status['stage'], status_step=first_status['step'], last_update=last,
        last_updates=[dict(step=step, logged=stamp(moment)) for step, moment in stamps[-8:]],
        updates_logged_after_job_end=sum(moment > end for _, moment in stamps),
        first_update_logged=stamp(stamps[0][1]), start_up_logged=stamp(utc(first_events[0]) + offset),
        job_state=job['state'], job_end=job['end'], batch=job.get('batch'),
        stopped_or_complete_row=any(row.get('stage') in END_STAGES for row in first_events),
        unfinished_save=dict(unfinished_save(first_sections, first_manifests, last), still_in_run_folder=still_there),
        resume=dict(check_runs=len(before), submitted=[row['job'] for row in before if row.get('job')],
                    modes=sorted({row.get('mode') for row in before}),
                    refused=sum(1 for row in before if row.get('refused')),
                    first=stamp(min(times)) if times else None, last=stamp(max(times)) if times else None,
                    all_before_job_end=True, rows_after_job_end=len(resumes) - len(before)),
        submissions=[submission_row(submission)])


def submission_row(row):
    keys = ('segment', 'state', 'resumed_from_update', 'last_logged_update', 'stop_after', 'previous_job')
    return dict(job=row['job'], submitted_utc=row['submitted_utc'], qos=row['qos'], time_limit=row['time_limit'],
                resume=row['resume'], clone=row['clone'], **{key: row.get(key) for key in keys})


def resume_record(row, offset):
    """A resume helper run (check, submit or release), without the folder it moved a used lock to."""
    keys = ('mode', 'job', 'previous_job', 'released_job', 'state', 'qos', 'limit', 'stop_after', 'resume_from_update',
            'stopped_step', 'estimate_hours', 'refused')
    return dict(at=stamp(utc(row['at_utc']) + offset), **{key: row.get(key) for key in keys})


def submit_lines(texts):
    """{job: SubmitLine} from saved `scontrol show job` texts of finishing jobs: one text per job, each a --resume line."""
    out = {}
    for text in texts:
        if len(re.findall(r'\bJobId=', text)) > 1 or len(re.findall(r'\bSubmitLine=', text)) > 1:
            raise ValueError('An scontrol text names more than one job; give one text per job')
        job, line = re.search(r'\bJobId=(\d+)', text), re.search(r'\bSubmitLine=(.*)$', text, re.M)
        if not job or not line:
            raise ValueError('An scontrol text without JobId or SubmitLine')
        if job.group(1) in out:
            raise ValueError(f'Two scontrol texts name job {job.group(1)}')
        out[job.group(1)] = line.group(1).strip()
        if '--resume' not in out[job.group(1)].split():
            raise ValueError(f'Job {job.group(1)}: its SubmitLine has no --resume, so it is not a finishing job\'s')
    return out


def stop_flag(job, submission, lines, helper):
    """The --stop-after a resumed job was given, and where that comes from: its SubmitLine if given, else the helper's
    rule (the flag only when the update to stop after is not the last planned one), which needs the helper as run.
    The two must agree."""
    if helper is not None:
        rule = HELPER_STOP_RULE.search(helper)
        if not rule or int(rule.group(1)) != TOTAL:
            raise ValueError('The resume helper as run no longer passes --stop-after only before the last planned update')
    expected = submission['stop_after'] if submission['stop_after'] != TOTAL else None
    if job not in lines:
        if helper is None:
            raise ValueError(f'Job {job}: no SubmitLine, and no resume helper as run ({HELPER}) to read its stop from')
        return expected, 'the resume helper\'s rule'
    if '--resume' not in lines[job].split():
        raise ValueError(f'Job {job}: its SubmitLine has no --resume')
    flags = re.findall(r'--stop-after[ =](\d+)', lines[job])
    given = int(flags[0]) if len(flags) == 1 else None
    if len(flags) > 1 or given != expected:
        rule = ('the stop rule (no --stop-after at the last planned update, else the submit record\'s stop'
                + (', as the resume helper as run has it)' if helper is not None else ')'))
        raise ValueError(f'Job {job}: its SubmitLine and {rule} disagree on --stop-after')
    return given, 'SubmitLine'


def segments(parts, first_part, jobs_data, submissions, offset, manifests, first_manifests, milestones, first_milestones,
             listed, lines=None, helper=None):
    """The five training jobs: what Slurm, the submit record and the log say about each, checked against each other."""
    by_job = {row['job']: row for row in jobs_data['jobs']}
    lines = lines or {}
    if [row['job'] for row in submissions] != list(RUN_JOBS):
        raise ValueError('The submit record does not name the run\'s jobs in order')
    if set(lines) - set(RUN_JOBS[1:]):
        raise ValueError('An scontrol text names a job that did not resume the run')
    out, previous = [], None
    for number, (job, part, submission) in enumerate(zip(RUN_JOBS, [first_part] + parts[1:], submissions), 1):
        sacct = by_job[job]
        train, start, end_row = part['train'], part['start'], part['end']
        start_time, sacct_start = utc(start) + offset, datetime.fromisoformat(sacct['start'])
        # The job's processes may log until its batch step ends, which can be after the job's own end time.
        sacct_end = max(datetime.fromisoformat(sacct['end']), datetime.fromisoformat((sacct.get('batch') or sacct)['end']))
        first_logged, last_logged = utc(train[0]) + offset, utc(train[-1]) + offset
        last_row_time = utc(end_row) + offset if end_row else last_logged
        if not 0 <= (start_time - sacct_start).total_seconds() <= 300 or last_row_time > sacct_end:
            raise ValueError(f'Job {job}: its log rows are not inside its Slurm start and end')
        submitted = utc(submission['submitted_utc']) + offset
        if (abs((submitted - datetime.fromisoformat(sacct['submit'])).total_seconds()) > 60
                or submission.get('segment', number) != number):
            raise ValueError(f'Job {job}: the submit record and sacct disagree on the submit time or the job\'s place')
        if number == 1:
            if submission['resume'] or start['step'] != 0:
                raise ValueError('The first job should start at update 0')
        else:
            killed = previous['how_it_ended'] == 'killed at its time limit'
            # A job killed at its limit leaves a log past its newest full restart, which the resume starts from; a job
            # that stopped wrote a full restart at its last update.
            saved = first_manifests if previous['segment'] == 1 else manifests
            restart = (max(step for step, data in saved.items() if step <= previous['last_update']
                           and json.loads(data)['kind'] == 'full_restart_checkpoint') if killed else previous['last_update'])
            expected = dict(resume=True, previous_job=previous['job'], resumed_from_update=start['step'],
                            last_logged_update=previous['last_update'], stop_after=end_row['step'] if end_row else None,
                            state='timeout' if killed else 'clean')
            if any(submission.get(key) != value for key, value in expected.items()) or start['step'] != restart:
                raise ValueError(f'Job {job}: the submit record, the log and sacct disagree on where it resumed or stopped')
        if end_row is None:
            if sacct['state'] != 'TIMEOUT':
                raise ValueError(f'Job {job}: no end row, but Slurm did not end it at its time limit')
            how = 'killed at its time limit'
        elif sacct['state'] == 'COMPLETED':
            how = 'complete' if end_row['stage'] == 'complete' else 'stopped'
        else:
            raise ValueError(f'Job {job}: an end row, but Slurm says {sacct["state"]}')
        restart_saved = None
        if end_row:
            restart_saved = end_row['step']
            if json.loads(manifests[restart_saved])['kind'] != 'full_restart_checkpoint':
                raise ValueError(f'Job {job}: no full restart at the update it stopped after')
        saves = sorted(step for step in (first_manifests if number == 1 else manifests)
                       if train[0]['step'] <= step <= train[-1]['step'])
        for step in saves:
            folder = listed.get(f'step-{step:06d}') if number > 1 or step <= parts[0]['train'][-1]['step'] else None
            if folder and not sacct_start <= datetime.fromisoformat(folder['modified']) <= sacct_end:
                raise ValueError(f'step-{step:06d} was not written while job {job} ran')
        checks = sorted(entry['prefix'] for entry in (first_milestones if number == 1 else milestones)
                        if train[0]['step'] <= entry['prefix'] <= train[-1]['step'])
        flag, flag_from = (stop_flag(job, submission, lines, helper) if number > 1
                           else (submission.get('stop_after'), 'the submit record'))
        span = train[-1]['step'] - train[0]['step']
        item = dict(
            segment=number, job=job, qos=sacct.get('qos'), partition=sacct.get('partition'), time_limit=sacct['timelimit'],
            node=sacct['node'], submitted=sacct['submit'], started=sacct['start'], ended=sacct['end'],
            elapsed_seconds=sacct['elapsed_seconds'], state=sacct['state'], exit=sacct['exit'], batch=sacct.get('batch'),
            gpu_hours=sacct['gpu_hours'], cost_usd=sacct['cost_usd'],
            submission=submission_row(submission),
            resumed_from_update=start['step'] if number > 1 else None, stop_after=submission.get('stop_after'),
            stop_flag=flag, stop_flag_from=flag_from, previous_job=submission.get('previous_job'),
            start_row=dict(step=start['step'], logged=stamp(start_time)),
            seconds_to_start_row=round((start_time - sacct_start).total_seconds(), 3),
            first_update=train[0]['step'], last_update=train[-1]['step'], updates=len(train),
            first_update_logged=stamp(first_logged), last_update_logged=stamp(last_logged),
            start_up_seconds=(first_logged - sacct_start).total_seconds(),
            seconds_per_update=(last_logged - first_logged).total_seconds() / span if span else None,
            mean_step_seconds=math.fsum(row['result']['step_seconds'] for row in train) / len(train),
            seconds_per_update_all_in=sacct['elapsed_seconds'] / len(train),
            end_row=dict(stage=end_row['stage'], step=end_row['step'], logged=stamp(utc(end_row) + offset)) if end_row else None,
            seconds_from_last_update_to_end_row=(last_row_time - last_logged).total_seconds() if end_row else None,
            seconds_from_last_row_to_batch_end=(sacct_end - last_row_time).total_seconds(),
            how_it_ended=how, restart_saved=restart_saved, saves=saves, heldout_checks=checks,
            log='first pass (archived)' if number == 1 else 'completed run',
            updates_in_completed_log=len(parts[number - 1]['train']))
        out.append(item)
        previous = item
    return out


def build(run, receipts_dir, manifests_dir, setup, sacct, hyakusage=None, preliminary=None, extra_names=(), *,
          first_pass, archived, tail_receipts, scontrol=()):
    """All outputs as {file name: bytes}, after every consistency and privacy check."""
    first_pass, archived, tail_receipts = Path(first_pass), Path(archived), Path(tail_receipts)
    scontrol = [Path(path) for path in scontrol]
    # The completed run's records.
    raw, events, sections = read_run(run)
    train = train_rows(events)
    last = train[-1]['step']
    status, config = json.loads(raw['status.json']), json.loads(raw['run-config.json'])
    if last != TOTAL:
        raise ValueError(f'The log ends at update {last:,}, not at {TOTAL:,}')
    parts = completed_log(events, status)
    if (config['entropy'] != 0 or config['policy'] != 'direct REINFORCE' or config['weights_every'] != EVERY
            or config['full_restart_every'] != FULL_EVERY or not config['reward'].startswith('paired gap')):
        raise ValueError('The run settings are not those of the gap-reward run')
    stops = {part['end']['step'] for part in parts if part['end']}
    manifests = read_manifests(manifests_dir)
    # The first pass's records as copied before the resume, and what the cluster kept of them in superseded/.
    first_raw, first_events, first_sections = read_run(first_pass / 'run')
    first_train = train_rows(first_events)
    first_last = first_train[-1]['step']
    first_status = json.loads(first_raw['status.json'])
    if first_raw['run-config.json'] != raw['run-config.json']:
        raise ValueError('The two passes\' run settings differ')
    first_manifests = read_manifests(first_pass / 'manifests')
    first_parts = log_parts(first_events)
    if len(first_parts) != 1 or first_parts[0]['job'] != RUN_JOBS[0]:
        raise ValueError('The first pass\'s log should be one job\'s, from update 0')
    archive_name = (archived / 'archive-name.txt').read_text().strip()
    archived_digest = (archived / 'events.sha256').read_text().split()[0]
    archived_bytes = int((archived / 'events.bytes').read_text().split()[0])
    if (hashlib.sha256(first_raw['events.jsonl']).hexdigest(), len(first_raw['events.jsonl'])) != (archived_digest,
                                                                                                   archived_bytes):
        raise ValueError('The first pass\'s log differs from the copy the cluster keeps in superseded/')
    archived_manifests = read_manifests(archived / 'manifests')
    resume_from = parts[1]['start']['step']
    if (sorted(archived_manifests) != [step for step in sorted(first_manifests) if step > resume_from]
            or any(archived_manifests[step] != first_manifests[step] for step in archived_manifests)):
        raise ValueError('The archived step folders are not the first pass\'s saves after the restart it resumed from')
    if any(first_manifests[step] != manifests[step] for step in first_manifests if step <= resume_from):
        raise ValueError('A step folder up to the restart differs between the two passes')
    superseded = sections.get(f'superseded/{archive_name}', {})
    if (sorted(name for name, entry in sections.get('superseded', {}).items()) != [archive_name]
            or superseded.get('events.jsonl', {}).get('bytes') != archived_bytes
            or step_folders(sections, f'superseded/{archive_name}') != [f'step-{s:06d}' for s in sorted(archived_manifests)]):
        raise ValueError('The run folder\'s superseded/ does not hold the first pass\'s log and saves')
    # The log rows up to the restart are the same bytes in both logs.
    final_lines, first_lines = raw['events.jsonl'].split(b'\n'), first_raw['events.jsonl'].split(b'\n')
    identical = next((index for index, (a, b) in enumerate(zip(final_lines, first_lines)) if a != b),
                     min(len(final_lines), len(first_lines)))
    if identical != len(parts[0]['train']) + 1 or parts[0]['train'][-1]['step'] != resume_from:
        raise ValueError('The completed log does not repeat the first pass\'s rows up to the restart byte for byte')
    # Step folders, receipts and listings.
    checkpoint_steps = list(range(EVERY, TOTAL + 1, EVERY))
    if sorted(manifests) != checkpoint_steps:
        raise ValueError(f'Expected a manifest for every {EVERY} updates up to {TOTAL:,}')
    if step_folders(sections) != [f'step-{step:06d}' for step in checkpoint_steps]:
        raise ValueError('The run folder listing and the manifests name different step folders')
    if step_folders(first_sections) != [f'step-{step:06d}' for step in sorted(first_manifests)]:
        raise ValueError('The first pass\'s listing and its manifests name different step folders')
    for step in archived_manifests:
        manifest_row(step, archived_manifests[step], set())
    receipts = read_receipts([receipts_dir, tail_receipts, first_pass / 'receipts'])
    copies = {'completed run': dict(files={name: raw[name] for name in RECORD_FILES},
                                    status=(status['stage'], status['step'])),
              'first pass': dict(files={name: first_raw[name] for name in RECORD_FILES},
                                 status=(first_status['stage'], first_status['step']))}
    final_receipts, _, receipts_data = receipt_summary(receipts, manifests, archived_manifests, copies)
    checkpoints = checkpoint_rows(manifests, final_receipts, last, stops)
    # Slurm, the submit and resume records.
    setup_files = sorted(path for path in Path(setup).rglob('*') if path.is_file())
    setup_texts = {path.relative_to(setup).as_posix(): path.read_text() for path in setup_files}
    sacct_texts = [Path(path).read_text() for path in sacct]
    scontrol_texts = [path.read_text() for path in scontrol]
    before_path = first_pass / 'slurm/hyakusage.txt'
    names = account_names([raw['listing.txt'].decode(), first_raw['listing.txt'].decode(), *setup_texts.values(),
                           *sacct_texts, *scontrol_texts, Path(hyakusage).read_text() if hyakusage else '',
                           before_path.read_text() if before_path.is_file() else ''], extra_names)
    jobs_data = jobs(sacct, hyakusage, before_path if before_path.is_file() else None)
    jobs_data['utc_offset_hours'] = utc_offset(jobs_data, first_events)
    offset = timedelta(hours=jobs_data['utc_offset_hours'])
    submissions = text_lines(setup_texts.get('submissions-regret-run.jsonl', ''))
    resumes = text_lines(setup_texts.get('resume-regret-run.jsonl', ''))
    milestones, first_milestones = json.loads(raw['milestones.json']), json.loads(first_raw['milestones.json'])
    run_segments = segments(parts, first_parts[0], jobs_data, submissions, offset, manifests, first_manifests,
                            milestones, first_milestones, sections['.'], submit_lines(scontrol_texts), setup_texts.get(HELPER))
    by_job = {item['job']: item for item in jobs_data['jobs']}
    for segment in run_segments:
        segment['part'] = by_job[segment['job']]['part'] = (
            f'The run, job {segment["segment"]} of {len(RUN_JOBS)}: updates '
            f'{segment["first_update"]:,}–{segment["last_update"]:,}, '
            + ('killed at its time limit' if segment['how_it_ended'] == 'killed at its time limit' else
               f'from the full restart at {segment["resumed_from_update"]:,}'
               + (', complete' if segment['how_it_ended'] == 'complete' else '')))
    run_job = by_job[RUN_JOBS[0]]
    # The unfinished save is still in the run folder, unchanged (the same listing entries in both copies).
    writing = [key for key in first_sections['.'] if key.startswith('.writing-')]
    still_there = all(first_sections['.'][name] == sections['.'].get(name)
                      and first_sections.get(name) == sections.get(name)
                      and first_sections.get(f'{name}/hypernet') == sections.get(f'{name}/hypernet') for name in writing)
    ending = first_job_ending(run_job, first_events, first_train, first_status, first_sections, first_manifests, resumes,
                              offset, submissions[0], still_there)
    # Policies: the completed run's saves, and the first pass's two later saves and unfinished save.
    snapshots = json.loads(raw['policy-snapshots.json'])
    first_snapshots = json.loads(first_raw['policy-snapshots.json'])
    final_policy = policy(snapshots, checkpoint_steps)
    first_policy = policy(first_snapshots, sorted(first_manifests))
    superseded_policy = {int(path.rsplit('step-', 1)[1]): policy_values(values)
                         for path, values in snapshots.get('superseded', {}).items()
                         if path.startswith(f'superseded/{archive_name}/step-')}
    if (sorted(superseded_policy) != sorted(archived_manifests) or len(snapshots.get('superseded', {})) != len(superseded_policy)
            or any(superseded_policy[step] != first_policy['snapshots'][str(step)] for step in superseded_policy)):
        raise ValueError('The archived saves\' policies differ from the first pass\'s saved policies')
    if any(final_policy['snapshots'][str(step)] != first_policy['snapshots'][str(step)]
           for step in first_manifests if step <= resume_from):
        raise ValueError('A saved policy up to the restart differs between the two passes')
    if final_policy['unfinished_save'] != first_policy['unfinished_save'] or first_policy['unfinished_save'] is None:
        raise ValueError('The unfinished save\'s policy is missing or differs between the two copies')
    # Held-out checks: the first pass's up to the restart are the completed run's.
    first_by_prefix = {entry['prefix']: entry for entry in first_milestones}
    final_by_prefix = {entry['prefix']: entry for entry in milestones}
    if any(first_by_prefix[prefix] != final_by_prefix.get(prefix) for prefix in first_by_prefix if prefix <= resume_from):
        raise ValueError('A held-out check up to the restart differs between the two passes')
    # The first pass's tail.
    comparison = compare_passes(train, first_train, resume_from)
    first_checkpoints = []
    for step in sorted(archived_manifests):
        row = manifest_row(step, archived_manifests[step], set())
        row.update(archived_at=f'superseded/{archive_name}/step-{step:06d}',
                   receipts=[{key: r[key] for key in ('path_in_repo', 'commit', 'verified_at_utc', 'replaced_by')}
                             for r in receipts_data['first_pass_checkpoints'] if r['step'] == step])
        first_checkpoints.append(row)
    first_pass_data = dict(
        log=dict(archive=f'superseded/{archive_name}', bytes=len(first_raw['events.jsonl']),
                 sha256=hashlib.sha256(first_raw['events.jsonl']).hexdigest(), rows=len(first_events),
                 train_rows=len(first_train), first_update=first_train[0]['step'], last_update=first_last,
                 same_as_cluster_copy=True,
                 other_stages={stage: sum(1 for row in first_events if row['stage'] == stage)
                               for stage in sorted({row['stage'] for row in first_events if row['stage'] != 'train'})}),
        prefix=dict(identical_leading_rows=identical, last_identical_update=resume_from, resumed_from_update=resume_from,
                    note='the start row and updates 1 to the restart are the same bytes in both logs'),
        tail=dict(first_update=resume_from + 1, last_update=first_last, updates=first_last - resume_from),
        comparison=comparison,
        rejected=rejected_draws(first_train[resume_from:]),
        milestones=milestone_rows([entry for entry in first_milestones if entry['prefix'] > resume_from], first_train),
        status=dict(stage=first_status['stage'], step=first_status['step'], logged=stamp(utc(first_status) + offset),
                    best_step=first_status.get('best_step'), best_gap_bpb=first_status.get('best_gap_bpb')),
        policy=dict(snapshots={str(step): first_policy['snapshots'][str(step)] for step in sorted(archived_manifests)},
                    unfinished_save=first_policy['unfinished_save']),
        checkpoints=first_checkpoints,
        train_checks=train_checks(first_train))
    # Inputs: every file read, named by its path below the folder that holds them all, so that each name is unique.
    read_files = ([run / name for name in sorted(raw)] + [run / 'events.sha256', run / 'events.bytes']
                  + [manifests_dir / f'step-{step:06d}/manifest.json' for step in sorted(manifests)]
                  + sorted(Path(receipts_dir).glob('*.json')) + setup_files + [Path(path) for path in sacct] + scontrol
                  + ([Path(hyakusage)] if hyakusage else [])
                  + [first_pass / 'run' / name for name in sorted(first_raw)]
                  + [first_pass / 'run/events.sha256', first_pass / 'run/events.bytes']
                  + [first_pass / f'manifests/step-{step:06d}/manifest.json' for step in sorted(first_manifests)]
                  + sorted((first_pass / 'receipts').glob('*.json')) + ([before_path] if before_path.is_file() else [])
                  + [archived / name for name in ('archive-name.txt', 'events.sha256', 'events.bytes')]
                  + [archived / f'manifests/step-{step:06d}/manifest.json' for step in sorted(archived_manifests)]
                  + sorted(tail_receipts.glob('*.json')))
    read_files = [path for path in read_files if path.is_file()]
    base = Path(os.path.commonpath([str(path.resolve().parent) for path in read_files]))
    inputs = sorted((file_record(path.resolve().relative_to(base).as_posix(), path.read_bytes()) for path in read_files),
                    key=lambda item: item['name'])
    if len({item['name'] for item in inputs}) != len(inputs):
        raise ValueError('An input file was named twice')
    if preliminary:
        inputs.append(file_record('docs/online-tokenizer-handoff/preliminary-results.json', Path(preliminary).read_bytes()))
    rejected = rejected_draws(train)
    other = [row for row in events if row['stage'] != 'train']
    source = dict(
        provenance=PROVENANCE, run_config=config, patch=patch_facts((Path(setup) / 'online-regret.patch').read_bytes(),
                                                                    (Path(setup) / 'online-regret.sha256').read_bytes()),
        packages=packages(setup_texts.get('pip-freeze-regret-run.txt', '')),
        events=dict(bytes=len(raw['events.jsonl']), sha256=hashlib.sha256(raw['events.jsonl']).hexdigest(),
                    rows=len(events), train_rows=len(train),
                    other_stages=sorted({row['stage'] for row in other}),
                    stage_counts={stage: sum(1 for row in other if row['stage'] == stage)
                                  for stage in sorted({row['stage'] for row in other})},
                    other_rows=[dict(stage=row['stage'], step=row['step'], logged=stamp(utc(row) + offset),
                                     job=row_job(row)) for row in other]),
        train_checks=train_checks(train),
        milestones=dict(count=len(milestones), steps=sorted(entry['prefix'] for entry in milestones),
                        planned=config['milestones']),
        ending=ending, segments=run_segments,
        resume_records=[resume_record(row, offset) for row in resumes],
        completion=dict(stage=status['stage'], step=status['step'], total=status['total'], logged=stamp(utc(status) + offset),
                        best_step=status.get('best_step'), status_equals_last_row=True, train_rows=len(train),
                        start_rows=[part['start']['step'] for part in parts],
                        stopped_rows=[part['end']['step'] for part in parts if part['end'] and part['end']['stage'] == 'stopped'],
                        complete_row=parts[-1]['end']['step'],
                        updates_trained=sum(item['updates'] for item in run_segments),
                        updates_trained_twice=dict(first=resume_from + 1, last=first_last, count=first_last - resume_from)),
        inputs=inputs)
    outputs = {
        'updates.csv.gz': csv_bytes(update_rows(train), columns(), compress=True),
        'first_pass_updates.csv.gz': csv_bytes(update_rows(first_train[resume_from:]), columns(), compress=True),
        'first_pass.json': json_bytes(first_pass_data),
        'rejected.json': json_bytes(rejected),
        'milestones.json': json_bytes(milestone_rows(milestones, train)),
        'policy.json': json_bytes(dict(snapshots=final_policy['snapshots'])),
        'checkpoints.csv': csv_bytes([dict(row, job=next(item['job'] for item in run_segments[1:] + run_segments[:1]
                                                         if item['first_update'] <= row['step'] <= item['last_update']))
                                      for row in checkpoints], CHECKPOINT_FIELDS),
        'receipts.json': json_bytes(receipts_data),
        'jobs.json': json_bytes(jobs_data),
        'source.json': json_bytes(mask(source, names))}
    if preliminary:
        written = json.loads(Path(preliminary).read_text())
        outputs['pilot.json'] = json_bytes({key: written[key] for key in ('frozen_direct_policy', 'dropout_check')})
    outputs = {name: (data if name.endswith('.gz') else mask(data.decode(), names).encode())
               for name, data in outputs.items()}
    refuse_private(outputs, names)
    return outputs, dict(updates=len(train), first_pass_tail=first_last - resume_from, checkpoints=len(checkpoints),
                         published=sum(row['published'] == 'yes' for row in checkpoints), rejected_draws=len(rejected),
                         milestones=len(milestones), segments=len(run_segments), receipts=len(receipts),
                         names_masked=len(names))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True,
                        help='The completed run\'s copied records: events.jsonl, milestones.json, status.json, '
                             'run-config.json, listing.txt, policy-snapshots.json (and events.sha256, events.bytes)')
    parser.add_argument('--receipts', type=Path, required=True, help='The run\'s folder of upload receipts (*.json)')
    parser.add_argument('--manifests', type=Path, required=True, help='Folder of step-NNNNNN/manifest.json')
    parser.add_argument('--setup', type=Path, required=True,
                        help='Reward patch and checksums, submit and resume records, package list, uploader log')
    parser.add_argument('--sacct', type=Path, nargs='+', required=True,
                        help='sacct -P files with the eleven jobs (job rows, and batch steps for the end state)')
    parser.add_argument('--scontrol', type=Path, nargs='*', default=[],
                        help='Saved `scontrol show job` texts of finishing jobs; their SubmitLine shows the --stop-after '
                             'each was given')
    parser.add_argument('--hyakusage', type=Path, help='hyakusage output for the stf account, after the last job')
    parser.add_argument('--preliminary', type=Path,
                        help='docs/online-tokenizer-handoff/preliminary-results.json of the code as run (384350b)')
    parser.add_argument('--first-pass', type=Path, required=True,
                        help='The first pass\'s records as copied before the resume: run/, manifests/, receipts/ '
                             '(and slurm/hyakusage.txt, the usage report before the resume)')
    parser.add_argument('--archived', type=Path, required=True,
                        help='What the cluster kept of the first pass in superseded/: archive-name.txt, events.sha256, '
                             'events.bytes and manifests/step-NNNNNN/manifest.json')
    parser.add_argument('--tail-receipts', type=Path, required=True,
                        help='Upload receipts of the first pass\'s tail at its own place in the repository')
    parser.add_argument('--private', action='append', default=[], help='Another string that must never be written')
    parser.add_argument('--out', type=Path, default=OUT, help='Output folder (default reports/online-tokenizer-regret-20k/data)')
    args = parser.parse_args()
    outputs, summary = build(args.run, args.receipts, args.manifests, args.setup, args.sacct, args.hyakusage,
                             args.preliminary, args.private, first_pass=args.first_pass, archived=args.archived,
                             tail_receipts=args.tail_receipts, scontrol=args.scontrol)
    write(args.out, outputs)
    print(json.dumps(dict(summary, files={name: len(data) for name, data in sorted(outputs.items())})))


if __name__ == '__main__':
    main()
