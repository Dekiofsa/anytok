"""Extract the report inputs of the online tokenizer run with the gap reward (job 536061) from its copied records.

Reads the copies made from Tillicum (all local, no network) and writes compact, privacy-clean files to
reports/online-tokenizer-regret-20k/data/:

  updates.csv.gz   one row per logged update: the proposed settings (domain shares, web and Wikipedia language
                   shares, vocabulary size, splitting rule), the reward parts and the policy's advantage
  rejected.json    the infeasible proposals that were drawn before an update's accepted one
  milestones.json  the held-out checks (winner tokenizer, per-domain BPB, tokens per prefix byte)
  policy.json      the policy's 80 saved parameters at every checkpoint, and in the unfinished save
  checkpoints.csv  every step folder's manifest, and its upload receipt when one exists
  receipts.json    the upload receipts
  jobs.json        the Slurm jobs of the experiment and the account's usage report
  pilot.json       the write-up's frozen direct-policy search and dropout check (384350b, docs/)
  source.json      hashes of the inputs, the reward patch, the run settings and how the run ended

The cluster account name is replaced by <user> wherever it appears, and nothing is written if a private string
(an account or local user name, a local or unmasked cluster path, an email address or a token) survives. The same
inputs give the same bytes: JSON with sorted keys, gzip with mtime 0.

  .venv/bin/python -B -E -s scripts/extract_online_tokenizer_regret.py --run RUN --receipts RECEIPTS \\
      --manifests MANIFESTS --setup SETUP --sacct SACCT [SACCT ...] --hyakusage HYAKUSAGE --preliminary PRELIMINARY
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
RUN_JOB = '536061'
# The experiment's Slurm jobs (sacct -P: one row per job, and its batch step for the end state), by job id. The
# rehearsal step counts are those of their run folders.
JOBS = {'535394': 'Smoke test of 384350b (one update)',
        '535395': 'Rehearsal of 384350b, part 1 (to update 101)',
        '535396': 'Rehearsal of 384350b, part 2 (to update 410)',
        '535993': 'Smoke test with the gap reward (one update)',
        '535994': 'Rehearsal with the gap reward, part 1 (to update 60)',
        '535995': 'Rehearsal with the gap reward, part 2 (to update 120)',
        RUN_JOB: 'The run (updates 1-19,187 of 20,000)'}
# Fixed facts of the run that the copied files do not hold, from the submit record and the run's handoff notes.
PROVENANCE = dict(
    code=dict(repository='qingy1337/anytok', branch='online-tokenizer-training-20k', commit='384350b',
              patched_files=4, patch_sha256=PATCH_SHA256),
    start=dict(repository='qingy2024/anytok-pool-smollm2-20k', revision='6043d83785fd40293bef0a94d588f525f153ec2f',
               folder='checkpoints/step-020000', run='Uniform 20k'),
    inputs=dict(repository='cminst/anytok-training-inputs', revision='c2421b0c046967a7eb05fa628546c5058f69d035'))
# How the job ended. The launcher asks Slurm for SIGUSR1 five minutes before the limit (#SBATCH --signal=B:USR1@300);
# it then finishes the update, writes a full restart and reports "stopped". The limit and the time the signal was due
# follow from sacct (start + time limit); the time the same signal was sent by hand (scancel --batch --signal=USR1,
# cluster time, UTC-8) was recorded when it was sent and is in none of the copied files.
RECORDED_ENDING = dict(stop_signal='SIGUSR1', signal_lead_seconds=300, signal_sent_by_hand='2026-11-28T21:58:09')
RECORD_FILES = ('events.jsonl', 'milestones.json', 'run-config.json', 'status.json')
CHECKPOINT_FIELDS = ['step', 'kind', 'files', 'bytes', 'manifest_sha256', 'published', 'commit', 'verified_at_utc']
PACKAGES = ('torch', 'transformers', 'tokenizers', 'numpy', 'huggingface_hub', 'safetensors', 'accelerate')
FIELDS = ['gap_bpb', 'transferred_nats', 'canonical_nats', 'scored_bytes', 'scored_tokens', 'total_prefix_bytes',
          'maximum_positions', 'rejected_examples', 'truncated_forms', 'lexical_loss', 'policy_advantage_bpb']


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
    snapshots = {int(step): policy_values(values) for step, values in raw['snapshots'].items()}
    if sorted(snapshots) != steps or raw.get('errors'):
        raise ValueError('Expected one policy snapshot per step folder and no read errors')
    unfinished = list(raw.get('unfinished_save', {}).values())
    if len(unfinished) > 1:
        raise ValueError('More than one unfinished save')
    return dict(snapshots={str(step): snapshots[step] for step in steps},
                unfinished_save=policy_values(unfinished[0]) if unfinished else None)


def checkpoint_rows(manifests, receipts, last):
    """Each step folder's manifest, with its upload receipt when one exists; a receipt must match its manifest."""
    steps = list(range(EVERY, last // EVERY * EVERY + 1, EVERY))
    if sorted(manifests) != steps:
        raise ValueError(f'Expected a manifest for every {EVERY} updates up to {steps[-1]:,}')
    stray = sorted(set(receipts) - set(steps))
    if stray:
        raise ValueError(f'Upload receipts for steps without a step folder: {stray}')
    rows = []
    for step in steps:
        data = manifests[step]
        manifest, digest = json.loads(data), hashlib.sha256(data).hexdigest()
        kind = 'full_restart_checkpoint' if step % FULL_EVERY == 0 else 'weights_only_checkpoint'
        expected = {'hypernet/config.json', 'hypernet/model.safetensors', 'lm.pt', 'policy.pt'}
        if kind == 'full_restart_checkpoint':
            expected |= {'optimizer.pt', 'state.pt'}
        if manifest['step'] != step or manifest['kind'] != kind or set(manifest['files']) != expected:
            raise ValueError(f'Step {step}: unexpected manifest')
        row = dict(step=step, kind=kind, files=len(manifest['files']),
                   bytes=sum(entry['bytes'] for entry in manifest['files'].values()), manifest_sha256=digest,
                   published='no', commit='', verified_at_utc='')
        receipt = receipts.get(step)
        if receipt:
            prefix = f'{FOLDER}/step-{step:06d}'
            uploaded = {path[len(prefix) + 1:]: entry for path, entry in receipt['files'].items()
                        if path.startswith(prefix + '/')}
            if (receipt['step'] != step or receipt['kind'] != kind or receipt['manifest_sha256'] != digest
                    or receipt['repo'] != REPO or receipt['path_in_repo'] != prefix or receipt['item'] != f'step-{step:06d}'
                    or len(uploaded) != len(receipt['files']) or uploaded != manifest['files']):
                raise ValueError(f'Step {step}: the upload receipt differs from the manifest')
            row.update(published='yes', commit=receipt['commit'], verified_at_utc=receipt['verified_at_utc'])
        rows.append(row)
    return rows


def receipt_files(receipt):
    """A receipt's files as {path in the repository: {bytes, sha256}} (a plain list of paths gives empty entries)."""
    files = receipt.get('files') or {}
    return {path: dict(entry) for path, entry in files.items()} if isinstance(files, dict) else {path: {} for path in files}


def receipt_summary(receipts, other, copies):
    """Step receipts, and any other receipt (such as the run's record files) with each file checked against the copy
    this extract read, where there is one."""
    rows = [dict(item=r['item'], step=r['step'], kind=r['kind'], commit=r['commit'], files=len(r['files']),
                 bytes=sum(entry['bytes'] for entry in r['files'].values()), manifest_sha256=r['manifest_sha256'],
                 verified_at_utc=r['verified_at_utc']) for _, r in sorted(receipts.items())]
    others = []
    for r in sorted(other, key=lambda item: str(item.get('item'))):
        files = receipt_files(r)
        if r.get('repo', REPO) != REPO or any(not path.startswith(FOLDER + '/') for path in files):
            raise ValueError(f'Receipt {r.get("item")} names another repository or folder')
        names = {path[len(FOLDER) + 1:]: entry for path, entry in files.items()}
        same = {name: (entry.get('sha256') == hashlib.sha256(copies[name]).hexdigest()
                       and entry.get('bytes') == len(copies[name])) for name, entry in names.items() if name in copies}
        others.append(dict(item=r.get('item'), commit=r.get('commit'), verified_at_utc=r.get('verified_at_utc'),
                           stage=r.get('stage'), step=r.get('step'), files=sorted(names), same_as_copy=same))
    return dict(repo=REPO, folder=FOLDER, checkpoints=rows, other_items=others)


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


def jobs(paths, hyakusage):
    """The experiment's jobs from sacct -P rows (job rows, and the batch step for the end state), costed at $0.90 per
    GPU-hour, and the account's usage report. The Slurm account name is not kept."""
    table = sacct_rows(paths)
    if sorted(job for job in table if '.' not in job) != sorted(JOBS):
        raise ValueError('The sacct files must hold exactly the experiment\'s jobs')
    out = []
    for job, part in JOBS.items():
        row = table[job]
        gpus = int(re.search(r'gres/gpu=(\d+)', row.get('AllocTRES') or row['ReqTRES']).group(1))
        elapsed = int(row['ElapsedRaw']) if row.get('ElapsedRaw') else seconds(row['Elapsed'])
        if elapsed != seconds(row['Elapsed']):
            raise ValueError(f'Job {job}: Elapsed and ElapsedRaw disagree')
        hours = elapsed * gpus / 3600
        item = dict(job=job, name=row['JobName'], part=part, state=row['State'], exit=row['ExitCode'],
                    elapsed=row['Elapsed'], elapsed_seconds=elapsed, start=row['Start'], end=row['End'],
                    node=row['NodeList'], gpus=gpus, gpu_hours=hours, cost_usd=hours * USD_PER_GPU_HOUR)
        for key, name in (('QOS', 'qos'), ('Partition', 'partition'), ('Submit', 'submit'), ('Timelimit', 'timelimit')):
            if row.get(key):
                item[name] = row[key]
        tres = row.get('AllocTRES') or row['ReqTRES']
        item['allocation'] = dict(re.findall(r'(cpu|mem|gres/gpu:h200)=([^,]+)', tres))
        batch = table.get(job + '.batch')
        if batch:
            item['batch'] = dict(state=batch['State'], exit=batch['ExitCode'], end=batch['End'])
        out.append(item)
    total = dict(gpu_hours=sum(row['gpu_hours'] for row in out), cost_usd=sum(row['cost_usd'] for row in out))
    return dict(source='sacct -P (job rows; batch step for the end state)', usd_per_gpu_hour=USD_PER_GPU_HOUR, jobs=out,
                total=total,
                hyakusage=usage(hyakusage) if hyakusage else None)


def usage(path):
    """The account's hyakusage row for this experiment's user; neither the user's nor the account's name is kept."""
    text = Path(path).read_text()
    section = text.split('Usage Report for Account stf:', 1)[1].split('Usage Report for Account', 1)[0]
    period = re.search(r'Usage User Breakdown \((\d{4}-\d\d-\d\d) to (\d{4}-\d\d-\d\d)\)', section)
    cells = [[cell.strip() for cell in line.strip('│ ').split('│')] for line in section.splitlines()
             if line.startswith('│') and re.search(r'\$\d', line)]
    usage_rows = [cells for cells in cells if len(cells) == 5 and cells[1].isdigit()]
    if len(usage_rows) != 1:
        raise ValueError('Expected one user row in the stf usage breakdown')
    _, count, excess, gpu_hours, cost = usage_rows[0]
    return dict(period=list(period.groups()), jobs=int(count), excess_cpu_hours=float(excess),
                billable_gpu_hours=float(gpu_hours), cost_usd=float(cost.lstrip('$')))


def utc_offset(jobs_data, events):
    """sacct prints cluster time; the run's first log row (written at start-up) gives its offset from UTC."""
    run = next(row for row in jobs_data['jobs'] if row['job'] == RUN_JOB)
    first = datetime.fromisoformat(events[0]['at_utc']).replace(tzinfo=None)
    difference = (datetime.fromisoformat(run['start']) - first).total_seconds()
    hours = round(difference / 3600)
    if abs(difference - 3600 * hours) > 300:
        raise ValueError('The run\'s first log row is not near its job start')
    return hours


def listing(text):
    """The run folder's ls -l --full-time listing: name -> size (and whether a folder) per subfolder."""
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
                                                              owner=parts[2])
    if headers:
        base = min(headers, key=len).rsplit('/', 1)[0]
        sections = {('.' if key == '.' else key[len(base) + 1:]): value for key, value in sections.items()}
    return sections


def unfinished_save(sections, manifests):
    """The partly written save that the kill left behind: its files and sizes, against the last full restart."""
    folders = [name for name, entry in sections['.'].items() if entry['folder'] and name.startswith('.writing-')]
    if len(folders) != 1:
        raise ValueError('Expected one unfinished save in the run folder')
    name = folders[0]
    files = {key: entry['bytes'] for key, entry in sections.get(name, {}).items() if not entry['folder']}
    files.update({f'hypernet/{key}': entry['bytes'] for key, entry in sections.get(f'{name}/hypernet', {}).items()})
    last_full = max((step for step in manifests if step % FULL_EVERY == 0), default=None)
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


def lines(data):
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


def build(run, receipts_dir, manifests_dir, setup, sacct, hyakusage=None, preliminary=None, extra_names=()):
    """All outputs as {file name: bytes}, after every consistency and privacy check."""
    raw = {name: (run / name).read_bytes() for name in ('events.jsonl', 'milestones.json', 'status.json',
                                                         'run-config.json', 'listing.txt', 'policy-snapshots.json')}
    for name, expected in (('events.sha256', hashlib.sha256(raw['events.jsonl']).hexdigest()),
                           ('events.bytes', str(len(raw['events.jsonl'])))):
        if (run / name).is_file() and (run / name).read_text().split()[0] != expected:
            raise ValueError(f'events.jsonl differs from the cluster copy\'s {name}')
    events = lines(raw['events.jsonl'])
    train = train_rows(events)
    last = train[-1]['step']
    status, config = json.loads(raw['status.json']), json.loads(raw['run-config.json'])
    if status['step'] != last or status.get('result', {}).get('step') != last:
        raise ValueError('status.json does not name the last logged update')
    if (config['entropy'] != 0 or config['policy'] != 'direct REINFORCE' or config['weights_every'] != EVERY
            or config['full_restart_every'] != FULL_EVERY or not config['reward'].startswith('paired gap')):
        raise ValueError('The run settings are not those of the gap-reward run')
    manifests = {int(path.parent.name.removeprefix('step-')): path.read_bytes()
                 for path in sorted(manifests_dir.glob('step-*/manifest.json'))}
    step_receipts, other_receipts = {}, []
    for path in sorted(receipts_dir.glob('*.json')):
        receipt = json.loads(path.read_text())
        if re.fullmatch(r'step-\d{6}', str(receipt.get('item'))):
            if receipt['step'] in step_receipts:
                raise ValueError(f'Two receipts for step {receipt["step"]}')
            step_receipts[receipt['step']] = receipt
        else:
            other_receipts.append(receipt)
    checkpoints = checkpoint_rows(manifests, step_receipts, last)
    steps = [row['step'] for row in checkpoints]
    sections = listing(raw['listing.txt'].decode())
    folders = sorted(name for name, entry in sections['.'].items() if entry['folder'] and name.startswith('step-'))
    if folders != [f'step-{step:06d}' for step in steps]:
        raise ValueError('The run folder listing and the manifests name different step folders')
    for name in ('events.jsonl', 'milestones.json', 'status.json', 'run-config.json'):
        if sections['.'][name]['bytes'] != len(raw[name]):
            raise ValueError(f'The copied {name} differs in size from the run folder\'s')
    patch, sums = (setup / 'online-regret.patch').read_bytes(), (setup / 'online-regret.sha256').read_bytes()
    setup_texts = {path.name: path.read_text() for path in sorted(setup.iterdir()) if path.is_file()}
    sacct_texts = [Path(path).read_text() for path in sacct]
    names = account_names([raw['listing.txt'].decode(), *setup_texts.values(), *sacct_texts,
                           Path(hyakusage).read_text() if hyakusage else ''], extra_names)
    jobs_data = jobs(sacct, hyakusage)
    jobs_data['utc_offset_hours'] = utc_offset(jobs_data, events)
    submissions = [json.loads(line) for line in setup_texts.get('submissions-regret-run.jsonl', '').splitlines() if line.strip()]
    resumes = [json.loads(line) for line in setup_texts.get('resume-regret-run.jsonl', '').splitlines() if line.strip()]
    run_job = next(row for row in jobs_data['jobs'] if row['job'] == RUN_JOB)
    end = datetime.fromisoformat(run_job['end'])
    offset = timedelta(hours=jobs_data['utc_offset_hours'])
    limit = datetime.fromisoformat(run_job['start']) + timedelta(seconds=seconds(run_job['timelimit']))
    stamps = [(row['step'], datetime.fromisoformat(row['at_utc']).replace(tzinfo=None) + offset) for row in train]
    resume_times = [datetime.fromisoformat(row['at_utc'].replace('Z', '+00:00')).replace(tzinfo=None) + offset
                    for row in resumes]
    ending = dict(
        RECORDED_ENDING, limit=limit.isoformat(timespec='seconds'),
        signal_due=(limit - timedelta(seconds=RECORDED_ENDING['signal_lead_seconds'])).isoformat(timespec='seconds'),
        seconds_past_limit=int((end - limit).total_seconds()),
        status_stage=status['stage'], status_step=status['step'], last_update=last,
        last_updates=[dict(step=step, logged=stamp.isoformat(timespec='seconds')) for step, stamp in stamps[-8:]],
        updates_logged_after_job_end=sum(stamp > end for _, stamp in stamps),
        first_update_logged=stamps[0][1].isoformat(timespec='seconds'),
        start_up_logged=(datetime.fromisoformat(events[0]['at_utc']).replace(tzinfo=None) + offset).isoformat(timespec='seconds'),
        job_state=run_job['state'], job_end=run_job['end'], batch=run_job.get('batch'),
        stopped_or_complete_row=any(row.get('stage') in ('stopped', 'complete') for row in events),
        unfinished_save=unfinished_save(sections, manifests),
        resume=dict(check_runs=len(resumes), submitted=[row['job'] for row in resumes if row.get('job')],
                    modes=sorted({row.get('mode') for row in resumes}),
                    refused=sum(1 for row in resumes if row.get('refused')),
                    first=min(resume_times).isoformat(timespec='seconds') if resumes else None,
                    last=max(resume_times).isoformat(timespec='seconds') if resumes else None,
                    all_before_job_end=all(stamp < end for stamp in resume_times)),
        submissions=[dict(job=row['job'], submitted_utc=row['submitted_utc'], qos=row['qos'], time_limit=row['time_limit'],
                          resume=row['resume'], clone=row['clone']) for row in submissions])
    snapshots = json.loads(raw['policy-snapshots.json'])
    milestones = json.loads(raw['milestones.json'])
    rejected = [dict(step=row['step'], reason=item['reason'], settings=draw(item['settings']))
                for row in train for item in row['result']['rejected_settings']]
    for item in rejected:
        settings_row(item['settings'])
    # Every input is named by its path relative to the folder that holds them all, so that each name is unique.
    folders = [run, receipts_dir, manifests_dir, setup, *(Path(path).parent for path in sacct)]
    base = Path(os.path.commonpath([str(Path(folder).resolve()) for folder in folders
                                    + ([Path(hyakusage).parent] if hyakusage else [])]))
    named = lambda path: Path(path).resolve().relative_to(base).as_posix()
    inputs = [file_record(named(run / name), data) for name, data in sorted(raw.items())]
    inputs += [file_record(named(manifests_dir / f'step-{step:06d}/manifest.json'), data)
               for step, data in sorted(manifests.items())]
    inputs += [file_record(named(path), path.read_bytes()) for path in sorted(receipts_dir.glob('*.json'))]
    inputs += [file_record(named(path), path.read_bytes()) for path in sorted(setup.iterdir()) if path.is_file()]
    inputs += [file_record(named(path), Path(path).read_bytes()) for path in sacct]
    if hyakusage:
        inputs.append(file_record(named(hyakusage), Path(hyakusage).read_bytes()))
    if preliminary:
        inputs.append(file_record('docs/online-tokenizer-handoff/preliminary-results.json', Path(preliminary).read_bytes()))
    source = dict(
        provenance=PROVENANCE, run_config=config, patch=patch_facts(patch, sums),
        packages=packages(setup_texts.get('pip-freeze-regret-run.txt', '')),
        events=dict(bytes=len(raw['events.jsonl']), sha256=hashlib.sha256(raw['events.jsonl']).hexdigest(),
                    rows=len(events), train_rows=len(train),
                    other_stages=sorted({row['stage'] for row in events if row['stage'] != 'train'})),
        train_checks=dict(updates=len(train), first=train[0]['step'], last=last, valid_examples=128,
                          maximum_positions=max(row['result']['maximum_positions'] for row in train),
                          rejected_draws=len(rejected), advantage=baseline_check(train),
                          bpb_equals_nats_over_scored_bytes=True),
        milestones=dict(count=len(milestones), steps=sorted(entry['prefix'] for entry in milestones),
                        planned=config['milestones']),
        ending=ending, inputs=inputs)
    outputs = {
        'updates.csv.gz': csv_bytes(update_rows(train), columns(), compress=True),
        'rejected.json': json_bytes(rejected),
        'milestones.json': json_bytes(milestone_rows(milestones, train)),
        'policy.json': json_bytes(policy(snapshots, steps)),
        'checkpoints.csv': csv_bytes(checkpoints, CHECKPOINT_FIELDS),
        'receipts.json': json_bytes(receipt_summary(step_receipts, other_receipts,
                                                    {name: raw[name] for name in RECORD_FILES})),
        'jobs.json': json_bytes(jobs_data),
        'source.json': json_bytes(mask(source, names))}
    if preliminary:
        written = json.loads(Path(preliminary).read_text())
        outputs['pilot.json'] = json_bytes({key: written[key] for key in ('frozen_direct_policy', 'dropout_check')})
    outputs = {name: (data if name.endswith('.gz') else mask(data.decode(), names).encode())
               for name, data in outputs.items()}
    refuse_private(outputs, names)
    return outputs, dict(updates=len(train), checkpoints=len(checkpoints),
                         published=sum(row['published'] == 'yes' for row in checkpoints), rejected_draws=len(rejected),
                         milestones=len(milestones), names_masked=len(names))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True,
                        help='Copied run records: events.jsonl, milestones.json, status.json, run-config.json, '
                             'listing.txt, policy-snapshots.json (and events.sha256, events.bytes)')
    parser.add_argument('--receipts', type=Path, required=True, help='Folder of upload receipts (*.json), any number')
    parser.add_argument('--manifests', type=Path, required=True, help='Folder of step-NNNNNN/manifest.json')
    parser.add_argument('--setup', type=Path, required=True,
                        help='Reward patch and checksums, submit and resume records, package list, uploader log')
    parser.add_argument('--sacct', type=Path, nargs='+', required=True,
                        help='sacct -P files with the seven jobs (job rows, and batch steps for the end state)')
    parser.add_argument('--hyakusage', type=Path, help='hyakusage output for the stf account')
    parser.add_argument('--preliminary', type=Path,
                        help='docs/online-tokenizer-handoff/preliminary-results.json of the code as run (384350b)')
    parser.add_argument('--private', action='append', default=[], help='Another string that must never be written')
    parser.add_argument('--out', type=Path, default=OUT, help='Output folder (default reports/online-tokenizer-regret-20k/data)')
    args = parser.parse_args()
    outputs, summary = build(args.run, args.receipts, args.manifests, args.setup, args.sacct, args.hyakusage,
                             args.preliminary, args.private)
    write(args.out, outputs)
    print(json.dumps(dict(summary, files={name: len(data) for name, data in sorted(outputs.items())})))


if __name__ == '__main__':
    main()
