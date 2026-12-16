"""Tune a copy of the hypernetwork on ONE tokenizer and read held-back loss along the way.

A measurement pilot for two candidate adversary rewards (plans/paired-regret-pilot.md):

    U    = loss(step 0) - loss(step 200)   the regular hypernetwork against a specialist
    J_n  = loss(step n) - loss(step 200)   n = 50 or 100, two later points of the same tuning

One unit = one tokenizer x one checkpoint x one seed:

  1. restore the checkpoint's hypernetwork weights and its own AdamW moments;
  2. rebuild the tokenizer exactly from the online run's logged settings and seed
     (the SHA-256 of the rebuilt tokenizer must equal the logged one);
  3. read the held-back loss with dropout off: the 156-passage panel and a fixed
     set of fresh training-style batches;
  4. train with the upstream update on batches that all use this tokenizer. Only
     the hypernetwork's optimizer steps, so the language model never changes. The
     language model's gradients are still computed, which keeps the 0.1 gradient
     clip exactly as in regular training;
  5. read the held-back loss again at the read-out steps.

The upstream trainer is imported, never modified. Each unit writes one JSON
file atomically, so a later job continues where an earlier one stopped.

python tune_probe.py --clone CLONE --inputs INPUT --checkpoint STEP_FOLDER \
    --checkpoint-name uniform20k --base-step 0 --stream-state STATE_PT \
    --plan plan.json --output RUN_FOLDER
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time


READOUTS = (0, 10, 25, 50, 100, 200)
STEPS = 200
EVAL_BATCHES = 16          # held-back training-style batches, shared by every unit
SPARE_BATCHES = 20         # tuning batches kept in reserve per seed
BANK_PER_BUCKET = 64       # replacement windows per bucket, drawn once and shared by every batch
ALL_SEEDS = (1, 2)         # text for both seeds is always drawn, so positions never depend on the job
CLAIM_SECONDS = 3600       # a claim older than this with no result is treated as abandoned
# Own-tokenizer BPB on the 156-passage panel, from the project owner's fixed-text evaluation of both checkpoints.
KNOWN_CANONICAL_BPB = dict(uniform20k=1.0203784439298842, online20k=0.9927123453882005)
KNOWN_BASE_STEP = dict(uniform20k=0, online20k=20000)


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix='.' + path.name + '-', delete=False) as handle:
        json.dump(value, handle, allow_nan=False)
        handle.write('\n')
        staged = Path(handle.name)
    staged.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def estimate_step_seconds(vocab_size):
    """Measured full update with the control pass on an H200 (online run): 0.85 s + 0.0443 s per 1,000 entries."""
    return 0.85 + 0.0443 * vocab_size / 1000


def estimate_unit_seconds(vocab_size, steps=STEPS, readouts=len(READOUTS)):
    """A little above the first measured run: 529 s at 37,039 entries (2.46 s per step, 3.8 s per read-out)."""
    return 45 + 1.04 * steps * estimate_step_seconds(vocab_size) + readouts * (1.5 + 0.06 * vocab_size / 1000)


def slice_optimizer_state(saved, groups=2):
    """Keep the first `groups` parameter groups of a saved AdamW state and their per-parameter moments.

    The upstream optimizer has four groups in this order: hypernetwork matrices,
    hypernetwork biases and norms, LM matrices, LM biases and norms. Parameter
    ids in a saved state are positions across all groups, so the first two
    groups keep their ids.
    """
    kept = saved['param_groups'][:groups]
    if len(kept) != groups:
        raise ValueError('Saved optimizer has too few parameter groups')
    ids = [index for group in kept for index in group['params']]
    if ids != list(range(len(ids))):
        raise ValueError('Hypernetwork parameter ids are not the first positions of the saved optimizer')
    return dict(state={index: saved['state'][index] for index in ids if index in saved['state']},
                param_groups=copy.deepcopy(kept))


def unit_path(output, checkpoint_name, tokenizer_id, seed):
    return Path(output) / 'units' / checkpoint_name / tokenizer_id / f'seed-{seed}.json'


def failed_path(path):
    return Path(path).with_suffix('.failed.json')


def unit_order(plan, seeds, only=None):
    """Seed by seed, in the plan's tokenizer order: a partial run then covers every tokenizer once first."""
    wanted = None if not only else set(only)
    return [(row, seed) for seed in seeds for row in plan['tokenizers'] if wanted is None or row['id'] in wanted]


def claim(path, job, ttl=CLAIM_SECONDS, clock=time.time):
    """Take a unit for this job. False if it is done or another live job holds it."""
    path = Path(path)
    if path.exists():
        return False
    lock = path.with_suffix('.claim')
    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                age = clock() - lock.stat().st_mtime
            except FileNotFoundError:
                continue
            if age <= ttl:
                return False
            # abandoned by a job that died mid-unit: set it aside and take the unit
            try:
                lock.rename(lock.with_name(lock.name + f'.stale-{int(clock())}'))
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(handle, 'w') as stream:
            json.dump(dict(job=job, at_utc=now()), stream)
        return True
    return False


def release(path):
    Path(path).with_suffix('.claim').unlink(missing_ok=True)


class BucketView:
    """The text stream without the buckets whose unseen text has run out."""

    def __init__(self, corpus, excluded):
        kept = [(name, weight) for name, weight in zip(corpus.names, corpus.weights) if name not in excluded]
        self.names = [name for name, _ in kept]
        self.weights = [weight for _, weight in kept]
        self._corpus = corpus

    def next_text(self, name, chars=512, min_chars=64):
        return self._corpus.next_text(name, chars=chars, min_chars=min_chars)


class FrozenShared:
    """One shared batch of 128 text windows with a fixed bank of replacement windows.

    The upstream SharedBatch draws replacements from the live text stream, so
    what one tokenizer rejects would shift the text every later batch reads.
    Here every window is drawn in advance and nothing depends on the tokenizer.
    """

    def __init__(self, windows, bank, offset):
        self.windows = windows
        self.bank = bank
        self.offset = offset
        self.requests = 0

    def replacement(self, name, index):
        self.requests = max(self.requests, index + 1)
        rows = self.bank[name]
        return rows[(self.offset + index) % len(rows)]

    def digest(self):
        return hashlib.sha256(json.dumps([self.windows, self.offset]).encode()).hexdigest()


def build_text(shared_batch_class, corpus, steps=STEPS, seeds=ALL_SEEDS):
    """Draw every text window of the pilot in one fixed order: bank, evaluation, then each seed's tuning text.

    Buckets that have already wrapped around hold no unseen text and are left
    out. Returns the batches and a record of any bucket that wraps while drawing.
    """
    excluded = sorted(name for name in corpus.names if corpus.epochs[name] > 0)
    view = BucketView(corpus, excluded)
    start = dict(corpus.epochs)
    wrapped = {}

    def note(label):
        for name in corpus.names:
            if corpus.epochs[name] != start[name] and name not in wrapped:
                wrapped[name] = label

    counter = 0

    def draw_bank(label):
        bank = {name: [corpus.next_text(name, chars=2048)[:512] for _ in range(BANK_PER_BUCKET)] for name in view.names}
        note(label)
        return bank

    def draw(rng, bank, label):
        nonlocal counter
        shared = shared_batch_class(view, rng)
        counter += 1
        note(label)
        return FrozenShared(list(shared.windows), bank, 7 * counter)

    # The evaluation text and the tuning text never share a window: each has its own replacement bank.
    eval_bank = draw_bank('evaluation bank')
    eval_rng = random.Random(9002)
    evaluation = [draw(eval_rng, eval_bank, f'evaluation batch {index}') for index in range(EVAL_BATCHES)]
    tuning_bank = draw_bank('tuning bank')
    tuning = {}
    for seed in seeds:
        rng = random.Random(9100 + seed)
        tuning[seed] = [draw(rng, tuning_bank, f'seed {seed} tuning batch {index}')
                        for index in range(steps + SPARE_BATCHES)]
    return evaluation, tuning, dict(excluded_buckets=excluded, wrapped_while_drawing=wrapped)


def domain_mean_bpb(panel, nats):
    """Mean over the nine domains of the domain's bits per byte, as the held-out protocol defines it."""
    if len(panel) != len(nats):
        raise ValueError('One loss per panel passage is required')
    totals = {}
    for row, value in zip(panel, nats):
        entry = totals.setdefault(row['domain'], [0.0, 0])
        entry[0] += value
        entry[1] += row['continuation_bytes']
    per_domain = {name: total / (math.log(2) * size) for name, (total, size) in sorted(totals.items())}
    return sum(per_domain.values()) / len(per_domain), per_domain


def pooled_bpb(nats, sizes):
    return math.fsum(nats) / (math.log(2) * sum(sizes))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--clone', type=Path, required=True, help='Checkout of the online trainer (read only)')
    parser.add_argument('--inputs', type=Path, required=True, help='Verified input/ directory')
    parser.add_argument('--checkpoint', type=Path, required=True, help='Step folder with lm.pt, hypernet/ and optimizer.pt')
    parser.add_argument('--checkpoint-name', required=True, help='Label used in the output paths, e.g. uniform20k')
    parser.add_argument('--base-step', type=int, required=True,
                        help='Online updates already behind this checkpoint (0 for Uniform 20k, 20000 for the finished online run)')
    parser.add_argument('--stream-state', type=Path, required=True,
                        help='state.pt whose text position is past everything both checkpoints trained on')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', default='1,2')
    parser.add_argument('--only', default='', help='Comma-separated tokenizer ids')
    parser.add_argument('--max-units', type=int, default=10**6)
    parser.add_argument('--budget-seconds', type=float, default=3420, help='Stop starting units after this much time')
    parser.add_argument('--steps', type=int, default=STEPS)
    args = parser.parse_args()
    started = time.monotonic()
    job = os.environ.get('SLURM_JOB_ID', f'pid{os.getpid()}')
    seeds = [int(value) for value in args.seeds.split(',') if value]
    if not set(seeds) <= set(ALL_SEEDS):
        parser.error(f'--seeds must come from {ALL_SEEDS}')
    readouts = tuple(step for step in READOUTS if step <= args.steps)
    plan = json.loads(args.plan.read_text())
    order = unit_order(plan, seeds, [value for value in args.only.split(',') if value])
    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    def open_units():
        return [(row, seed) for row, seed in order
                if not unit_path(output, args.checkpoint_name, row['id'], seed).exists()
                and not failed_path(unit_path(output, args.checkpoint_name, row['id'], seed)).exists()]

    def event(stage, **fields):
        row = dict(at_utc=now(), stage=stage, job=job, checkpoint=args.checkpoint_name, **fields)
        with (output / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        print(json.dumps(row, allow_nan=False), flush=True)
        folder = output / 'units' / args.checkpoint_name
        done = sum(1 for path in folder.rglob('seed-?.json')) if folder.is_dir() else 0
        atomic_json(output / f'status-{args.checkpoint_name}.json',
                    dict(row, completed=done, total=len(plan['tokenizers']) * len(ALL_SEEDS), platform='Tillicum · H200',
                         workers=[] if stage in ('complete', 'stopped', 'failed') else [dict(id=job, state=stage)]))

    stop = output / 'STOP'
    if stop.exists():
        # an earlier job met a failure that needs a person; later jobs of the chain end at once and cost nothing
        event('stopped', note='STOP file present: ' + stop.read_text()[:300])
        return
    todo = open_units()
    if not todo:
        event('complete', note='every requested unit already has a result; nothing loaded')
        return
    event('loading', todo=len(todo), first_unit_estimate_seconds=round(estimate_unit_seconds(todo[0][0]['vocab_size'], args.steps)))

    clone = args.clone.resolve()
    os.chdir(clone)
    sys.path[:0] = [str(clone / 'scripts')]
    import torch
    import torch.nn.functional as F
    import run_online_tokenizer_training as launcher
    from natural_transfer import score_rows
    from online_reward_scoring import SharedBatch, digest, heldout_panel, paired_batch
    from online_tokenizer_training import JointScorer
    from run_raw_bpb_training import prepare_code

    torch.set_num_threads(1)
    if torch.__version__ != '2.15.0+cu132' or 'H200' not in torch.cuda.get_device_name():
        raise ValueError('Expected a Tillicum H200 and PyTorch 2.15.0+cu132, as in the runs being measured')
    if args.checkpoint_name in KNOWN_BASE_STEP and args.base_step != KNOWN_BASE_STEP[args.checkpoint_name]:
        raise ValueError('The base step does not belong to this checkpoint name')
    script_sha = sha256_file(Path(__file__).resolve())
    checkpoint = args.checkpoint.resolve()
    manifest = json.loads((checkpoint / 'manifest.json').read_text())
    needed = ('lm.pt', 'hypernet/config.json', 'hypernet/model.safetensors', 'optimizer.pt')
    receipt = output / f'checkpoint-{args.checkpoint_name}.json'
    for name in needed:
        if (checkpoint / name).stat().st_size != manifest['files'][name]['bytes']:
            raise ValueError(f'Checkpoint file size differs from its manifest: {name}')
    if not receipt.exists():
        for name in needed:
            if sha256_file(checkpoint / name) != manifest['files'][name]['sha256']:
                raise ValueError(f'Checkpoint file differs from its manifest: {name}')
        atomic_json(receipt, dict(checkpoint=str(checkpoint), manifest_step=manifest.get('step'),
                                  manifest_kind=manifest.get('kind'), verified_utc=now(),
                                  files={name: manifest['files'][name] for name in needed}))

    from transformers import AutoTokenizer
    canonical = AutoTokenizer.from_pretrained(args.inputs / 'model', local_files_only=True)
    panel = heldout_panel(args.inputs, canonical, launcher.PANEL_REPLAY)
    code = prepare_code(output.parent)
    trainer = launcher.load_trainer(code)
    scorer = JointScorer(trainer, args.inputs, checkpoint, json.loads((args.inputs / 'recipe.json').read_text()))
    lm_parameters = [p for p in scorer.lm.parameters() if p.requires_grad]

    # The hypernetwork's own AdamW moments, taken from the checkpoint's joint optimizer state.
    optimizer = torch.optim.AdamW(trainer.make_optimizer_groups(scorer.hn, 0.), betas=(.9, .95), eps=1e-8, fused=True)
    saved = torch.load(checkpoint / 'optimizer.pt', map_location='cpu', weights_only=True, mmap=True)
    if len(saved['param_groups']) != 4:
        raise ValueError('Expected the four-group joint optimizer state')
    optimizer.load_state_dict(slice_optimizer_state(saved))
    del saved
    unused = {scorer.hn.model.word_embeddings.weight, scorer.hn.model.lang_embedding.weight}
    with_moments = 0
    for group in optimizer.param_groups:
        for parameter in group['params']:
            state = optimizer.state.get(parameter)
            if state is None and any(parameter is other for other in unused):
                continue
            if state is None or any(state[name].shape != parameter.shape for name in ('exp_avg', 'exp_avg_sq')):
                raise ValueError('AdamW state does not match the hypernetwork parameters')
            with_moments += 1
    pristine_optimizer = copy.deepcopy(optimizer.state_dict())
    pristine_weights = {name: value.detach().clone() for name, value in scorer.hn.state_dict().items()}

    def weights_fingerprint():
        with torch.no_grad():
            return [float(value.detach().double().sum()) for value in scorer.hn.state_dict().values()]

    def moments_fingerprint():
        with torch.no_grad():
            return [float(optimizer.state[parameter][name].double().sum())
                    for group in optimizer.param_groups for parameter in group['params']
                    if parameter in optimizer.state for name in ('step', 'exp_avg', 'exp_avg_sq')]

    start_weights, start_moments = weights_fingerprint(), moments_fingerprint()

    def lm_fingerprint():
        with torch.no_grad():
            return [float(value.detach().double().sum()) for value in scorer.lm.state_dict().values()
                    if value.is_floating_point()] + [float(scorer.source.detach().double().sum())]

    lm_before = lm_fingerprint()

    stream_state = torch.load(args.stream_state, map_location='cpu', weights_only=True)
    corpus = trainer.BalancedTextStream(args.inputs / 'recipe.json', args.inputs / 'corpus', stream_state['corpus'])
    evaluation, tuning, text = build_text(SharedBatch, corpus, args.steps)
    corpus.close()
    text.update(stream_state_step=int(stream_state['step']), stream_state=str(args.stream_state),
                bank_sha256=[hashlib.sha256(json.dumps(sorted(batches[0].bank.items())).encode()).hexdigest()
                             for batches in (evaluation, tuning[ALL_SEEDS[0]])],
                evaluation_sha256=hashlib.sha256(''.join(b.digest() for b in evaluation).encode()).hexdigest(),
                tuning_sha256={str(seed): hashlib.sha256(''.join(b.digest() for b in batches).encode()).hexdigest()
                               for seed, batches in tuning.items()})

    identity = dict(checkpoint=str(checkpoint), manifest_sha256=sha256_file(checkpoint / 'manifest.json'),
                    base_step=args.base_step, steps=args.steps, stream_state=str(args.stream_state),
                    plan_sha256=sha256_file(args.plan), evaluation_sha256=text['evaluation_sha256'],
                    tuning_sha256=text['tuning_sha256'], bank_sha256=text['bank_sha256'],
                    excluded_buckets=text['excluded_buckets'])
    identity_file = output / f'identity-{args.checkpoint_name}.json'
    if identity_file.exists():
        if json.loads(identity_file.read_text()) != identity:
            raise ValueError(f'This job does not match the run recorded in {identity_file.name}')
    else:
        atomic_json(identity_file, identity)

    def score_examples(table, examples):
        """Per-example continuation loss in nats, dropout off (call inside scorer.inference())."""
        totals = []
        for start in range(0, len(examples), 32):
            micro = examples[start:start + 32]
            embeds, mask, labels, positions = trainer.make_lm_microbatch(micro, table, scorer.source, 'cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = scorer.lm(inputs_embeds=embeds, attention_mask=mask, position_ids=positions,
                                use_cache=False, labels=labels)
            gold = labels[:, 1:]
            logits = out.logits[:, :-1].float()
            nats = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), gold.reshape(-1),
                                   ignore_index=-100, reduction='none').reshape(gold.shape)
            valid = gold != -100
            if valid.sum(1).tolist() != [len(row[1]) for row in micro]:
                raise ValueError('Scored token count changed')
            if abs(float(nats[valid].mean()) - float(out.loss)) > 1e-4:
                raise ValueError('Per-token losses disagree with the model loss')
            totals.extend((nats * valid).sum(1).double().cpu().tolist())
            del embeds, mask, labels, positions, out, logits, nats
        return totals

    with scorer.inference():
        panel_canonical = [math.fsum(row) for row in score_rows(scorer.lm, scorer.source, scorer.source, panel)]
    panel_sizes = [row['continuation_bytes'] for row in panel]
    canonical_panel_bpb = domain_mean_bpb(panel, panel_canonical)[0]
    known = KNOWN_CANONICAL_BPB.get(args.checkpoint_name)
    if known is not None and abs(canonical_panel_bpb - known) > 1e-4:
        (output / 'STOP').write_text(f'{now()} job {job}: own-tokenizer BPB {canonical_panel_bpb} is not the known '
                                     f'{known} for {args.checkpoint_name}\n')
        raise ValueError('The checkpoint does not score like the one its name says it is')
    atomic_json(output / f'panel-{args.checkpoint_name}.json',
                dict(ids=[row['id'] for row in panel], domains=[row['domain'] for row in panel],
                     continuation_bytes=panel_sizes, canonical_nats=panel_canonical,
                     canonical_bpb=canonical_panel_bpb, text=text, script_sha256=script_sha,
                     evaluation_buckets=[name for shared in evaluation for name, _ in shared.windows],
                     torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                     hypernetwork_parameters_with_moments=with_moments))
    event('ready', seconds=round(time.monotonic() - started, 1), text=text, canonical_bpb=canonical_panel_bpb)

    def make_batch(native, shared, forms, priors):
        examples, controls, proofs, rejected, prefix_bytes = paired_batch(trainer, canonical, native, shared)
        metrics = dict(valid_examples=len(examples), rejected_examples=rejected,
                       scored_bytes=sum(row[2] for row in examples), scored_tokens=sum(len(row[1]) for row in examples),
                       total_prefix_bytes=sum(prefix_bytes),
                       maximum_positions=max(row['maximum_positions'] for row in proofs),
                       paired_batch_sha256=digest(proofs))
        return examples, controls, forms, priors, metrics

    def run_unit(row, seed):
        began = time.monotonic()
        settings = row['settings']
        torch.manual_seed(100_000 * seed + int(row['update']))
        torch.cuda.manual_seed_all(100_000 * seed + int(row['update']))
        scorer.hn.load_state_dict(pristine_weights)
        optimizer.load_state_dict(copy.deepcopy(pristine_optimizer))
        if weights_fingerprint() != start_weights or moments_fingerprint() != start_moments:
            raise ValueError('The hypernetwork or its AdamW moments were not restored to the checkpoint')
        optimizer.zero_grad(set_to_none=True)
        for parameter in lm_parameters:
            parameter.grad = None
        torch.cuda.reset_peak_memory_stats()
        for shared in evaluation + tuning[seed]:
            shared.requests = 0
        phase = {}

        t_build = time.monotonic()
        sample = scorer.generator.sample(**settings)
        if (len(sample.vocabulary) != settings['vocab_size'] or sum(sample.bucket_quotas.values()) != 200_000_000
                or not 0 <= 200_000_000 - sample.bytes_used <= 3 * len(sample.bucket_quotas)):
            raise ValueError('Unexpected realized vocabulary or byte budget')
        native, forms_array, priors_array, truncated = sample.training_inputs(
            canonical, scorer.fallback, trainer.build_surface_forms)
        tokenizer_sha = hashlib.sha256(native.to_str().encode()).hexdigest()
        if row.get('tokenizer_sha256') and tokenizer_sha != row['tokenizer_sha256']:
            raise ValueError(f'Rebuilt tokenizer differs from the logged one: {row["id"]}')
        forms = torch.as_tensor(forms_array, device='cuda', dtype=torch.long)
        priors = torch.as_tensor(priors_array, device='cuda')
        phase['build_tokenizer'] = round(time.monotonic() - t_build, 2)
        prefix_tokens, panel_problem = [], None
        for passage in panel:
            ids = native.encode(passage['prefix'], add_special_tokens=False).ids
            if (not ids or len(ids) > 95 or {0, 1}.intersection(ids)
                    or native.decode(ids, skip_special_tokens=False) != passage['prefix']):
                panel_problem = f'Invalid generated-tokenizer prefix for {passage["id"]}'
                break
            prefix_tokens.append(len(ids))
        if panel_problem and (row.get('expected_gap') or {}).get(args.checkpoint_name) is not None:
            raise ValueError(panel_problem)      # this tokenizer has a published score on the whole panel

        t_pair = time.monotonic()
        eval_examples, eval_controls, eval_rejected = [], [], 0
        for shared in evaluation:
            examples, controls, _, rejected, _ = paired_batch(trainer, canonical, native, shared)
            eval_examples += examples
            eval_controls += controls
            eval_rejected += rejected
        eval_sizes = [example[2] for example in eval_examples]
        eval_tokens = [len(example[1]) for example in eval_examples]
        phase['pair_evaluation_text'] = round(time.monotonic() - t_pair, 2)
        readings = {}

        def moved():
            """How far the hypernetwork's weights are from the checkpoint's (L2 norm over all weights)."""
            with torch.no_grad():
                total = sum(float((value.detach().double() - pristine_weights[name].double()).pow(2).sum())
                            for name, value in scorer.hn.state_dict().items() if value.is_floating_point())
            return math.sqrt(total)

        def read_out(step):
            t0 = time.monotonic()
            canonical_eval = None
            with scorer.inference():
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    table, extra, _ = scorer.hn(forms, priors, scorer.source, None, deterministic=True)
                if (extra is not None or table.shape != (len(forms_array), scorer.source.shape[1])
                        or not torch.isfinite(table).all()):
                    raise ValueError('Invalid embedding table at a read-out')
                panel_nats = None if panel_problem else [
                    math.fsum(values) for values in score_rows(scorer.lm, table, scorer.source, panel, native)]
                eval_nats = score_examples(table, eval_examples)
                if step == 0:
                    canonical_eval = score_examples(scorer.source, eval_controls)
                del table
            readings[str(step)] = dict(panel_nats=panel_nats, eval_nats=eval_nats,
                                       panel_bpb=None if panel_problem else domain_mean_bpb(panel, panel_nats)[0],
                                       eval_bpb=pooled_bpb(eval_nats, eval_sizes), weights_moved=moved(),
                                       seconds=round(time.monotonic() - t0, 3))
            expected = (row.get('expected_gap') or {}).get(args.checkpoint_name)
            if step == 0 and expected is not None and not panel_problem:
                found = readings['0']['panel_bpb'] - canonical_panel_bpb
                if abs(found - expected) > 1e-4:
                    raise ValueError(f'Step-0 panel gap {found:.6f} is not the published {expected:.6f}')
            if step == 0:
                # the other seed of this tokenizer starts from the same weights, so its step-0 reading must be the same
                other = unit_path(output, args.checkpoint_name, row['id'], ALL_SEEDS[0] if seed != ALL_SEEDS[0] else ALL_SEEDS[1])
                if other.exists():
                    earlier = json.loads(other.read_text())['readings']['0']
                    for name in ('panel_bpb', 'eval_bpb'):
                        if (earlier[name] is None) != (readings['0'][name] is None) or (
                                earlier[name] is not None and abs(earlier[name] - readings['0'][name]) > 1e-4):
                            raise ValueError(f'Step-0 {name} differs from the other seed: the reset between runs leaked')
            return canonical_eval

        eval_canonical = read_out(0)
        steps, batches, cursor, skipped = [], tuning[seed], 0, 0

        def prepare(index):
            return make_batch(native, batches[index], forms, priors)

        with ThreadPoolExecutor(max_workers=1) as worker:
            pending = worker.submit(prepare, cursor)
            for step in range(1, args.steps + 1):
                t_wait = time.monotonic()
                while True:
                    if pending is None:
                        raise ValueError('Ran out of spare tuning batches')
                    try:
                        batch = pending.result()
                    except ValueError as exc:
                        if 'rejection limit' not in str(exc):
                            raise
                        skipped += 1
                        cursor += 1
                        if cursor >= len(batches):
                            raise ValueError('Ran out of spare tuning batches') from exc
                        pending = worker.submit(prepare, cursor)
                        continue
                    used = cursor
                    cursor += 1
                    pending = worker.submit(prepare, cursor) if cursor < len(batches) and step < args.steps else None
                    break
                waited = time.monotonic() - t_wait
                t0 = time.monotonic()
                trained = scorer.update(batch, optimizer, args.base_step + step)
                seconds = time.monotonic() - t0
                # The LM's gradients are still there, already scaled by the clip. Read their norm, then drop them.
                with torch.no_grad():
                    clipped = torch.stack([parameter.grad.detach().float().pow(2).sum()
                                           for parameter in lm_parameters if parameter.grad is not None]).sum().sqrt().item()
                for parameter in lm_parameters:
                    parameter.grad = None
                total_norm = trained['gradient_norm']
                lm_norm = clipped * (total_norm + 1e-6) / 0.1 if total_norm > 0.1 else clipped
                metrics = batch[-1]
                steps.append(dict(step=step, batch=used, seconds=round(seconds, 4), waited=round(waited, 4),
                                  lm_gradient_norm=lm_norm,
                                  hn_gradient_norm=math.sqrt(max(0.0, total_norm ** 2 - lm_norm ** 2)),
                                  paired_batch_sha256=metrics['paired_batch_sha256'],
                                  transferred_nats=trained['transferred_nats'], canonical_nats=trained['canonical_nats'],
                                  gap_bpb=trained['gap_bpb'], raw_bpb=trained['raw_bpb'],
                                  lexical_loss=trained['lexical_loss'], gradient_norm=trained['gradient_norm'],
                                  hn_lr=trained['hn_lr'], scored_bytes=metrics['scored_bytes'],
                                  scored_tokens=metrics['scored_tokens'], rejected_examples=metrics['rejected_examples']))
                del batch
                if step in readouts:
                    if pending is not None:
                        wait([pending])     # never tokenize in two threads at once
                    read_out(step)
        if lm_fingerprint() != lm_before:
            raise ValueError('The language model changed during tuning')
        last = str(readouts[-1])
        canonical_eval_bpb = pooled_bpb(eval_canonical, eval_sizes)
        count = len(eval_sizes)
        summary = dict(
            panel_gap_step0=None if panel_problem else readings['0']['panel_bpb'] - canonical_panel_bpb,
            eval_gap_step0=readings['0']['eval_bpb'] - canonical_eval_bpb,
            expected_panel_gap=(row.get('expected_gap') or {}).get(args.checkpoint_name),
            panel_drop=None if panel_problem else {key: readings[key]['panel_bpb'] - readings[last]['panel_bpb']
                                                   for key in readings},
            eval_drop={key: readings[key]['eval_bpb'] - readings[last]['eval_bpb'] for key in readings},
            eval_drop_nats_per_example={key: (math.fsum(readings[key]['eval_nats']) - math.fsum(readings[last]['eval_nats'])) / count
                                        for key in readings},
            mean_step_seconds=sum(r['seconds'] for r in steps[2:]) / max(1, len(steps) - 2),
            first_training_gap=sum(r['gap_bpb'] for r in steps[:10]) / min(10, len(steps)),
            last_training_gap=sum(r['gap_bpb'] for r in steps[-10:]) / min(10, len(steps)))
        return dict(unit=dict(tokenizer=row['id'], group=row.get('group'), checkpoint=args.checkpoint_name, seed=seed,
                              update=row['update'], base_step=args.base_step, steps=args.steps, readouts=list(readouts)),
                    job=job, finished_utc=now(), script_sha256=script_sha, checkpoint_path=str(checkpoint),
                    text_sha256=dict(evaluation=text['evaluation_sha256'], tuning=text['tuning_sha256'][str(seed)]),
                    phase_seconds=phase, settings=settings, tokenizer_sha256=tokenizer_sha,
                    vocab_size=settings['vocab_size'], truncated_forms=int(truncated),
                    panel=dict(prefix_tokens=prefix_tokens, canonical_bpb=canonical_panel_bpb, problem=panel_problem),
                    evaluation=dict(examples=count, bytes=eval_sizes, tokens=eval_tokens,
                                    canonical_nats=eval_canonical, canonical_bpb=canonical_eval_bpb,
                                    rejected_examples=eval_rejected),
                    readings=readings, steps=steps, summary=summary,
                    checks=dict(lm_unchanged=True, restored_to_checkpoint=True,
                                tokenizer_matches_log=bool(row.get('tokenizer_sha256')),
                                skipped_tuning_batches=skipped,
                                most_replacements_in_a_batch=max(shared.requests for shared in batches + evaluation)),
                    memory=dict(allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                                reserved_gib=torch.cuda.max_memory_reserved() / 2**30),
                    seconds=round(time.monotonic() - began, 1))

    done = failures = 0
    stage = 'complete'
    for row, seed in todo:
        if done >= args.max_units:
            stage = 'stopped'
            break
        path = unit_path(output, args.checkpoint_name, row['id'], seed)
        if path.exists() or failed_path(path).exists():
            continue
        need = estimate_unit_seconds(row['vocab_size'], args.steps)
        if time.monotonic() - started + need > args.budget_seconds:
            # too long for what is left of this job; a shorter run later in the list may still fit
            if stage != 'stopped':
                event('out_of_time', first_unit_left=row['id'], seed=seed, needs_seconds=round(need))
            stage = 'stopped'
            continue
        if not claim(path, job):
            continue
        event('unit_start', tokenizer=row['id'], seed=seed, vocab_size=row['vocab_size'], estimate_seconds=round(need))
        try:
            result = run_unit(row, seed)
        except Exception as exc:
            failures += 1
            error = f'{type(exc).__name__}: {exc}'
            atomic_json(failed_path(path), dict(job=job, at_utc=now(), tokenizer=row['id'], seed=seed, error=error))
            release(path)
            event('unit_failed', tokenizer=row['id'], seed=seed, error=error)
            if done == 0 or failures >= 2:
                # the first unit of a job failing, or two failures, means something is wrong with the job itself
                stop.write_text(f'{now()} job {job} {args.checkpoint_name} {row["id"]} seed {seed}: {error}\n')
                event('failed', error=error)
                raise
            continue
        atomic_json(path, result)
        release(path)
        done += 1
        event('unit_done', tokenizer=row['id'], seed=seed, seconds=result['seconds'], summary=result['summary'],
              memory=result['memory'], checks=result['checks'])
    remaining = len(open_units())
    event(stage if remaining else 'complete', units_done_by_this_job=done, units_failed_in_this_job=failures,
          units_remaining=remaining, seconds=round(time.monotonic() - started, 1))


if __name__ == '__main__':
    main()
