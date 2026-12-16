"""One regret reading inside a live training process, done the pilot's way.

    regret(K) = held-back loss before tuning  -  held-back loss after K tuning steps

The tuning runs on a throwaway copy of the hypernetwork, on one tokenizer, with the
language model frozen (hyak/paired-pilot/tune_probe.py measured exactly this, one
process per checkpoint). Here "copy" means: remember the live hypernetwork's
weights, give a second optimizer private clones of its AdamW moments, tune the
live module in place, then put the weights back. The training run's own
optimizer, its moments, its gradients and its random streams end exactly as they
started, so the run's next update is the one it would have made anyway.

The CPU work (pairing text with the tokenizer) runs in one worker thread while
the GPU tunes. The held-back text is scored after tuning: the language model does
not change, so the "before" table can wait for it.

Nothing upstream is edited: the tuning step is the upstream JointScorer.update.

In a live run, measure before the run's update and only when no other thread is
pairing text: the launcher starts preparing the next update in a worker thread
from inside its update, and a tokenizer must not be used from two threads at once.
Wait for that preparation to finish first (the pilot did the same before a read-out).
"""

from contextlib import contextmanager, nullcontext
import copy
import hashlib
import math
import queue
import threading
import time

import torch


def clone_hypernetwork_moments(optimizer_state, groups=2):
    """A private copy of the AdamW state of the first `groups` parameter groups.

    The joint optimizer has four groups in this order: hypernetwork matrices,
    hypernetwork biases and norms, LM matrices, LM biases and norms. Parameter ids
    in a state are positions across all groups, so the first two groups keep their
    ids. Every tensor is cloned: an optimizer loading a state may keep the very
    tensors it is given, and the specialist must never write into the run's moments.
    """
    kept = optimizer_state['param_groups'][:groups]
    if len(kept) != groups:
        raise ValueError('The optimizer state has too few parameter groups')
    ids = [index for group in kept for index in group['params']]
    if ids != list(range(len(ids))):
        raise ValueError('Hypernetwork parameter ids are not the first positions of the optimizer state')
    state = {}
    for index in ids:
        if index in optimizer_state['state']:
            state[index] = {name: value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value)
                            for name, value in optimizer_state['state'][index].items()}
    return dict(state=state, param_groups=copy.deepcopy(kept))


def fingerprint(tensors):
    """Two float64 sums per tensor: any change to a weight or a moment shows."""
    with torch.no_grad():
        return [(float(value.detach().double().sum()), float(value.detach().double().square().sum()))
                for value in tensors]


def random_state():
    return torch.get_rng_state(), (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_random_state(state):
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state_all(state[1])


def same_random_state(first, second):
    if not torch.equal(first[0], second[0]) or (first[1] is None) != (second[1] is None):
        return False
    return first[1] is None or (len(first[1]) == len(second[1])
                                and all(torch.equal(a, b) for a, b in zip(first[1], second[1])))


AUTOCAST_DEVICES = ('cuda',)        # where bf16 autocast is used, as in training


def mixed_precision(device, wanted=True):
    """bf16 autocast as the trainer uses it, or nothing when `wanted` is false or the device has none."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=wanted and device.type in AUTOCAST_DEVICES)


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def reset_peak(device):
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()


def peak_memory(device):
    if device.type != 'cuda':
        return dict(allocated_gib=0., reserved_gib=0.)
    return dict(allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                reserved_gib=torch.cuda.max_memory_reserved() / 2**30)


@contextmanager
def throwaway_copy(hn, make_groups, student_optimizer, seed, also_clear=(), fused=True, record=None):
    """Tune the live hypernetwork as a throwaway copy; afterwards everything is as before.

    Yields an AdamW optimizer over the hypernetwork only, holding clones of the
    run's moments for it. On exit the hypernetwork's weights are put back, every
    gradient (the hypernetwork's and those of `also_clear`, the LM's parameters) is
    dropped, and the random streams are where they were. `student_optimizer` is the
    run's live optimizer or a saved state of it; it is only read.
    """
    record = {} if record is None else record
    began = time.monotonic()
    saved_state = student_optimizer.state_dict() if hasattr(student_optimizer, 'state_dict') else student_optimizer
    weights = {name: value.detach().clone() for name, value in hn.state_dict().items()}
    was_training = hn.training
    groups = make_groups(hn, 0.)
    optimizer = torch.optim.AdamW(groups, betas=(.9, .95), eps=1e-8, fused=fused)
    optimizer.load_state_dict(clone_hypernetwork_moments(saved_state, len(groups)))
    moments = sum(value.numel() * value.element_size() for state in optimizer.state.values()
                  for value in state.values() if torch.is_tensor(value))
    record.update(copy_seconds=time.monotonic() - began,
                  copied_gib=(sum(v.numel() * v.element_size() for v in weights.values()) + moments) / 2**30)
    streams = random_state()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        yield optimizer
    finally:
        began = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        hn.load_state_dict(weights)
        for parameter in also_clear:
            parameter.grad = None
        hn.train(was_training)
        set_random_state(streams)
        del optimizer, weights
        record['restore_seconds'] = time.monotonic() - began


class Feeder:
    """Pair text with the tokenizer in one worker thread, in the order the GPU needs it.

    Order: the first `first` tuning batches, then the held-back text, then tuning
    batches up to `total`. One thread, because a tokenizer must not be used from two
    threads at once. A tuning batch the tokenizer rejects too often is skipped and
    the next one takes its place, as in the pilot.
    """

    def __init__(self, make_batch, pair_evaluation, tuning, first, total):
        if not 0 < first <= total:
            raise ValueError('Expected 0 < first <= total')
        self.skipped = 0
        self.seconds = dict(tuning=0., evaluation=None)
        self._batches = queue.Queue()
        self._evaluation = None
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._error = None
        self._thread = threading.Thread(target=self._run, args=(make_batch, pair_evaluation, list(tuning), first, total),
                                        daemon=True)
        self._thread.start()

    def _run(self, make_batch, pair_evaluation, tuning, first, total):
        cursor = produced = 0
        paired = False
        try:
            for target in (first, total):
                while produced < target and not self._stop.is_set():
                    if cursor >= len(tuning):
                        raise ValueError('Ran out of spare tuning batches')
                    index, cursor = cursor, cursor + 1
                    began = time.monotonic()
                    try:
                        batch = make_batch(tuning[index])
                    except ValueError as exc:
                        if 'rejection limit' not in str(exc):
                            raise
                        batch = None
                    self.seconds['tuning'] += time.monotonic() - began
                    if batch is None:
                        self.skipped += 1
                    else:
                        produced += 1
                        self._batches.put((index, batch))
                if not paired and not self._stop.is_set():
                    paired = True
                    began = time.monotonic()
                    self._evaluation = pair_evaluation()
                    self.seconds['evaluation'] = time.monotonic() - began
                    self._ready.set()
        except BaseException as exc:          # handed to the thread that asks for the result
            self._error = exc
        finally:
            self._ready.set()
            self._batches.put(None)

    def next_batch(self):
        """(position in the tuning list, batch); waits for the worker if it is behind."""
        item = self._batches.get()
        if item is None:
            self._batches.put(None)
            error, self._error = self._error, None
            raise error or ValueError('No tuning batch is left')
        return item

    def evaluation(self):
        self._ready.wait()
        if self._evaluation is None:
            error, self._error = self._error, None
            raise error or ValueError('The held-back text was not paired')
        return self._evaluation

    def close(self, quiet=False):
        """Stop the worker. Unless `quiet`, raises an error of the worker that nobody has seen yet."""
        self._stop.set()
        self._thread.join()
        if self._error is not None and not quiet:
            error, self._error = self._error, None
            raise error


def build_tokenizer(scorer, trainer, canonical, settings):
    """Build one tokenizer with the generator, exactly as the trainer prepares it."""
    sample = scorer.generator.sample(**settings)
    if (len(sample.vocabulary) != settings['vocab_size'] or sum(sample.bucket_quotas.values()) != 200_000_000
            or not 0 <= 200_000_000 - sample.bytes_used <= 3 * len(sample.bucket_quotas)):
        raise ValueError('Unexpected realized vocabulary or byte budget')
    native, forms, priors, truncated = sample.training_inputs(canonical, scorer.fallback, trainer.build_surface_forms)
    return dict(native=native, forms=forms, priors=priors, truncated=int(truncated),
                sha256=hashlib.sha256(native.to_str().encode()).hexdigest(),
                quotas=dict(sample.bucket_quotas), used_bytes=int(sample.bytes_used))


def pooled_bpb(nats, sizes):
    return math.fsum(nats) / (math.log(2) * sum(sizes))


def score_examples(scorer, trainer, table, examples):
    """Per-example continuation loss in nats, dropout off (call inside scorer.inference()). The pilot's reading.

    The reading is a bf16 reading whatever the table's precision: the upstream microbatch casts every
    table row to bf16 and the LM runs in bf16. Two tables that differ in the last fp32 bit can therefore
    read differently by a whole bf16 rounding, so two readings are never compared to fp32 exactness.
    """
    from torch.nn import functional as F
    device = scorer.source.device
    totals = []
    for start in range(0, len(examples), 32):
        micro = examples[start:start + 32]
        embeds, mask, labels, positions = trainer.make_lm_microbatch(micro, table, scorer.source, device)
        with mixed_precision(device):                           # the LM in bf16, as the pilot read it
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


def generated_table(scorer, forms, priors, skip=None, autocast=True):
    """The embedding table for one tokenizer, dropout off (call inside scorer.inference()).

    Returns (table, record); the record is the padding skip's count of positions, or None.
    """
    device = scorer.source.device
    with (skip(scorer.hn) if skip else nullcontext()) as record:
        with mixed_precision(device, autocast):
            table, extra, _ = scorer.hn(forms, priors, scorer.source, None, deterministic=True)
    if extra is not None or table.shape != (len(forms), scorer.source.shape[1]) or not torch.isfinite(table).all():
        raise ValueError('Invalid embedding table')
    return table, record


def measure(scorer, trainer, tokenizer, forms, priors, *, make_batch, pair_evaluation, tuning, student_optimizer,
            student_step, seed, lm_parameters, readouts=(10, 25), stop_drop=None, skip=None, keep_losses=False,
            fused=True):
    """One regret reading on `tokenizer` in the live process.

    readouts    tuning steps after which the held-back text is read, e.g. (10, 25)
    stop_drop   stop at the first read-out whose drop (in BPB) reaches this; None reads them all
    skip        padding_skip.padding_skip, or None for the upstream hypernetwork as it is
    make_batch(native, shared, forms, priors) and pair_evaluation(native) pair text on the CPU;
    pair_evaluation returns (examples, their sizes in bytes, how many windows were replaced).
    student_step is the number of updates the run has made; tuning step i uses the
    learning rate of update student_step + i, as the pilot did.
    """
    began = time.monotonic()
    device = scorer.source.device
    native = tokenizer['native']
    seconds = dict(steps=[], waited_for_batches=0., waited_for_evaluation=0., tables=[], scoring=[])
    readings, drops, steps, record = {}, {}, [], {}
    reset_peak(device)
    feeder = Feeder(lambda shared: make_batch(native, shared, forms, priors), lambda: pair_evaluation(native),
                    tuning, readouts[0], readouts[-1])
    try:
        mark = time.monotonic()
        with scorer.inference():
            before, counted = generated_table(scorer, forms, priors, skip)
        synchronize(device)
        seconds['tables'].append(time.monotonic() - mark)
        examples = sizes = losses = rejected = None
        with throwaway_copy(scorer.hn, trainer.make_optimizer_groups, student_optimizer, seed,
                            also_clear=lm_parameters, fused=fused, record=record) as optimizer:
            done = 0
            for target in readouts:
                while done < target:
                    mark = time.monotonic()
                    index, batch = feeder.next_batch()
                    seconds['waited_for_batches'] += time.monotonic() - mark
                    mark = time.monotonic()
                    with (skip(scorer.hn) if skip else nullcontext()):
                        trained = scorer.update(batch, optimizer, student_step + done + 1)
                    for parameter in lm_parameters:           # computed for the 0.1 clip; the LM is never stepped
                        parameter.grad = None
                    seconds['steps'].append(time.monotonic() - mark)
                    steps.append(dict(step=done + 1, batch=index, transferred_nats=trained['transferred_nats'],
                                      gap_bpb=trained['gap_bpb'], lexical_loss=trained['lexical_loss'],
                                      gradient_norm=trained['gradient_norm'], hn_lr=trained['hn_lr'],
                                      paired_batch_sha256=batch[-1].get('paired_batch_sha256')))
                    del batch
                    done += 1
                mark = time.monotonic()
                with scorer.inference():
                    after, _ = generated_table(scorer, forms, priors, skip)
                    synchronize(device)
                    seconds['tables'].append(time.monotonic() - mark)
                    if examples is None:
                        mark = time.monotonic()
                        examples, sizes, rejected = feeder.evaluation()
                        seconds['waited_for_evaluation'] = time.monotonic() - mark
                        mark = time.monotonic()
                        losses = {'0': score_examples(scorer, trainer, before, examples)}
                        seconds['scoring'].append(time.monotonic() - mark)
                        readings['0'] = pooled_bpb(losses['0'], sizes)
                        del before
                    mark = time.monotonic()
                    losses[str(target)] = score_examples(scorer, trainer, after, examples)
                    seconds['scoring'].append(time.monotonic() - mark)
                    del after
                readings[str(target)] = pooled_bpb(losses[str(target)], sizes)
                drops[str(target)] = readings['0'] - readings[str(target)]
                if stop_drop is not None and drops[str(target)] >= stop_drop:
                    break
        stopped_at = done
    except BaseException:
        feeder.close(quiet=True)              # the error on its way out is the one to report
        raise
    # After an early stop the worker may have gone on pairing tuning batches nobody will use. A failure
    # there must not throw away a finished measurement, so it is noted, not raised.
    unused_text_error = None
    try:
        feeder.close()
    except Exception as exc:
        if stopped_at == readouts[-1]:
            raise
        unused_text_error = f'{type(exc).__name__}: {exc}'
    seconds.update(copy=record.get('copy_seconds'), restore=record.get('restore_seconds'),
                   cpu_tuning_batches=feeder.seconds['tuning'], cpu_evaluation=feeder.seconds['evaluation'],
                   total=time.monotonic() - began)
    result = dict(readings=readings, drops=drops, stopped_at=stopped_at, steps=steps, seconds=seconds,
                  examples=len(examples), rejected_examples=rejected, scored_bytes=sum(sizes),
                  skipped_tuning_batches=feeder.skipped, unused_text_error=unused_text_error,
                  copied_gib=record.get('copied_gib'),
                  groups=None if counted is None else counted.groups, memory=peak_memory(device))
    if keep_losses:
        result['losses_nats'] = losses
    return result
