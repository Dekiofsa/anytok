"""Tests of the tuning-regret wrapper's measurement path with real torch (the kit's second test tier).

CPU only, no GPU and no cluster. The wrapper's Run (open_proof, measured, measure_pick, pilot_check) runs the
kit's real measure.py (the pinned copy of hyak/cheap-regret/measure.py) with the wrapper's own TorchOps
(checksums, bitwise comparisons, random streams) on the small stand-in of tests/cheap_regret_fakes.py: the real
upstream hypernetwork at a small size, a toy language model and the steps of the upstream update. The models
start in eval mode, as from_pretrained leaves the launcher's freshly loaded ones. Skipped, loudly, where torch
is not installed.
"""

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import re
import types

import pytest

torch = pytest.importorskip('torch', reason='SKIPPED, NOT TESTED: torch is not installed in this environment')
import numpy  # noqa: E402

import cheap_regret_fakes as fakes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / 'hyak' / 'online-tuning-regret'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wrapper = load(KIT / 'run_online_tuning_regret.py', 'tuning_regret_wrapper_torch_tier')
tr = wrapper.tr
meter = load(KIT / 'measure.py', 'tuning_regret_measure_torch_tier')
NAMES = dict(weights_equal='the hypernetwork\'s parameters or buffers', identity_equal='the identity of the trained tensors',
             moments_equal='the run optimizer\'s moments', language_model_equal='the language model',
             optimizer_settings_equal='the run optimizer\'s settings or learning rates',
             gradients_none='the gradients (all None)', torch_random_equal='the torch random streams',
             python_random_equal='Python\'s random stream', numpy_random_equal='NumPy\'s random stream',
             modes_equal='the train/eval modes')


class CpuOps(wrapper.TorchOps):
    def after_measurement(self):
        """On the cluster: empty the CUDA cache and reset the peaks. There is no CUDA here."""


def zett_rates(optimizer, position):
    """The trainer's set_learning_rates with the run's schedule (the stand-in's own rates are a toy)."""
    hn_lr, lm_lr = tr.zett_learning_rate(position), tr.zett_learning_rate(position, 1e-6)
    for group in optimizer.param_groups[:2]:
        group['lr'] = hn_lr
    for group in optimizer.param_groups[2:]:
        group['lr'] = lm_lr
    return hn_lr, lm_lr


class World:
    """A stand-in launcher state just before update 1: the joint AdamW with moments, the models as loaded."""

    def __init__(self, monkeypatch, eval_mode=True):
        torch.set_num_threads(1)
        monkeypatch.setattr(fakes.TRAINER, 'set_learning_rates', zett_rates)
        self.scorer = scorer = fakes.FakeScorer(monkeypatch)
        scorer.canonical, scorer.in_measurement = None, False
        self.optimizer = torch.optim.AdamW(fakes.make_optimizer_groups(scorer.hn, 0.) + fakes.make_optimizer_groups(scorer.lm, 0.),
                                           betas=(.9, .95), eps=1e-8, fused=False)
        warm = fakes.FakeSample(59, 3)
        forms, priors = torch.as_tensor(warm._forms, dtype=torch.long), torch.as_tensor(warm._priors)
        for index in range(2):                       # real AdamW moments, as Uniform's optimizer.pt has
            examples, controls, _, _, _ = fakes.paired_batch(None, None, warm._native, fakes.FakeShared('warm', index))
            metrics = dict(scored_bytes=sum(r[2] for r in examples), scored_tokens=sum(len(r[1]) for r in examples))
            scorer.update((examples, controls, forms, priors, metrics), self.optimizer, index + 1)
        if eval_mode:                                # from_pretrained leaves both models in eval mode
            scorer.hn.eval()
            scorer.lm.eval()
        evaluation, tuning = fakes.text()
        self.tuning = tuning[1]
        self.run = wrapper.Run(reference={}, online_text=[], wrapper_sha='w', module_sha='m', measure=meter,
                               scoring=fakes, ops=CpuOps())
        self.run.base_update = type(scorer).update
        self.run.evaluation = evaluation
        torch.manual_seed(42)                        # the launcher's seed before update 1

    def tokenizer(self, vocab_size=47, seed=5):
        sample = self.scorer.generator.sample(vocab_size=vocab_size, seed=seed)
        native, forms, priors, _ = sample.training_inputs(None, self.scorer.fallback, None)
        return native, torch.as_tensor(forms, dtype=torch.long), torch.as_tensor(priors)

    def measured(self, vocab_size=47, seed=5):
        native, forms, priors = self.tokenizer(vocab_size, seed)
        before = self.run.open_proof(self.scorer, self.optimizer, None)
        return self.run.measured(self.scorer, native, forms, priors, self.tuning, self.optimizer, before=before,
                                 student_step=0, seed=tr.dropout_seed(1), corpus=None, what='update 1')

    def plain_update(self):
        """The run's own update 1 on a fixed batch: its numbers and the hypernetwork's weights after it."""
        native, forms, priors = self.tokenizer(61, 9)
        examples, controls, _, _, _ = fakes.paired_batch(None, None, native, fakes.FakeShared('run', 1))
        metrics = dict(scored_bytes=sum(r[2] for r in examples), scored_tokens=sum(len(r[1]) for r in examples))
        result = self.scorer.update((examples, controls, forms, priors, metrics), self.optimizer, 1)
        return result, {name: value.detach().clone() for name, value in self.scorer.hn.state_dict().items()}


def bump(tensor):
    """Change the lowest bit of the tensor's first value."""
    with torch.no_grad():
        flat = tensor.data.view(-1)
        flat[0] = torch.nextafter(flat[0], torch.tensor(math.inf, dtype=flat.dtype))


def leaking(world, leak):
    def measure(*args, **kwargs):
        result = meter.measure(*args, **kwargs)
        leak(world)
        return result
    return types.SimpleNamespace(measure=measure, build_tokenizer=meter.build_tokenizer)


def first_hn(world):
    return next(p for p in world.scorer.hn.parameters() if p.requires_grad)


def first_lm(world):
    return next(p for p in world.scorer.lm.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------------------------------------
# The whole measurement path


def test_the_measurement_path_runs_end_to_end_from_models_in_eval_mode(monkeypatch):
    world = World(monkeypatch)
    assert (world.scorer.hn.training, world.scorer.lm.training) == (False, False)
    weights = {name: value.detach().clone() for name, value in world.scorer.hn.state_dict().items()}
    result, proof, counted, side = world.measured()
    checks = [key for key, value in proof.items() if isinstance(value, bool) and key != 'passed']
    assert set(checks) == set(NAMES) | {'run_text_equal', 'seed_stream_equal'}
    assert proof['passed'] and all(proof[key] for key in checks)
    assert proof['before_sha256'] == proof['after_sha256'] and proof['checksummed'] > proof['tensors'] > 0
    assert counted == result['stopped_at'] in tr.READOUTS and isinstance(side['held_back_paired_sha256'], str)
    assert all(torch.equal(value, weights[name]) for name, value in world.scorer.hn.state_dict().items())
    assert (world.scorer.hn.training, world.scorer.lm.training) == (True, True)
    # the proof's state taken with the models as loaded: the very first measurement of every process failed
    world = World(monkeypatch)
    monkeypatch.setattr(world.run, 'open_proof',
                        lambda scorer, optimizer, corpus: world.run.proof_before(scorer, optimizer, corpus))
    with pytest.raises(ValueError, match=re.escape('the train/eval modes not restored after the measurement at update 1')):
        world.measured()


def test_the_run_update_after_a_measurement_is_the_one_without_it(monkeypatch):
    """Weights, moments, random streams and modes are restored, so update 1 is bit for bit the plain one."""
    plain = World(monkeypatch)
    plain_result, plain_weights = plain.plain_update()
    measured = World(monkeypatch)
    measured.measured()
    result, weights = measured.plain_update()
    assert result == plain_result
    assert all(torch.equal(value, plain_weights[name]) for name, value in weights.items())


@pytest.mark.parametrize('check, leak', [
    ('weights_equal', lambda w: bump(first_hn(w))),
    ('identity_equal', lambda w: setattr(first_hn(w), 'data', first_hn(w).data.clone())),
    ('moments_equal', lambda w: bump(w.optimizer.state[first_hn(w)]['exp_avg'])),
    ('moments_equal', lambda w: w.optimizer.state[first_lm(w)]['step'].add_(1)),
    ('language_model_equal', lambda w: bump(first_lm(w))),
    ('language_model_equal', lambda w: bump(w.scorer.source)),
    ('optimizer_settings_equal', lambda w: w.optimizer.param_groups[0].update(lr=w.optimizer.param_groups[0]['lr'] + 1e-12)),
    ('optimizer_settings_equal', lambda w: w.optimizer.param_groups[3].update(weight_decay=0.5)),
    ('gradients_none', lambda w: setattr(first_lm(w), 'grad', torch.zeros_like(first_lm(w)))),
    ('torch_random_equal', lambda w: torch.rand(1)),
    ('python_random_equal', lambda w: random.random()),
    ('numpy_random_equal', lambda w: numpy.random.random()),
    ('modes_equal', lambda w: w.scorer.lm.eval()),
])
def test_one_deliberate_leak_per_proof_check(monkeypatch, check, leak):
    world = World(monkeypatch)
    world.run.measure_code = leaking(world, leak)
    with pytest.raises(ValueError) as caught:
        world.measured()
    assert str(caught.value).startswith(f'tuning regret: {NAMES[check]} not restored after the measurement at update 1')


# ---------------------------------------------------------------------------------------------------------
# The rebuild, inside the proof's window


def trained_batch(world, vocab_size=47, seed=5):
    settings = dict(vocab_size=vocab_size, seed=seed)
    sample = world.scorer.generator.sample(**settings)
    native, forms, priors, truncated = sample.training_inputs(None, world.scorer.fallback, None)
    metrics = dict(settings=settings, tokenizer_sha256=hashlib.sha256(native.to_str().encode()).hexdigest(),
                   actual_quotas=sample.bucket_quotas, used_bytes=sample.bytes_used, truncated_forms=truncated)
    return [], [], torch.as_tensor(forms, dtype=torch.long), torch.as_tensor(priors), metrics


class Reached(Exception):
    """The measurement got past the rebuild check to the tuning text."""


def test_a_rebuild_that_returns_another_tokenizer_is_refused(monkeypatch):
    world = World(monkeypatch)
    world.run.stream = types.SimpleNamespace(hand_out=lambda step: (_ for _ in ()).throw(Reached()))
    with pytest.raises(Reached):                                   # the same tokenizer passes every comparison
        world.run.measure_pick(world.scorer, trained_batch(world), world.optimizer, 1, 'toy', None)
    world.run.measure_code = types.SimpleNamespace(
        measure=meter.measure, build_tokenizer=lambda scorer, trainer, canonical, settings: meter.build_tokenizer(
            scorer, trainer, canonical, dict(settings, seed=settings['seed'] + 1)))
    with pytest.raises(ValueError, match='rebuilt from the settings of update 1 is not the trained one: '
                                         'sha_equal, forms_equal, priors_equal$'):
        world.run.measure_pick(world.scorer, trained_batch(world), world.optimizer, 1, 'toy', None)


def test_a_rebuild_that_draws_from_a_random_stream_fails_the_proof(monkeypatch):
    world = World(monkeypatch)
    world.run.stream = types.SimpleNamespace(hand_out=lambda step: world.tuning,
                                             consume=lambda *args: (_ for _ in ()).throw(Reached()))

    def drawing(scorer, trainer, canonical, settings):
        torch.rand(1)
        return meter.build_tokenizer(scorer, trainer, canonical, settings)

    world.run.measure_code = types.SimpleNamespace(measure=meter.measure, build_tokenizer=drawing)
    with pytest.raises(ValueError, match=re.escape('tuning regret: the torch random streams not restored')):
        world.run.measure_pick(world.scorer, trained_batch(world), world.optimizer, 1, 'toy', None)


# ---------------------------------------------------------------------------------------------------------
# The checksums


WIDTH = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.float64: torch.int64}


def flipped(tensor, index, bit):
    other = tensor.clone()
    bits = other.element_size() * 8
    mask = 1 << bit
    if mask >= 1 << (bits - 1):
        mask -= 1 << bits                             # the sign bit, as a signed integer of this width
    flat = other.view(-1).view(WIDTH[tensor.dtype])
    flat[index] = flat[index] ^ mask
    return other


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16, torch.float64])
def test_a_checksum_sees_every_single_bit_and_every_swap(dtype):
    ops = CpuOps()
    tensor = torch.randn(37, 5, generator=torch.Generator().manual_seed(1)).to(dtype)
    base = ops.checksums([tensor])[0]
    bits = tensor.element_size() * 8
    for index in (0, 17, tensor.numel() - 1):
        for bit in (0, 1, bits // 2, bits - 2, bits - 1):
            assert ops.checksums([flipped(tensor, index, bit)])[0] != base, (index, bit)
    swapped = tensor.clone().view(-1)
    swapped[[3, 4]] = swapped[[4, 3]]
    assert ops.checksums([swapped.view(37, 5)])[0][1] != base[1]
    # slices: the same sums whatever the slice length, and a change in the last slice still shows
    sliced = CpuOps()
    sliced.SLICE = 7
    assert sliced.checksums([tensor]) == [base]
    assert sliced.checksums([flipped(tensor, tensor.numel() - 1, 0)])[0] != base


def test_a_tensor_longer_than_one_slice_is_summed_whole():
    ops = CpuOps()
    tensor = torch.zeros(ops.SLICE + 3, dtype=torch.bfloat16)
    tensor[-1] = 1.0
    base = ops.checksums([tensor])[0]
    assert base[0] == 0x3F80 and base[1] == 0x3F80 * (1 + (ops.SLICE + 2) % 31)
    assert ops.checksums([flipped(tensor, ops.SLICE + 2, 0)])[0] != base
    assert ops.checksums([flipped(tensor, ops.SLICE + 1, 15)])[0] != base


# ---------------------------------------------------------------------------------------------------------
# The pilot-value check (decision D7) with real torch


def pilot_units(monkeypatch, folder, updates=(('u00813-O', 813, 47, 5), ('u00166-R', 166, 53, 6))):
    """Unit files the pilot's way (every read-out, no stop) measured on a world as the pilot had it."""
    maker = World(monkeypatch, eval_mode=False)
    pins = {}
    for name, update, vocab_size, seed in updates:
        native, forms, priors = maker.tokenizer(vocab_size, seed)
        make_batch, pair_evaluation, _ = maker.run.pairing(maker.scorer)
        facade = types.SimpleNamespace(source=maker.scorer.source, hn=maker.scorer.hn, lm=maker.scorer.lm,
                                       inference=maker.scorer.inference,
                                       update=lambda b, o, s: type(maker.scorer).update(maker.scorer, b, o, s))
        result = meter.measure(facade, fakes.TRAINER, {'native': native}, forms, priors, make_batch=make_batch,
                               pair_evaluation=pair_evaluation, tuning=maker.tuning, student_optimizer=maker.optimizer,
                               student_step=0, seed=tr.PILOT_SEED_BASE + update,
                               lm_parameters=[p for p in maker.scorer.lm.parameters() if p.requires_grad],
                               readouts=tr.READOUTS, stop_drop=None, fused=True)
        unit = dict(unit=dict(tokenizer=name, checkpoint='uniform20k', base_step=0, seed=1, update=update),
                    settings=dict(vocab_size=vocab_size, seed=seed),
                    tokenizer_sha256=hashlib.sha256(native.to_str().encode()).hexdigest(), vocab_size=vocab_size,
                    evaluation=dict(examples=result['examples']),
                    readings={key: dict(eval_bpb=value) for key, value in result['readings'].items()},
                    steps=result['steps'])
        path = folder / name / 'seed-1.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(unit))
        pins[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pins


def checking_world(monkeypatch, folder, pins):
    world = World(monkeypatch)
    run = world.run
    run.pilot_units, run.pilot_pins, run.pilot_batches, run.kind = folder, pins, world.tuning, 'fresh'
    return world


def test_the_pilot_check_reproduces_the_pilot_exactly_from_models_in_eval_mode(monkeypatch, tmp_path, capsys):
    pins = pilot_units(monkeypatch, tmp_path)
    world = checking_world(monkeypatch, tmp_path, pins)
    world.run.pilot_check(world.scorer, world.optimizer, 1, None)
    line = [json.loads(text) for text in capsys.readouterr().out.splitlines() if 'tuning_regret_pilot_check' in text][0]
    found = line['tuning_regret_pilot_check']
    assert world.run.pilot_done and found['passed']
    for name in pins:
        assert found[name]['problems'] == [] and found[name]['proof'] is True
        assert found[name]['differences'] == dict(largest_reading_bpb=0.0, largest_step_relative=0.0,
                                                  within_loose_bounds=True)
        assert found[name]['base_updates'] == found[name]['stopped_at']
    assert (world.scorer.hn.training, world.scorer.lm.training) == (True, True)


@pytest.mark.parametrize('slip', ['seed', 'last_bit'])
def test_the_pilot_check_fails_on_another_dropout_seed_or_one_bit_off(monkeypatch, tmp_path, slip):
    pins = pilot_units(monkeypatch, tmp_path)
    path = tmp_path / 'u00166-R' / 'seed-1.json'
    unit = json.loads(path.read_text())
    if slip == 'seed':
        unit['unit']['update'] += 1                     # the dropout seed is 100,000 + the update
    else:
        unit['readings']['0']['eval_bpb'] = math.nextafter(unit['readings']['0']['eval_bpb'], 1.)
    path.write_text(json.dumps(unit))
    pins['u00166-R'] = hashlib.sha256(path.read_bytes()).hexdigest()
    world = checking_world(monkeypatch, tmp_path, pins)
    words = 'tuning step 1\'s loss' if slip == 'seed' else 'the reading at step 0'
    with pytest.raises(ValueError, match='the measured values are not the pilot\'s') as caught:
        world.run.pilot_check(world.scorer, world.optimizer, 1, None)
    assert f'u00166-R: {words}' in str(caught.value) and 'u00813-O' not in str(caught.value)
