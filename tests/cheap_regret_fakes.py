"""A small stand-in for the cluster, for CPU tests of hyak/cheap-regret/.

The hypernetwork is the real upstream class at a small size, with the upstream
training memory execution installed (its chunked LayerNorm needs CUDA and is left
out). The language model, the tokenizer generator, the text and the training
update are toys with the same interfaces: the update follows the steps of the
upstream JointScorer.update one by one. So a test here exercises this project's
own code end to end, not the upstream update, which only runs on CUDA.

By default everything computes in fp32. With BF16 set (and measure.AUTOCAST_DEVICES
including 'cpu') the stand-in rounds where the GPU run rounds: the hypernetwork and
the LM run under bf16 autocast, and every row handed to the LM is cast to bf16
first, as the upstream microbatch does. A reading is then a bf16 reading even of
an fp32 table, which is what the job's loss comparisons have to live with.
"""

from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import types
from types import MethodType, SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / 'runtime/anytok_pool_20k', ROOT / 'scripts'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


def _load_hypernet_code():
    """Import the upstream hypernetwork. Without `transformers`, stand in for the four names it uses to build."""
    stubbed = False
    try:
        import transformers  # noqa: F401
    except ModuleNotFoundError:
        stubbed = True

        class PretrainedConfig:
            def __init__(self, **values):
                for name, value in values.items():
                    setattr(self, name, value)

            @classmethod
            def from_dict(cls, values):
                return cls(**values)

            def to_dict(self):
                return dict(vars(self))

        class RobertaConfig(PretrainedConfig):
            def __init__(self, **values):
                defaults = dict(vocab_size=50265, hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
                                intermediate_size=3072, hidden_act='gelu', hidden_dropout_prob=0.1,
                                attention_probs_dropout_prob=0.1, max_position_embeddings=512, type_vocab_size=2,
                                initializer_range=0.02, layer_norm_eps=1e-12)
                defaults.update(values)
                super().__init__(**defaults)

        class PreTrainedModel(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                self.config = config

            def post_init(self):
                pass

            @property
            def device(self):
                return next(self.parameters()).device

            @property
            def dtype(self):
                return next(self.parameters()).dtype

        stub = types.ModuleType('transformers')
        stub.PretrainedConfig, stub.RobertaConfig, stub.PreTrainedModel = PretrainedConfig, RobertaConfig, PreTrainedModel
        stub.RobertaModel = stub.T5Config = object
        sys.modules['transformers'] = stub
    try:
        from hf_hypernet.identity_warmup import build_input_hypernet, freeze_rescalers
    finally:
        if stubbed:
            # Other test files must find things as they were: `transformers` missing, and no copy of the
            # hypernetwork modules that was built on the stand-in. This file keeps its own references.
            for name in [name for name in sys.modules if name == 'transformers' or name.split('.')[0] == 'hf_hypernet']:
                del sys.modules[name]
    return build_input_hypernet, freeze_rescalers


build_input_hypernet, freeze_rescalers = _load_hypernet_code()
import pool_training_memory  # noqa: E402
import rift_eval_memory  # noqa: E402


def load(name):
    """A module of hyak/cheap-regret/, loaded by path (the folder name is not a package name). Where that folder is
    not present (it is not in a clean clone), the kit's own pinned copy of the file is used, and a test that needs a
    file the kit does not hold is skipped."""
    for folder in ('hyak/cheap-regret', 'hyak/online-tuning-regret'):
        path = ROOT / folder / f'{name}.py'
        if path.is_file():
            break
    else:
        import pytest
        pytest.skip(f'SKIPPED, NOT TESTED: {name}.py is not present here (neither in hyak/cheap-regret nor in '
                    'the tuning-regret kit)')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SOURCE, WIDTH, EXTRA, PIECES, BATCH = 96, 24, 5, 10, 8
BF16 = False                        # a test sets this (see the module's docstring)


def bf16():
    return torch.autocast('cpu', dtype=torch.bfloat16, enabled=BF16)


def install_memory_execution(hn, monkeypatch):
    """The upstream training execution, without the chunked LayerNorm (CUDA only; same operator as the module's own)."""
    monkeypatch.setattr(pool_training_memory, 'apply_chunked_norm', lambda *args, **kwargs: None)
    pool_training_memory.apply_gpu_memory_fix(hn)
    return hn


# ---------------------------------------------------------------------------------------------------------------------
# the trainer's helpers, as upstream writes them (train_joint_smollm_input.py, joint_training.py, paired_reward.py)

def make_optimizer_groups(module, learning_rate):
    decay, no_decay = [], []
    for name, parameter in module.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if parameter.ndim < 2 or name.endswith('bias') or 'norm' in name.lower() else decay).append(parameter)
    return [{'params': decay, 'lr': learning_rate, 'weight_decay': 0.01},
            {'params': no_decay, 'lr': learning_rate, 'weight_decay': 0.0}]


def set_learning_rates(optimizer, update):
    hn_lr, lm_lr = 2e-3 * (1 + (update % 7) / 100), 1e-3
    for group in optimizer.param_groups[:2]:
        group['lr'] = hn_lr
    for group in optimizer.param_groups[2:]:
        group['lr'] = lm_lr
    return hn_lr, lm_lr


def make_lm_microbatch(examples, generated, source, device):
    dtype = torch.bfloat16 if BF16 else source.dtype              # upstream casts every row to bf16
    sequences, masks, labels = [], [], []
    for prefix_ids, continuation_ids, _ in examples:
        prefix = torch.tensor(prefix_ids, device=device, dtype=torch.long)
        continuation = torch.tensor(continuation_ids, device=device, dtype=torch.long)
        sequence = torch.cat([source[0:1].to(dtype), generated[prefix].to(dtype), source[continuation].to(dtype)])
        sequences.append(sequence)
        masks.append(torch.ones(len(sequence), device=device, dtype=torch.long))
        labels.append(torch.cat([torch.full((1 + len(prefix),), -100, device=device, dtype=torch.long), continuation]))
    pad = torch.nn.utils.rnn.pad_sequence
    embeds, mask = pad(sequences, batch_first=True), pad(masks, batch_first=True)
    targets = pad(labels, batch_first=True, padding_value=-100)
    return embeds, mask, targets, torch.arange(embeds.shape[1], device=device)[None].expand(len(examples), -1)


def input_lexical_loss(generated, surface_forms, source, pad_id, eos_id):
    first_ids = surface_forms[:, 0]
    overlap = (surface_forms[:, 1:] == pad_id).all(dim=1) & (first_ids < source.shape[0]) & (first_ids != eos_id)
    if not overlap.any():
        raise ValueError('No original tokens overlap the sampled vocabulary')
    target = source[first_ids[overlap]].float()
    return (generated[overlap].float() - target).square().sum(-1).mean() / target.norm(dim=1).mean()


def canonical_loss_nats(lm, examples, source, microbatch_size, make_microbatch):
    total = 0.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for start in range(0, len(examples), microbatch_size):
            micro = examples[start:start + microbatch_size]
            embeds, mask, labels, positions = make_microbatch(micro, source, source, source.device)
            with bf16():
                loss = lm(inputs_embeds=embeds, attention_mask=mask, position_ids=positions, labels=labels,
                          use_cache=False).loss
            total += float(loss) * sum(len(example[1]) for example in micro)
    return total


TRAINER = SimpleNamespace(make_optimizer_groups=make_optimizer_groups, set_learning_rates=set_learning_rates,
                          make_lm_microbatch=make_lm_microbatch, input_lexical_loss=input_lexical_loss,
                          canonical_loss_nats=canonical_loss_nats, build_surface_forms=None,
                          backward_hypernetwork=pool_training_memory.backward_hypernetwork)


# ---------------------------------------------------------------------------------------------------------------------
# toys

class TinyLM(torch.nn.Module):
    """A causal toy with the interface the scorer uses: inputs_embeds and labels in, loss and logits out."""

    def __init__(self):
        super().__init__()
        self.inner = torch.nn.Linear(WIDTH, 40)
        self.mix = torch.nn.GRU(40, 40, batch_first=True)
        self.head = torch.nn.Linear(40, SOURCE)
        self.config = SimpleNamespace(attention_dropout=0.0)

    def forward(self, inputs_embeds=None, attention_mask=None, position_ids=None, labels=None, use_cache=False):
        # The two matrix products round to bf16 under autocast; the recurrent layer between them stays in fp32.
        hidden, _ = self.mix(torch.tanh(self.inner(inputs_embeds.float())).float())
        logits = self.head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, SOURCE), labels[:, 1:].reshape(-1), ignore_index=-100)
        return SimpleNamespace(loss=loss, logits=logits)


class FakeNative:
    def __init__(self, vocab_size, seed):
        self.vocab_size, self.seed = vocab_size, seed

    def to_str(self):
        return f'toy-tokenizer-{self.vocab_size}-{self.seed}'


class FakeSample:
    def __init__(self, vocab_size, seed):
        rng = np.random.default_rng([vocab_size, seed % 2**32])
        self.vocabulary = [(f'piece{index}', float(-index)) for index in range(vocab_size)]
        self.bucket_quotas, self.bytes_used = {'only': 200_000_000}, 200_000_000
        lengths = rng.choice([1, 1, 1, 2, 2, 3, 4, 6, 9, 10], size=vocab_size)
        lengths[:3] = (10, 1, 10)
        forms = np.full((vocab_size, PIECES), SOURCE, dtype=np.int32)          # the padding id follows the source ids
        for row, length in enumerate(lengths):
            forms[row, :length] = rng.integers(1, SOURCE + 1 + EXTRA, length)
            forms[row, :length][forms[row, :length] == SOURCE] = 3
        self._forms, self._priors = forms, rng.normal(size=vocab_size).astype(np.float32)
        self._native = FakeNative(vocab_size, seed)

    def training_inputs(self, canonical, fallback, build_surface_forms):
        return self._native, self._forms, self._priors, 3


class FakeGenerator:
    def sample(self, mixture=None, *, vocab_size, language_mix=None, pretokenizer='regex', seed=0):
        return FakeSample(vocab_size, seed)


class FakeShared:
    """One batch of text windows, like the pilot's FrozenShared."""

    def __init__(self, label, index, reject=False):
        self.windows = [(f'bucket{position % 3}', f'{label}-{index}-{position}') for position in range(BATCH)]
        self.requests, self.reject = 0, reject


def paired_batch(trainer, canonical, native, shared):
    """Pair each window with the tokenizer: the continuation depends on the text only, the prefix on the tokenizer too."""
    if shared.reject:
        raise ValueError('Paired training-example rejection limit exceeded')
    examples, controls, proofs, prefix_bytes = [], [], [], []
    for _, text in shared.windows:
        rng = random.Random(text)
        targets = [rng.randrange(1, SOURCE) for _ in range(rng.randrange(3, 7))]
        canonical_prefix = [rng.randrange(1, SOURCE) for _ in range(rng.randrange(2, 6))]
        own = random.Random(f'{text}|{native.to_str()}')
        native_prefix = [own.randrange(2, native.vocab_size) for _ in range(own.randrange(2, 8))]
        size = 4 * len(targets)
        examples.append((native_prefix, targets, size))
        controls.append((canonical_prefix, targets, size))
        proofs.append(dict(maximum_positions=1 + max(len(native_prefix), len(canonical_prefix)) + len(targets)))
        prefix_bytes.append(3 * len(canonical_prefix))
    return examples, controls, proofs, 0, prefix_bytes


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class FakeScorer:
    """The parts of the upstream JointScorer the test script touches."""

    def __init__(self, monkeypatch, seed=11):
        torch.manual_seed(seed)
        hn = build_input_hypernet(SOURCE, WIDTH, hidden_width=32, intermediate_width=64, layers=3, attention_heads=4)
        hn.expand_fallback_embeddings(1 + EXTRA)
        freeze_rescalers(hn)
        hn.model.activation_checkpointing = True
        hn.activation_checkpoint_input = True
        self.hn = install_memory_execution(hn, monkeypatch)
        self.lm = TinyLM()
        self.source = torch.randn(SOURCE, WIDTH)
        self.params = [p for model in (self.hn, self.lm) for p in model.parameters() if p.requires_grad]
        self.generator, self.fallback, self.trainer = FakeGenerator(), {}, TRAINER
        self.updates = 0

    @contextmanager
    def inference(self):
        self.lm.eval()
        self.hn.eval()
        methods = [(layer, rift_eval_memory.inference_layer) for layer in self.hn.model.layers]
        methods += [(attention, rift_eval_memory.inference_attention) for layer in self.hn.model.layers
                    for attention in (layer.attention, layer.inter_token_attention_down, layer.inter_token_attention_up)]
        saved = [(module, module.forward) for module, _ in methods]
        try:
            for module, function in methods:
                module.forward = MethodType(function, module)
            with torch.inference_mode():
                yield
        finally:
            for module, forward in saved:
                module.forward = forward
            self.hn.train()
            self.lm.train()

    def update(self, batch, optimizer, step, reward_callback=None):
        """The steps of the upstream update, in its order."""
        examples, controls, forms, priors, metrics = batch
        self.updates += 1
        self.lm.train()
        self.hn.train()
        hn_lr, lm_lr = TRAINER.set_learning_rates(optimizer, 20000 + step - 1)
        optimizer.zero_grad(set_to_none=True)
        canonical_nats = canonical_loss_nats(self.lm, controls, self.source, 4, make_lm_microbatch)
        with bf16():
            generated, output, _ = self.hn(forms, priors, self.source, None, deterministic=False)
        if output is not None or not torch.isfinite(generated).all():
            raise ValueError('Invalid training hypernetwork output')
        leaf = generated.detach().float().requires_grad_(True)
        loss_nats = 0.
        for start in range(0, len(examples), 4):
            micro = examples[start:start + 4]
            embeds, mask, labels, positions = make_lm_microbatch(micro, leaf, self.source, self.source.device)
            with bf16():
                loss = self.lm(inputs_embeds=embeds, attention_mask=mask, position_ids=positions, labels=labels).loss
            count = sum(len(row[1]) for row in micro)
            loss_nats += float(loss.detach()) * count
            (loss * count / metrics['scored_tokens']).backward()
        lexical = input_lexical_loss(generated, forms, self.source, self.hn.config.pad_token_id, 0)
        TRAINER.backward_hypernetwork(generated, leaf.grad.detach(), lexical, optimized=True)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, .1, foreach=False)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        denominator = metrics['scored_bytes'] * 0.6931471805599453
        return dict(raw_bpb=loss_nats / denominator, canonical_bpb=canonical_nats / denominator,
                    gap_bpb=(loss_nats - canonical_nats) / denominator, transferred_nats=loss_nats,
                    canonical_nats=canonical_nats, training_loss_nats=loss_nats, lexical_loss=float(lexical.detach()),
                    gradient_norm=float(grad_norm), hn_lr=hn_lr, lm_lr=lm_lr)


def text(reject=()):
    evaluation = [FakeShared('held-back', index) for index in range(4)]
    tuning = {seed: [FakeShared(f'tuning{seed}', index, reject=(seed, index) in reject) for index in range(40)]
              for seed in (1, 2)}
    return evaluation, tuning
