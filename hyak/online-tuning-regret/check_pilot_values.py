"""The rehearsal's value check (decision D7): measured regrets against the pilot's recorded readings.

The first rehearsal job runs this, in its own process, before the wrapper starts and before anything is trained
(online_tuning_regret.sbatch, ANYTOK_PILOT_CHECK=1). It loads Uniform's step 20,000 exactly as the launcher's
train() does (the same trainer, the wrapper's scorer, the joint AdamW with Uniform's moments), then measures the
pilot's tokenizers u00813-O and u00166-R through the wrapper's own measurement (Run.pilot_check): rebuilt from
their logged settings, with the pilot's dropout seeds (100,000 + the tokenizer's update), the pilot's seed-1
tuning batches and held-back text, at the pilot's learning-rate positions (student step 0), with the restore
proved after each. Reading 0 and step 1's loss must be the pilot's exactly (first_test.py reproduced the pilot to
the last bit on this cluster), the later readings within 1e-9 BPB, the later step losses within 1e-9 of
themselves, the learning rates within 1e-12, and the stop (10 or 25 steps) the one the pilot's readings make. It
fails on a wrong optimizer or moments, a wrong learning-rate position, a before-reading taken after tuning and an
ignored dropout seed (tuning_regret.pilot_value_problems; tests/test_online_tuning_regret.py breaks each one). The
report also gives, per tokenizer, the largest differences and whether they are within the design's looser bounds
(5e-5 BPB, 1e-5 relative), which says how far off a failed check is.

    python check_pilot_values.py --launcher CLONE/scripts/run_online_tokenizer_training.py --inputs INPUT \
        --checkpoint UNIFORM_STEP_20000 --text-state UNIFORM_STEP_20000_STATE_PT --units PILOT_UNITS \
        --staged WORK --report REPORT.json

PILOT_UNITS is the pilot's units/uniform20k folder (<id>/seed-1.json, pinned by the wrapper). WORK is the
folder that holds the staged trainer (the run folders' parent). Nothing is saved and no run folder is touched.
The report holds, per tokenizer, the readings and the pilot's, the stop, the proof and the problems.

Exit status: 0 the values are the pilot's; 1 they are not, or a check refused before measuring; 2 usage.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback


HERE = Path(__file__).resolve().parent
WRAPPER = HERE / 'run_online_tuning_regret.py'
TORCH_VERSION = '2.15.0+cu132'


def load_wrapper(path=WRAPPER):
    spec = importlib.util.spec_from_file_location('tuning_regret_wrapper_for_pilot_check', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(wrapper, launcher, inputs, checkpoint, text_state, units):
    """The checks that need no GPU, then the launcher with the wrapper's names in place: (module, run)."""
    tr = wrapper.tr
    problems = (wrapper.kit_pin_problems() + wrapper.text_state_problems(text_state)
                + wrapper.pilot_unit_problems(units))
    if problems:
        raise ValueError('; '.join(problems))
    reference = wrapper.load_reference()
    online_text = wrapper.load_online_text()
    measure = wrapper.load_pinned(wrapper.MEASURE, tr.MEASURE_SHA256, 'tuning_regret_measure')
    probe = wrapper.load_pinned(wrapper.TUNE_PROBE, tr.TUNE_PROBE_SHA256, 'tuning_regret_text')
    module = wrapper.load_launcher(launcher)
    run = wrapper.Run(reference=reference, online_text=online_text, wrapper_sha=wrapper.file_sha256(wrapper.__file__),
                      module_sha=wrapper.file_sha256(wrapper.MODULE), text_state=text_state, guard_seconds=None,
                      checkpoint=checkpoint, output=None, resume=False, smoke=False, pilot_units=units, measure=measure,
                      probe=probe)
    wrapper.patch(module, run)
    return module, run


def measure_pilot(module, run, inputs, checkpoint, staged):
    """Load Uniform's step 20,000 the way the launcher's train() does and run the wrapper's pilot check on it.
    Raises ValueError when the values are not the pilot's (the wrapper's message)."""
    torch = module.torch
    torch.set_num_threads(1)
    if torch.__version__ != TORCH_VERSION or 'H200' not in torch.cuda.get_device_name():
        raise ValueError(f'Expected a Tillicum H200 and PyTorch {TORCH_VERSION}')
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    module.verify_inputs(inputs, checkpoint)
    code = module.prepare_code(staged)
    trainer = module.load_trainer(code)
    scorer = module.JointScorer(trainer, inputs, checkpoint, module.read(inputs / 'recipe.json'))
    optimizer = torch.optim.AdamW(trainer.make_optimizer_groups(scorer.hn, 0.) + trainer.make_optimizer_groups(scorer.lm, 0.),
                                  betas=(.9, .95), eps=1e-8, fused=True)
    optimizer.load_state_dict(torch.load(checkpoint / 'optimizer.pt', map_location='cpu', weights_only=True, mmap=True))
    module.verify_optimizer(scorer, optimizer)
    run.pilot_check(scorer, optimizer, 1, None)
    return run


def main(argv=None, wrapper=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument('--launcher', type=Path, required=True, help='scripts/run_online_tokenizer_training.py of the clone')
    parser.add_argument('--inputs', type=Path, required=True, help='the inputs folder')
    parser.add_argument('--checkpoint', type=Path, required=True, help='Uniform\'s step-020000 folder')
    parser.add_argument('--text-state', type=Path, required=True, help='Uniform\'s step-20,000 state.pt (pinned)')
    parser.add_argument('--units', type=Path, required=True, help='the pilot\'s units/uniform20k folder')
    parser.add_argument('--staged', type=Path, required=True, help='the folder that holds the staged trainer')
    parser.add_argument('--report', type=Path, required=True, help='where the JSON report is written')
    args = parser.parse_args(argv)
    began = time.monotonic()
    report = dict(check='pilot values (D7)', passed=False, units=str(args.units), tokenizers={}, error=None)
    wrapper = wrapper or load_wrapper()
    original_say = wrapper.say

    def say(**fields):                      # keep the wrapper's pilot-check line for the report
        if 'tuning_regret_pilot_check' in fields:
            report['tokenizers'] = fields['tuning_regret_pilot_check']
        original_say(**fields)

    wrapper.say = say
    try:
        module, run = prepare(wrapper, args.launcher, args.inputs, args.checkpoint, args.text_state, args.units)
        report.update(wrapper=wrapper.file_sha256(wrapper.__file__), module=wrapper.file_sha256(wrapper.MODULE))
        measure_pilot(module, run, args.inputs, args.checkpoint, args.staged)
        report['passed'] = bool(run.pilot_done and report['tokenizers'].get('passed') is True)
        if not report['passed']:
            report['error'] = 'the pilot check did not report a pass'
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        report['traceback'] = traceback.format_exc(limit=8)
    finally:
        wrapper.say = original_say
    report['seconds'] = round(time.monotonic() - began, 1)
    text = json.dumps(report, indent=2, sort_keys=True, default=str)
    try:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + '\n')
    except OSError as exc:
        print(f'the report could not be written to {args.report}: {exc}', file=sys.stderr)
    print(json.dumps(dict(pilot_value_check='passed' if report['passed'] else 'failed', error=report['error'],
                          report=str(args.report)), sort_keys=True), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
