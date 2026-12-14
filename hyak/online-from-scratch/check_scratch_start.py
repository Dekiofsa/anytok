"""Check, on the GPU node and before a from-scratch run trains, that the start is what it should be.

The batch file runs this in its own process before the wrapper, at every job that starts from the start
(a fresh start, or a recover with no restart save). It exits 0 when every comparison passed, 1 when anything
differs or could not be compared, and 3 when it could not run (no staged trainer folder yet, or a report path
inside a folder the run uses). It writes nothing but its report.

    python check_scratch_start.py --inputs INPUT --checkpoint START --staged PARENT \
        --launcher CLONE/scripts/run_online_tokenizer_training.py --report LOGS/start-check-RUN-JOB.json \
        [--run RUN] [--uniform UNIFORM_STEP_020000]

What it compares:

* files: the start's manifest.json is the published one byte for byte, the four start files and the two
  warm-up files have their pinned sizes and SHA-256 (the warm-up's as docs/raw-bpb-handoff/BUNDLE_MANIFEST.json
  lists them);
* optimizer.pt: no per-parameter state, 4 groups, learning rate 0.0, weight decay [0.01, 0, 0.01, 0], betas
  (0.9, 0.95), eps 1e-8, fused;
* lm.pt: every tensor equal to the pretrained model in INPUT/model after the trainer's
  separate_input_embeddings_and_freeze_output (on the CPU);
* hypernet: the start's hypernetwork, loaded the way the launcher loads it, equal tensor for tensor to INPUT/warmup
  rebuilt the way the trainer builds its start (seed 42 for torch and CUDA, moved to the GPU, enable_byte_fallbacks,
  freeze_rescalers); its config equal apart from transformers_version. The 21 byte-fallback rows, the only random
  part of the start, are reported on their own; a difference there fails the check like any other.
* with --uniform (Uniform's own step-020000, when it is still on the cluster): the hypernetwork tensors that
  never train (word and language embeddings, which get no gradient, and the two frozen rescalers) equal to
  Uniform's. That Uniform started from this warm-up is otherwise known by provenance only.

The trainer is imported from the staged folder (PARENT/.raw-bpb-code-<16>) the way the launcher's load_trainer
imports it, after checking that its files are the ones the launcher would stage.
"""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run_online_from_scratch as wrapper  # noqa: E402  (the wrapper next to this file: the pinned values)


SEED = 42
LAUNCHER_TORCH = '2.15.0+cu132'
FALLBACK_KEY = 'fallback_embeddings.weight'
# Hypernetwork tensors that never change in training: the backbone's word and language embeddings get no
# gradient (the launcher's verify_optimizer exempts them), and the two rescalers are frozen.
FROZEN_PREFIXES = ('model.word_embeddings.', 'model.lang_embedding.', 'in_scaler.', 'scaler.')
EXIT_PASSED, EXIT_FAILED, EXIT_NOT_RUN = 0, 1, 3


class NotReady(Exception):
    """Something the check needs before it can compare anything is missing."""


# ---------------------------------------------------------------------------------------------------------
# Comparisons that need no torch (tested on the Mac)


def compare_tensors(expected, actual, equal):
    """Keys missing from `actual`, keys only in `actual`, and keys whose tensors differ."""
    return dict(missing=sorted(set(expected) - set(actual)), extra=sorted(set(actual) - set(expected)),
                differing=sorted(key for key in set(expected) & set(actual) if not equal(expected[key], actual[key])))


def same_tensors(comparison):
    return not (comparison['missing'] or comparison['extra'] or comparison['differing'])


def without_versions(value):
    """A config dictionary without its transformers_version entries, at any depth."""
    if isinstance(value, dict):
        return {key: without_versions(item) for key, item in value.items() if key != 'transformers_version'}
    if isinstance(value, list):
        return [without_versions(item) for item in value]
    return value


LOAD_PATH_KEY = '_name_or_path'     # the folder a config was loaded from: it differs by construction, it is no setting


def config_differences(expected, actual):
    """The top-level keys whose values differ, apart from the library version and the folder each was loaded from."""
    left, right = without_versions(expected), without_versions(actual)
    return sorted(key for key in set(left) | set(right) if key != LOAD_PATH_KEY and left.get(key) != right.get(key))


def fallback_rows(expected, actual, equal):
    """The byte-fallback table: row 0 (the padding row, from the warm-up) and the rows drawn at the start."""
    if FALLBACK_KEY not in expected or FALLBACK_KEY not in actual:
        return dict(present=False)
    left, right = expected[FALLBACK_KEY], actual[FALLBACK_KEY]
    if len(left) != len(right):
        return dict(present=True, rows=[len(left), len(right)], padding_row_equal=None, drawn_rows_equal=False)
    return dict(present=True, rows=len(left), padding_row_equal=bool(equal(left[:1], right[:1])),
                drawn_rows_equal=bool(equal(left[1:], right[1:])))


def frozen_keys(keys):
    return sorted(key for key in keys if key.startswith(FROZEN_PREFIXES))


def frozen_problems(keys):
    """Each kind of never-trained tensor must be there, or the comparison with Uniform says little."""
    return [f'no hypernetwork tensor starts with {prefix}' for prefix in FROZEN_PREFIXES
            if not any(key.startswith(prefix) for key in keys)]


def inside(path, folder):
    path, folder = Path(path).resolve(), Path(folder).resolve()
    return path == folder or folder in path.parents


def report_path(report, folders, staged_parent=None):
    """Where to write the report: never inside a folder the run reads or writes, never inside a staged trainer
    folder (STAGED_PARENT/.raw-bpb-code-*; the parent itself may hold the logs), never over an older report."""
    for folder in folders:
        if folder is not None and inside(report, folder):
            raise NotReady(f'the report {report} would be inside {folder}')
    if staged_parent is not None:
        resolved, parent = Path(report).resolve(), Path(staged_parent).resolve()
        if resolved == parent or (parent in resolved.parents
                                  and resolved.relative_to(parent).parts[0].startswith('.raw-bpb-code-')):
            raise NotReady(f'the report {report} would be inside the staged trainer in {staged_parent}')
    report = Path(report)
    candidate, number = report, 1
    while candidate.exists():
        candidate = report.with_name(f'{report.stem}-{number}{report.suffix}')
        number += 1
    return candidate


def staged_trainer(launcher, staged_parent):
    """The staged trainer folder, checked against the files the launcher would stage into it."""
    hashes, folder, manifest = wrapper.trainer_manifest(Path(launcher).resolve())
    code = Path(staged_parent) / folder
    if not code.is_dir():
        raise NotReady(f'the staged trainer folder {code} does not exist yet; the start check runs only after a '
                       'launcher run has staged it')
    changed = sorted(name for name, expected in hashes.items()
                     if not (code / name).is_file() or wrapper.file_sha256(code / name) != expected)
    if changed:
        raise NotReady(f'the staged trainer in {code} differs from the clone\'s: ' + ', '.join(changed[:5]))
    return code, manifest


def optimizer_problems(saved):
    """Why optimizer.pt is not the start's empty AdamW, and the sizes of its groups."""
    problems = wrapper.fresh_optimizer_problems(saved['state'], saved['param_groups'], fused=True)
    return problems, [len(group['params']) for group in saved['param_groups']]


# ---------------------------------------------------------------------------------------------------------
# The comparisons on the GPU node


def load_trainer(code):
    """As the launcher's load_trainer: the staged folder and its scripts/ first on the path."""
    sys.path[:0] = [str(code), str(code / 'scripts')]
    spec = importlib.util.spec_from_file_location('direct_joint_base', code / 'scripts/train_joint_smollm_input.py')
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    return trainer


def torch_checks(args, code, result):
    import torch

    problems = result['problems']
    result['torch'] = torch.__version__
    result['cuda'] = torch.cuda.is_available()
    result['device'] = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    if torch.__version__ != LAUNCHER_TORCH:
        problems.append(f'torch is {torch.__version__}, not {LAUNCHER_TORCH} (the launcher refuses any other)')
    if not result['device'] or 'H200' not in result['device']:
        problems.append(f'the GPU is {result["device"]}, not an H200')
        return
    trainer = load_trainer(code)
    inputs, start = args.inputs, args.checkpoint

    # The hypernetwork first, right after seeding: its byte-fallback rows are the start's only random numbers.
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    canonical = trainer.AutoTokenizer.from_pretrained(inputs / 'model', local_files_only=True)
    rebuilt = trainer.ZettHypernet.from_pretrained(inputs / 'warmup', local_files_only=True).to('cuda')
    trainer.enable_byte_fallbacks(rebuilt, canonical)
    trainer.freeze_rescalers(rebuilt)
    expected = {key: value.detach().cpu() for key, value in rebuilt.state_dict().items()}
    expected_config = rebuilt.config.to_dict()
    del rebuilt
    published = trainer.ZettHypernet.from_pretrained(start / 'hypernet', local_files_only=True)
    trainer.enable_byte_fallbacks(published, canonical)
    trainer.freeze_rescalers(published)
    actual = {key: value.detach() for key, value in published.state_dict().items()}
    comparison = compare_tensors(expected, actual, torch.equal)
    rows = fallback_rows(expected, actual, torch.equal)
    differing_config = config_differences(expected_config, published.config.to_dict())
    result['hypernet'] = dict(comparison, tensors=len(actual), fallback_rows=rows, config_differences=differing_config)
    if not same_tensors(comparison):
        only_rows = comparison['differing'] == [FALLBACK_KEY] and not comparison['missing'] and not comparison['extra']
        problems.append('the start\'s hypernetwork differs from the seed-42 rebuild of the warm-up'
                        + (' in the byte-fallback rows only' if only_rows else ': ' + ', '.join(
                            (comparison['missing'] + comparison['extra'] + comparison['differing'])[:8])))
    if differing_config:
        problems.append('the start\'s hypernetwork config differs from the rebuild\'s in ' + ', '.join(differing_config))

    if args.uniform is not None:
        uniform_hypernet = args.uniform / 'hypernet'
        if (uniform_hypernet / 'model.safetensors').is_file():
            uniform = trainer.ZettHypernet.from_pretrained(uniform_hypernet, local_files_only=True)
            uniform_state = {key: value.detach() for key, value in uniform.state_dict().items()}
            keys = frozen_keys(actual)
            missing = frozen_problems(keys)
            frozen = compare_tensors({key: actual[key] for key in keys},
                                     {key: uniform_state[key] for key in keys if key in uniform_state}, torch.equal)
            result['uniform_frozen_tensors'] = dict(frozen, compared=keys, folder=str(args.uniform))
            if missing or not same_tensors(frozen):
                problems.append('the never-trained hypernetwork tensors differ from Uniform\'s step 20,000: '
                                + ', '.join((missing + frozen['missing'] + frozen['differing'])[:8]))
            else:
                result['notes'].append('Uniform\'s step 20,000 holds the same never-trained hypernetwork tensors '
                                       '(word and language embeddings, rescalers); this agrees with Uniform having '
                                       'started from this warm-up, which for the trained tensors rests on provenance')
            del uniform, uniform_state
        else:
            result['uniform_frozen_tensors'] = dict(compared=[], folder=str(args.uniform), present=False)
            result['notes'].append(f'{uniform_hypernet} is not there: no comparison with Uniform\'s tensors')
    del published, actual, expected

    saved = torch.load(start / 'optimizer.pt', map_location='cpu', weights_only=True)
    optimizer, sizes = optimizer_problems(saved)
    result['optimizer'] = dict(group_sizes=sizes, state_entries=len(saved['state']))
    problems += ['optimizer.pt: ' + problem for problem in optimizer]

    lm = trainer.AutoModelForCausalLM.from_pretrained(inputs / 'model', local_files_only=True, dtype=torch.float32,
                                                      low_cpu_mem_usage=True)
    trainer.separate_input_embeddings_and_freeze_output(lm)
    stored = torch.load(start / 'lm.pt', map_location='cpu', weights_only=True, mmap=True)
    comparison = compare_tensors(lm.state_dict(), stored, torch.equal)
    result['lm'] = dict(comparison, tensors=len(stored))
    if not same_tensors(comparison):
        problems.append('lm.pt differs from the pretrained model: ' + ', '.join(
            (comparison['missing'] + comparison['extra'] + comparison['differing'])[:8]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument('--inputs', type=Path, required=True, help='the verified inputs folder (model/, warmup/)')
    parser.add_argument('--checkpoint', type=Path, required=True, help='the start (raw-bpb-rl-20k step-000000)')
    parser.add_argument('--staged', type=Path, required=True, help='the folder that holds .raw-bpb-code-<16>')
    parser.add_argument('--launcher', type=Path, required=True,
                        help='scripts/run_online_tokenizer_training.py in the clone Online-RL used')
    parser.add_argument('--report', type=Path, required=True, help='where to write the JSON verdict')
    parser.add_argument('--run', type=Path, help='the run\'s output folder (the report may not go there)')
    parser.add_argument('--uniform', type=Path, help='Uniform\'s own step-020000, if it is on the cluster')
    args = parser.parse_args(argv)
    result = dict(check='from-scratch start', started_utc=datetime.now(timezone.utc).isoformat(),
                  job=os.environ.get('SLURM_JOB_ID'), inputs=str(args.inputs), checkpoint=str(args.checkpoint),
                  start_digest=wrapper.START_DIGEST, check_sha256=wrapper.file_sha256(__file__),
                  wrapper_sha256=wrapper.file_sha256(wrapper.__file__), problems=[], notes=[])
    try:
        report = report_path(args.report, [args.checkpoint, args.inputs, args.run], args.staged)
    except NotReady as exc:
        print(json.dumps(dict(result, verdict='not run', reason=str(exc))), flush=True)
        return EXIT_NOT_RUN
    status = EXIT_FAILED
    try:
        code, manifest = staged_trainer(args.launcher, args.staged)
        result['staged_trainer'] = str(code)
        result['trainer_manifest'] = manifest
        problems = result['problems']
        problems += wrapper.start_manifest_problems(args.checkpoint)
        problems += wrapper.file_problems(args.checkpoint, wrapper.START_FILES)
        problems += wrapper.file_problems(args.inputs, wrapper.WARMUP_FILES)
        if not any('warmup' in problem for problem in problems):
            result['notes'].append('input/warmup has the hashes docs/raw-bpb-handoff/BUNDLE_MANIFEST.json lists; that '
                                   'Uniform started from the same files rests on provenance')
        torch_checks(args, code, result)
    except NotReady as exc:
        result['verdict'], result['reason'], status = 'not run', str(exc), EXIT_NOT_RUN
    except Exception as exc:
        result['problems'].append(f'the check could not finish: {type(exc).__name__}: {exc}')
    if 'verdict' not in result:
        result['verdict'] = 'failed' if result['problems'] else 'passed'
        status = EXIT_FAILED if result['problems'] else EXIT_PASSED
    result['finished_utc'] = datetime.now(timezone.utc).isoformat()
    report.parent.mkdir(parents=True, exist_ok=True)
    staging = report.with_name(f'.{report.name}.writing')
    staging.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    staging.replace(report)
    print(json.dumps(dict(verdict=result['verdict'], report=str(report), problems=result['problems'],
                          reason=result.get('reason'))), flush=True)
    return status


if __name__ == '__main__':
    raise SystemExit(main())
