"""Continue the Uniform pool run from its step-20,000 restart to update 40,000 on one Tillicum H200.

The source run (qingy2024/anytok-pool-smollm2-20k, trainer c6406d26) trained updates 1-20,000 on one
Modal B300 through scripts/modal_anytok_pool_20k.py, which imported the trainer and called its main()
in-process. This wrapper does the same: byte for byte the same trainer and helpers, the launcher's own
arguments, the same restart state, the same inputs and the same software versions. Only these differ:
  - the input and output locations (model, warmup_checkpoint in run_config.json);
  - the protected saves, 500..40,000 instead of 500..20,000, without which the trainer deletes each
    new save before writing the next;
  - the stop (--stop-at-update 40000, or --max-updates-this-run N for a shorter job);
  - the hypernetwork's GPU-only memory execution (scripts/pool_training_memory.py), without which every
    draw of about 83,000 entries or more does not fit the H200's 139.81 GiB. The trainer's own
    embedding backward is kept;
  - the GPU type. Everything drawn on the host continues exactly (data order, pool picks, queue, corpus
    cursors, learning-rate schedule, save and evaluation cadence), but the dropout masks and kernel
    numerics on the GPU are not those the B300 would have produced: CUDA's dropout kernels size their
    grid, and so their use of the restored random stream, from the device's multiprocessor count.
The trainer's check_resume_settings is replaced by a guard that accepts exactly these differences at
the step-20,000 restart and nothing else. The trainer logs the guard's record as an event.

As the Modal launcher did, each save gets a manifest.json, and saves on the 500 grid that are not
multiples of 2,000 lose optimizer.pt and state.pt once a newer full restart on the grid exists; the
new save is fsynced first. Before each job a pre-flight repairs what a killed job leaves behind (see
preflight()). --stop-after-seconds sends this process SIGTERM, on which the trainer finishes the update,
evaluates, writes a full restart and logs paused_at. status.json in the run folder follows every logged
row; a monitoring failure never stops training.

--mode eval20000 trains nothing and writes nothing into the run folder: it loads the step-20,000
restart as a resume does, with the memory execution, runs the trainer's own held-out evaluation and
compares it with the values the source run logged at update 20,000. Exit status 1 if they differ by
more than --eval-tolerance, or if the example, byte or form counts differ.

    python resume_uniform_40k.py --code DIR --inputs DIR --run DIR [--mode train|eval20000]
        (--stop-at-update 40000 | --max-updates-this-run N) [--stop-after-seconds S] [--eval-tolerance X]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import tempfile
import threading
import time

START, STOP = 20000, 40000
# The Modal launcher's grid: a save every 500 updates, a full restart kept every 2,000.
CHECKPOINT_INTERVAL, RESUME_INTERVAL = 500, 2000
WEIGHT_FILES = ('hypernet/config.json', 'hypernet/model.safetensors', 'lm.pt')
FULL_FILES = WEIGHT_FILES + ('optimizer.pt', 'state.pt')
SAVED_PROTECTED = list(range(CHECKPOINT_INTERVAL, START + 1, CHECKPOINT_INTERVAL))
REQUESTED_PROTECTED = list(range(CHECKPOINT_INTERVAL, STOP + 1, CHECKPOINT_INTERVAL))
LOCATIONS = ('model', 'warmup_checkpoint')
ALLOWED_CHANGES = set(LOCATIONS) | {'protected_steps'}
RUN_FILES = ('run_config.json', 'heldout_tokenizers.json', 'initial_eval.json')
PLATFORM = 'Tillicum · H200'
MIN_STOP_SECONDS = 60
STEP_NAME = re.compile(r'step-(\d{6})')
# The chunk size of the H200 128k fit test and of the handoff trainer (also the fix's default).
MEMORY_CHUNK_ROWS = 16384

TRAINER = 'scripts/train_joint_smollm_input.py'
MEMORY_FILES = ('pool_training_memory.py', 'local_memory_variants.py', 'chunked_hypernetwork.py',
                'lossless_layer_norm.py', 'lossless_mlp.py')
# runtime/anytok_pool_20k (the source run's trainer, helpers and Rust sampler) and the five memory files
# from scripts/, whose hashes equal memory_source_sha256 of the upstream regret 40k run.
CODE_SHA256 = {
    'scripts/train_joint_smollm_input.py': 'c6406d263fb9cbc8638492d8c77327ce249e215eb74dc43e10335bc95a11ed52',
    'hf_hypernet/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    'hf_hypernet/configuration_hypernet.py': 'e986d140ad63311b63425a3cac6e4af2410ed180c184847aca80e0ab6af554de',
    'hf_hypernet/hyper_roberta.py': '5c385150184fd0a55fb45a289a4eed2b6b7756880849f080c4f55b25355b8512',
    'hf_hypernet/hyper_t5.py': 'c40548e12cb2f2074ead8ce7876cf40c1ed77b057e735c0b6f9a8027b3e50eb2',
    'hf_hypernet/identity_warmup.py': '1c5cca36d2a2b3cdfeb7e2d3fbb8efdc300c69fd6f0bee47e2876d49b8ff5666',
    'hf_hypernet/joint_training.py': '7ce18a9d9843faac1a9438f6ad595588569c0512574b7a602e5b11b432bdaf5e',
    'hf_hypernet/modeling_hypernet.py': '9314094415250b093040f27948434f949811913d5a82b77c5676681361031541',
    'hf_hypernet/pool_sampling.py': '846446a0ddb8b833801bb74b7939452a3195760a98e9bab2a3dd2e73d57f1b57',
    'hf_hypernet/smollm_setup.py': '17082b9e68320bb763ba6ca8f0772ec4fc49f84e23abf404b27d1a4b299eed06',
    'hf_hypernet/tokenizer_inputs.py': '70e99d9edb56fead0597a2d593dc992a2ad3b85d688c09bfe953bcc7d42077c8',
    'rust_utils/target/release/librust_utils.so': '9b485a745b374afbe20d846eba6e63c47fa251ff56c133f40c20c0fa7000e2f4',
    'scripts/pool_training_memory.py': '3c482f79514a11d1fd65a7ecb033a3ec8a18bbd72e26ce5196948695f7ee93f8',
    'scripts/local_memory_variants.py': 'c1610140bf517fc26fbb41e541ccf0f135dbacc59df3a3ca880d1e1a4b599de6',
    'scripts/chunked_hypernetwork.py': 'ecf04b58a90bee6211f9fda3712d73649e89f9c42fa01179caebbe48cbe26afd',
    'scripts/lossless_layer_norm.py': '0bd292f45fdceb9eda11c1bff970a2a90f9e645c08f5135c02dcea9d36da1d8d',
    'scripts/lossless_mlp.py': 'b7849b1455a5d62f034ae83ad6a4a86b532e03398323a8d9c7398934a4807872',
}
# The guard compares paths only, so the model, warmup and evaluation content is pinned here (bundle
# manifest docs/raw-bpb-handoff/BUNDLE_MANIFEST.json, equal to plans/zett-modal-20k-inputs.json). The
# Modal launcher hashed every input at the start of each segment; so does each job. The recipe, corpus
# and pool are pinned by the hashes the trainer puts into run_config.json, which the guard requires to
# equal the source run's.
INPUT_SHA256 = {
    'model/config.json': '33397f6af8090f7290f27ce6fb1cd23a95fd0915a5c648dfd10b6002aaf7fc48',
    'model/model.safetensors': '1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0',
    'model/tokenizer.json': '9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c',
    'warmup/config.json': '864a608717ca78bb73b059caa5bf47cb4ceb00a3a94cc4e406a57cd8601f4cb8',
    'warmup/model.safetensors': 'a41fb71cadc201ae6bbdfa5baf5abb225f58da1b7a8f4b9fc70b7575f2b0647b',
    'eval/books-en.jsonl.gz': 'be41f082eab2105947f1ef6be6b2bcf7d1760dbb824c7d264425163d332943d1',
    'eval/code.jsonl.gz': '135e3dabd9b37eacceef78b06714a91bb7b61e756e84ee4cd2cf2e007c8d6a5c',
    'eval/legal-en.jsonl.gz': '0018bf162ac8dc639ab7666330a70bd44b32c5a13f4a169147260253915a2320',
    'eval/legal.jsonl.gz': '0018bf162ac8dc639ab7666330a70bd44b32c5a13f4a169147260253915a2320',
    'eval/math-en.jsonl.gz': '6c2c80aa14179af6f8772b55d383961cead8ba11038eaa9db96c74b96aa8208d',
    'eval/math.jsonl.gz': '6c2c80aa14179af6f8772b55d383961cead8ba11038eaa9db96c74b96aa8208d',
    'eval/medical-en.jsonl.gz': '2240a09c7d24a089913f755205b190ec1fc3bb54b915d121e0b84db9b7b61489',
    'eval/medical.jsonl.gz': '2240a09c7d24a089913f755205b190ec1fc3bb54b915d121e0b84db9b7b61489',
    'eval/papers-en.jsonl.gz': 'e52eaa93351b7cf6f997ba20c1c345dc3ddffa51a6fec35ed6971b01ad55f137',
    'eval/qa-en.jsonl.gz': '6016847e1cb896a19480cc8f706d17c4f3c67dd33866d8f4759c476f73587f43',
    'eval/web-ar.jsonl.gz': '46fdaf8aef2d19512d50d702f22cdb070a14f1daac44306e380b93dec0121242',
    'eval/web-en.jsonl.gz': '63389c9f58edd9cf55ac9576ea0e94c8704d65e5a9375004b59bbc7eff3a2a91',
    'eval/web-es.jsonl.gz': '7d449d800de68abd3a3cc43441944d7bdc2983a6897454d5c2c4b62f98c9b0a2',
    'eval/web-fr.jsonl.gz': '031e9e8dbb7f40f55f70d130b8ff9318550ce716ba09bc4814fbe3fa295cdd7d',
    'eval/web-hi.jsonl.gz': 'd7f3b27038894ff1e027991a3414bd64e479fcbc19e3b9e4e8c93ec757a82d65',
    'eval/web-ja.jsonl.gz': '9696fc7d8a59234b6e164a5b48a48a42f09fa0e072b15bbe583afce09743dea3',
    'eval/web-ru.jsonl.gz': 'f7567922cd1bb0cc04cd27e8cea2f96e0f2241bb349b4ec9565d0213e5042f9f',
    'eval/web-zh.jsonl.gz': '61b8fd1ad71c5fdca8f20260ec85d271493c6f6da62f642ed150f3feb47d60b1',
    'eval/wiki-ar.jsonl.gz': '4c62111545d430d6cb4d032ff0033c953b2b96a8fe697ce2bf2f2177f21644bf',
    'eval/wiki-en.jsonl.gz': '8e75c40ebab8f81220c1bc37a7bad0c694a540b354ff83474f1ad77cffcaec13',
    'eval/wiki-es.jsonl.gz': '79ee5763f65ef3d4aea51a5428c66ffff71afc2d400872b70fc07c0110951694',
    'eval/wiki-fr.jsonl.gz': '52bc188f3b058fd2ffa6e5c17bbf204219efc2e25f5af7c8e02ee43277cf791f',
    'eval/wiki-hi.jsonl.gz': '21e64c6a67e318fe1406f66e591eec36f1bfb1698e0360ff59c71dfad4d59ba9',
    'eval/wiki-ja.jsonl.gz': 'b9556b92590824df366fa888625882ef1c4603293ca8d3e32f3eeb8a6c3ba2ed',
    'eval/wiki-ru.jsonl.gz': 'd806ce0cdd9912d554cb89baa954635322c2ca8d1f94fc9f75d15f658f34b780',
    'eval/wiki-zh.jsonl.gz': '9fc868799dc030fc3871a35a39889abbb0db8a36c0fed90f6d43f3c712ab18ba',
}
INPUT_REQUIRED = ('recipe.json', 'corpus/manifest.json', 'pool/full-results.json', 'pool/plan.json')
# The run's files as they stood on Modal at update 20,000: the configuration is the bundle's
# uniform_run_config.json (the Hub's run/run_config.json is the update-4,088 snapshot), the held-out
# tokenizers equal both the bundle's uniform_heldout_tokenizers.json and the Hub copy, and
# initial_eval.json (the trainer's "more than doubled" reference) is the Hub copy.
SOURCE_RUN_CONFIG_SHA256 = '794c45ad0a11a76363ee10b947a6c3fdc615a2b0c9a1ea725f3843f7f497a210'
RUN_FILE_SHA256 = {
    'heldout_tokenizers.json': 'f2731fdda25480376cae15e6e8902d8dd3f3884d9c2463d2c1d394714325b6dd',
    'initial_eval.json': '3a817a3b11d64203c236b9fb8af9c5d6a0c1a592c160f4e5e5afd4f3d74d1c69',
}
# checkpoints/step-020000/manifest.json of qingy2024/anytok-pool-smollm2-20k at revision 3392c838; it
# lists state.pt as e6079237..., 5,988,373 bytes.
RESTART_20000_MANIFEST_SHA256 = 'cb56dc7926d5322c027a263c5b4740d0fe5ff1dbd6cb8458fe67f279c51a79ab'
# The source run's Modal image (scripts/modal_anytok_pool_20k.py) and docs/raw-bpb-handoff/requirements.txt.
SOFTWARE_PINS = {'torch': '2.15.0', 'transformers': '5.15.1', 'tokenizers': '0.22.2', 'numpy': '2.3.5',
                 'safetensors': '0.8.0', 'accelerate': '1.14.0'}
PYTHON_VERSION = (3, 12)
# The source run's evaluation of the step-20,000 weights
# (reports/rl-tokenizer-selection-20k/data/training/sanity.csv, rows uniform,20000,T1 and T2).
LOGGED_EVAL_20000 = (
    dict(tokenizer='T1', generated_bpb=1.0489674048491955, canonical_bpb=1.0021875894374956,
         examples=92, bytes=10452, truncated_forms=596),
    dict(tokenizer='T2', generated_bpb=1.0187582314438266, canonical_bpb=1.0025872303371415,
         examples=92, bytes=10610, truncated_forms=88),
)
TRAINER_MODULES = ('hf_hypernet', 'pool_training_memory', 'chunked_hypernetwork', 'local_memory_variants',
                   'lossless_layer_norm', 'lossless_mlp')


class RestartEvaluated(Exception):
    """Unwinds the trainer's main() once the restart is loaded and evaluated, before any update."""

    def __init__(self, results):
        super().__init__('evaluated the restart')
        self.results = results


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def hash_files(folder, names):
    """SHA-256 of several files at once: hashlib releases the GIL, so a save's idle GPU time shrinks."""
    names = list(names)
    with ThreadPoolExecutor(max_workers=max(1, min(4, len(names)))) as pool:
        return dict(zip(names, pool.map(lambda name: sha256(folder / name), names)))


def atomic_write(path, text):
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    temporary.write_text(text)
    os.replace(temporary, path)


def fsync_folder(folder):
    """Make a save durable before compaction removes older restart state (the Modal volume commit).

    As hyak/train/retention.fsync_checkpoint: every file, every directory, the folder and its parent
    (the trainer's rename). Errors on files propagate, so the older restart is then kept.
    """
    directories = [folder]
    for path in sorted(folder.rglob('*')):
        if path.is_symlink():
            continue
        if path.is_dir():
            directories.append(path)
        elif path.is_file():
            descriptor = os.open(path, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    for directory in [*reversed(directories), folder.parent]:
        try:
            descriptor = os.open(directory, os.O_RDONLY)
        except OSError:
            continue
        try:
            os.fsync(descriptor)
        except OSError:
            pass  # some filesystems refuse fsync on a directory; the files above are what matters
        finally:
            os.close(descriptor)


def redact(text):
    user = os.environ.get('USER', '')
    return re.sub(r'(?<=/)' + re.escape(user) + r'(?![\w.-])', '<user>', text) if user else text


def say(stage, **fields):
    print(json.dumps(dict(stage=stage, at_utc=now(), **fields)), flush=True)


def finite(value):
    """JSON without NaN or infinity: a non-finite evaluation must not break status.json."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    return value


def step_of(folder):
    return int(folder.name.removeprefix('step-'))


def step_folders(run):
    """[(step, folder)] of the run's step-* entries; anything but a step-NNNNNN folder stops the job.

    The trainer and the compaction parse every step-* name, so an odd one would otherwise end the job
    in the middle of a save, after up to 500 paid updates.
    """
    rows = []
    for path in sorted(run.glob('step-*')):
        match = STEP_NAME.fullmatch(path.name)
        if not match or path.is_symlink() or not path.is_dir():
            raise ValueError(f'Unexpected entry {path.name} in the run folder: only step-NNNNNN folders may be '
                             f'named step-*. Remedy: move it out of the run folder')
        rows.append((int(match.group(1)), path))
    return rows


def newest_full_restart(run):
    """The folder the trainer resumes from: the newest step folder that holds state.pt."""
    full = sorted(p for p in run.glob('step-*') if p.is_dir() and (p / 'state.pt').is_file())
    return full[-1] if full else None


def plain_files(folder):
    return {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()} - {'manifest.json'}


def verify_code(code):
    """Every staged file must be the pinned one, and nothing importable may sit beside them."""
    for name, expected in sorted(CODE_SHA256.items()):
        path = code / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError('Staged code differs from the pinned file: ' + name)
    # code/ and code/scripts come first on sys.path: a stray module, extension, sourceless .pyc, .pth or
    # package there would shadow the environment's own.
    for folder in (code, code / 'scripts', code / 'hf_hypernet'):
        for path in folder.iterdir():
            name = path.relative_to(code).as_posix()
            if path.is_dir():
                if name not in ('scripts', 'hf_hypernet') and any(
                        (path / ('__init__' + suffix)).exists() for suffix in ('.py', '.pyc', '.so')):
                    raise ValueError('Unexpected package in the staged code: ' + name)
            elif path.suffix in ('.py', '.pyc', '.so', '.pth') and name not in CODE_SHA256:
                raise ValueError('Unexpected module in the staged code: ' + name)
    return dict(CODE_SHA256)


def verify_inputs(inputs):
    for name in INPUT_REQUIRED:
        if not (inputs / name).is_file():
            raise ValueError('Missing input: ' + name)
    # The trainer evaluates every eval/*.jsonl.gz whose bucket it knows, so no unpinned file may join.
    extra = sorted(p.relative_to(inputs).as_posix() for p in (inputs / 'eval').glob('*.jsonl.gz')
                   if p.relative_to(inputs).as_posix() not in INPUT_SHA256)
    if extra:
        raise ValueError('Unexpected evaluation file: ' + ', '.join(extra))
    for name, expected in sorted(INPUT_SHA256.items()):
        path = inputs / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError('Input differs from its bundle manifest: ' + name)
    # The trainer stores the resolved warmup path; the guard needs its last folder name to stay "warmup".
    if (inputs / 'warmup').resolve().name != 'warmup':
        raise ValueError('inputs/warmup must not resolve to a folder of another name')


def verify_run_files(run):
    """The run files the trainer reads, as the source run had them at update 20,000.

    run_config.json is the source configuration until the first resume rewrites it; from then on the
    guard's run_config.modal.json keeps the source configuration and the trainer itself refuses any
    change to the rewritten one.
    """
    for name in RUN_FILES:
        if not (run / name).is_file():
            raise ValueError('Missing run file: ' + name)
    for name, expected in sorted(RUN_FILE_SHA256.items()):
        if sha256(run / name) != expected:
            raise ValueError('Run file differs from the source run\'s: ' + name)
    source = run / 'run_config.modal.json'
    if not source.is_file():
        source = run / 'run_config.json'
    if sha256(source) != SOURCE_RUN_CONFIG_SHA256:
        raise ValueError(f'{source.name} is not the source run\'s step-20,000 configuration '
                         f'(the bundle\'s uniform_run_config.json)')


def installed_version(name):
    from importlib import metadata
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def verify_software():
    """The tokenizers, the Unigram encoding and every random stream depend on these versions."""
    found = {name: installed_version(name) for name in SOFTWARE_PINS}
    python = '.'.join(map(str, sys.version_info[:3]))
    wrong = [f'{name} {found[name]} (pinned {expected})' for name, expected in SOFTWARE_PINS.items()
             if (found[name] or '').split('+')[0] != expected]
    if tuple(sys.version_info[:2]) != PYTHON_VERSION:
        wrong.insert(0, f'Python {python} (pinned {".".join(map(str, PYTHON_VERSION))})')
    if wrong:
        raise ValueError('The environment differs from the source run\'s image: ' + ', '.join(wrong))
    return dict(python=python, **found)


def describe_device(torch_module):
    """The CUDA build and the GPU, for the record: they decide the dropout masks and kernel numerics."""
    cuda = getattr(torch_module, 'cuda', None)
    record = dict(torch_cuda=getattr(getattr(torch_module, 'version', None), 'cuda', None), gpu=None)
    try:
        if cuda is not None and cuda.is_available():
            record['gpu'] = cuda.get_device_name(0)
    except Exception as error:  # a record only; the trainer itself refuses a missing GPU
        record['gpu'] = f'unknown ({type(error).__name__})'
    return record


def verify_restart(folder, step, trainer_sha256):
    """The restart a job starts from must match its manifest, as the Modal launcher checked each segment."""
    if not (folder / 'manifest.json').is_file():
        raise ValueError(f'The restart has no manifest (a job stopped between its save and the manifest?): '
                         f'{folder.name}')
    if step == START and sha256(folder / 'manifest.json') != RESTART_20000_MANIFEST_SHA256:
        raise ValueError(f'{folder.name}/manifest.json is not the published step-20,000 manifest')
    manifest = json.loads((folder / 'manifest.json').read_text())
    if (manifest.get('kind') != 'full_restart_checkpoint' or manifest.get('step') != step
            or manifest.get('trainer_sha256') != trainer_sha256 or set(manifest.get('files', {})) != set(FULL_FILES)):
        raise ValueError(f'Invalid restart manifest: {folder.name}')
    present = sorted(p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file())
    if present != sorted(set(FULL_FILES) | {'manifest.json'}):
        raise ValueError(f'Unexpected files in the restart: {folder.name}')
    for name, expected in manifest['files'].items():
        path = folder / name
        if path.stat().st_size != expected['bytes'] or sha256(path) != expected['sha256']:
            raise ValueError(f'Restart checksum mismatch: {folder.name}/{name}')
    return dict(step=step, bytes=sum(row['bytes'] for row in manifest['files'].values()))


class RunLock:
    """The trainer's own run/.run.lock, held while the pre-flight changes the run folder.

    flock conflicts between two opens even in one process, so it is released before the trainer's
    main() takes it; a second job that slips in between makes that main() refuse, which is safe.
    """

    def __init__(self, run):
        self.path = run / '.run.lock'

    def __enter__(self):
        self.handle = self.path.open('a+')
        try:
            fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.handle.close()
            raise RuntimeError('Another process is training in this run folder (run/.run.lock is held)') from error
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.handle, fcntl.LOCK_UN)
        self.handle.close()


def preflight(run, trainer_sha256):
    """Repair what a killed job leaves behind, as hyak/train/retention.preflight did for the 20k runs.

    Call with the run lock held. In order:
      1. refuse step-* entries that are not step-NNNNNN folders (nothing is changed);
      2. delete the trainer's .writing-* staging folders (a save killed before its rename) and the
         wrapper's own .manifest.json.*.tmp files;
      3. finish an interrupted compaction: a manifest that already says weights-only while optimizer.pt
         or state.pt is still there (the manifest is rewritten first, then the two files go);
      4. finish an interrupted deletion: an off-grid folder older than the newest full restart without
         state.pt is the remainder of the trainer's prune (every off-grid save is a full restart);
      5. adopt a newest full restart without manifest.json (a kill between the trainer's rename and the
         manifest) when it holds exactly the five files: the trainer renames a save into place only once
         it is written. Only after 20,000 and once the guard has kept run_config.modal.json, which proves
         the save was made by this continuation;
      6. move every step folder newer than the newest full restart out of the run folder, to
         <run>.interrupted/<utc>/, since the trainer raises FileExistsError when it replays onto one.
    """
    report = dict(removed_staging=[], removed_temporaries=[], finished_compactions=[], finished_deletions=[],
                  adopted=None, moved_aside=[], moved_to=None)
    steps = step_folders(run)
    for path in sorted(run.glob('.writing-*')):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
        report['removed_staging'].append(path.name)
    for _, folder in steps:
        for path in sorted(folder.glob('.manifest.json.*.tmp')):
            path.unlink()
            report['removed_temporaries'].append(f'{folder.name}/{path.name}')
    for step, folder in steps:
        if step <= START or not (folder / 'manifest.json').is_file():
            continue
        if json.loads((folder / 'manifest.json').read_text()).get('kind') == 'weights_only_checkpoint' and any(
                (folder / name).exists() for name in ('optimizer.pt', 'state.pt')):
            (folder / 'optimizer.pt').unlink(missing_ok=True)
            (folder / 'state.pt').unlink(missing_ok=True)
            report['finished_compactions'].append(step)
    full = [(step, folder) for step, folder in steps if (folder / 'state.pt').is_file()]
    if not full:
        raise ValueError('The run folder holds no full restart')
    newest_step, newest = full[-1]
    for step, folder in steps:
        if START < step < newest_step and step % CHECKPOINT_INTERVAL and not (folder / 'state.pt').is_file():
            shutil.rmtree(folder)
            report['finished_deletions'].append(step)
    if not (newest / 'manifest.json').is_file():
        previous = f'step-{full[-2][0]:06d}' if len(full) > 1 else None
        aside = (f'Remedy: move {newest.name} out of the run folder (for example into {run.name}.interrupted/manual/) '
                 f'and the next job resumes from {previous}' if previous
                 else 'It is the run\'s only full restart: restore the run folder by hand')
        if plain_files(newest) != set(FULL_FILES):
            raise ValueError(f'The newest full restart {newest.name} has no manifest and holds '
                             f'{sorted(plain_files(newest))}, not a whole save. {aside}')
        if newest_step <= START or not (run / 'run_config.modal.json').is_file():
            raise ValueError(f'The newest full restart {newest.name} has no manifest, and nothing proves this '
                             f'continuation wrote it. {aside}')
        write_manifest(newest, newest_step, trainer_sha256)
        fsync_folder(newest)
        report['adopted'] = newest_step
    later = [(step, folder) for step, folder in steps if step > newest_step and folder.exists()]
    if later:
        archive = run.parent / f'{run.name}.interrupted' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        archive.mkdir(parents=True)
        for step, folder in later:
            shutil.move(str(folder), str(archive / folder.name))
            report['moved_aside'].append(step)
        report['moved_to'] = redact(str(archive))
    return report


def trainer_argv(code, inputs, output, stop_at_update=None, max_updates=None):
    """The Modal launcher's sys.argv (scripts/modal_anytok_pool_20k.py, train_segment), with --resume."""
    stop = (['--stop-at-update', str(stop_at_update)] if stop_at_update is not None
            else ['--max-updates-this-run', str(max_updates)])
    return [str(code / TRAINER),
            '--recipe', str(inputs / 'recipe.json'),
            '--data-dir', str(inputs / 'corpus'),
            '--data-manifest', str(inputs / 'corpus/manifest.json'),
            '--eval-dir', str(inputs / 'eval'),
            '--output', str(output),
            '--warmup-checkpoint', str(inputs / 'warmup'),
            '--model', str(inputs / 'model'),
            '--tokenizer-pool', str(inputs / 'pool'),
            '--microbatch-size', '32', '--save-every', str(CHECKPOINT_INTERVAL),
            '--protected-steps', *map(str, REQUESTED_PROTECTED),
            '--eval-every', str(CHECKPOINT_INTERVAL),
            *stop,
            '--seed', '42', '--resume']


def migration(saved, requested, checkpoint_step, code_sha256, environment=None):
    """The record of the one allowed change, or ValueError for anything else."""
    trainer_sha256 = code_sha256[TRAINER]
    if checkpoint_step != START:
        raise ValueError('Settings may differ only when resuming the step-20,000 restart')
    if saved.get('training_script_sha256') != trainer_sha256 or requested.get('training_script_sha256') != trainer_sha256:
        raise ValueError('Only the Uniform run with its own trainer may continue')
    changed = sorted(key for key in set(saved) | set(requested) if saved.get(key) != requested.get(key))
    if not set(changed) <= ALLOWED_CHANGES:
        raise ValueError('Material training settings changed: ' + ', '.join(sorted(set(changed) - ALLOWED_CHANGES)))
    for key in sorted(set(changed) & set(LOCATIONS)):
        before, after = saved.get(key), requested.get(key)
        if not (isinstance(before, str) and isinstance(after, str) and Path(before).name
                and Path(before).name == Path(after).name):
            raise ValueError('Input changed beyond its location: ' + key)
    if saved.get('protected_steps') != SAVED_PROTECTED or requested.get('protected_steps') != REQUESTED_PROTECTED:
        raise ValueError('The protected saves may only grow from 500..20,000 to 500..40,000 (every 500)')
    changes = {key: dict(before=saved[key], after=redact(requested[key])) for key in changed if key in LOCATIONS}
    changes['protected_steps'] = dict(before='500..20000 every 500 (40 saves)', after='500..40000 every 500 (80 saves)')
    return dict(
        stage='execution_migration', step=checkpoint_step,
        reason='Moved from one Modal B300 to one Tillicum H200 and continued from update 20,000 to 40,000: '
               'same trainer, restart state, inputs, training settings and software versions, so the '
               'host-side random streams, data order, pool picks, schedule and cadence continue exactly; '
               'the inputs moved, every save on the 500 grid up to 40,000 is protected, and the '
               'hypernetwork runs with the GPU-only memory execution. Dropout masks and kernel numerics '
               'on the GPU differ from what the B300 would have produced, because the GPU type changed',
        changed=changed, changes=changes,
        memory_execution='optimized',
        memory_hook='pool_training_memory.apply_gpu_memory_fix(hypernetwork, chunk_rows=16384) once, at the '
                    'trainer\'s first make_optimizer_groups call with the hypernetwork, after it set '
                    'activation_checkpointing and activation_checkpoint_input (the order of the H200 trainer '
                    'c411e683); the trainer\'s own embedding backward is kept',
        memory_source_sha256={name: code_sha256['scripts/' + name] for name in sorted(MEMORY_FILES)},
        training_script_sha256=trainer_sha256,
        environment=environment,
        source_config='run_config.modal.json (the bundle\'s uniform_run_config.json, the run\'s configuration '
                      'on Modal at update 20,000)')


def keep_source_config(output):
    """Keep the run's configuration as it was on Modal before the trainer rewrites it, once."""
    kept = output / 'run_config.modal.json'
    if not kept.exists():
        atomic_write(kept, (output / 'run_config.json').read_text())


def install_guard(trainer, output, code_sha256, environment=None):
    original = trainer.check_resume_settings

    def checked(saved, requested, allow_microbatch_migration, checkpoint_step, allow_min_chars_migration=False):
        if saved == requested:
            return original(saved, requested, allow_microbatch_migration, checkpoint_step, allow_min_chars_migration)
        event = migration(saved, requested, checkpoint_step, code_sha256, environment)
        keep_source_config(output)
        return event

    trainer.check_resume_settings = checked


def install_memory_fix(trainer, memory, on_installed=None):
    """Apply the memory execution where the H200 trainer applies it: after the two checkpoint flags.

    The trainer's first make_optimizer_groups call is make_optimizer_groups(hn, 0.0), after it sets
    hn.model.activation_checkpointing and hn.activation_checkpoint_input and before any forward pass.
    The fix only rebinds forward methods, so the parameter list the trainer collected just before
    stays valid; that is checked here.
    """
    original = trainer.make_optimizer_groups
    state = dict(hypernetwork=None)

    def groups(module, learning_rate):
        if isinstance(module, trainer.ZettHypernet):
            if state['hypernetwork'] is not None:
                raise ValueError('The hypernetwork reached make_optimizer_groups twice')
            if not (module.model.activation_checkpointing is True and module.activation_checkpoint_input is True):
                raise ValueError('Memory execution requested before the trainer set its activation-checkpoint flags')
            before = [(name, id(p), p.requires_grad) for name, p in module.named_parameters()]
            memory.apply_gpu_memory_fix(module, chunk_rows=MEMORY_CHUNK_ROWS)
            if [(name, id(p), p.requires_grad) for name, p in module.named_parameters()] != before:
                raise ValueError('Memory execution changed the hypernetwork parameters')
            state['hypernetwork'] = module
            # The migration event is written once, at the first resume; this line is each job's own proof.
            installed = dict(chunk_rows=MEMORY_CHUNK_ROWS,
                             activation_checkpointing=module.model.activation_checkpointing,
                             activation_checkpoint_input=module.activation_checkpoint_input)
            say('memory_fix_installed', **installed)
            if on_installed is not None:
                on_installed(dict(installed, installed_at=now()))
        elif state['hypernetwork'] is None:
            raise ValueError('The trainer built optimizer groups before the hypernetwork')
        return original(module, learning_rate)

    trainer.make_optimizer_groups = groups
    return state


def write_manifest(checkpoint, step, trainer_sha256):
    names = sorted(p.relative_to(checkpoint).as_posix() for p in checkpoint.rglob('*') if p.is_file())
    if set(names) != set(FULL_FILES):
        raise ValueError(f'Unexpected files in a new save: {checkpoint.name}')
    digests = hash_files(checkpoint, names)
    manifest = {'step': step, 'kind': 'full_restart_checkpoint',
                'files': {name: {'bytes': (checkpoint / name).stat().st_size, 'sha256': digests[name]}
                          for name in names},
                'trainer_sha256': trainer_sha256}
    atomic_write(checkpoint / 'manifest.json', json.dumps(manifest, indent=2) + '\n')
    return manifest


def compact_grid_checkpoints(run):
    """scripts/modal_anytok_pool_20k.py's compaction for the steps after 20,000.

    A save on the 500 grid that is not a multiple of 2,000 keeps only its weights once a newer full
    restart on the grid exists. One difference from Modal: a newer full restart off the grid (a stop
    between saves) does not count, because the trainer deletes it before its next save, so the last
    grid restart stays full until the next grid save is written. Off-grid saves are never touched (the
    trainer prunes them), nor anything at or below 20,000, nor the newest save.
    """
    checkpoints = sorted(p for p in run.glob('step-*') if p.is_dir())
    grid_full = [p for p in checkpoints if (p / 'state.pt').is_file() and step_of(p) % CHECKPOINT_INTERVAL == 0]
    kept = {grid_full[-1] if grid_full else None, checkpoints[-1] if checkpoints else None}
    changed = []
    for checkpoint in checkpoints:
        step = step_of(checkpoint)
        if (step <= START or step % CHECKPOINT_INTERVAL or step % RESUME_INTERVAL == 0 or checkpoint in kept):
            continue
        manifest_path = checkpoint / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        if manifest['kind'] == 'weights_only_checkpoint':
            continue
        if manifest['kind'] != 'full_restart_checkpoint':
            raise ValueError(f'Unknown checkpoint kind at {checkpoint.name}')
        digests = hash_files(checkpoint, WEIGHT_FILES)
        for name in WEIGHT_FILES:
            expected = manifest['files'][name]
            if (checkpoint / name).stat().st_size != expected['bytes'] or digests[name] != expected['sha256']:
                raise ValueError(f'Weight checksum mismatch: {checkpoint.name}/{name}')
        manifest['kind'] = 'weights_only_checkpoint'
        manifest['files'] = {name: manifest['files'][name] for name in WEIGHT_FILES}
        atomic_write(manifest_path, json.dumps(manifest, indent=2) + '\n')
        (checkpoint / 'optimizer.pt').unlink(missing_ok=True)
        (checkpoint / 'state.pt').unlink(missing_ok=True)
        changed.append(step)
    return changed


def install_saves(trainer, trainer_sha256):
    original = trainer.save_checkpoint

    def save_and_compact(output, step, *args, **kwargs):
        original(output, step, *args, **kwargs)
        checkpoint = Path(output) / f'step-{step:06d}'
        manifest = write_manifest(checkpoint, step, trainer_sha256)
        fsync_folder(checkpoint)
        say('checkpoint_manifest', step=step, bytes=sum(row['bytes'] for row in manifest['files'].values()))
        compacted = compact_grid_checkpoints(Path(output))
        if compacted:
            say('compacted_checkpoints', steps=compacted)

    trainer.save_checkpoint = save_and_compact


class Status:
    """status.json in the dashboard's progress_json shape, rewritten atomically after every logged row.

    completed/total count absolute updates (20,000 of 40,000 at the start); continuation_completed and
    continuation_total count this continuation's 20,000 updates. A stop timer may write from its own
    thread, hence the lock.
    """

    def __init__(self, run, start_step, torch_module=None):
        self.run, self.torch = run, torch_module
        self.started, self.start_step = time.monotonic(), start_step
        self.account = os.environ.get('SLURM_JOB_ACCOUNT') or 'local'
        self.fields = dict(step=start_step, job_start_step=start_step, started_at=now())
        self.stage = 'starting'
        self.lock = threading.RLock()

    def peak_reserved_gib(self):
        cuda = getattr(self.torch, 'cuda', None)
        return round(cuda.max_memory_reserved() / 2**30, 2) if cuda is not None else None

    def note(self, **fields):
        with self.lock:
            self.fields.update(fields)

    def row(self, event):
        with self.lock:
            stage = event.get('stage', 'unknown')
            if stage == 'paused_at':
                stage = 'complete' if event['step'] >= STOP else 'stopped'
            if isinstance(event.get('step'), int):
                self.fields['step'] = event['step']
            if stage == 'train':
                # The trainer resets the peak counters at the start of each update and logs the allocated
                # peak, which decides whether a draw fits. Under expandable segments the reserved figure
                # sits near the 139.81 GiB ceiling on every update, so it is for information only.
                last = {key: event.get(key) for key in ('loss_nats_per_token', 'peak_gib', 'tokenizer_vocab_size',
                                                         'tokenizer_pool_index', 'seconds')}
                last['peak_reserved_gib'] = self.peak_reserved_gib()
                self.fields['last_update'] = last
                peak = self.fields.get('job_peak', {})
                for key in ('peak_gib', 'peak_reserved_gib'):
                    if isinstance(last[key], (int, float)) and last[key] > peak.get(key, {}).get('gib', -1):
                        peak[key] = dict(gib=last[key], step=event['step'], vocab_size=last['tokenizer_vocab_size'])
                self.fields['job_peak'] = peak
            elif stage == 'eval':
                self.fields['last_eval'] = dict(step=event['step'], results=[
                    {key: result.get(key) for key in ('generated_bpb', 'canonical_bpb')} for result in event['results']])
            self.write(stage)

    def write(self, stage, **fields):
        with self.lock:
            self.stage = stage
            self.fields.update(fields)
            step = self.fields['step']
            elapsed = time.monotonic() - self.started
            done = step - self.start_step
            eta = round((STOP - step) * elapsed / done, 1) if done > 0 and step < STOP else None
            ended = stage in ('complete', 'stopped', 'failed')
            row = dict(self.fields)
            row.update(at_utc=now(), stage=stage, step=step, completed=step, total=STOP,
                       continuation_completed=step - START, continuation_total=STOP - START, platform=PLATFORM,
                       profiles=[self.account], elapsed_seconds=round(elapsed, 1), eta_seconds=eta)
            row['state'] = stage if ended else 'running'
            row['workers'] = [] if ended else [dict(
                id=os.environ.get('SLURM_JOB_ID', str(os.getpid())), profile=self.account, platform=PLATFORM,
                state=stage, started_at=self.fields['started_at'], eta_seconds=eta)]
            atomic_write(self.run / 'status.json', json.dumps(finite(row), allow_nan=False) + '\n')


def report_failure(run, error, status=None):
    """Mark status.json failed, also for a refusal before the trainer runs; never masks the error itself.

    A job that another live job's lock turned away leaves that job's status.json alone.
    """
    text = redact(f'{type(error).__name__}: {error}')[:1000]
    try:
        if status is not None:
            if not str(error).startswith('Another process is already training'):
                status.write('failed', error=text)
            return
        if not run.is_dir():
            return
        try:
            lock = RunLock(run).__enter__()
        except RuntimeError:
            say('status_left_alone', reason='another process holds run/.run.lock')
            return
        try:
            try:
                row = json.loads((run / 'status.json').read_text())
            except (OSError, ValueError):
                row = {}
            row = row if isinstance(row, dict) else {}
            row.update(at_utc=now(), stage='failed', state='failed', workers=[], eta_seconds=None, error=text,
                       total=STOP, continuation_total=STOP - START, platform=PLATFORM,
                       profiles=[os.environ.get('SLURM_JOB_ACCOUNT') or 'local'])
            atomic_write(run / 'status.json', json.dumps(finite(row), allow_nan=False) + '\n')
        finally:
            lock.__exit__(None, None, None)
    except Exception as problem:
        say('status_write_failed', error=redact(f'{type(problem).__name__}: {problem}')[:300])


def install_status(trainer, run, start_step):
    status = Status(run, start_step, getattr(trainer, 'torch', None))
    original = trainer.record

    def record(output, event):
        original(output, event)
        # Monitoring only: the Modal launcher had no status file, so its failure must not end training.
        try:
            status.row(event)
        except Exception as error:
            say('status_write_failed', error=redact(f'{type(error).__name__}: {error}')[:300])

    trainer.record = record
    return status


class StopTimer(threading.Thread):
    """SIGTERM to this process after `seconds`, but only once a Python handler is installed.

    Before the trainer's main() installs its handler, SIGTERM's default action would kill the job with
    nothing saved, so the timer waits for it.
    """

    def __init__(self, seconds, before=None):
        super().__init__(daemon=True)
        self.seconds, self.before, self.cancelled = seconds, before, threading.Event()

    def run(self):
        if self.cancelled.wait(self.seconds):
            return
        while not callable(signal.getsignal(signal.SIGTERM)):
            if self.cancelled.wait(1.0):
                return
        if self.before is not None:
            try:
                self.before()
            except Exception:
                pass  # a status line must not keep the stop from being sent
        os.kill(os.getpid(), signal.SIGTERM)

    def cancel(self):
        self.cancelled.set()


def start_stop_timer(seconds, before=None):
    """As the Modal launcher did: the trainer then stops itself cleanly even if Slurm's signal never arrives."""
    timer = StopTimer(seconds, before)
    timer.start()
    return timer


def load_trainer(code):
    sys.path[:0] = [str(code / 'scripts'), str(code)]
    spec = importlib.util.spec_from_file_location('uniform_40k_trainer', code / TRAINER)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    spec = importlib.util.spec_from_file_location('pool_training_memory', code / 'scripts/pool_training_memory.py')
    memory = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(memory)
    sys.modules['pool_training_memory'] = memory
    # The memory execution imports lossless_mlp only at the first forward; load it now so it is checked.
    importlib.import_module('lossless_mlp')
    names = [*TRAINER_MODULES, *sorted(name for name in sys.modules if name.startswith('hf_hypernet.'))]
    for name in names:
        module = sys.modules.get(name)
        if module is None or not getattr(module, '__file__', None):
            raise ValueError(f'{name} was not loaded from the staged code')
        if not Path(module.__file__).resolve().is_relative_to(code):
            raise ValueError(f'{name} was imported from outside the staged code')
    return trainer, memory


def run_trainer(trainer, argv):
    old_argv = sys.argv
    sys.argv = argv
    try:
        trainer.main()
    finally:
        sys.argv = old_argv


def compare_with_logged(results, tolerance):
    rows, differences, counts_equal = [], [], len(results) == len(LOGGED_EVAL_20000)
    for result, logged in zip(results, LOGGED_EVAL_20000):
        same = all(result.get(key) == logged[key] for key in ('examples', 'bytes', 'truncated_forms'))
        counts_equal = counts_equal and same
        for metric in ('generated_bpb', 'canonical_bpb'):
            differences.append(abs(result[metric] - logged[metric]))
        rows.append(dict(tokenizer=logged['tokenizer'], generated_bpb=result['generated_bpb'],
                         canonical_bpb=result['canonical_bpb'], logged_generated_bpb=logged['generated_bpb'],
                         logged_canonical_bpb=logged['canonical_bpb'], examples=result.get('examples'),
                         bytes=result.get('bytes'), truncated_forms=result.get('truncated_forms'),
                         counts_equal_logged=same))
    largest = max(differences) if differences else None
    return dict(stage='eval20000_check', step=START, results=rows, max_abs_difference=largest, tolerance=tolerance,
                passed=bool(counts_equal and largest is not None and largest <= tolerance))


def evaluate_restart(args, code, inputs, run, code_sha256, software):
    """Load step-20,000 as a resume does, evaluate it with the trainer's evaluate(), train nothing.

    The trainer runs on a scratch output folder that holds copies of the three run files and a link to
    run/step-020000, so its lock, the guard's record and run_config.json land there, not in the run.
    Three trainer functions are wrapped for this mode only: enable_byte_fallbacks and
    separate_input_embeddings_and_freeze_output pass through and hand over the objects main() built,
    and prime_sampler, which main() calls once the restart's weights, optimizer and random state are
    loaded and before the first update, evaluates and unwinds main().
    """
    restart = run / f'step-{START:06d}'
    verify_restart(restart, START, code_sha256[TRAINER])
    with tempfile.TemporaryDirectory(prefix='uniform-40k-eval20000-') as temporary:
        scratch = Path(temporary) / 'run'
        scratch.mkdir()
        for name in RUN_FILES:
            shutil.copyfile(run / name, scratch / name)
        (scratch / restart.name).symlink_to(restart, target_is_directory=True)
        trainer, memory = load_trainer(code)
        environment = dict(software, **describe_device(getattr(trainer, 'torch', None)))
        say('environment', **environment)
        install_guard(trainer, scratch, code_sha256, environment)
        fix = install_memory_fix(trainer, memory)
        built = {}
        fallbacks, separate = trainer.enable_byte_fallbacks, trainer.separate_input_embeddings_and_freeze_output

        def enable_byte_fallbacks(hypernetwork, tokenizer):
            built.update(hypernetwork=hypernetwork, tokenizer=tokenizer,
                         fallback=fallbacks(hypernetwork, tokenizer))
            return built['fallback']

        def separate_input_embeddings_and_freeze_output(lm):
            built['lm'] = lm
            return separate(lm)

        def evaluate_instead(sampler, queue_batches):
            if fix['hypernetwork'] is None or fix['hypernetwork'] is not built.get('hypernetwork'):
                raise ValueError('The restart was loaded without the memory execution')
            lm = built['lm']
            # main()'s `source`: the frozen input embedding, filled in place by the restart's lm.pt.
            source = lm.get_input_embeddings().weight.detach()
            specs = json.loads((scratch / 'heldout_tokenizers.json').read_text())
            raise RestartEvaluated(trainer.evaluate(lm, built['hypernetwork'], source, built['tokenizer'], specs,
                                                    built['fallback'], inputs / 'eval'))

        trainer.enable_byte_fallbacks = enable_byte_fallbacks
        trainer.separate_input_embeddings_and_freeze_output = separate_input_embeddings_and_freeze_output
        trainer.prime_sampler = evaluate_instead
        try:
            run_trainer(trainer, trainer_argv(code, inputs, scratch, STOP))
        except RestartEvaluated as done:
            results = done.results
        else:
            raise RuntimeError('The trainer finished without loading the restart')
    report = compare_with_logged(results, args.eval_tolerance)
    print(json.dumps(report, allow_nan=False), flush=True)
    return 0 if report['passed'] else 1


def train(args, code, inputs, run, code_sha256, software, holder):
    trainer_sha256 = code_sha256[TRAINER]
    with RunLock(run):
        repairs = preflight(run, trainer_sha256)
        if any(repairs.values()):
            say('preflight_repairs', **repairs)
        restart = newest_full_restart(run)
        start = step_of(restart)
        if not START <= start < STOP:
            raise ValueError(f'The newest full restart is at {start}, outside {START}..{STOP - 1}')
        if args.max_updates_this_run is not None and start + args.max_updates_this_run > STOP:
            raise ValueError(f'{args.max_updates_this_run} updates from {start} would pass {STOP}; '
                             f'use --stop-at-update {STOP}')
        say('verified_restart', **verify_restart(restart, start, trainer_sha256))
    remaining = None
    if args.stop_after_seconds:
        # Counted from the wrapper's start, so the hash checks above do not push the stop past the job's limit.
        remaining = args.stop_after_seconds - (time.monotonic() - args.started)
        if remaining < MIN_STOP_SECONDS:
            raise ValueError(f'Only {max(0.0, remaining):.0f} s of --stop-after-seconds are left after the checks; '
                             f'a job needs at least {MIN_STOP_SECONDS} s')
    trainer, memory = load_trainer(code)
    environment = dict(software, **describe_device(getattr(trainer, 'torch', None)))
    say('environment', **environment)
    install_guard(trainer, run, code_sha256, environment)
    status = install_status(trainer, run, start)
    holder['status'] = status
    status.note(environment=environment)
    fix = install_memory_fix(trainer, memory, on_installed=lambda installed: status.note(memory_fix=installed))
    prime = trainer.prime_sampler

    def prime_after_fix(sampler, queue_batches):
        if fix['hypernetwork'] is None:
            raise ValueError('The restart was loaded without the memory execution')
        return prime(sampler, queue_batches)

    trainer.prime_sampler = prime_after_fix
    install_saves(trainer, trainer_sha256)
    status.write('starting')
    timer = None
    if remaining is not None:
        def stop_noted():
            status.write(status.stage, stop_requested=dict(at_utc=now(), by='--stop-after-seconds'))
            say('stop_timer_fired', seconds=args.stop_after_seconds)

        timer = start_stop_timer(remaining, before=stop_noted)
        say('stop_timer', seconds=args.stop_after_seconds, remaining_seconds=round(remaining, 1))
    try:
        run_trainer(trainer, trainer_argv(code, inputs, run, args.stop_at_update, args.max_updates_this_run))
    finally:
        if timer:
            timer.cancel()
    latest = newest_full_restart(run)
    try:
        status.write(status.stage, latest_restart=step_of(latest))
    except Exception as error:
        say('status_write_failed', error=redact(f'{type(error).__name__}: {error}')[:300])
    say('segment_end', ended=status.stage, step=status.fields['step'], latest_restart=step_of(latest))
    return 0


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--code', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--mode', choices=['train', 'eval20000'], default='train')
    stop = parser.add_mutually_exclusive_group()
    # The trainer refuses protected steps above --stop-at-update, so with 500..40,000 protected the
    # only absolute stop is 40,000; shorter jobs use --max-updates-this-run.
    stop.add_argument('--stop-at-update', type=int, choices=[STOP])
    stop.add_argument('--max-updates-this-run', type=int)
    parser.add_argument('--stop-after-seconds', type=float,
                        help='send this process SIGTERM S seconds after the wrapper started (train mode; '
                             'ignored by eval20000); the trainer then finishes the update, evaluates and saves')
    parser.add_argument('--eval-tolerance', type=float, default=5e-4,
                        help='largest allowed BPB difference from the logged step-20,000 evaluation')
    args = parser.parse_args(argv)
    args.started = time.monotonic()
    if args.mode == 'train' and args.stop_at_update is None and args.max_updates_this_run is None:
        parser.error('train mode needs --stop-at-update 40000 or --max-updates-this-run N')
    if args.max_updates_this_run is not None and args.max_updates_this_run < 1:
        parser.error('--max-updates-this-run must be positive')
    if args.stop_after_seconds is not None and args.stop_after_seconds < MIN_STOP_SECONDS:
        parser.error(f'--stop-after-seconds must be at least {MIN_STOP_SECONDS}')
    if not args.eval_tolerance > 0:
        parser.error('--eval-tolerance must be positive')
    return args


def main(argv=None):
    args = parse(argv)
    code, inputs, run = args.code.resolve(), args.inputs.resolve(), args.run.resolve()
    holder = {}
    try:
        code_sha256 = verify_code(code)
        verify_inputs(inputs)
        verify_run_files(run)
        software = verify_software()
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        os.environ['HF_HUB_OFFLINE'] = '1'
        # As in every earlier Tillicum H200 job, including the 128k fit test; it changes no numerics.
        os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
        if args.mode == 'eval20000':
            return evaluate_restart(args, code, inputs, run, code_sha256, software)
        return train(args, code, inputs, run, code_sha256, software, holder)
    except BaseException as error:
        if args.mode == 'train':
            report_failure(run, error, holder.get('status'))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
