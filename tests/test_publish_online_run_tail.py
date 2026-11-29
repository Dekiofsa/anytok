import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

import publish_online_run_tail as tail
import upload_online_run_checkpoints as base
from test_upload_online_run_checkpoints import FakeHub, write_records, write_step

PREFIX = 'online-regret-20k'
RECORD_PATHS = ['%s/%s' % (PREFIX, name) for name in sorted(base.RECORDS)]
OLD_CARD, NEW_CARD = b'# old card\n', b'# new card\n'


class Hub(FakeHub):
    """The looping uploader's fake Hub, plus the head commit, the download and the parent-commit guard the README part uses."""

    def __init__(self, cache, **kwargs):
        super().__init__(**kwargs)
        self.cache = cache

    def head(self):
        return 'head-%d' % len(self.calls)

    def repo_info(self, repo_id, repo_type):
        return SimpleNamespace(sha=self.head())

    def hf_hub_download(self, repo_id, filename, repo_type, revision):
        assert revision == self.head()
        self.cache.mkdir(exist_ok=True)
        path = self.cache / filename
        path.write_bytes(self.files[filename])
        return str(path)

    def create_commit(self, repo_id, repo_type, operations, commit_message, parent_commit=None):
        if parent_commit is not None and parent_commit != self.head():
            raise ValueError('the branch moved since the check')
        return super().create_commit(repo_id, repo_type, operations, commit_message)


@pytest.fixture(autouse=True)
def plain_operations(monkeypatch):
    monkeypatch.setattr(base, 'commit_operation', lambda path, data: SimpleNamespace(path_in_repo=path, path_or_fileobj=data))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def quiet(run, age=600):
    """Date every file in the run folder back, as if the job ended age seconds ago."""
    then = time.time() - age
    for path in run.rglob('*'):
        if path.is_file() and not path.is_symlink():
            os.utime(str(path), (then, then))


def build_run(tmp_path):
    """The run as the time limit left it: full restart 18000, weights 18500 and 19000, a cut-off save, status at 19187."""
    run = tmp_path / 'run'
    write_step(run, 17500, full=False)
    write_step(run, 18000, full=True)
    write_step(run, 18500, full=False)
    write_step(run, 19000, full=False)
    writing = run / '.writing-019187'
    (writing / 'hypernet').mkdir(parents=True)
    (writing / 'lm.pt').write_bytes(b'half a save')
    write_records(run, 'train', 19187, events=[dict(stage='train', step=19186), dict(stage='train', step=19187)])
    quiet(run)
    return run


def build_extra(tmp_path, secret=False):
    extra = tmp_path / 'extra'
    (extra / 'plots').mkdir(parents=True)
    (extra / 'README.md').write_text('# Online tokenizer run\n')
    (extra / 'plots' / 'notes.txt').write_text('made in /home/secretname/plots\n' if secret else 'reward by update\n')
    return extra


def listing(run):
    """Every path in the run folder with its bytes and change time, to show nothing was written there."""
    out = {'.': (None, run.stat().st_mtime_ns)}
    for path in sorted(run.rglob('*')):
        data = path.read_bytes() if path.is_file() and not path.is_symlink() else None
        out[path.relative_to(run).as_posix()] = (data, path.lstat().st_mtime_ns)
    return out


def make_hub(tmp_path, **kwargs):
    return Hub(tmp_path / 'hf-cache', **kwargs)


def argv(tmp_path, *parts, receipts=None, log=None):
    return ['--run', str(tmp_path / 'run'), '--repo', 'someone/repo', '--prefix', PREFIX,
            '--receipts', str(receipts or tmp_path / 'receipts'), '--log', str(log or tmp_path / 'tail.log'),
            '--private', 'secretname', '/home/secretname'] + list(parts)


def publish(tmp_path, hub, *parts):
    return tail.main(argv(tmp_path, *parts), api=hub)


def uploads(hub, kind):
    return [call[1] for call in hub.calls if call[0] == kind]


def everything(tmp_path):
    card = tmp_path / 'card.md'
    card.write_bytes(NEW_CARD)
    return ('--steps', '18500', '19000', '--records', '--extra', str(build_extra(tmp_path)),
            '--root-readme', str(card), '--expect-root-sha256', sha(OLD_CARD))


def test_weights_only_steps_newer_than_the_newest_full_restart_are_published_with_the_note(tmp_path, capsys):
    run = build_run(tmp_path)
    before = listing(run)
    hub = make_hub(tmp_path)
    assert publish(tmp_path, hub, '--steps', '19000', '18500') == 0
    assert uploads(hub, 'folder') == [PREFIX + '/step-018500', PREFIX + '/step-019000']      # ascending
    assert 'weights only' in hub.calls[0][2]
    looping = base.Uploader(hub, base.parse_args(['--run', str(run), '--repo', 'someone/repo', '--prefix', PREFIX,
                                                   '--receipts', str(tmp_path / 'receipts'), '--log', str(tmp_path / 'loop.log')]))
    for step in (18500, 19000):
        item, folder = 'step-%06d' % step, run / ('step-%06d' % step)
        receipt = json.loads((tmp_path / 'receipts' / ('%s.json' % item)).read_text())
        assert receipt['note'] == tail.NOTE_NEWER and receipt['kind'] == base.WEIGHTS and receipt['step'] == step
        manifest = json.loads((folder / 'manifest.json').read_text())
        # the looping uploader takes it for one of its own receipts
        assert looping.receipt_ok(item, PREFIX + '/' + item, looping.manifest_files(PREFIX + '/' + item, manifest))
        for name in ('hypernet/config.json', 'lm.pt', 'manifest.json'):
            assert hub.files['%s/%s/%s' % (PREFIX, item, name)] == (folder / name).read_bytes()
    assert not any('writing' in name or 'step-017500' in name for name in hub.files)
    assert listing(run) == before
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith('step-018500: published: weights only, 3 files, commit ')
    assert out[-1] == 'RESULT: 2 parts published, 0 refused'


def test_a_step_already_on_the_hub_gets_a_receipt_without_a_second_upload(tmp_path):
    run = build_run(tmp_path)
    hub = make_hub(tmp_path)
    for name in ('hypernet/config.json', 'lm.pt', 'manifest.json'):
        hub.files['%s/step-018500/%s' % (PREFIX, name)] = (run / 'step-018500' / name).read_bytes()
    assert publish(tmp_path, hub, '--steps', '18500') == 0
    assert hub.calls == [] and json.loads((tmp_path / 'receipts' / 'step-018500.json').read_text())['note'] == tail.NOTE_NEWER


def test_a_step_that_differs_from_its_manifest_is_refused_and_the_other_parts_still_run(tmp_path, capsys):
    run = build_run(tmp_path)
    (run / 'step-018500' / 'lm.pt').write_bytes(b'WEIGHTS18500')                 # same size, other bytes
    hub = make_hub(tmp_path)
    assert publish(tmp_path, hub, '--steps', '18500', '19000', '--records') == 3
    assert uploads(hub, 'folder') == [PREFIX + '/step-019000'] and uploads(hub, 'commit') == [RECORD_PATHS]
    receipts = tmp_path / 'receipts'
    assert (receipts / 'refused-step-018500.json').exists() and not (receipts / 'step-018500.json').exists()
    out = capsys.readouterr().out
    assert 'step-018500: refused: lm.pt differs from the checksum in its manifest' in out
    assert out.splitlines()[-1] == 'RESULT: 2 parts published, 1 refused'


def test_a_writing_folder_a_missing_step_a_symlink_and_a_bad_manifest_are_refused(tmp_path, capsys):
    run = build_run(tmp_path)
    (run / 'step-020000').symlink_to(run / 'step-019000', target_is_directory=True)
    (run / 'step-017500' / 'manifest.json').write_text(json.dumps(dict(step=17000, kind=base.WEIGHTS, files={})))
    hub = make_hub(tmp_path)
    assert publish(tmp_path, hub, '--steps', '.writing-019187', '19500', '20000', '../step-019000', '17500', '19000') == 3
    assert uploads(hub, 'folder') == [PREFIX + '/step-019000']
    assert sorted(p.name for p in (tmp_path / 'receipts').iterdir()) == ['step-019000.json']       # no marker for these
    out = capsys.readouterr().out
    assert 'step .writing-019187: refused: not a step number' in out and 'step ../step-019000: refused: not a step number' in out
    assert 'step-019500: refused: there is no folder' in out and 'step-020000: refused: there is no folder' in out
    assert 'step-017500: refused: its manifest cannot be used' in out
    assert out.splitlines()[-1] == 'RESULT: 1 parts published, 5 refused'


def test_records_are_published_byte_for_byte_while_status_still_says_train(tmp_path, capsys):
    run = build_run(tmp_path)
    before = listing(run)
    hub = make_hub(tmp_path, lfs_suffixes=('.pt', '.jsonl'))                  # the Hub stores events.jsonl with LFS
    assert publish(tmp_path, hub, '--records') == 0
    assert uploads(hub, 'commit') == [RECORD_PATHS]                           # one commit
    for name in base.RECORDS:
        assert hub.files['%s/%s' % (PREFIX, name)] == (run / name).read_bytes()
    receipt = json.loads((tmp_path / 'receipts' / 'records-ended-019187.json').read_text())
    assert receipt['stage'] == 'train' and receipt['step'] == 19187 and receipt['path_in_repo'] == PREFIX
    assert receipt['files'] == {'%s/%s' % (PREFIX, name): dict(bytes=len((run / name).read_bytes()), sha256=sha((run / name).read_bytes()))
                                for name in base.RECORDS}
    assert listing(run) == before
    assert capsys.readouterr().out.splitlines()[-1] == 'RESULT: 1 parts published, 0 refused'


@pytest.mark.parametrize('events', [
    b'{"stage": "train", "step": 19186}\n{"stage": "train", "step": 19187, "reward": 1.2}\n',      # the last row is not status.json
    b'{"stage": "train", "step": 19187}',                                                         # no final newline
])
def test_records_are_refused_when_events_do_not_end_with_the_status_row(tmp_path, capsys, events):
    run = build_run(tmp_path)
    (run / 'events.jsonl').write_bytes(events)
    quiet(run)
    hub = make_hub(tmp_path)
    assert publish(tmp_path, hub, '--records') == 3
    assert hub.calls == [] and not list((tmp_path / 'receipts').glob('*.json'))
    out = capsys.readouterr().out
    assert 'records: refused: ' in out and out.splitlines()[-1] == 'RESULT: 0 parts published, 1 refused'


def test_nothing_at_all_is_uploaded_while_a_record_file_changed_less_than_settle_seconds_ago(tmp_path, capsys):
    run = build_run(tmp_path)
    recently = time.time() - 30
    os.utime(str(run / 'events.jsonl'), (recently, recently))
    hub = make_hub(tmp_path)
    parts = everything(tmp_path)
    hub.files['README.md'] = OLD_CARD
    assert publish(tmp_path, hub, *parts) == 3                                 # --settle 120 by default
    assert hub.calls == [] and not list((tmp_path / 'receipts').glob('*.json'))
    out = capsys.readouterr().out
    assert 'records: refused: the run folder is not quiet (events.jsonl changed ' in out
    assert out.splitlines()[-1] == 'RESULT: 0 parts published, 5 refused'
    logged = [json.loads(line) for line in (tmp_path / 'tail.log').read_text().splitlines()]
    assert [(row['item'], row['state']) for row in logged if row['event'] == 'outcome'] == [
        ('step-018500', 'refused'), ('step-019000', 'refused'), ('records', 'refused'), ('extra', 'refused'), ('root README', 'refused')]
    assert publish(tmp_path, hub, *(parts + ('--settle', '20'))) == 0


def test_a_private_string_in_one_extra_file_refuses_the_extra_part_only(tmp_path, capsys):
    build_run(tmp_path)
    hub = make_hub(tmp_path)
    assert publish(tmp_path, hub, '--records', '--extra', str(build_extra(tmp_path, secret=True))) == 3
    assert uploads(hub, 'commit') == [RECORD_PATHS] and len(list((tmp_path / 'receipts').glob('refused-extra-*.json'))) == 1
    out = capsys.readouterr().out
    assert 'extra: refused: plots/notes.txt contains a private string' in out
    assert 'secretname' not in out and 'secretname' not in (tmp_path / 'tail.log').read_text()
    assert out.splitlines()[-1] == 'RESULT: 1 parts published, 1 refused'


@pytest.mark.parametrize('layout', ['events.jsonl', 'status.json/notes.txt', 'step-000500/notes.txt', 'a symlink', 'inside the run',
                                    'holds the run', 'holds the log', 'holds the receipts'])
def test_an_unsafe_extra_folder_is_refused_as_a_whole(tmp_path, capsys, layout):
    run = build_run(tmp_path)
    extra = build_extra(tmp_path)
    where = {}
    if layout == 'a symlink':
        (tmp_path / 'elsewhere.txt').write_text('outside\n')
        (extra / 'plots' / 'link.txt').symlink_to(tmp_path / 'elsewhere.txt')
    elif layout == 'inside the run':
        extra = run / 'step-018000' / 'hypernet'
    elif layout == 'holds the run':
        extra = tmp_path
    elif layout == 'holds the log':
        where = dict(log=extra / 'tail.log')             # it grows on every run, so the same command would publish again
    elif layout == 'holds the receipts':
        where = dict(receipts=extra / 'receipts')
    else:
        (extra / layout).parent.mkdir(parents=True, exist_ok=True)
        (extra / layout).write_text('{"stage": "complete"}\n')
    before = listing(run)
    hub = make_hub(tmp_path)
    assert tail.main(argv(tmp_path, '--records', '--extra', str(extra), **where), api=hub) == 3
    assert uploads(hub, 'commit') == [RECORD_PATHS]                           # the records still go up, nothing from DIR
    assert hub.files['%s/events.jsonl' % PREFIX] == (run / 'events.jsonl').read_bytes()
    assert not list(where.get('receipts', tmp_path / 'receipts').glob('*extra-*.json')) and listing(run) == before
    assert 'extra: refused: ' in capsys.readouterr().out


def test_the_root_readme_is_replaced_only_when_the_hub_has_the_expected_one(tmp_path, capsys):
    build_run(tmp_path)
    hub = make_hub(tmp_path)
    hub.files['README.md'] = OLD_CARD
    card = tmp_path / 'card.md'
    card.write_bytes(NEW_CARD)
    receipt = tmp_path / 'receipts' / ('root-readme-%s.json' % sha(NEW_CARD)[:12])
    assert publish(tmp_path, hub, '--root-readme', str(card), '--expect-root-sha256', sha(b'# another card\n')) == 3
    assert hub.files['README.md'] == OLD_CARD and hub.calls == [] and not receipt.exists()
    assert 'root README: refused: the README.md on the Hub has SHA-256 %s, not the expected' % sha(OLD_CARD) in capsys.readouterr().out
    assert publish(tmp_path, hub, '--root-readme', str(card), '--expect-root-sha256', sha(OLD_CARD).upper()) == 0
    assert hub.files['README.md'] == NEW_CARD and uploads(hub, 'commit') == [['README.md']]
    assert json.loads(receipt.read_text())['expected_root_sha256'] == sha(OLD_CARD)
    # a second run: the receipt holds, although the Hub no longer has the expected README
    assert publish(tmp_path, hub, '--root-readme', str(card), '--expect-root-sha256', sha(OLD_CARD)) == 0 and len(hub.calls) == 1


def test_a_hub_that_already_has_the_new_readme_is_still_checked_against_the_expected_sha256(tmp_path, capsys):
    build_run(tmp_path)
    hub = make_hub(tmp_path)
    hub.files['README.md'] = NEW_CARD                                         # as after a run cut off before its receipt
    card = tmp_path / 'card.md'
    card.write_bytes(NEW_CARD)
    receipt = tmp_path / 'receipts' / ('root-readme-%s.json' % sha(NEW_CARD)[:12])
    assert publish(tmp_path, hub, '--root-readme', str(card), '--expect-root-sha256', sha(b'# another card\n')) == 3
    assert hub.calls == [] and not receipt.exists()
    assert 'root README: refused: the README.md on the Hub is already the --root-readme file' in capsys.readouterr().out
    assert publish(tmp_path, hub, '--root-readme', str(card), '--expect-root-sha256', sha(NEW_CARD)) == 0
    assert hub.calls == [] and json.loads(receipt.read_text())['expected_root_sha256'] == sha(NEW_CARD)


@pytest.mark.parametrize('start', [OLD_CARD, NEW_CARD])
def test_a_readme_that_changes_between_the_check_and_the_commit_is_not_overwritten(tmp_path, start):
    build_run(tmp_path)
    hub = make_hub(tmp_path)
    hub.files['README.md'] = start
    real = hub.hf_hub_download

    def download_then_someone_commits(**kwargs):
        path = real(**kwargs)
        hub.calls.append(('commit', ['README.md'], 'someone else'))
        hub.files['README.md'] = b'# their card\n'
        return path

    hub.hf_hub_download = download_then_someone_commits
    card = tmp_path / 'card.md'
    card.write_bytes(NEW_CARD)
    assert publish(tmp_path, hub, '--root-readme', str(card), '--expect-root-sha256', sha(start)) == 4
    assert hub.files['README.md'] == b'# their card\n' and not list((tmp_path / 'receipts').glob('root-readme-*.json'))


def test_a_dry_run_checks_everything_uploads_nothing_and_writes_no_receipt(tmp_path, capsys):
    run = build_run(tmp_path)
    before = listing(run)
    hub = make_hub(tmp_path)
    hub.files['README.md'] = OLD_CARD
    assert publish(tmp_path, hub, *(everything(tmp_path) + ('--dry-run',))) == 0
    assert hub.calls == [] and not list((tmp_path / 'receipts').glob('*.json')) and listing(run) == before
    out = capsys.readouterr().out
    assert 'would publish %s/step-018500/lm.pt (12 bytes)' % PREFIX in out
    assert 'would publish %s/events.jsonl (%d bytes)' % (PREFIX, (run / 'events.jsonl').stat().st_size) in out
    assert 'would publish %s/plots/notes.txt (17 bytes)' % PREFIX in out and 'would publish README.md (11 bytes)' in out
    assert out.splitlines()[-2:] == ['dry run: 5 parts would be published', 'RESULT: 0 parts published, 0 refused']
    (run / 'step-019000' / 'lm.pt').write_bytes(b'WEIGHTS19000')
    assert publish(tmp_path, hub, '--steps', '19000', '--dry-run') == 3
    assert hub.calls == [] and not list((tmp_path / 'receipts').glob('*.json'))                  # no marker either


def test_a_dry_run_leaves_a_receipt_without_the_note_alone_and_a_real_run_adds_it(tmp_path):
    build_run(tmp_path)
    hub = make_hub(tmp_path)
    assert publish(tmp_path, hub, '--steps', '18500') == 0
    receipt = tmp_path / 'receipts' / 'step-018500.json'
    record = json.loads(receipt.read_text())
    del record['note']                                                        # as if cut off between the two writes
    base.atomic_json(receipt, record)
    before = receipt.read_bytes()
    assert publish(tmp_path, hub, '--steps', '18500', '--dry-run') == 0
    assert receipt.read_bytes() == before and len(hub.calls) == 1
    assert publish(tmp_path, hub, '--steps', '18500') == 0
    assert json.loads(receipt.read_text())['note'] == tail.NOTE_NEWER and len(hub.calls) == 1


def test_a_second_run_uploads_nothing_new_exits_0_and_nothing_is_ever_written_into_the_run_folder(tmp_path, capsys):
    run = build_run(tmp_path)
    before = listing(run)
    hub = make_hub(tmp_path)
    hub.files['README.md'] = OLD_CARD
    parts = everything(tmp_path)
    assert publish(tmp_path, hub, *parts) == 0
    assert len(hub.calls) == 5 and capsys.readouterr().out.splitlines()[-1] == 'RESULT: 5 parts published, 0 refused'
    calls, receipts = list(hub.calls), {p.name: p.read_bytes() for p in (tmp_path / 'receipts').iterdir()}
    assert sorted(name for name in receipts if not name.startswith('extra-')) == sorted(
        ['step-018500.json', 'step-019000.json', 'records-ended-019187.json', 'root-readme-%s.json' % sha(NEW_CARD)[:12]])
    assert len(receipts) == 5
    assert publish(tmp_path, hub, *parts) == 0
    assert hub.calls == calls and {p.name: p.read_bytes() for p in (tmp_path / 'receipts').iterdir()} == receipts
    out = capsys.readouterr().out
    assert out.count('already published') == 5 and out.splitlines()[-1] == 'RESULT: 5 parts published, 0 refused'
    assert listing(run) == before


def test_an_unexpected_error_in_one_part_exits_4_and_the_later_parts_still_run(tmp_path, capsys):
    build_run(tmp_path)
    hub = make_hub(tmp_path)
    hub.fail_next = 1                                                         # the first upload meets a network error
    assert publish(tmp_path, hub, '--steps', '18500', '--records') == 4
    assert uploads(hub, 'commit') == [RECORD_PATHS]
    assert sorted(p.name for p in (tmp_path / 'receipts').iterdir()) == ['records-ended-019187.json']
    assert 'step-018500: error: ConnectionError' in capsys.readouterr().out


def test_a_log_that_cannot_be_written_is_refused_before_anything_is_done(tmp_path, capsys):
    build_run(tmp_path)
    hub = make_hub(tmp_path)
    assert tail.main(argv(tmp_path, '--steps', '18500', log=tmp_path / 'no-such-folder' / 'tail.log'), api=hub) == 3
    assert hub.calls == [] and not (tmp_path / 'receipts').exists()
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith('command: refused: the log cannot be written') and out[-1] == 'RESULT: 0 parts published, 1 refused'


def test_a_log_that_fails_during_the_run_still_ends_with_exit_4_and_a_result_line(tmp_path, capsys, monkeypatch):
    build_run(tmp_path)
    hub = make_hub(tmp_path)
    real = tail.TailPublisher.log

    def log(self, event, **fields):
        if event != 'started':                                                # the disk fills up after the first line
            raise OSError('no space left on device')
        return real(self, event, **fields)

    monkeypatch.setattr(tail.TailPublisher, 'log', log)
    assert publish(tmp_path, hub, '--steps', '18500', '--records') == 4
    out = capsys.readouterr().out.splitlines()
    assert out[-2].startswith('ERROR: OSError') and out[-1] == 'RESULT: 0 parts published, 2 refused'


@pytest.mark.parametrize('inside', ['receipts', 'log'])
def test_receipts_or_a_log_inside_the_run_folder_are_refused(tmp_path, capsys, inside):
    run = build_run(tmp_path)
    before = listing(run)
    hub = make_hub(tmp_path)
    where = dict(receipts=run / 'receipts') if inside == 'receipts' else dict(log=run / 'tail.log')
    assert tail.main(argv(tmp_path, '--steps', '18500', '--records', **where), api=hub) == 3
    assert hub.calls == [] and listing(run) == before and not (tmp_path / 'receipts').exists()
    assert capsys.readouterr().out.splitlines()[-1] == 'RESULT: 0 parts published, 2 refused'


def test_the_account_name_and_home_are_always_searched_and_the_options_are_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(tail.getpass, 'getuser', lambda: 'loginname')
    monkeypatch.setattr(tail.Path, 'home', classmethod(lambda cls: Path('/home/loginname')))
    common = ['--run', 'RUN', '--repo', 'a/b', '--prefix', 'p', '--receipts', 'R', '--log', 'L']
    assert tail.parse_args(common + ['--records', '--private', 'other', '', '--private', 'more']).private == \
        ['loginname', '/home/loginname', 'other', 'more']
    for wrong in (['--root-readme', 'FILE'], ['--records', '--expect-root-sha256', 'a' * 64], [],
                  ['--root-readme', 'FILE', '--expect-root-sha256', 'not hex'], ['--records', '--prefix', '../p']):
        with pytest.raises(SystemExit):
            tail.parse_args(common + wrong)
