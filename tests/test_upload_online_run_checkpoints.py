import builtins
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import upload_online_run_checkpoints as uploader


def write_step(run, step, full, payload=b'weights', config=b'{"a": 1}'):
    folder = run / ('step-%06d' % step)
    (folder / 'hypernet').mkdir(parents=True)
    files = {'hypernet/config.json': config, 'lm.pt': payload + str(step).encode()}
    if full:
        files['state.pt'] = b'state' + str(step).encode()
    for name, data in files.items():
        (folder / name).write_bytes(data)
    manifest = dict(step=step, kind=uploader.FULL if full else uploader.WEIGHTS,
                    files={name: dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest()) for name, data in files.items()})
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    return folder


def write_records(run, stage, step, events=None):
    for name in ('run-config.json', 'milestones.json'):
        (run / name).write_text('{"file": "%s"}\n' % name)
    (run / 'status.json').write_text(json.dumps(dict(stage=stage, step=step)))
    rows = events if events is not None else [dict(stage='train', step=step), dict(stage=stage, step=step)]
    (run / 'events.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))


class FakeHub:
    """Stores uploads in memory and answers get_paths_info the way the Hub does."""

    def __init__(self, lfs_suffixes=('.pt',), corrupt=None):
        self.files, self.calls, self.lfs_suffixes, self.corrupt = {}, [], lfs_suffixes, corrupt
        self.fail_next, self.during_upload = 0, None
        self.uploaded = []          # every (path, bytes) ever uploaded, in order, also those uploaded again later

    def store(self, name, data):
        self.uploaded.append((name, data))
        self.files[name] = data + b'!' if self.corrupt and name.endswith(self.corrupt) else data

    def begin(self, kind, where, message):
        self.calls.append((kind, where, message))
        if self.fail_next:
            self.fail_next -= 1
            raise ConnectionError('network is down')
        if self.during_upload:
            self.during_upload()

    def upload_folder(self, repo_id, repo_type, folder_path, path_in_repo, allow_patterns, commit_message):
        self.begin('folder', path_in_repo, commit_message)
        for name in allow_patterns:
            self.store('%s/%s' % (path_in_repo, name), (Path(folder_path) / name).read_bytes())
        return SimpleNamespace(oid='commit-%d' % len(self.calls))

    def create_commit(self, repo_id, repo_type, operations, commit_message):
        self.begin('commit', sorted(op.path_in_repo for op in operations), commit_message)
        for op in operations:
            assert isinstance(op.path_or_fileobj, bytes)          # the snapshot, never a path to the live file
            self.store(op.path_in_repo, op.path_or_fileobj)
        return SimpleNamespace(oid='commit-%d' % len(self.calls))

    def get_paths_info(self, repo_id, paths, repo_type):
        out = []
        for name in paths:
            if name in self.files:
                data = self.files[name]
                lfs = dict(size=len(data), sha256=hashlib.sha256(data).hexdigest(), pointer_size=130) if name.endswith(self.lfs_suffixes) else None
                out.append(SimpleNamespace(path=name, size=len(data), blob_id=uploader.blob_id_of_bytes(data), lfs=lfs))
        return out


@pytest.fixture(autouse=True)
def plain_operations(monkeypatch):
    monkeypatch.setattr(uploader, 'commit_operation', lambda path, data: SimpleNamespace(path_in_repo=path, path_or_fileobj=data))


def make(tmp_path, hub, repo='someone/repo', prefix='online-regret-20k', **overrides):
    run, receipts = tmp_path / 'run', tmp_path / 'receipts'
    run.mkdir(exist_ok=True)
    args = uploader.parse_args(['--run', str(run), '--repo', repo, '--prefix', prefix, '--receipts', str(receipts),
                                '--log', str(tmp_path / 'upload.log'), '--settle', '0',
                                '--private', 'secretname', '--private', '/home/secretname'])
    for key, value in overrides.items():
        setattr(args, key, value)
    return run, receipts, uploader.Uploader(hub, args)


def events(tmp_path):
    return [json.loads(line)['event'] for line in (tmp_path / 'upload.log').read_text().splitlines()]


def folder_uploads(hub):
    return [call[1] for call in hub.calls if call[0] == 'folder']


def test_scan_file_finds_a_split_string_and_returns_the_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(uploader, 'CHUNK', 8)
    path = tmp_path / 'blob'
    path.write_bytes(b'0123456secretname9')
    data = b'0123456secretname9'
    assert uploader.scan_file(path, [b'secretname']) == ('secretname', hashlib.sha256(data).hexdigest(), uploader.blob_id_of_bytes(data))
    assert uploader.scan_file(path, [b'absent'])[0] is None and uploader.scan_file(path, [])[0] is None
    monkeypatch.setattr(uploader, 'SMALL', 4)
    assert uploader.scan_file(path, [])[2] is None                      # large files get no git blob id


def test_git_blob_id_matches_git(tmp_path):
    path = tmp_path / 'file'
    path.write_bytes(b'hello\n')
    assert uploader.git_blob_id(path) == 'ce013625030ba8dba906f756967f9e9ca394464a' == uploader.blob_id_of_bytes(b'hello\n')


def test_full_restarts_go_first_and_weights_wait_for_a_verified_later_one(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 500, full=False)
    assert up.once() == (False, 0) and hub.calls == []                 # a weights-only save alone is not final
    write_step(run, 2000, full=True)
    write_step(run, 2500, full=False)
    before = sorted(p.relative_to(run).as_posix() for p in run.rglob('*'))
    up.once()
    assert folder_uploads(hub) == ['online-regret-20k/step-002000', 'online-regret-20k/step-000500']
    assert 'student step 22000' in hub.calls[0][2] and 'full restart' in hub.calls[0][2] and 'weights only' in hub.calls[1][2]
    assert sorted(p.name for p in receipts.glob('step-*.json')) == ['step-000500.json', 'step-002000.json']
    assert sorted(p.relative_to(run).as_posix() for p in run.rglob('*')) == before      # nothing written into the run folder
    calls = len(hub.calls)
    up.once()
    assert len(hub.calls) == calls                                      # receipts stop a second upload


def test_weights_are_not_published_when_the_later_full_restart_fails_its_check(tmp_path):
    hub = FakeHub(corrupt='state.pt')
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 500, full=False)
    write_step(run, 2000, full=True)
    up.once()
    assert folder_uploads(hub) == ['online-regret-20k/step-002000'] and not list(receipts.glob('step-*.json'))


def test_a_folder_already_on_the_hub_gets_a_receipt_without_a_second_upload(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    folder = write_step(run, 2000, full=True)
    for name in ('hypernet/config.json', 'lm.pt', 'state.pt', 'manifest.json'):
        hub.files['online-regret-20k/step-002000/%s' % name] = (folder / name).read_bytes()
    up.once()
    assert hub.calls == [] and (receipts / 'step-002000.json').exists()


def test_a_refusal_marks_one_item_and_the_others_still_upload(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 2000, full=True, payload=b'xx /home/secretname/data xx')          # a private string
    extra = write_step(run, 4000, full=True)
    (extra / 'extra.bin').write_bytes(b'unexpected')                                   # not what the manifest lists
    changed = write_step(run, 6000, full=True)
    (changed / 'hypernet' / 'config.json').write_bytes(b'{"a": 2}')                    # same size, different content
    write_step(run, 8000, full=True)
    finished, refused = up.once()
    assert (finished, refused) == (False, 3)
    assert folder_uploads(hub) == ['online-regret-20k/step-008000'] and (receipts / 'step-008000.json').exists()
    assert sorted(p.name for p in receipts.glob('refused-*.json')) == ['refused-step-%06d.json' % s for s in (2000, 4000, 6000)]
    reasons = [json.loads((receipts / ('refused-step-%06d.json' % s)).read_text())['why'] for s in (2000, 4000, 6000)]
    assert 'private string' in reasons[0] and 'differ from its manifest' in reasons[1] and 'checksum' in reasons[2]
    logged = len(events(tmp_path))
    assert up.once() == (False, 3) and len(events(tmp_path)) == logged                 # refused items are not rescanned
    up.args.once = True
    assert up.loop() == 3


def test_an_upload_that_keeps_differing_is_retried_then_refused(tmp_path):
    hub = FakeHub(corrupt='lm.pt')
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 2000, full=True)
    for attempt in range(uploader.TRIES):
        assert not (receipts / 'refused-step-002000.json').exists()
        up.once()
    assert len(folder_uploads(hub)) == uploader.TRIES and (receipts / 'refused-step-002000.json').exists()
    assert not (receipts / 'step-002000.json').exists()


def test_a_network_error_is_retried_on_the_next_pass(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 2000, full=True)
    hub.fail_next = 1
    assert up.once() == (False, 0) and not list(receipts.glob('*.json')) and 'error' in events(tmp_path)
    up.once()
    assert (receipts / 'step-002000.json').exists() and not list(receipts.glob('refused-*.json'))


def test_a_receipt_for_another_repository_or_path_does_not_count(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 2000, full=True)
    up.once()
    other_hub = FakeHub()
    _, _, other = make(tmp_path, other_hub, repo='someone/other', prefix='elsewhere')
    other.once()
    assert folder_uploads(other_hub) == ['elsewhere/step-002000'] and 'receipt ignored' in events(tmp_path)
    assert json.loads((receipts / 'step-002000.json').read_text())['repo'] == 'someone/other'


def test_an_unusable_manifest_skips_that_folder_only(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 2000, full=True)
    bad = write_step(run, 4000, full=True)
    (bad / 'manifest.json').write_text('{"step": 4000, "kind": "something else", "files": {}}')
    write_records(run, 'complete', 4000)
    finished, refused = up.once()
    assert folder_uploads(hub) == ['online-regret-20k/step-002000'] and (finished, refused) == (False, 0)
    assert 'step folder skipped' in events(tmp_path)


def test_records_wait_for_a_finished_and_settled_segment(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 20000, full=True)
    write_records(run, 'train', 19999)
    up.once()
    assert not any(call[0] == 'commit' for call in hub.calls)            # a running segment: no records
    write_records(run, 'complete', 20000)
    up.args.settle = 3600
    assert up.once() == (False, 0) and not any(call[0] == 'commit' for call in hub.calls)   # just written: wait
    up.args.settle = 0
    assert up.once() == (True, 0)
    assert [call[1] for call in hub.calls if call[0] == 'commit'] == [['online-regret-20k/%s' % n for n in sorted(uploader.RECORDS)]]
    assert (receipts / 'records-complete-020000.json').exists()
    assert uploader.Uploader(hub, up.args).loop() == 0


def test_records_publish_exactly_the_bytes_that_were_searched(tmp_path):
    hub = FakeHub(lfs_suffixes=('.pt', '.jsonl'))                         # the Hub stores events.jsonl with LFS
    run, receipts, up = make(tmp_path, hub)
    write_records(run, 'stopped', 410)
    searched = (run / 'events.jsonl').read_bytes()

    def a_new_job_starts():
        with (run / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(stage='failed', step=410, error='bad file /home/secretname/run/x')) + '\n')
        (run / 'status.json').write_text(json.dumps(dict(stage='failed', step=410)))

    hub.during_upload = a_new_job_starts
    up.once()
    assert hub.files['online-regret-20k/events.jsonl'] == searched       # the snapshot, without the later row
    assert b'secretname' not in b''.join(hub.files.values())
    assert (receipts / 'records-stopped-000410.json').exists() and not list(receipts.glob('refused-*.json'))


def test_records_are_skipped_when_a_new_job_wrote_while_they_were_read(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_records(run, 'stopped', 410, events=[dict(stage='stopped', step=410), dict(stage='Loading', step=410)])
    up.once()
    assert hub.calls == [] and not list(receipts.glob('*.json')) and 'records changed while being read' in events(tmp_path)


def test_a_private_string_in_the_records_does_not_stop_the_checkpoints(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 20000, full=True)
    write_records(run, 'complete', 20000, events=[dict(stage='failed', step=3, error='/gpfs/x/secretname/run'), dict(stage='complete', step=20000)])
    finished, refused = up.once()
    assert (finished, refused) == (True, 1) and folder_uploads(hub) == ['online-regret-20k/step-020000']
    assert (receipts / 'refused-records-complete-020000.json').exists() and not any(call[0] == 'commit' for call in hub.calls)
    assert uploader.Uploader(hub, up.args).loop() == 3


def test_dry_run_changes_nothing_and_the_stop_file_ends_the_loop(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub, dry_run=True)
    write_step(run, 2000, full=True)
    write_step(run, 4000, full=True, payload=b'secretname')
    write_records(run, 'stopped', 4000)
    assert up.loop() == 3 and hub.calls == [] and not list(receipts.glob('*.json'))
    assert events(tmp_path).count('would upload') == 2 and 'refused' in events(tmp_path)
    (receipts / 'STOP').write_text('')
    assert up.loop() == 2


def test_receipts_and_log_must_be_outside_the_run_folder_and_nothing_is_created(tmp_path):
    run = tmp_path / 'run'; run.mkdir()
    args = uploader.parse_args(['--run', str(run), '--repo', 'a/b', '--prefix', 'p', '--receipts', str(run / 'r' / 'deep')])
    with pytest.raises(SystemExit):
        uploader.Uploader(FakeHub(), args)
    args = uploader.parse_args(['--run', str(run), '--repo', 'a/b', '--prefix', 'p', '--receipts', str(tmp_path / 'ok'), '--log', str(run / 'upload.log')])
    with pytest.raises(SystemExit):
        uploader.Uploader(FakeHub(), args)
    assert list(run.iterdir()) == [] and not (tmp_path / 'ok').exists()


def test_a_missing_run_folder_just_waits(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    run.rmdir()
    assert up.once() == (False, 0) and hub.calls == []


def test_a_checkpoint_that_appears_during_a_long_upload_is_not_missed(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 19600, full=True)
    write_records(run, 'stopped', 19600)

    def the_final_job_finishes():
        if not (run / 'step-020000').exists():
            write_step(run, 20000, full=True)
            write_records(run, 'complete', 20000)

    hub.during_upload = the_final_job_finishes
    finished, problems = up.once()
    assert not finished and not (receipts / 'step-020000.json').exists()      # the last checkpoint is not on the Hub yet
    assert up.once() == (True, 0)
    assert (receipts / 'step-020000.json').exists() and (receipts / 'records-complete-020000.json').exists()


def test_a_refused_final_checkpoint_blocks_later_weights_and_the_run_still_ends(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 18000, full=True)
    write_step(run, 18500, full=False)
    write_step(run, 20000, full=True, payload=b'secretname')
    write_records(run, 'complete', 20000)
    finished, problems = up.once()
    assert finished and problems == 2                                          # step 20000 refused, step 18500 blocked
    assert folder_uploads(hub) == ['online-regret-20k/step-018000'] and not (receipts / 'step-018500.json').exists()
    up.args.once = True
    assert up.loop() == 3


def test_a_stray_failed_job_after_completion_does_not_hang_the_uploader(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 20000, full=True)
    write_records(run, 'failed', 20000, events=[dict(stage='complete', step=20000), dict(stage='failed', step=20000, error='already committed')])
    finished, problems = up.once()
    assert finished and problems == 1 and (receipts / 'step-020000.json').exists()
    assert not any(call[0] == 'commit' for call in hub.calls) and 'records blocked' in events(tmp_path)


def test_records_go_up_when_the_process_died_before_writing_the_stop_row(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 20000, full=True)
    write_records(run, 'complete', 20000, events=[dict(stage='train', step=19999), dict(stage='train', step=20000)])
    assert up.once() == (True, 0) and (receipts / 'records-complete-020000.json').exists()


def test_a_records_receipt_for_other_bytes_does_not_count(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_records(run, 'stopped', 410)
    receipts.mkdir(exist_ok=True)
    (receipts / 'records-stopped-000410.json').write_text(json.dumps(dict(repo='someone/repo', path_in_repo='online-regret-20k', files={})))
    up.once()
    assert any(call[0] == 'commit' for call in hub.calls)
    assert json.loads((receipts / 'records-stopped-000410.json').read_text())['files'] != {}


def test_removing_a_marker_gives_the_item_a_full_set_of_new_tries(tmp_path):
    hub = FakeHub(corrupt='lm.pt')
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 2000, full=True)
    for _ in range(uploader.TRIES):
        up.once()
    marker = receipts / 'refused-step-002000.json'
    assert marker.exists()
    marker.unlink()
    up.once()
    assert not marker.exists() and len(folder_uploads(hub)) == uploader.TRIES + 1      # one new try, not an instant refusal
    hub.corrupt = None
    up.once()
    assert (receipts / 'step-002000.json').exists()


def test_a_manifest_that_is_not_an_object_skips_only_that_folder(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 2000, full=True)
    bad = write_step(run, 4000, full=True)
    (bad / 'manifest.json').write_text('[]')
    up.once()
    assert folder_uploads(hub) == ['online-regret-20k/step-002000'] and 'step folder skipped' in events(tmp_path)


def test_once_reports_a_pass_that_raised(tmp_path, monkeypatch):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub, once=True)
    monkeypatch.setattr(uploader, 'step_folders', lambda run: (_ for _ in ()).throw(RuntimeError('boom')))
    assert up.loop() == 4


def test_dry_run_also_searches_weights_only_folders_and_the_current_records(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub, dry_run=True)
    write_step(run, 500, full=False, payload=b'secretname')
    write_step(run, 2000, full=True)
    write_records(run, 'train', 2100, events=[dict(stage='train', step=2100, note='/home/secretname/x')])
    assert up.loop() == 3 and hub.calls == [] and not list(receipts.glob('*.json'))
    refused = [json.loads(line) for line in (tmp_path / 'upload.log').read_text().splitlines() if json.loads(line)['event'] == 'refused']
    assert sorted(row['item'] for row in refused) == ['records-train-002100', 'step-000500']


def test_the_account_name_and_home_are_always_searched_and_an_empty_list_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(uploader.getpass, 'getuser', lambda: 'loginname')
    monkeypatch.setattr(uploader.Path, 'home', classmethod(lambda cls: Path('/home/loginname')))
    base = ['--run', str(tmp_path / 'run'), '--repo', 'a/b', '--prefix', 'p', '--receipts', str(tmp_path / 'r')]
    assert uploader.parse_args(base).private == ['loginname', '/home/loginname']
    assert uploader.parse_args(base + ['--private', 'other', '--private', '']).private == ['loginname', '/home/loginname', 'other']
    args = uploader.parse_args(base)
    args.private = ['']
    with pytest.raises(SystemExit):
        uploader.Uploader(FakeHub(), args)
    assert not (tmp_path / 'r').exists()


def test_removing_a_records_marker_also_gives_new_tries(tmp_path):
    hub = FakeHub(corrupt='status.json')
    run, receipts, up = make(tmp_path, hub)
    write_records(run, 'stopped', 410)
    for _ in range(uploader.TRIES):
        up.once()
    marker = receipts / 'refused-records-stopped-000410.json'
    assert marker.exists()
    marker.unlink()
    up.once()
    assert not marker.exists()                                           # one new try, not an instant refusal
    hub.corrupt = None
    up.once()
    assert (receipts / 'records-stopped-000410.json').exists()


def test_a_verified_item_forgets_its_earlier_failed_checks(tmp_path):
    hub = FakeHub(corrupt='lm.pt')
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 2000, full=True)
    up.once()
    up.once()
    assert up.tries == {'step-002000': 2}
    hub.corrupt = None
    up.once()
    assert (receipts / 'step-002000.json').exists() and up.tries == {}


def test_records_are_skipped_when_milestones_change_while_they_are_read(tmp_path, monkeypatch):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_records(run, 'stopped', 410)
    real, reads = Path.read_bytes, []

    def read_bytes(self):
        data = real(self)
        reads.append(self.name)
        if len(reads) == len(uploader.RECORDS):                          # right after the snapshot was taken
            (run / 'milestones.json').write_text('{"from": "the next job"}\n')
        return data

    monkeypatch.setattr(Path, 'read_bytes', read_bytes)
    up.once()
    assert reads[:4] == list(uploader.RECORDS) and hub.calls == [] and 'records changed while being read' in events(tmp_path)
    up.once()                                                            # steady now: the files go up as one consistent set
    assert hub.files['online-regret-20k/milestones.json'] == b'{"from": "the next job"}\n'


def test_a_run_that_died_just_before_complete_is_flagged_once(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    write_step(run, 20000, full=True)
    write_records(run, 'train', 20000)
    for _ in range(5):
        assert up.once() == (False, 0)
    assert events(tmp_path).count('waiting for the complete status') == 1 and (receipts / 'step-020000.json').exists()


# ---- the Uniform continuation: saves that change after they are written --------------------------

WEIGHT_FILES = ('hypernet/config.json', 'hypernet/model.safetensors', 'lm.pt')
FULL_FILES = WEIGHT_FILES + ('optimizer.pt', 'state.pt')
RECORD_NAMES = {'status.json', 'events.jsonl', 'run_config.json', 'run-config.json', 'milestones.json'}
# Tonight's options: --total 40000 --full-multiple 2000 --first-step 20500 --no-records --step-offset 0
UNIFORM = dict(prefix='uniform-40k', total=40000, full_multiple=2000, first_step=20500, no_records=True, step_offset=0)


def write_atomically(path, text):
    temporary = path.parent / ('.%s.1.1.tmp' % path.name)
    temporary.write_text(text)
    os.replace(str(temporary), str(path))


class UniformRun:
    """The run folder as the trainer and hyak/uniform-40k/resume_uniform_40k.py change it, one write at a time.

    saves() yields after every single change, so a test can run a pass of the uploader at each moment.
    For each save: the trainer deletes the full restarts off the 500 grid (they are not protected),
    renames the new save into place, the wrapper writes its manifest, then strips every save on the
    500 grid above 20,000 that is not a multiple of 2,000, unless it is the newest full restart on the
    grid or the newest save: manifest first, then optimizer.pt, then state.pt.
    """

    def __init__(self, run):
        self.run = run

    def folder(self, step):
        return self.run / ('step-%06d' % step)

    def steps(self):
        return sorted(int(path.name[len('step-'):]) for path in self.run.glob('step-*'))

    def full(self):
        return [step for step in self.steps() if (self.folder(step) / 'state.pt').is_file()]

    def write_save(self, step):
        folder = self.folder(step)
        (folder / 'hypernet').mkdir(parents=True)
        for name in FULL_FILES:
            (folder / name).write_bytes(('%s of update %d' % (name, step)).encode())

    def write_manifest(self, step):
        folder = self.folder(step)
        files = {name: dict(bytes=(folder / name).stat().st_size, sha256=hashlib.sha256((folder / name).read_bytes()).hexdigest())
                 for name in FULL_FILES}
        write_atomically(folder / 'manifest.json', json.dumps(dict(step=step, kind=uploader.FULL, files=files,
                                                                   trainer_sha256='c6406d26' * 8), indent=2) + '\n')

    def upstream_start(self):
        """step-020000 as the source run published it: a full restart with its manifest."""
        self.write_save(20000)
        self.write_manifest(20000)

    def saves(self, steps):
        for step in steps:
            for stale in [other for other in self.full() if other % 500]:
                shutil.rmtree(str(self.folder(stale)))
                yield 'the trainer deleted step-%06d' % stale
            self.write_save(step)
            yield 'step-%06d renamed into place' % step
            self.write_manifest(step)
            yield 'step-%06d has its manifest' % step
            newest_grid, newest = [other for other in self.full() if other % 500 == 0][-1], self.steps()[-1]
            for other in self.steps():
                if other <= 20000 or other % 500 or other % 2000 == 0 or other in (newest_grid, newest):
                    continue
                path = self.folder(other) / 'manifest.json'
                manifest = json.loads(path.read_text())
                if manifest['kind'] == uploader.WEIGHTS:
                    continue
                manifest.update(kind=uploader.WEIGHTS, files={name: manifest['files'][name] for name in WEIGHT_FILES})
                write_atomically(path, json.dumps(manifest, indent=2) + '\n')
                yield 'step-%06d says weights only' % other
                (self.folder(other) / 'optimizer.pt').unlink()
                yield 'step-%06d lost optimizer.pt' % other
                (self.folder(other) / 'state.pt').unlink()
                yield 'step-%06d lost state.pt' % other

    def build(self, steps):
        for _ in self.saves(steps):
            pass

    def until(self, moments, wanted):
        for moment in moments:
            if moment == wanted:
                return
        raise AssertionError('no moment %r' % wanted)


def uniform(tmp_path, hub, **overrides):
    run, receipts, up = make(tmp_path, hub, **dict(UNIFORM, **overrides))
    return run, receipts, up, UniformRun(run)


def uploaded_steps(hub):
    return [int(where.rsplit('step-', 1)[1]) for where in folder_uploads(hub)]


def logged(tmp_path, event):
    rows = [json.loads(line) for line in (tmp_path / 'upload.log').read_text().splitlines()]
    return [row for row in rows if row['event'] == event]


def run_to_the_end(up, monkeypatch):
    """The loop as on the cluster; a pass that does not finish fails the test instead of sleeping."""
    monkeypatch.setattr(uploader.time, 'sleep', lambda seconds: pytest.fail('the uploader did not finish'))
    return up.loop()


def test_a_full_restart_that_is_not_a_multiple_is_held_until_it_is_weights_only(tmp_path, monkeypatch):
    hub = FakeHub()
    run, receipts, up, u = uniform(tmp_path, hub)
    u.build([38000, 38500])                                         # 38,500 is the newest grid save: still full
    assert up.once() == (False, 0) and uploaded_steps(hub) == [38000]
    u.build([39000, 39500])                                         # 38,500 and 39,000 stripped, 39,500 full
    assert up.once() == (False, 0) and uploaded_steps(hub) == [38000]          # no later multiple of 2,000 yet
    moments = u.saves([40000])
    u.until(moments, 'step-040000 has its manifest')                # the run is complete, 39,500 still full
    for _ in range(2):
        assert up.once() == (False, 0)                              # held back: not finished
    assert uploaded_steps(hub) == [38000, 40000, 38500, 39000]
    assert not any('/step-039500/' in name for name, _ in hub.uploaded)
    # 39,000 was full only between two passes, so no pass saw it full
    assert [row['item'] for row in logged(tmp_path, 'step folder held')] == ['step-038500', 'step-039500']
    for _ in moments:                                               # 39,500 stripped to its weights
        pass
    assert up.once() == (True, 0) and uploaded_steps(hub) == [38000, 40000, 38500, 39000, 39500]
    assert sorted(name for name, _ in hub.uploaded if '/step-039500/' in name) == \
        ['uniform-40k/step-039500/%s' % name for name in sorted(WEIGHT_FILES + ('manifest.json',))]
    assert json.loads(hub.files['uniform-40k/step-039500/manifest.json'])['kind'] == uploader.WEIGHTS
    assert run_to_the_end(uploader.Uploader(hub, up.args), monkeypatch) == 0


def test_an_off_grid_full_restart_is_never_uploaded_and_its_deletion_lets_the_script_finish(tmp_path, monkeypatch):
    hub = FakeHub()
    run, receipts, up, u = uniform(tmp_path, hub, total=38000)
    u.build(range(36000, 38001, 500))
    u.write_save(37470)                                             # a stop's save that the trainer has not deleted
    u.write_manifest(37470)
    for _ in range(3):
        assert up.once() == (False, 0)
    assert uploaded_steps(hub) == [36000, 38000, 36500, 37000, 37500]
    assert not any('step-037470' in name for name, _ in hub.uploaded) and not list(receipts.glob('*037470*'))
    shutil.rmtree(str(u.folder(37470)))
    assert up.once() == (True, 0)
    assert run_to_the_end(uploader.Uploader(hub, up.args), monkeypatch) == 0
    assert not any('step-037470' in name for name, _ in hub.uploaded)


def test_a_later_full_restart_that_is_not_a_multiple_does_not_release_weights_only_folders(tmp_path):
    hub = FakeHub()
    run, receipts, up, u = uniform(tmp_path, hub)
    u.build([36500, 37000, 37470])                                  # 36,500 weights only; 37,000 and 37,470 full
    assert [u.folder(step).joinpath('state.pt').exists() for step in (36500, 37000, 37470)] == [False, True, True]
    for _ in range(2):
        assert up.once() == (False, 0)                              # pending, not blocked
    assert hub.calls == []
    u.build([37500, 38000])                                         # 37,470 deleted, 37,000 and 37,500 stripped
    assert up.once() == (False, 0) and uploaded_steps(hub) == [38000, 36500, 37000, 37500]


def test_folders_below_the_first_step_are_left_out_and_logged_once(tmp_path, monkeypatch):
    hub = FakeHub()
    run, receipts, up, u = uniform(tmp_path, hub, total=22000)
    u.upstream_start()
    (run / 'step-019500').mkdir()                                   # below the first step and without a manifest
    u.build([20500, 21000])                                         # 20,500 weights only, 21,000 full
    assert up.once() == (False, 0) and hub.calls == []              # step-020000 is a full restart but releases nothing
    u.build([21500, 22000])
    assert up.once() == (True, 0)                                   # step-020000 holds nothing back
    assert uploaded_steps(hub) == [22000, 20500, 21000, 21500]
    assert up.once() == (True, 0) and run_to_the_end(up, monkeypatch) == 0
    assert sorted(row['item'] for row in logged(tmp_path, 'step folder left out')) == ['step-019500', 'step-020000']
    assert not logged(tmp_path, 'step folder skipped')
    assert not any('step-020000' in name or 'step-019500' in name for name, _ in hub.uploaded)


def test_no_records_finishes_without_reading_or_uploading_any_record_file(tmp_path, monkeypatch):
    hub = FakeHub()
    run, receipts, up, u = uniform(tmp_path, hub, total=22000)
    u.upstream_start()
    u.build(range(20500, 22001, 500))
    secret = '{"stage": "train", "step": 21999, "note": "/home/secretname/run"}\n'          # not complete, and private
    for name in RECORD_NAMES:
        (run / name).write_text(secret)
    opened, real_open, real_path_open = [], builtins.open, Path.open

    def plain_open(file, *args, **kwargs):
        opened.append(Path(file).name if isinstance(file, (str, os.PathLike)) else file)
        return real_open(file, *args, **kwargs)

    def path_open(self, *args, **kwargs):
        opened.append(self.name)
        return real_path_open(self, *args, **kwargs)

    monkeypatch.setattr(builtins, 'open', plain_open)
    monkeypatch.setattr(Path, 'open', path_open)
    assert run_to_the_end(up, monkeypatch) == 0
    for _ in range(4):
        assert up.once() == (True, 0)
    assert 'lm.pt' in opened and not RECORD_NAMES & set(opened)      # the step files were read, the records never
    assert uploaded_steps(hub) == [22000, 20500, 21000, 21500] and not any(call[0] == 'commit' for call in hub.calls)
    assert not any(name.rsplit('/', 1)[1] in RECORD_NAMES for name, _ in hub.uploaded)
    assert b'secretname' not in b''.join(data for _, data in hub.uploaded)
    assert not list(receipts.glob('refused-*')) and not list(receipts.glob('records-*'))
    assert 'waiting for the complete status' not in events(tmp_path)
    assert all(row['records'] == 'off' for row in logged(tmp_path, 'heartbeat'))


def test_the_commit_title_counts_from_the_step_offset(tmp_path):
    for offset, student in ((None, 56000), (0, 36000)):
        place = tmp_path / str(offset)
        place.mkdir()
        hub = FakeHub()
        run, receipts, up = make(place, hub, prefix='uniform-40k', **({} if offset is None else dict(step_offset=offset)))
        write_step(run, 36000, full=True)
        up.once()
        assert hub.calls[0][2] == 'Add uniform-40k/step-036000 (full restart, student step %d)' % student
    base = ['--run', 'r', '--repo', 'a/b', '--prefix', 'p', '--receipts', 'x']
    assert uploader.parse_args(base).step_offset == 20000 and uploader.parse_args(base + ['--step-offset', '0']).step_offset == 0


def test_a_folder_caught_between_its_weights_only_manifest_and_the_deletions(tmp_path, monkeypatch):
    hub = FakeHub()
    run, receipts, up, u = uniform(tmp_path, hub)
    moments = u.saves([39500, 40000])
    u.until(moments, 'step-039500 says weights only')               # 40,000 has its manifest; 39,500 keeps both files
    assert up.once() == (False, 0) and uploaded_steps(hub) == [40000]
    next(moments)                                                   # optimizer.pt deleted, state.pt still there
    assert up.once() == (False, 0) and uploaded_steps(hub) == [40000]
    assert not list(receipts.glob('refused-*'))
    assert [row['item'] for row in logged(tmp_path, 'step folder waiting')] == ['step-039500']       # logged once
    next(moments)
    assert up.once() == (True, 0) and uploaded_steps(hub) == [40000, 39500]
    assert run_to_the_end(uploader.Uploader(hub, up.args), monkeypatch) == 0


def test_without_full_multiple_a_folder_caught_in_that_instant_is_refused_as_before(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub, total=40000)
    u = UniformRun(run)
    u.until(u.saves([39500, 40000]), 'step-039500 says weights only')
    assert up.once() == (False, 1)
    assert uploaded_steps(hub) == [40000] and (receipts / 'refused-step-039500.json').exists()
    assert 'differ from its manifest' in json.loads((receipts / 'refused-step-039500.json').read_text())['why']


def test_a_save_that_is_never_stripped_is_reported_once(tmp_path):
    hub = FakeHub()
    run, receipts, up, u = uniform(tmp_path, hub)
    moments = u.saves([39500, 40000])
    u.until(moments, 'step-040000 has its manifest')                # say the job died before the compaction
    for _ in range(5):
        assert up.once() == (False, 0)
    assert [row['items'] for row in logged(tmp_path, 'waiting for compaction')] == [['step-039500']]
    for _ in moments:
        pass
    assert up.once() == (True, 0)


def test_the_new_options_are_checked_before_anything_is_created(tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    command = ['--run', str(run), '--repo', 'someone/repo', '--prefix', 'uniform-40k', '--receipts', str(tmp_path / 'r'),
               '--log', str(tmp_path / 'upload.log'), '--interval', '300', '--total', '40000', '--full-multiple', '2000',
               '--first-step', '20500', '--no-records', '--step-offset', '0']
    args = uploader.parse_args(command)
    assert (args.total, args.full_multiple, args.first_step, args.no_records, args.step_offset) == (40000, 2000, 20500, True, 0)
    defaults = uploader.parse_args(command[:10])
    assert (defaults.full_multiple, defaults.first_step, defaults.no_records, defaults.step_offset) == (0, 0, False, 20000)
    for wrong in (['--total', '39500'], ['--full-multiple', '-2000']):
        with pytest.raises(SystemExit):
            uploader.Uploader(FakeHub(), uploader.parse_args(command + wrong))
    assert not (tmp_path / 'r').exists() and list(run.iterdir()) == []


def test_the_uniform_continuation_from_36000_to_40000_with_a_pass_at_every_moment(tmp_path, monkeypatch):
    hub = FakeHub()
    run, receipts, up, u = uniform(tmp_path, hub)
    u.upstream_start()
    u.build(range(20500, 36001, 500))                               # the run as the uploader first finds it
    results = [('start', up.once())]
    for moment in u.saves([36500, 37000, 37470] + list(range(37500, 40001, 500))):      # with a timed stop at 37,470
        results.append((moment, up.once()))
    passed = [moment for moment, _ in results]
    for wanted in ('step-037470 has its manifest', 'the trainer deleted step-037470', 'step-037500 says weights only',
                   'step-037500 lost optimizer.pt', 'step-040000 has its manifest', 'step-039500 says weights only',
                   'step-039500 lost optimizer.pt', 'step-039500 lost state.pt'):
        assert wanted in passed                                     # a pass ran at each of these moments
    assert passed.index('step-040000 has its manifest') < passed.index('step-039500 says weights only')
    assert [result for _, result in results[:-1]] == [(False, 0)] * (len(results) - 1)
    assert results[-1] == ('step-039500 lost state.pt', (True, 0))
    assert not list(receipts.glob('refused-*')) and not logged(tmp_path, 'refused')
    assert sorted(row['item'] for row in logged(tmp_path, 'step folder waiting')) == ['step-037500', 'step-039500']
    assert [row['item'] for row in logged(tmp_path, 'step folder left out')] == ['step-020000']      # once over every pass
    calls = len(hub.calls)
    assert run_to_the_end(uploader.Uploader(hub, up.args), monkeypatch) == 0                       # a restarted uploader
    assert len(hub.calls) == calls

    # The final folder: 20,000 (left out), full restarts at every multiple of 2,000, weights only between, no 37,470.
    assert u.steps() == list(range(20000, 40001, 500))
    final = {}
    for step in u.steps()[1:]:
        folder = u.folder(step)
        names = sorted(p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file())
        assert names == sorted((FULL_FILES if step % 2000 == 0 else WEIGHT_FILES) + ('manifest.json',))
        final.update({'uniform-40k/step-%06d/%s' % (step, name): (folder / name).read_bytes() for name in names})
    # Every path went up exactly once, with its final bytes, and nothing else ever went up.
    assert sorted(name for name, _ in hub.uploaded) == sorted(final)
    assert all(data == final[name] for name, data in hub.uploaded)
    for name, _ in hub.uploaded:
        step = int(name.split('/')[1][len('step-'):])
        assert step not in (20000, 37470)
        assert step % 2000 == 0 or not name.endswith(('/optimizer.pt', '/state.pt'))
    assert hub.calls[0][2] == 'Add uniform-40k/step-022000 (full restart, student step 22000)'
    assert 'Add uniform-40k/step-039500 (weights only, student step 39500)' in [call[2] for call in hub.calls]


# ---- restarts by hand, and a last job that stopped before the wrapper finished --------------------

PLANNED = ['--interval', '300', '--total', '40000', '--full-multiple', '2000', '--first-step', '20500', '--no-records',
           '--step-offset', '0']
WRAPPER = ROOT / 'hyak' / 'uniform-40k' / 'resume_uniform_40k.py'


def command(tmp_path, *options, prefix='uniform-40k'):
    return ['--run', str(tmp_path / 'run'), '--repo', 'someone/repo', '--prefix', prefix, '--receipts', str(tmp_path / 'receipts'),
            '--log', str(tmp_path / 'upload.log'), '--private', 'secretname'] + list(options)


def drop(argv, flag, values=1):
    at = argv.index(flag)
    return argv[:at] + argv[at + 1 + values:]


def the_wrapper():
    """hyak/uniform-40k/resume_uniform_40k.py, whose functions the log lines name as the remedy."""
    if not WRAPPER.is_file():
        pytest.skip('hyak/uniform-40k/resume_uniform_40k.py is not in this checkout')
    spec = importlib.util.spec_from_file_location('resume_uniform_40k_for_upload_tests', str(WRAPPER))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_restart_with_other_options_is_refused_before_any_hub_call(tmp_path, monkeypatch):
    hub = FakeHub()
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(HfApi=lambda: hub))
    receipts = tmp_path / 'receipts'
    (tmp_path / 'run').mkdir()
    u = UniformRun(tmp_path / 'run')
    u.upstream_start()
    u.build([38000, 38500])                                         # 38,500 is the newest grid save: full for now
    planned = command(tmp_path, *PLANNED) + ['--once']
    assert uploader.main(planned) == 0 and uploaded_steps(hub) == [38000]
    record = (receipts / 'options.json').read_bytes()
    assert json.loads(record) == dict(repo='someone/repo', prefix='uniform-40k', total=40000, full_multiple=2000,
                                      first_step=20500, no_records=True, step_offset=0)
    calls, kept = list(hub.calls), sorted(p.name for p in receipts.iterdir())
    restarts = {
        '--full-multiple': drop(planned, '--full-multiple'),        # would publish 38,500 with optimizer.pt and state.pt
        '--first-step': drop(planned, '--first-step'),              # would publish the upstream step-020000
        '--no-records': drop(planned, '--no-records', values=0),    # would read and publish status.json and events.jsonl
        '--step-offset': drop(planned, '--step-offset'),            # would title 38,500 'student step 58500'
        '--prefix': command(tmp_path, *PLANNED, prefix='online-regret-20k') + ['--once'],
        '--total': command(tmp_path, '--interval', '300', '--once'),                       # the online run's command line
        'a dry run': drop(planned, '--full-multiple') + ['--dry-run'],
    }
    for name, argv in restarts.items():
        with pytest.raises(SystemExit) as refused:
            uploader.main(argv)
        message = str(refused.value.code)
        assert message.startswith('Refusing to start') and 'options.json' in message, name
        assert (name if name.startswith('--') else '--full-multiple 2000 then, 0 now') in message
        assert hub.calls == calls and sorted(p.name for p in receipts.iterdir()) == kept
        assert (receipts / 'options.json').read_bytes() == record
    assert not any('/step-038500/' in path or '/step-020000/' in path for path, _ in hub.uploaded)
    assert uploader.main(planned) == 0 and hub.calls == calls                  # the same options start as before
    assert logged(tmp_path, 'step folder held')[-1]['item'] == 'step-038500'


def test_the_options_record_is_written_only_by_a_real_start_with_the_new_options(tmp_path):
    hub = FakeHub()
    receipts = tmp_path / 'receipts'
    make(tmp_path, hub)                                             # today's options: nothing new in the receipts folder
    make(tmp_path, hub, dry_run=True, **UNIFORM)                    # a dry run never writes the record
    assert list(receipts.iterdir()) == []
    make(tmp_path, hub, **UNIFORM)
    assert json.loads((receipts / 'options.json').read_text())['full_multiple'] == 2000
    make(tmp_path, hub, dry_run=True, **UNIFORM)                    # the same options, also in a dry run
    with pytest.raises(SystemExit, match='--full-multiple 2000 then, 0 now'):
        make(tmp_path, hub, dry_run=True, **dict(UNIFORM, full_multiple=0))
    with pytest.raises(SystemExit) as refused:
        make(tmp_path, hub)                                         # a start with none of the new options is checked too
    assert ('(--first-step 20500 then, 0 now, --full-multiple 2000 then, 0 now, --no-records true then, false now, '
            '--prefix "uniform-40k" then, "online-regret-20k" now, --step-offset 0 then, 20000 now, '
            '--total 40000 then, 20000 now)') in str(refused.value.code)
    (receipts / 'options.json').write_text('{"repo": ')
    with pytest.raises(SystemExit, match='the record cannot be read'):
        make(tmp_path, hub, **UNIFORM)
    assert hub.calls == []


@pytest.mark.parametrize('stopped', ['step-040000 renamed into place', 'step-040000 has its manifest',
                                     'step-039500 says weights only', 'step-039500 lost optimizer.pt'])
def test_a_last_job_that_stopped_before_the_wrapper_finished_is_reported_with_a_remedy_that_works(tmp_path, monkeypatch, stopped):
    hub = FakeHub()
    run, receipts, up, u = uniform(tmp_path, hub)
    u.upstream_start()
    u.build([38000, 38500, 39000])
    u.until(u.saves([39500, 40000]), stopped)                       # the job dies here, and no later job finishes the work
    for _ in range(5):
        assert up.once() == (False, 0)                              # it waits, and keeps waiting
    for path, _ in hub.uploaded:
        step = int(path.split('/')[1][len('step-'):])
        assert step != 39500 and (step % 2000 == 0 or not path.endswith(('/optimizer.pt', '/state.pt')))
    if stopped == 'step-040000 renamed into place':                 # no manifest at 40,000: the run is not complete
        rows = logged(tmp_path, 'waiting for the last manifest')
        assert [row['item'] for row in rows] == ['step-040000'] and not logged(tmp_path, 'waiting for compaction')
    else:
        rows = logged(tmp_path, 'waiting for compaction')
        still = ['step-039500'] if stopped == 'step-040000 has its manifest' else []
        half = [] if still else ['step-039500']
        assert [(row['items'], row['still_full'], row['half_stripped']) for row in rows] == [(['step-039500'], still, half)]
        assert not logged(tmp_path, 'waiting for the last manifest')
    assert len(rows) == 1 and rows[0]['remedy'] == uploader.BY_HAND and 'compact_grid_checkpoints(run)' in rows[0]['remedy']

    # The remedy the log line names, with the wrapper's own functions; the running uploader then ends by itself.
    wrapper = the_wrapper()
    (run / 'run_config.modal.json').write_text('{}\n')             # what the pre-flight takes as proof that the save is this run's
    with wrapper.RunLock(run):
        wrapper.preflight(run, 'c6406d26' * 8)
        wrapper.compact_grid_checkpoints(run)
    assert up.once() == (True, 0)
    final = {}
    for step in u.steps()[1:]:
        folder = u.folder(step)
        names = sorted(p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file())
        assert names == sorted((FULL_FILES if step % 2000 == 0 else WEIGHT_FILES) + ('manifest.json',))
        final.update({'uniform-40k/step-%06d/%s' % (step, name): (folder / name).read_bytes() for name in names})
    assert sorted(path for path, _ in hub.uploaded) == sorted(final)             # every path once, with its final bytes
    assert all(data == final[path] for path, data in hub.uploaded)
    assert run_to_the_end(uploader.Uploader(hub, up.args), monkeypatch) == 0


def test_without_full_multiple_a_last_save_without_manifest_logs_as_before(tmp_path):
    hub = FakeHub()
    run, receipts, up = make(tmp_path, hub)
    (run / 'step-020000').mkdir()                                   # the online run's last save, without its manifest
    for _ in range(5):
        assert up.once() == (False, 0)
    assert events(tmp_path).count('step folder skipped') == 5 and 'waiting for the last manifest' not in events(tmp_path)
    assert list(receipts.iterdir()) == []
