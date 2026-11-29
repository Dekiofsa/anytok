import hashlib
import json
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

    def store(self, name, data):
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
