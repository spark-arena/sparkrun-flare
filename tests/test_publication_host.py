"""Publication inputs share a private filesystem with outputs without mutating source data."""

import errno
import json
import os
from pathlib import Path

import pytest

from sparkrun_flare import _publication_host as host


@pytest.fixture
def staging(tmp_path):
    root = tmp_path / 'cache'
    (root / 'publications').mkdir(parents=True, mode=0o700)
    source = tmp_path / 'source'
    (source / 'weights').mkdir(parents=True)
    (source / 'model.safetensors').write_bytes(b'signed header')
    (source / 'weights/data').write_bytes(b'unchanged weights')
    settings = {'root': str(root), 'source': str(source), 'token': 'a' * 32}
    return source, settings


def test_private_input_links_survive_as_published_payloads_after_input_cleanup(staging, capsys):
    source, settings = staging
    result = host.stage(settings)
    target = Path(result['source'])
    assert result['hardlinked_files'] == 2 and result['copied_files'] == 0
    assert target.stat().st_mode & 0o077 == 0
    assert (source / 'weights/data').stat().st_ino == (target / 'weights/data').stat().st_ino
    published = target.parent.parent / 'published-core'
    published.mkdir()
    os.link(target / 'weights/data', published / 'weights')
    assert host.cleanup(settings) == {'removed': True}
    assert (source / 'weights/data').read_bytes() == (published / 'weights').read_bytes() == b'unchanged weights'
    assert not target.exists()
    events = [json.loads(line.removeprefix('SPARKRUN_FLARE_PROGRESS ')) for line in capsys.readouterr().err.splitlines()]
    assert events[0]['stage'] == events[-1]['stage'] == 'publication_stage'
    assert '2 hard-linked' in events[-1]['message']
    assert all('bytes' not in event for event in events)  # Logical links are not measured transfer bytes.


def test_cross_filesystem_source_falls_back_to_copy(staging, monkeypatch):
    source, settings = staging

    def cross_device(*args):
        raise OSError(errno.EXDEV, 'cross device')

    monkeypatch.setattr(host.os, 'link', cross_device)
    result = host.stage(settings)
    target = Path(result['source'])
    assert result['copied_files'] == 2 and result['hardlinked_files'] == 0
    assert (target / 'weights/data').stat().st_ino != (source / 'weights/data').stat().st_ino
    assert (target / 'weights/data').read_bytes() == b'unchanged weights'
    assert host.cleanup(settings)['removed']


@pytest.mark.parametrize('special', ['symlink', 'fifo'])
def test_special_source_files_fail_before_creating_input(staging, special):
    source, settings = staging
    if special == 'symlink':
        (source / 'unsafe').symlink_to(source / 'weights/data')
    else:
        os.mkfifo(source / 'unsafe')
    with pytest.raises(ValueError, match='symlink or special'):
        host.stage(settings)
    assert not host.location(settings).exists()
    assert (source / 'weights/data').read_bytes() == b'unchanged weights'


@pytest.mark.parametrize('token', ['../other-job', 'a' * 31])
def test_cleanup_rejects_unscoped_token(staging, token):
    _, settings = staging
    with pytest.raises(ValueError, match='token'):
        host.cleanup({**settings, 'token': token})


def test_failed_staging_removes_only_its_partial_links(staging, monkeypatch):
    source, settings = staging
    original = host.os.link
    calls = 0

    def fail_second_link(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError(errno.ENOSPC, 'no space')
        return original(*args)

    monkeypatch.setattr(host.os, 'link', fail_second_link)
    with pytest.raises(OSError, match='no space'):
        host.stage(settings)
    assert not host.location(settings).exists()
    assert (source / 'model.safetensors').read_bytes() == b'signed header'
    assert (source / 'model.safetensors').stat().st_nlink == 1


def test_public_workspace_rejected_before_staging(staging):
    source, settings = staging
    (Path(settings['root']) / 'publications').chmod(0o755)
    with pytest.raises(ValueError, match='private'):
        host.stage(settings)
    assert (source / 'weights/data').stat().st_nlink == 1
