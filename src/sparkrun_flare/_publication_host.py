"""Stage disposable publication inputs beside outputs so native promotion can hard-link payloads."""

import errno
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import time


def location(settings):
    root = Path(settings['root']) / 'publications'
    token = settings['token']
    if not root.is_absolute() or root.is_symlink() or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError('publication workspace must be private and owned by the host user')
    if not re.fullmatch('[0-9a-f]{32}', token):
        raise ValueError('invalid publication input token')
    parent = root / '.inputs'
    if parent.is_symlink():
        raise ValueError('publication inputs cannot be a symlink')
    parent.mkdir(exist_ok=True, mode=0o700)
    if parent.stat().st_uid != os.getuid() or parent.stat().st_mode & 0o077:
        raise ValueError('publication inputs must be private and owned by the host user')
    return parent / token


def cleanup(settings):
    target = location(settings)
    if target.is_symlink():
        raise ValueError('publication input cannot be a symlink')
    if target.exists():
        if target.stat().st_uid != os.getuid():
            raise ValueError('publication input belongs to a different owner')
        shutil.rmtree(target)
    return {'removed': not target.exists()}


def stage(settings):
    target = location(settings)
    source = Path(settings['source'])
    if not source.is_absolute() or '..' in source.parts or source.is_symlink() or not source.is_dir():
        raise ValueError('publication source must be an absolute regular directory')
    if target.exists() or target.is_symlink():
        raise ValueError('publication input must be a new directory')
    paths = sorted(source.rglob('*'))
    for path in paths:
        mode = path.lstat().st_mode
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise ValueError('publication source contains a symlink or special file')
    target.mkdir(mode=0o700)
    linked, copied, updated = 0, 0, time.monotonic()

    def report():
        message = f'Staging publication source: {linked + copied} files ({linked} hard-linked, {copied} copied)'
        print('SPARKRUN_FLARE_PROGRESS ' + json.dumps({'stage': 'publication_stage', 'message': message}), file=sys.stderr, flush=True)

    try:
        report()
        for path in paths:
            destination = target / path.relative_to(source)
            if path.is_dir():
                destination.mkdir()
                continue
            try:
                os.link(path, destination)
                linked += 1
            except OSError as error:
                if error.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES):
                    raise
                shutil.copyfile(path, destination)
                copied += 1
            now = time.monotonic()
            if now - updated >= 10:
                report()
                updated = now
        report()
        return {'source': str(target), 'hardlinked_files': linked, 'copied_files': copied}
    except BaseException:
        shutil.rmtree(target)
        raise


if __name__ == '__main__':
    try:
        print(json.dumps({'stage': stage, 'cleanup': cleanup}[sys.argv[1]](json.load(sys.stdin))))
    except Exception as error:
        print('Publication input staging failed (' + type(error).__name__ + ').', file=sys.stderr)
        sys.exit(1)
