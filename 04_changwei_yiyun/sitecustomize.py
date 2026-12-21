import os, tempfile
_d = os.environ.get('TMPDIR', '/tmp')
os.makedirs(_d, exist_ok=True)
tempfile.tempdir = _d
tempfile._get_default_tempdir = lambda: _d
