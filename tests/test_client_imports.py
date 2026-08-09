from __future__ import annotations

import subprocess
import sys


def test_client_cli_import_does_not_load_torch():
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import fastsam_client.cli; assert 'torch' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
