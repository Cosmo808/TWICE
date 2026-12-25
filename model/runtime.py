import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def launch(script):
    if sys.platform == "win32":
        executable = os.environ.get("TWICE_WSL_PYTHON")
        if not executable:
            home = subprocess.check_output(
                ["wsl.exe", "--exec", "printenv", "HOME"], text=True
            ).strip()
            executable = home + "/miniconda3/envs/twice/bin/python"
        path = Path(script).resolve().relative_to(ROOT).as_posix()
        args = sys.argv[1:]
        result = subprocess.run(
            ["wsl.exe", "--cd", str(ROOT), "--exec", executable, path, *args], check=False
        )
        raise SystemExit(result.returncode)
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), os.getenv("PYTHONPATH")]))
