"""Select a tested build without moving or deleting any model. The previous pointer is retained."""
import argparse
import fcntl
from qwen_artifact import verify
import os
from pathlib import Path
import subprocess
import tempfile


def select(root, model, version):
    model = model.absolute()
    verify(model, version)
    if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./-" for c in str(model)):
        raise ValueError("unsupported model path")
    with (root / ".v100-big.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.run(["tmux", "has-session", "-t", "=llm"], capture_output=True).returncode == 0:
            raise RuntimeError("stop the LLM first")
        current = root / ".v100-ninfer-model"
        default = root / "models/llm/qwen4-unbound-ninfer/qwen4-35b-a3b-unbound-q4km-vision.ninfer"
        old = current.read_text().strip() if current.is_file() else str(default)
        if old == str(model):
            return
        for target, value in [(root / ".v100-ninfer-previous", old), (current, str(model))]:
            with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
                f.write(value + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(f.name, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("version", help="version in conversion metadata, e.g. v1.3")
    args = parser.parse_args()
    select(Path.home(), args.model, args.version)
