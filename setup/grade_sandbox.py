"""Run generated code only in a disposable rootless Podman container. No host execution fallback."""
import json
import os
import selectors
import shutil
import subprocess
import tempfile
import time
import uuid

IMAGE = "localhost/v100-grader:1"


def check_runtime():
    if os.name != "posix" or os.geteuid() == 0:
        raise RuntimeError("The grader requires rootless Podman under a non-root Linux account")
    if not shutil.which("podman"):
        raise RuntimeError("Missing rootless Podman. See ROLLOUT.md before running code evaluations.")
    rootless = subprocess.check_output(["podman", "--remote=false", "info", "--format",
                                        "{{.Host.Security.Rootless}}"], timeout=10, text=True)
    if rootless.strip().lower() != "true":
        raise RuntimeError("Podman did not confirm rootless execution")
    subprocess.run(["podman", "--remote=false", "image", "exists", IMAGE], timeout=10, check=True)


def grade(case, code, seconds=30):
    check_runtime()
    name = "v100-grade-" + uuid.uuid4().hex
    command = ["podman", "--remote=false", "run", "--rm", "--pull=never", "--name", name,
               "--network=none", "--read-only", "--read-only-tmpfs=false",
               "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=32m", "--user=65534:65534",
               "--cap-drop=all", "--security-opt=no-new-privileges", "--pids-limit=32",
               "--cpus=1", "--memory=1g", "--memory-swap=1g", "--ulimit", "nofile=64:64",
               "--ulimit", "fsize=1048576:1048576", "--timeout", str(seconds),
               "--log-driver=none", "-i", IMAGE]
    count = 2 if case.startswith("hard_") else 1
    failure = [("invalid grader output or timeout", False)] * count
    with tempfile.TemporaryFile() as data, selectors.DefaultSelector() as selector:
        data.write(json.dumps([case, code]).encode())
        data.seek(0)
        end = time.monotonic() + seconds + 5
        with subprocess.Popen(command, stdin=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
            try:
                selector.register(proc.stdout, selectors.EVENT_READ)
                out = bytearray()
                while True:
                    if not selector.select(max(0, end - time.monotonic())):
                        return failure
                    chunk = os.read(proc.stdout.fileno(), 4096)
                    if not chunk:
                        break
                    out.extend(chunk)
                    if len(out) > 8192:
                        return failure
                status = proc.wait(timeout=max(0, end - time.monotonic()))
                if status in (125, 126, 127):
                    raise RuntimeError(f"Podman failed to start the grader (exit {status})")
                if status:
                    return failure
                result = json.loads(out)
                if (not isinstance(result, list) or len(result) != count
                        or any(not isinstance(x, list) or len(x) != 2 or not isinstance(x[0], str)
                               or type(x[1]) is not bool for x in result)):
                    return failure
                return result
            except (ValueError, subprocess.TimeoutExpired):
                return failure
            finally:
                if proc.poll() is None:
                    proc.kill()
                    subprocess.run(["podman", "--remote=false", "rm", "-f", "--ignore", name], timeout=10, check=True)
