"""Preflight the specific single-file Qwen4 35B Unbound builds used on this host."""
import json
import re
from pathlib import Path


def verify(model, version=None):
    model = Path(model)
    meta = json.loads(Path(str(model) + ".conversion.json").read_bytes())
    name = meta["name"]
    if version is not None:
        # The original release predates versioned artifact names.
        suffix = "" if version == "v1.0" else "-" + version
        if name != "Qwen4-35B-A3B-Unbound" + suffix + "-Q4_K_M":
            raise ValueError("conversion metadata does not match requested version")
    file, = meta["files"]
    if not 0 < file["payload_bytes"] <= model.stat().st_size:
        raise ValueError("invalid or truncated model payload")
    with model.open("rb") as f:
        binding = re.search(rb'volume_id[^a-f0-9]{1,10}([a-f0-9]{32})', f.read(16384))
    volume = Path(str(model) + ".ngram")
    # NInfer v3, Q8_0 engram. Reject a changed layout until it has been independently verified.
    with volume.open("rb") as f:
        header = f.read(4096)
    if (volume.stat().st_size != 21845827584 or binding is None
            or header[44:60] != bytes.fromhex(binding[1].decode())):
        raise ValueError("invalid or mismatched Qwen4 n-gram volume")
    return name


if __name__ == "__main__":
    import sys
    print(verify(*sys.argv[1:]))
