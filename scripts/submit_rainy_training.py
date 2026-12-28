"""Submit a changed, pinned notebook to the existing private Kaggle kernel."""
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

KERNEL = "borooboldkhuu/rainy-llm-qwen3-4b-rainydive-rainy-lens"
NOTEBOOK = Path("examples/kaggle_unsloth_qwen3_4b_rainydive_lens.ipynb")


def code(path):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(c["source"]).strip() for c in cells if c["cell_type"] == "code"]
    if not sources:
        raise ValueError("Empty notebook")
    return sources


def kaggle(*args):
    return subprocess.check_output(["kaggle", "kernels", *args], text=True)


def main():
    if not os.environ.get("KAGGLE_API_TOKEN"):
        raise SystemExit("Set the KAGGLE_API_TOKEN repository secret first.")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        kaggle("pull", KERNEL, "-p", tmp, "-m")
        remote, = folder.glob("*.ipynb")
        metadata_path = folder / "kernel-metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("id") != KERNEL:
            raise SystemExit("Unexpected Kaggle kernel")
        if code(remote) == code(NOTEBOOK):
            print("Training code already submitted. Skipping duplicate.")
            return
        status = kaggle("status", KERNEL).strip()
        if not re.search(r"\bcomplete\b", status, re.I):
            raise SystemExit("Previous run active, failed or unknown. Inspect Kaggle before retrying.")
        metadata.update(code_file=remote.name, is_private=True, enable_gpu=True, enable_internet=True)
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        remote.write_bytes(NOTEBOOK.read_bytes())
        print(kaggle("push", "-p", tmp, "--accelerator", "NvidiaTeslaT4"))
        print(kaggle("status", KERNEL))


if __name__ == "__main__":
    main()
