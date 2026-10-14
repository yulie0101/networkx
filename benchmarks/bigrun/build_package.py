"""Build the Linux benchmark package: one .tar.gz to copy to the machine.

Run from anywhere inside the repository::

    python benchmarks/bigrun/build_package.py

Writes ``benchmarks/results/bigrun_package/gabow_bigrun_<commit>.tar.gz``
(git-ignored) with this layout::

    gabow_bigrun/
        README_LINUX.md  preflight.sh  setup.sh  run.sh  collect.sh
        config_smoke.json  config_full.json  config_large.json
        COMMIT.txt                       # commit hash (+ "dirty" if needed)
        src/                             # networkx source, pip-installable
            pyproject.toml  README.rst  LICENSE.txt  networkx/...
        bench/                           # benchmark scripts
            final_runs.py  presentation_plots.py  run_all.py
            bench_matching.py  verify_complexity.py

Only files tracked by git are packed (their working-tree content). Text
files are written with LF line endings and the .sh files are executable,
so the package works on Linux even when built on Windows.
"""

import io
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(
    subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=HERE, encoding="utf-8"
    ).strip()
)
TOP = "gabow_bigrun"

BIGRUN_FILES = [
    "README_LINUX.md",
    "preflight.sh",
    "setup.sh",
    "run.sh",
    "collect.sh",
    "config_smoke.json",
    "config_full.json",
    "config_large.json",
]
BENCH_FILES = [
    "final_runs.py",
    "presentation_plots.py",
    "run_all.py",
    "bench_matching.py",
    "verify_complexity.py",
]
SRC_FILES = ["pyproject.toml", "README.rst", "LICENSE.txt"]
TEXT_SUFFIXES = {".py", ".sh", ".md", ".json", ".toml", ".rst", ".txt", ".cfg", ".ini"}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, encoding="utf-8")


def main():
    commit = git("rev-parse", "HEAD").strip()
    branch = git("rev-parse", "--abbrev-ref", "HEAD").strip()
    paths = [
        "networkx",
        *SRC_FILES,
        *(f"benchmarks/{f}" for f in BENCH_FILES),
        *(f"benchmarks/bigrun/{f}" for f in BIGRUN_FILES),
    ]
    dirty = git("status", "--porcelain", "--", *paths).strip()
    commit_txt = f"{commit} ({branch})" + (
        " + uncommitted changes in packaged files" if dirty else ""
    )

    members = []  # (archive path, source path)
    for f in BIGRUN_FILES:
        members.append((f"{TOP}/{f}", REPO / "benchmarks" / "bigrun" / f))
    for f in BENCH_FILES:
        members.append((f"{TOP}/bench/{f}", REPO / "benchmarks" / f))
    for f in SRC_FILES:
        members.append((f"{TOP}/src/{f}", REPO / f))
    for f in git("ls-files", "networkx").splitlines():
        members.append((f"{TOP}/src/{f}", REPO / f))
    missing = [str(src) for _a, src in members if not src.exists()]
    if missing:
        sys.exit(f"missing files (not committed yet?): {missing[:5]}")

    outdir = REPO / "benchmarks" / "results" / "bigrun_package"
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"{TOP}_{commit[:9]}{'_dirty' if dirty else ''}.tar.gz"
    now = time.time()

    def add_bytes(tar, name, data, mode):
        info = tarfile.TarInfo(name)
        info.size, info.mode, info.mtime = len(data), mode, now
        tar.addfile(info, io.BytesIO(data))

    with tarfile.open(out, "w:gz") as tar:
        for arcname, src in members:
            data = src.read_bytes()
            if src.suffix in TEXT_SUFFIXES:
                data = data.replace(b"\r\n", b"\n")
            add_bytes(tar, arcname, data, 0o755 if src.suffix == ".sh" else 0o644)
        add_bytes(tar, f"{TOP}/COMMIT.txt", (commit_txt + "\n").encode(), 0o644)

    print(f"{out}\n{out.stat().st_size / 1e6:.2f} MB, {len(members) + 1} files")
    print(f"COMMIT.txt: {commit_txt}")


if __name__ == "__main__":
    main()
