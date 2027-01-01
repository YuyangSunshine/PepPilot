#!/usr/bin/env python3
"""Read-only server inventory. Never print environment values or credentials."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys


def command(args):
    if not shutil.which(args[0]):
        return {"available": False}
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=15)
        return {"available": True, "returncode": result.returncode, "stdout": result.stdout.strip()[:6000]}
    except subprocess.TimeoutExpired:
        return {"available": True, "timeout": True}


def main():
    root = Path.cwd()
    versions = {}
    for name in ("rdkit", "numpy", "scipy", "biopython", "peppilot", "openmm", "pytest"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    disk = shutil.disk_usage(root)
    report = {
        "hostname": socket.gethostname(), "platform": platform.platform(), "python": sys.version.split()[0],
        "python_executable": sys.executable, "directory": str(root), "cpu_count": os.cpu_count(),
        "disk_free_gib": round(disk.free / 1024**3, 2), "packages": versions,
        "executables": {name: bool(shutil.which(name)) for name in ("git", "ssh", "sbatch", "squeue", "tmux", "nvidia-smi")},
        "gpu_inventory": command(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"]),
        "model_configuration_present": {name: bool(os.getenv(name)) for name in (
            "PEPPILOT_LLM_MODEL", "PEPPILOT_LLM_BASE_URL", "PEPPILOT_LLM_API_KEY_ENV", "PEPPILOT_LLM_API_KEY")},
        "gpu_job_started": False,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
