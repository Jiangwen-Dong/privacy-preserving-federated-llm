"""Launch one module on idle RTX 3090s only. Map by UUID, excluding physical index 3."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from .utility_study import choose_cards, idle_cards


def check_devices(count):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if (len(visible) != count or len(set(visible)) != count
            or not all(x.startswith("GPU-") for x in visible)):
        raise ValueError("Expected explicit idle GPU UUIDs from fedllm.idle_run")
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    )
    permitted = {row.split(",")[1].strip() for row in inventory.splitlines()
                 if int(row.split(",")[0]) != 3}
    if not set(visible) <= permitted:
        raise ValueError("GPU 3 and unknown UUIDs are excluded")
    return visible


def launch(count, command, *, log=None):
    locks = Path.home() / ".cache/fedllm-gpu-locks"
    locks.mkdir(exist_ok=True, parents=True, mode=0o700)
    while True:
        devices = choose_cards(count)
        with ExitStack() as stack:
            try:
                for _, uuid in devices:
                    handle = stack.enter_context((locks / uuid).open("a"))
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(1)
                continue
            fresh = idle_cards()
            if any(index == 3 or fresh.get(index) != uuid for index, uuid in devices):
                continue
            print(json.dumps({"event": "gpu_assignment", "devices": devices}),
                  file=log if log is not None else sys.stderr, flush=True)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(uuid for _, uuid in devices)}
            return subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT if log else None).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=1, choices=range(1, 10))
    parser.add_argument("module")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = [sys.executable]
    if args.nodes > 1:
        command.extend(["-m", "torch.distributed.run", "--standalone", "--max-restarts=0",
                        f"--nproc-per-node={args.nodes}"])
    command.extend(["-m", args.module, *args.args])
    raise SystemExit(launch(args.nodes, command))


if __name__ == "__main__":
    main()
