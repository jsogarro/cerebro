#!/usr/bin/env python3
"""Run a command with a wall-clock deadline without relying on GNU timeout."""

from __future__ import annotations

import argparse
import contextlib
import os
import signal
import subprocess


def _kill_group(proc: subprocess.Popen[bytes], sig: int) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                proc.send_signal(sig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run CMD with a deadline; exit 124 on expiry."
    )
    parser.add_argument(
        "-k",
        dest="kill_grace",
        type=float,
        default=None,
        help="Seconds to wait after SIGTERM before sending SIGKILL.",
    )
    parser.add_argument("seconds", type=float, help="Wall-clock deadline in seconds.")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute.")
    args = parser.parse_args(argv)

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("missing command")

    proc = subprocess.Popen(cmd, start_new_session=True)

    def _forward_term(signum: int, _frame: object) -> None:
        _kill_group(proc, signal.SIGTERM)
        _kill_group(proc, signal.SIGKILL)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _forward_term)
    signal.signal(signal.SIGINT, _forward_term)
    try:
        rc = proc.wait(timeout=args.seconds)
    except subprocess.TimeoutExpired:
        _kill_group(proc, signal.SIGTERM)
        if args.kill_grace is not None and args.kill_grace > 0:
            try:
                proc.wait(timeout=args.kill_grace)
            except subprocess.TimeoutExpired:
                _kill_group(proc, signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=0.5)
        else:
            _kill_group(proc, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=0.5)
        return 124

    if rc < 0:
        return 128 + (-rc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
