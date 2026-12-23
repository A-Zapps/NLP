"""Run a command and report wall time and peak process-tree memory.

Usage:
    python run_and_measure.py --log logs/smoke_test.log -- <command> [args...]
"""
import argparse
import subprocess
import sys
import time

import psutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]

    start = time.perf_counter()
    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    ps_proc = psutil.Process(proc.pid)
    peak_rss = 0
    lines = []
    while True:
        try:
            peak_rss = max(peak_rss, ps_proc.memory_info().rss)
            for child in ps_proc.children(recursive=True):
                try:
                    peak_rss = max(peak_rss, child.memory_info().rss)
                except psutil.Error:
                    pass
        except psutil.Error:
            pass
        line = proc.stdout.readline()
        if line:
            lines.append(line)
            print(line, end="")
        elif proc.poll() is not None:
            break
        else:
            time.sleep(0.05)
    proc.wait()
    elapsed = time.perf_counter() - start

    with open(args.log, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"\n[measure] exit_code={proc.returncode}")
    print(f"[measure] wall_time_seconds={elapsed:.2f}")
    print(f"[measure] peak_process_tree_rss_mb={peak_rss / (1024 * 1024):.1f}")
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
