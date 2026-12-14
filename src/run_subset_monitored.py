#!/usr/bin/env python
"""
run_subset_monitored.py
──────────────────────────
Runs a small number of regions from temporal_pooling_scalable.py as plain
background subprocesses.
 Built specifically to avoid overloading a shared server:

  • explicit, tunable concurrency cap (won't launch more than
    --max-concurrent region jobs at once)
  • before every launch, checks LIVE system memory/load and waits if the
    machine already looks busy, rather than trusting a static assumption
    about total capacity made in advance
  • safety thresholds default ADAPTIVELY from the actual detected machine
    (half of total RAM free, half of CPU count as max load average) --
    no need to already know the server's specs; override with
    --min-free-gb / --max-load1 to be more or less conservative
  • tracks PEAK memory per job across its FULL process tree (the main
    process + every GEV-worker child spawned by --gev-workers), not just
    the direct child -- matters because ProcessPoolExecutor workers can
    each hold their own copy of pooled per-event data
  • logs system-wide CPU/memory/load every --poll-s seconds for the whole
    run, so you can see the aggregate picture afterward, not just your own
    jobs' footprint

Usage:
    python run_subset_monitored.py --regions 4 12 5 8 --max-concurrent 2
    python run_subset_monitored.py --regions 4 12 5 8 --max-concurrent 2 \\
        --models IPSL-CM6A-LR MPI-ESM1-2-LR --n-per-region 15 --gev-workers 2
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime

from config import ATTR_DIR

try:
    import psutil
except ImportError:
    print("This script needs psutil: pip install psutil --break-system-packages")
    sys.exit(1)


def process_tree_rss_mb(pid):
    """Current RSS (MB) of pid + every descendant process, or 0 if gone."""
    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return 0.0
    total = 0
    for p in [proc] + proc.children(recursive=True):
        try:
            total += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total / 1e6


def system_free_gb():
    return psutil.virtual_memory().available / 1e9


def system_load1():
    return psutil.getloadavg()[0]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--regions", nargs="+", type=int, required=True)
    p.add_argument("--models", nargs="+", default=["IPSL-CM6A-LR"])
    p.add_argument("--n-per-region", type=int, default=15)
    p.add_argument("--all-events", action="store_true", default=False,
                   help="Pass --all-events to the wrapped script instead of "
                        "--n-per-region (every detected event, not a sample; "
                        "--n-per-region is ignored if this is set).")
    p.add_argument("--gev-workers", type=int, default=2)
    p.add_argument("--max-concurrent", type=int, default=2)
    p.add_argument("--min-free-gb", type=float, default=None,
                   help="don't launch a new region job while available RAM is "
                        "below this (default: 30% of total system RAM)")
    p.add_argument("--max-load1", type=float, default=None,
                   help="don't launch while 1-min load average exceeds this "
                        "(default: half of CPU count)")
    p.add_argument("--poll-s", type=float, default=10.0,
                   help="how often to sample memory/load and check for capacity (s)")
    p.add_argument("--nice", type=int, default=None,
                   help="run each region job under `nice -n NICE` (0=default "
                        "priority, 19=lowest CPU priority). Omit to skip nice.")
    p.add_argument("--ionice-class", type=int, default=None, choices=[1, 2, 3],
                   help="run each region job under `ionice -c CLASS` "
                        "(1=realtime, 2=best-effort, 3=idle). Idle can mean "
                        "near-total I/O starvation on a busy shared machine, "
                        "not just lower priority -- see the printed note if "
                        "you use it. Omit to skip ionice.")
    p.add_argument("--out-dir", default=ATTR_DIR)
    p.add_argument("--script", default=None,
                   help="path to the real pipeline script. Defaults to "
                       "temporal_pooling_scalable.py in the SAME directory as "
                       "this script (resolved via this script's own file "
                       "location, not the subprocess's working directory -- "
                       "see the fail-fast check right below for why).")
    args = p.parse_args()

    # RESOLVED EXPLICITLY, not left as a bare relative path: a relative
    # --script depends on whatever working directory the subprocess
    # inherits at launch time, which is NOT guaranteed to be this script's
    # own directory (confirmed directly: exactly this caused every one of
    # 46 region jobs to fail with "No such file or directory" once actual
    # path resolution diverged from what was assumed -- see project
    # history). Resolving here, once, against this script's own known
    # location removes that assumption entirely, regardless of its exact
    # cause (a differently-mounted node, a scheduler quirk, or anything
    # else). Checked BEFORE launching anything, not left to fail 46 times.
    # NOTE: .absolute() here, deliberately NOT .resolve() -- .resolve()
    # follows symlinks/automount boundaries and can silently REWRITE a
    # genuinely-correct path into a node-local alias that doesn't actually
    # work (confirmed directly: on this project's cluster, the canonical
    # path is /net/exo/..., but running from the node literally called
    # "land" caused .resolve() to rewrite it to /net/land/..., which does
    # not exist). .absolute() only prepends the current working directory
    # if needed, without following or rewriting anything.
    # An EXPLICITLY-given --script is used as a raw, literal string --
    # deliberately no .absolute()/.resolve()/any transformation at all,
    # not even a theoretically-no-op one. Confirmed directly: on this
    # project's cluster, __file__ itself can already contain a node-local
    # path (e.g. /net/land/...) by the time the interpreter sets it --
    # BEFORE any Python-level code runs -- when invoked from a node other
    # than the one the canonical path (/net/exo/...) is named for. No
    # pathlib method can recover the correct string once that's already
    # happened, so the only robust fix is to never derive this path at
    # all when the caller already knows the correct literal string --
    # which is exactly what an explicit --script provides.
    if args.script is None:
        script_path = Path(__file__).absolute().parent / "temporal_pooling_scalable.py"
        if not script_path.exists():
            raise SystemExit(f"--script resolved to {script_path}, which does not exist. "
                            f"Pass --script explicitly with the correct literal path -- "
                            f"this default derivation is not reliable on every cluster "
                            f"filesystem setup (see this check's own comment above).")
        args.script = str(script_path)
    else:
        if not os.path.exists(args.script):
            raise SystemExit(f"--script={args.script} does not exist as given. "
                            f"Passed through literally, with no path transformation applied.")
    print(f"Using --script -> {args.script}")

    out_dir = Path(args.out_dir)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    usage_csv_path = out_dir / "system_usage.csv"

    total_ram_gb = psutil.virtual_memory().total / 1e9
    cpu_count    = psutil.cpu_count()
    min_free_gb  = args.min_free_gb if args.min_free_gb is not None else round(0.3 * total_ram_gb, 1)
    max_load1    = args.max_load1   if args.max_load1   is not None else round(0.5 * cpu_count, 1)

    if args.ionice_class == 3:
        print("NOTE: ionice class 3 (idle) means these jobs get NO disk I/O "
              "at all while anything else on the machine is actively using "
              "the disk -- not just lower priority, but potential full "
              "starvation on a busy shared server. If the run looks stalled "
              "with near-zero progress despite free CPU/memory, this is the "
              "first thing to suspect. Class 2 (best-effort) with a low "
              "--nice is a middle ground that still yields but doesn't risk "
              "total starvation.\n")



    print(f"Detected: {cpu_count} CPUs, {total_ram_gb:.1f} GB total RAM  |  "
          f"currently free: {system_free_gb():.1f} GB, load1: {system_load1():.1f}")
    print(f"Safety thresholds -- min_free_gb={min_free_gb}, max_load1={max_load1}")
    print(f"Max concurrent region jobs: {args.max_concurrent}")
    print(f"Regions queued: {args.regions}\n", flush=True)

    usage_csv = open(usage_csv_path, "w", newline="")
    usage_writer = csv.writer(usage_csv)
    usage_writer.writerow(["time", "n_running", "system_used_gb", "system_free_gb",
                           "load1", "region_peaks_mb"])
    usage_csv.flush()

    pending = list(args.regions)
    running = []   # list of dicts: region, proc, log_path, peak_mb, t_launch, _logfile
    failed_regions = []   # (region_id, exit_code) -- surfaced as this script's own exit code below
    t_start = time.time()

    def log_usage():
        vm = psutil.virtual_memory()
        peaks = {}
        for job in running:
            cur = process_tree_rss_mb(job["proc"].pid)
            job["peak_mb"] = max(job["peak_mb"], cur)
            peaks[job["region"]] = round(job["peak_mb"])
        usage_writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            len(running),
            round((vm.total - vm.available) / 1e9, 2),
            round(vm.available / 1e9, 2),
            round(system_load1(), 2),
            peaks,
        ])
        usage_csv.flush()
        return vm.available / 1e9, system_load1()

    try:
        while pending or running:
            # Drop finished jobs, report them, close their log handles.
            still_running = []
            for job in running:
                ret = job["proc"].poll()
                if ret is None:
                    still_running.append(job)
                else:
                    job["_logfile"].close()
                    elapsed = time.time() - job["t_launch"]
                    status = "finished" if ret == 0 else "FAILED"
                    if ret != 0:
                        failed_regions.append((job["region"], ret))
                    print(f"[{datetime.now():%H:%M:%S}] Region {job['region']} {status} "
                          f"(exit {ret}) after {elapsed/60:.1f} min, "
                          f"peak process-tree RSS ~{job['peak_mb']/1e3:.1f} GB. "
                          f"Log: {job['log_path']}", flush=True)
            running = still_running

            # Launch more, one at a time, only while there's a free slot AND
            # the live system check says it's safe to.
            while pending and len(running) < args.max_concurrent:
                free_gb, load1 = log_usage()
                if free_gb < min_free_gb or load1 > max_load1:
                    print(f"[{datetime.now():%H:%M:%S}] Holding off -- "
                          f"free={free_gb:.1f}GB (need {min_free_gb}), "
                          f"load1={load1:.1f} (max {max_load1})", flush=True)
                    break   # stop trying this cycle; outer loop will re-check after sleeping

                region_id = pending.pop(0)
                log_path = log_dir / f"region_{region_id:03d}.log"

                cmd_tail = ["--regions", str(region_id),
                            "--models", *args.models,
                            "--gev-workers", str(args.gev_workers),
                            "--out-dir", str(out_dir)]
                if args.all_events:
                    cmd_tail.append("--all-events")
                else:
                    cmd_tail += ["--n-per-region", str(args.n_per_region)]

                nice_prefix = []
                if args.nice is not None:
                    nice_prefix += ["nice", "-n", str(args.nice)]
                if args.ionice_class is not None:
                    nice_prefix += ["ionice", "-c", str(args.ionice_class)]

                cmd = nice_prefix + [sys.executable, args.script] + cmd_tail
                print(f"[{datetime.now():%H:%M:%S}] Launching region {region_id} "
                      f"({len(running)+1}/{args.max_concurrent} concurrent slots)", flush=True)
                lf = open(log_path, "w")
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                        cwd=os.path.dirname(args.script))
                running.append(dict(region=region_id, proc=proc, log_path=log_path,
                                    peak_mb=0.0, t_launch=time.time(), _logfile=lf))

            log_usage()
            time.sleep(args.poll_s)
    finally:
        usage_csv.close()
        for job in running:
            job["_logfile"].close()

    total_min = (time.time() - t_start) / 60
    print(f"\nAll {len(args.regions)} region(s) done, {total_min:.1f} min total elapsed.")
    print(f"Per-job logs      : {log_dir}/")
    print(f"System-wide usage : {usage_csv_path}")

    # PROPAGATE failures as this script's own exit code. Without this,
    # run_full_pipeline.sh's `set -e` cannot detect that anything went
    # wrong here -- confirmed directly: all 46 region jobs failing with
    # exit code 2 (a missing --script path) still let this script exit 0,
    # so the pipeline silently continued to the next step with zero
    # actual output, only surfacing as a confusing "file not found" error
    # much later, far from the real cause.
    if failed_regions:
        print(f"\n{len(failed_regions)}/{len(args.regions)} region(s) FAILED: "
             f"{[r for r, _ in failed_regions]}")
        print("Check the corresponding log file(s) above for each one's actual error.")
        sys.exit(1)


if __name__ == "__main__":
    main()