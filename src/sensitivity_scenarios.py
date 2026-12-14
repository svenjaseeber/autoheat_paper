#!/usr/bin/env python
"""
sensitivity_scenarios.py
────────────────────────
Scenario registry + orchestrator for the heatwave-detection sensitivity study.
EXTENDED version of the earlier file of the same name: every scenario name,
folder name and output of the earlier version is unchanged, so runs that already
exist on disk are recognised and skipped.

Baseline (paper catalogue, never recomputed here):
    floor P90 | calendar-day P95 | kernel 3x3x3 | majority 60 % | restoration 2 cells / 2 days
    -> <LABEL_BASE>/era5_lr_floor90_p95_333

Sensitivity dimensions (one folder = one detection run)
  A. floor      : floor percentile of all-days daily-mean T          80 / 85 / 95   (baseline 90)
  B. doy_kernel : calendar-day percentile x majority-filter kernel   p90,p95 x 333/355/555
  C. majority   : majority-filter fraction 50 % (baseline 60 %), crossed with B     (NEW)
  D. dilation   : restoration steps (cells = days) 0 / 1 / 3   (baseline 2)          (NEW)
  Minimum event duration (none / 3 d / 5 d) is NOT a detection run: it is applied
  afterwards to the unfiltered catalogue (see label_scenario.py / the notebook), exactly
  as the pipeline does it (duration_days of the MAJORITY catalogue, same events kept in the
  flood-fill catalogue).

Where things are stored
  baseline                : <LABEL_BASE>/era5_lr_floor90_p95_333  (unchanged, read-only)
  every other scenario    : <SENS_DIR>/label_events/<folder>     (SENS_DIR = .../files/sensitivity)
  summaries, logs, figures: <SENS_DIR>/detection_summaries, logs, figures
  Runs that already exist in LABEL_BASE are brought over with:
      python sensitivity_scenarios.py migrate --group all            (dry run)
      python sensitivity_scenarios.py migrate --group all --yes      (copy; --mode move|link)

Folder naming (<dataset>_<doy>_<kernel>[_m<majority %>][_d<dilation>]):
    f90_p95_355      -> era5_lr_floor90_p95_355            (as before)
    f90_p95_355_m50  -> era5_lr_floor90_p95_355_m50        (majority 50 %)
    f90_p95_333_d1   -> era5_lr_floor90_p95_333_d1         (restoration 1 cell / 1 day)

Steps per scenario (each skipped when its output exists; nothing is ever overwritten)
  exceed  : make_floored_exceedance.py                 -> heat_<doy>_floor<F>_...nc
  label   : label_scenario.py (imports label_events_floor)   -> <SENS_DIR>/label_events/<folder>/
            (dilation scenarios re-use the majority/labelled files of the baseline)
  emdat   : emdat_scenario.py, which imports the functions of your validate_emdat_floor.py and validates
            the ALL-YEAR catalogue only (needs functions_Yann, i.e. your server)
            -> <folder>/emdat_validation_*_all_year.csv  + copy in <SENS_DIR>/detection_summaries/
  summary : summarize_scenario.py                   -> <SENS_DIR>/detection_summaries/<name>__floodfill.nc
                                                          + _events.parquet

Usage
  python sensitivity_scenarios.py list
  python sensitivity_scenarios.py run --group majority --dry-run
  python sensitivity_scenarios.py run --group dilation --steps label summary
  python sensitivity_scenarios.py run --scenarios f90_p95_333_m50 --jobs 1
  python sensitivity_scenarios.py run --group all --steps emdat      # EM-DAT only
  python sensitivity_scenarios.py cleanup --group all                # dry run: list big files
  python sensitivity_scenarios.py cleanup --group all --yes          # delete them

Paths (environment variables override the server defaults used elsewhere in the pipeline)
  (defaults for all paths: config.py)
  AUTOHEAT_EXC_DIR       ERA5 exceedance / anomaly / climatology files
  AUTOHEAT_LABEL_BASE    folder of the paper run (baseline), see config.LABEL_BASE
  AUTOHEAT_SENS_LABEL_BASE  where the non-baseline detection folders go (default <SENS_DIR>/label_events)
  AUTOHEAT_SENS_DIR      folder for everything produced here (floor maps, logs, detection_summaries)
  AUTOHEAT_CODE_DIR      folder with label_events_floor.py, label_scenario.py, ... (default: this folder)
  AUTOHEAT_PYTHON        python executable for the sub-steps (default: current interpreter)
  AUTOHEAT_LABEL_MODULE  module name of your detection script (default: label_events_floor)
  AUTOHEAT_EMDAT_SCRIPT  EM-DAT validation script (default: validate_emdat_floor.py)
  AUTOHEAT_EMDAT_EXTRA   extra arguments passed to the EM-DAT script (e.g. "--path-save /x")
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
import config as _cfg

EXC_DIR = os.environ.get("AUTOHEAT_EXC_DIR", str(_cfg.ERA5_EXC_DIR))
LABEL_BASE = str(_cfg.LABEL_BASE)          # override: AUTOHEAT_LABEL_BASE (read in config.py)
SENS_DIR = str(_cfg.SENS_DIR)              # override: AUTOHEAT_SENS_DIR (read in config.py)
# detection folders of all NON-baseline scenarios live here (the baseline stays in LABEL_BASE, read-only)
SENS_LABEL_BASE = os.environ.get("AUTOHEAT_SENS_LABEL_BASE", f"{SENS_DIR}/label_events")
CODE_DIR = os.environ.get("AUTOHEAT_CODE_DIR", os.path.dirname(os.path.abspath(__file__)))
PYTHON = os.environ.get("AUTOHEAT_PYTHON", sys.executable)
LABEL_MODULE = os.environ.get("AUTOHEAT_LABEL_MODULE", "label_events_floor")
EMDAT_SCRIPT = os.environ.get("AUTOHEAT_EMDAT_SCRIPT", "validate_emdat_floor.py")
EMDAT_EXTRA = os.environ.get("AUTOHEAT_EMDAT_EXTRA", "")

ANOM_ABS_FILE = f"{EXC_DIR}/t2m_daily_ano_1deg_1980_2025_ref_1980_2025.nc"
CLIM_FILE = f"{EXC_DIR}/t2m_daily_clim_1deg_1980_2025.nc"

SUMMARY_DIR = f"{SENS_DIR}/detection_summaries"

# baseline values of the two NEW dimensions (must equal the constants in label_events_floor.py)
BASE_MAJORITY = 0.6
BASE_DILATION = 2


# ─────────────────────────────────────────────────────────────────────────────
# SCENARIOS
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Scenario:
    name: str
    floor_pct: int
    doy: str                     # "p90" | "p95"
    kernel: tuple                # (time, lat, lon)
    group: str                   # baseline | floor | doy_kernel | majority | dilation | floor_extra
    note: str = ""
    majority: float = BASE_MAJORITY
    dilation: int = BASE_DILATION

    # ---- naming ----
    @property
    def dataset(self):        return f"era5_lr_floor{self.floor_pct}"
    @property
    def tag(self):            return f"{self.dataset}_{self.doy}"
    @property
    def kernel_tag(self):     return "".join(str(k) for k in self.kernel)
    @property
    def kernel_arg(self):     return ",".join(str(k) for k in self.kernel)

    @property
    def folder_suffix(self):
        """text after '<tag>_' in the folder name, e.g. '333', '355_m50', '333_d1'"""
        s = self.kernel_tag
        if abs(self.majority - BASE_MAJORITY) > 1e-9:
            s += f"_m{int(round(self.majority * 100))}"
        if self.dilation != BASE_DILATION:
            s += f"_d{self.dilation}"
        return s

    @property
    def label_dir(self):
        """baseline: its existing folder (read-only); all other scenarios: <SENS_DIR>/label_events/"""
        base = LABEL_BASE if self.is_baseline else SENS_LABEL_BASE
        return f"{base}/{self.tag}_{self.folder_suffix}"

    @property
    def legacy_label_dir(self):
        """where an earlier run of this scenario (old orchestrator) would have written it"""
        return f"{LABEL_BASE}/{self.tag}_{self.folder_suffix}"

    @property
    def is_baseline(self):    return self.group == "baseline"

    @property
    def parent(self):
        """scenario whose majority/labelled files can be re-used (same except dilation)"""
        if self.dilation != BASE_DILATION:
            return SCENARIOS[_name(self.floor_pct, self.doy, self.kernel, self.majority, BASE_DILATION)]
        return None

    # ---- inputs / outputs ----
    @property
    def exceedance_in(self):  return f"{EXC_DIR}/heat_{self.doy}_1980_2025_land_150km_1deg.nc"
    @property
    def exceedance_floored(self):
        return f"{EXC_DIR}/heat_{self.doy}_floor{self.floor_pct}_1980_2025_land_150km_1deg.nc"
    @property
    def floor_map(self):
        return f"{SENS_DIR}/floor_maps/t2m_floor_p{self.floor_pct}_{self.doy}_1deg_1980_2025.nc"

    def labeled(self, footprint="floodfill"):
        return (f"{self.label_dir}/{self.tag}_floodfill_labeled.nc" if footprint == "floodfill"
                else f"{self.label_dir}/{self.tag}_labeled.nc")

    def catalogue(self, footprint="floodfill"):
        """UNFILTERED all-year catalogue (minimum duration is applied afterwards)."""
        suffix = "_floodfill" if footprint == "floodfill" else ""
        return f"{self.label_dir}/{self.tag}{suffix}_hw_characteristics.parquet"

    @property
    def emdat_csv(self):
        return f"{self.label_dir}/emdat_validation_{self.tag}_floodfill_all_year.csv"

    def summary_file(self, footprint="floodfill"):
        return f"{SUMMARY_DIR}/{self.name}__{footprint}.nc"

    @property
    def events_file(self):
        return f"{SUMMARY_DIR}/{self.name}__floodfill_events.parquet"

    @property
    def emdat_collected(self):
        return f"{SUMMARY_DIR}/{self.name}__emdat.csv"

    @property
    def pretty(self):
        """short label for figures"""
        return pretty_label(self)


def pretty_label(sc: Scenario) -> str:
    """row labels of the Supplementary figure. Kernel order is (time, lat, lon) as in label_events_floor."""
    k = "×".join(str(x) for x in sc.kernel)
    if sc.group == "baseline":
        return "Baseline design"
    if sc.group in ("floor", "floor_extra"):
        return f"P{sc.floor_pct}"
    if sc.group == "doy_kernel":
        return f"DOY {sc.doy.upper()} · {k}"
    if sc.group == "majority":
        return f"DOY {sc.doy.upper()} · {k} · {int(round(sc.majority * 100))} %"
    if sc.group == "dilation":
        return f"{sc.dilation} cell/day" if sc.dilation == 1 else f"{sc.dilation} cells/days"
    return sc.name


def _name(floor, doy, kernel, majority=BASE_MAJORITY, dilation=BASE_DILATION):
    n = f"f{floor}_{doy}_{''.join(map(str, kernel))}"
    if abs(majority - BASE_MAJORITY) > 1e-9:
        n += f"_m{int(round(majority * 100))}"
    if dilation != BASE_DILATION:
        n += f"_d{dilation}"
    return n


def _s(floor, doy, kernel, group, note="", majority=BASE_MAJORITY, dilation=BASE_DILATION):
    return Scenario(_name(floor, doy, kernel, majority, dilation), floor, doy, tuple(kernel),
                    group, note, majority, dilation)


BASELINE = _s(90, "p95", (3, 3, 3), "baseline", "paper catalogue (existing outputs, read-only)")
KERNELS = ((3, 3, 3), (3, 5, 5), (5, 5, 5))

SCENARIOS: dict[str, Scenario] = {}
GROUPS: dict[str, list[str]] = {"baseline": [BASELINE.name], "floor": [], "doy_kernel": [],
                                "majority": [], "dilation": []}


def _register(sc: Scenario, *, in_group=True):
    SCENARIOS[sc.name] = sc
    if in_group and sc.group in GROUPS:
        GROUPS[sc.group].append(sc.name)


_register(BASELINE, in_group=False)

# A. floor percentile (p95 / 333)
for _f in (80, 85, 95):
    _register(_s(_f, "p95", (3, 3, 3), "floor"))
_register(_s(75, "p95", (3, 3, 3), "floor_extra"), in_group=False)   # optional: use --scenarios

# B. calendar-day percentile x kernel (floor 90, majority 60 %)
for _doy in ("p95", "p90"):
    for _k in KERNELS:
        if _doy == "p95" and _k == (3, 3, 3):
            continue
        _register(_s(90, _doy, _k, "doy_kernel",
                     "time kernel 5 also changes the effective minimum duration" if _k[0] == 5 else ""))

# C. majority fraction 50 % crossed with B (incl. the baseline cell p95/333)
for _doy in ("p95", "p90"):
    for _k in KERNELS:
        _register(_s(90, _doy, _k, "majority", majority=0.5))

# D. restoration (dilation) steps, baseline detection otherwise (re-uses the baseline's majority files)
for _d in (0, 1, 3):
    _register(_s(90, "p95", (3, 3, 3), "dilation", dilation=_d,
                 note="0 = no restoration (restored == filtered footprint)" if _d == 0 else ""))

GROUPS["all"] = (GROUPS["floor"] + GROUPS["doy_kernel"] + GROUPS["majority"] + GROUPS["dilation"])
GROUPS["new"] = GROUPS["majority"] + GROUPS["dilation"]
GROUPS["analysis"] = GROUPS["baseline"] + GROUPS["all"]     # what the notebook loads by default


def get(name: str) -> Scenario:
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario '{name}'. Known: {sorted(SCENARIOS)}")
    return SCENARIOS[name]


# ─────────────────────────────────────────────────────────────────────────────
# STEPS
# ─────────────────────────────────────────────────────────────────────────────
STEPS = ("exceed", "label", "emdat", "summary")


def _exists(p):
    return os.path.exists(p)


def step_done(sc: Scenario, step: str, footprint="floodfill") -> bool:
    if step == "exceed":
        return _exists(sc.exceedance_floored)
    if step == "label":
        return (_exists(sc.catalogue("floodfill")) and _exists(sc.catalogue("majority"))
                and _exists(sc.labeled("floodfill")))
    if step == "emdat":
        return _exists(sc.emdat_collected)
    if step == "summary":
        return _exists(sc.summary_file(footprint))
    raise ValueError(step)


def step_cmd(sc: Scenario, step: str, footprint="floodfill") -> list[str]:
    if step == "exceed":
        return [PYTHON, f"{CODE_DIR}/make_floored_exceedance.py",
                "--exceedance-file", sc.exceedance_in,
                "--anom-abs-file", ANOM_ABS_FILE, "--clim-file", CLIM_FILE,
                "--var", "t2m", "--floor-pct", str(sc.floor_pct),
                "--out-file", sc.exceedance_floored,
                "--out-floor-map", sc.floor_map]
    if step == "label":
        cmd = [PYTHON, f"{CODE_DIR}/label_scenario.py",
               "--floor", str(sc.floor_pct), "--doy", sc.doy, "--kernel", sc.kernel_arg,
               "--majority", str(sc.majority), "--dilation", str(sc.dilation),
               "--out-dir", sc.label_dir, "--label-module", LABEL_MODULE,
               "--code-dir", CODE_DIR]
        if sc.parent is not None:
            cmd += ["--reuse-from", sc.parent.label_dir]
        return cmd
    if step == "emdat":
        return ([PYTHON, f"{CODE_DIR}/emdat_scenario.py",
                 "--validator", f"{CODE_DIR}/{EMDAT_SCRIPT}",
                 "--input-dir", sc.label_dir,
                 "--dataset", sc.dataset, "--percentile", sc.doy, "--kernel", sc.folder_suffix,
                 "--emdat-xlsx", str(_cfg.EMDAT_XLSX),
                 "--resume"] + shlex.split(EMDAT_EXTRA))
    if step == "summary":
        return [PYTHON, f"{CODE_DIR}/summarize_scenario.py", "--scenario", sc.name,
                "--footprint", footprint]
    raise ValueError(step)


def _guard(sc: Scenario, step: str):
    """Hard safety rules: nothing of the baseline is (re)computed, and
    nothing is written outside the floor/sensitivity namespace."""
    if sc.is_baseline and step in ("exceed", "label"):
        raise RuntimeError(f"{sc.name} is the baseline: '{step}' is never run by this tool "
                           f"(existing outputs are only read).")
    if step == "label" and ("_floor" not in sc.dataset
                            or "floor" not in os.path.basename(sc.exceedance_floored)):
        raise RuntimeError(f"{sc.name}: label step would not carry the floor tag")


def collect_emdat(sc: Scenario):
    """Copy the columns the notebook needs from the validation CSV into SUMMARY_DIR."""
    import pandas as pd
    df = pd.read_csv(sc.emdat_csv)
    keep = [c for c in ("DisNo.", "country", "iso3", "emdat_continent", "detected", "start", "end",
                        "peak_date", "n_labels_matched", "matched_orig_labels") if c in df.columns]
    os.makedirs(SUMMARY_DIR, exist_ok=True)
    tmp = sc.emdat_collected + ".tmp"
    df[keep].to_csv(tmp, index=False)
    os.replace(tmp, sc.emdat_collected)
    n_valid = int(df["detected"].notna().sum())
    n_det = int((df["detected"] == True).sum())          # noqa: E712
    return f"collected {len(df):,} EM-DAT rows ({n_det}/{n_valid} detected, all durations)"


def run_scenario(sc: Scenario, steps, footprint, dry_run, log_dir) -> list[tuple[str, str]]:
    out = []
    os.makedirs(log_dir, exist_ok=True)
    for st in steps:
        try:
            _guard(sc, st)
        except RuntimeError as e:
            out.append((st, f"SKIP ({e})"))
            continue
        if step_done(sc, st, footprint):
            out.append((st, "skip (output exists)"))
            continue

        # prerequisites -------------------------------------------------------
        if st == "label":
            if not step_done(sc, "exceed"):
                if dry_run:
                    out.append((st, "WOULD RUN after exceed"))
                else:
                    out.append((st, "FAILED: floored exceedance missing (run step 'exceed' first)"))
                    break
            if sc.parent is not None and not step_done(sc.parent, "label") and not dry_run:
                out.append((st, f"FAILED: parent run missing: {sc.parent.label_dir}"))
                break
        if st in ("emdat", "summary") and not step_done(sc, "label") and not dry_run:
            out.append((st, "FAILED: label output missing (run step 'label' first)"))
            break

        # baseline: its EM-DAT validation CSV already exists -> only collect it, never re-validate
        if st == "emdat" and sc.is_baseline and _exists(sc.emdat_csv):
            if dry_run:
                out.append((st, "WOULD collect existing baseline EM-DAT csv"))
            else:
                os.makedirs(SUMMARY_DIR, exist_ok=True)
                out.append((st, "OK | " + collect_emdat(sc)))
            continue

        # (a partially finished EM-DAT run -- CSV exists but not collected -- is resumed by --resume)
        cmd = step_cmd(sc, st, footprint)
        if dry_run:
            out.append((st, "WOULD RUN: " + " ".join(cmd)))
            continue
        for d in (os.path.dirname(sc.floor_map), SUMMARY_DIR):
            os.makedirs(d, exist_ok=True)
        log = f"{log_dir}/{sc.name}__{st}.log"
        t0 = time.time()
        with open(log, "w") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
        status = f"{'OK' if rc == 0 else f'FAILED rc={rc}'} ({time.time() - t0:.0f}s, log {log})"
        if rc == 0 and st == "emdat":
            try:
                status += " | " + collect_emdat(sc)
            except Exception as e:                       # noqa: BLE001
                status = f"FAILED to collect EM-DAT csv: {e}"
                rc = 1
        out.append((st, status))
        if rc != 0:
            break
    return out


# ─────────────────────────────────────────────────────────────────────────────
# MIGRATE: bring runs that already exist in LABEL_BASE (from the old orchestrator) into
# SENS_LABEL_BASE. Dry run unless --yes. Copies go to <folder>.copying first and are renamed
# at the end, so an interrupted copy never looks like a finished folder.
# ─────────────────────────────────────────────────────────────────────────────
def _tree_size(path):
    tot = 0
    for r, _, fs in os.walk(path):
        for f in fs:
            p = os.path.join(r, f)
            if not os.path.islink(p):
                tot += os.path.getsize(p)
    return tot


def migrate(scs, mode: str, yes: bool):
    total = 0
    for sc in scs:
        if sc.is_baseline:
            continue
        old, new = sc.legacy_label_dir, sc.label_dir
        if os.path.lexists(new):
            print(f"{sc.name}: already in {SENS_LABEL_BASE}")
            continue
        if not os.path.isdir(old):
            continue                                        # never run before: nothing to bring over
        sz = _tree_size(old)
        total += sz
        print(f"{sc.name}: {'%s' % mode if yes else 'would ' + mode}  {old}  ->  {new}  ({sz / 1e9:.2f} GB)")
        if not yes:
            continue
        os.makedirs(SENS_LABEL_BASE, exist_ok=True)
        if mode == "copy":
            tmp = new + ".copying"
            if os.path.exists(tmp):
                shutil.rmtree(tmp)
            shutil.copytree(old, tmp, symlinks=True)
            os.replace(tmp, new)
        elif mode == "move":
            shutil.move(old, new)
        else:                                               # link
            os.symlink(os.path.realpath(old), new)
    print(f"\n{'Done' if yes else 'Would handle'}: {total / 1e9:.1f} GB ({mode})")


# ─────────────────────────────────────────────────────────────────────────────
# CLEANUP (disk space): the big NetCDFs of a scenario are not needed once its
# summary and EM-DAT results are collected. Dry run unless --yes.
# ─────────────────────────────────────────────────────────────────────────────
def cleanup(scs, include_floodfill: bool, yes: bool):
    total = 0
    for sc in scs:
        if sc.is_baseline:
            print(f"{sc.name}: baseline, never touched")
            continue
        if not (step_done(sc, "summary") and step_done(sc, "emdat")):
            print(f"{sc.name}: summary and/or EM-DAT not done -> keeping its files")
            continue
        names = [f"{sc.tag}_majority.nc", f"{sc.tag}_labeled.nc",
                 f"{sc.tag}_majority.nc.tmp"]
        if include_floodfill:
            names.append(f"{sc.tag}_floodfill_labeled.nc")
        for nm in names:
            p = os.path.join(sc.label_dir, nm)
            if os.path.islink(p):
                print(f"{sc.name}: {'REMOVE' if yes else 'would remove'} symlink {nm}")
                if yes:
                    os.unlink(p)
            elif os.path.isfile(p):
                sz = os.path.getsize(p)
                total += sz
                print(f"{sc.name}: {'REMOVE' if yes else 'would remove'} {nm}  ({sz / 1e9:.2f} GB)")
                if yes:
                    os.remove(p)
    print(f"\n{'Freed' if yes else 'Would free'} {total / 1e9:.1f} GB")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def _print_list():
    print(f"{'scenario':<20}{'group':<11}{'floor':>6} {'doy':<4}{'kernel':<8}{'maj':>5}{'dil':>4}"
          f"{'exceed':>7}{'label':>7}{'emdat':>7}{'summary':>8}   note")
    for sc in SCENARIOS.values():
        fl = lambda s: "yes" if step_done(sc, s) else "-"       # noqa: E731
        print(f"{sc.name:<20}{sc.group:<11}{sc.floor_pct:>6} {sc.doy:<4}{sc.kernel_arg:<8}"
              f"{sc.majority:>5.2f}{sc.dilation:>4}"
              f"{fl('exceed'):>7}{fl('label'):>7}{fl('emdat'):>7}{fl('summary'):>8}   {sc.note}")
    print(f"\nEXC_DIR    = {EXC_DIR}\nLABEL_BASE = {LABEL_BASE}\nSENS_DIR   = {SENS_DIR}\n"
          f"CODE_DIR   = {CODE_DIR}\nLABEL_MODULE = {LABEL_MODULE}")


def _resolve(a, ap):
    names = list(a.scenarios or []) + (GROUPS[a.group] if a.group else [])
    if not names:
        ap.error("give --group or --scenarios")
    return [get(n) for n in dict.fromkeys(names)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="show scenarios and which steps are already done")

    r = sub.add_parser("run", help="run steps for scenarios")
    r.add_argument("--group", choices=sorted(GROUPS), help="predefined set of scenarios")
    r.add_argument("--scenarios", nargs="+", help="explicit scenario names")
    r.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    r.add_argument("--footprint", choices=("floodfill", "majority"), default="floodfill",
                   help="labelled footprint used by the summary step (default floodfill)")
    r.add_argument("--jobs", type=int, default=1,
                   help="scenarios processed in parallel (each can need tens of GB RAM; default 1)")
    r.add_argument("--dry-run", action="store_true")

    m = sub.add_parser("migrate", help="bring existing runs from LABEL_BASE into the sensitivity folder")
    m.add_argument("--group", choices=sorted(GROUPS))
    m.add_argument("--scenarios", nargs="+")
    m.add_argument("--mode", choices=("copy", "move", "link"), default="copy",
                   help="copy (default, keeps the originals), move, or link (symlink to the original)")
    m.add_argument("--yes", action="store_true", help="really do it (default: dry run)")

    c = sub.add_parser("cleanup", help="delete big intermediate NetCDFs of finished scenarios")
    c.add_argument("--group", choices=sorted(GROUPS))
    c.add_argument("--scenarios", nargs="+")
    c.add_argument("--include-floodfill", action="store_true",
                   help="also delete the flood-fill labelled file (needed to redo EM-DAT/summary)")
    c.add_argument("--yes", action="store_true", help="really delete (default: dry run)")
    a = ap.parse_args()

    if a.cmd == "list":
        _print_list()
        return
    scs = _resolve(a, ap)
    if a.cmd == "migrate":
        migrate(scs, a.mode, a.yes)
        return
    if a.cmd == "cleanup":
        cleanup(scs, a.include_floodfill, a.yes)
        return

    log_dir = f"{SENS_DIR}/logs"
    print(f"Scenarios: {[s.name for s in scs]}\nSteps: {a.steps}  footprint={a.footprint}  "
          f"jobs={a.jobs}  dry_run={a.dry_run}\n")
    results = {}
    if a.jobs <= 1 or a.dry_run:
        for sc in scs:
            results[sc.name] = run_scenario(sc, a.steps, a.footprint, a.dry_run, log_dir)
    else:
        with cf.ThreadPoolExecutor(a.jobs) as ex:
            futs = {ex.submit(run_scenario, sc, a.steps, a.footprint, False, log_dir): sc for sc in scs}
            for f in cf.as_completed(futs):
                results[futs[f].name] = f.result()
    print("\n=== summary ===")
    for n, res in results.items():
        print(n)
        for st, msg in res:
            print(f"   {st:<8} {msg}")


if __name__ == "__main__":
    main()
