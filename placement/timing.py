"""Measure wall and CPU time in shuffled rounds after warming up each method."""

import gc
import os
import platform
import random
import statistics
import subprocess
import time
from importlib.metadata import PackageNotFoundError, version


def _run(cmd):
    try:
        return subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _sysctl(key):
    return _run(["sysctl", "-n", key])


def machine():
    """Hardware, software and load at the moment of the call."""
    pmset = _run(["pmset", "-g"])
    batt = _run(["pmset", "-g", "batt"])
    versions = {}
    for pkg in ("numpy", "pandas", "highspy", "pulp"):
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return dict(
        chip=_sysctl("machdep.cpu.brand_string") or platform.processor(),
        performance_cores=_sysctl("hw.perflevel0.physicalcpu"),
        efficiency_cores=_sysctl("hw.perflevel1.physicalcpu"),
        os=platform.platform(),
        python=platform.python_version(),
        arch=platform.machine(),
        **versions,
        power="AC" if "AC Power" in batt else "battery" if "Battery Power" in batt else "unknown",
        low_power_mode=any(
            line.split()[-1] == "1"
            for line in pmset.splitlines()
            if line.strip().startswith(("lowpowermode", "powermode"))
        ),
        load_1min=round(os.getloadavg()[0], 2),
    )


def quiet_problems(max_load=None):
    """Reasons this machine is not in a fit state for timing (empty list = fine)."""
    m = machine()
    if max_load is None:
        p_cores = int(m["performance_cores"] or os.cpu_count() or 2)
        max_load = max(1.0, p_cores - 1)
    problems = []
    if m["load_1min"] > max_load:
        problems.append(f"1-minute load is {m['load_1min']} (limit {max_load}); close other programs")
    if m["power"] == "battery":
        problems.append("running on battery; plug in")
    if m["low_power_mode"]:
        problems.append("Low Power Mode is on")
    return problems


def _sample(fn, loops):
    """Return the last result and mean wall and CPU seconds per call."""
    gc_was_on = gc.isenabled()
    gc.disable()
    try:
        cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
        for _ in range(loops):
            result = fn()
        wall, cpu = time.perf_counter_ns() - wall0, time.process_time_ns() - cpu0
    finally:
        if gc_was_on:
            gc.enable()
    return result, wall / 1e9 / loops, cpu / 1e9 / loops


def compare(calls, repeats=5, warmup=1, min_sample_s=0.005, single_shot_above_s=5.0, seed=0):
    """Map each method to its last result and timing statistics.

    Batch fast calls to reduce clock noise. Stop repeating a method if its
    first measured call exceeds the single-shot threshold.
    """
    rng = random.Random(seed)
    names = list(calls)
    loops, results, first, samples = {}, {}, {}, {n: [] for n in names}
    cpu = {n: [] for n in names}
    for name in names:
        fn = calls[name]
        # Untimed warm-up calls (at least one, which also sizes the loop).
        for i in range(max(warmup, 1)):
            results[name], per_call, _ = _sample(fn, 1)
            if i == 0:
                first[name] = per_call
        # Loop fast calls until one sample lasts at least min_sample_s.
        n = 1
        while per_call * n < min_sample_s and n < 1_000_000:
            n = min(1_000_000, max(n * 2, int(min_sample_s / max(per_call, 1e-9)) + 1))
            results[name], per_call, _ = _sample(fn, n)
        loops[name] = n
    for _ in range(repeats):
        rng.shuffle(names)
        for name in names:
            if samples[name] and samples[name][0] > single_shot_above_s:
                continue
            results[name], t, c = _sample(calls[name], loops[name])
            samples[name].append(t)
            cpu[name].append(c)
    out = {}
    for name, ts in samples.items():
        stats = _summary(ts, "")
        stats.update(_summary(cpu[name], "cpu_"))
        stats.update(
            repeats=len(ts),
            loops=loops[name],
            samples_s=ts,
            cpu_samples_s=cpu[name],
            first_call_s=first[name],
            wall_over_cpu=stats["median_s"] / stats["cpu_median_s"]
            if stats["cpu_median_s"]
            else float("nan"),
        )
        out[name] = (results[name], stats)
    return out


def _summary(ts, prefix):
    ts_sorted = sorted(ts)
    q1, q3 = statistics.quantiles(ts_sorted, n=4)[0::2] if len(ts) >= 2 else (ts[0], ts[0])
    med = statistics.median(ts)
    return {
        f"{prefix}median_s": med,
        f"{prefix}min_s": ts_sorted[0],
        f"{prefix}q1_s": q1,
        f"{prefix}q3_s": q3,
        f"{prefix}rel_spread": (q3 - q1) / med if med else 0.0,
    }


def measure(fn, **kwargs):
    """Time one zero-argument callable. Returns (last_result, stats)."""
    return compare({"call": fn}, **kwargs)["call"]
