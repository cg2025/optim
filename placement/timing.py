"""Latency measurement for Phase 2.

Phase 1 timed each solver once per case, sometimes with other jobs on the CPU,
and folded fixed costs (model export, process startup) into solver time. This
module fixes those problems:

* every call gets warm-up runs that are thrown away, then several timed samples;
* calls faster than ``min_sample_s`` run in a loop, as timeit does, so each
  sample is far above the clock's resolution;
* methods being compared are timed in interleaved rounds in a random order, so
  slow drift (heat, background work) hits all of them equally;
* garbage collection is off while a sample runs;
* the machine state (chip, power source, load) is recorded, and
  ``quiet_problems`` lists reasons the machine is too busy to time on.

macOS cannot pin a thread to a performance core. Keep the 1-minute load below
the number of performance cores and run timings one at a time, in the
foreground, on mains power.
"""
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
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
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
    return dict(chip=_sysctl("machdep.cpu.brand_string") or platform.processor(),
                performance_cores=_sysctl("hw.perflevel0.physicalcpu"),
                efficiency_cores=_sysctl("hw.perflevel1.physicalcpu"),
                os=platform.platform(), python=platform.python_version(),
                arch=platform.machine(), **versions,
                power="AC" if "AC Power" in batt else "battery" if "Battery Power" in batt else "unknown",
                low_power_mode=any(line.split()[-1] == "1" for line in pmset.splitlines()
                                   if line.strip().startswith(("lowpowermode", "powermode"))),
                load_1min=round(os.getloadavg()[0], 2))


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
    gc_was_on = gc.isenabled()
    gc.disable()
    try:
        start = time.perf_counter_ns()
        for _ in range(loops):
            result = fn()
        elapsed = time.perf_counter_ns() - start
    finally:
        if gc_was_on:
            gc.enable()
    return result, elapsed / 1e9 / loops


def compare(calls, repeats=5, warmup=1, min_sample_s=0.005, single_shot_above_s=5.0, seed=0):
    """Time several zero-argument callables on the same input.

    ``calls`` maps a name to a callable. Returns {name: (last_result, stats)},
    where stats holds the per-call median, min, quartiles, relative spread
    (IQR / median), the samples, the loop count and the time of the very
    first (cold, untimed-in-stats) call. Calls slower than
    ``single_shot_above_s`` (for example searches that hit a time limit) are
    sampled once, since repeating them costs much more than their noise.
    """
    rng = random.Random(seed)
    names = list(calls)
    loops, results, first, samples = {}, {}, {}, {n: [] for n in names}
    for name in names:
        fn = calls[name]
        # Untimed warm-up calls (at least one, which also sizes the loop).
        for i in range(max(warmup, 1)):
            results[name], per_call = _sample(fn, 1)
            if i == 0:
                first[name] = per_call
        # Loop fast calls until one sample lasts at least min_sample_s.
        n = 1
        while per_call * n < min_sample_s and n < 1_000_000:
            n = min(1_000_000, max(n * 2, int(min_sample_s / max(per_call, 1e-9)) + 1))
            results[name], per_call = _sample(fn, n)
        loops[name] = n
    for _ in range(repeats):
        rng.shuffle(names)
        for name in names:
            if samples[name] and samples[name][0] > single_shot_above_s:
                continue
            results[name], t = _sample(calls[name], loops[name])
            samples[name].append(t)
    out = {}
    for name, ts in samples.items():
        ts_sorted = sorted(ts)
        q1, q3 = (statistics.quantiles(ts_sorted, n=4)[0::2] if len(ts) >= 2 else (ts[0], ts[0]))
        med = statistics.median(ts)
        out[name] = (results[name], dict(median_s=med, min_s=ts_sorted[0], q1_s=q1, q3_s=q3,
                                         rel_spread=(q3 - q1) / med if med else 0.0,
                                         repeats=len(ts), loops=loops[name], samples_s=ts,
                                         first_call_s=first[name]))
    return out


def measure(fn, **kwargs):
    """Time one zero-argument callable. Returns (last_result, stats)."""
    return compare({"call": fn}, **kwargs)["call"]
