from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Sequence
import math
import random
import numpy as np


def parse_angle_set(text: str) -> list[float]:
    values = []
    for part in text.replace("，", ",").split(","):
        part = part.strip()
        if part:
            values.append(float(part))
    if not values:
        raise ValueError("Angle set is empty.")
    out = []
    seen = set()
    for v in values:
        key = round(v, 10)
        if key not in seen:
            out.append(v)
            seen.add(key)
    return out


def trig_vector(angle_deg: float) -> np.ndarray:
    t = math.radians(angle_deg)
    return np.array([
        math.cos(2 * t),
        math.cos(4 * t),
        math.sin(2 * t),
        math.sin(4 * t),
    ], dtype=float)


def make_symmetric_layup(half_stack: Sequence[float]) -> list[float]:
    return list(half_stack) + list(reversed(half_stack))


def xiA_from_layup(layup: Sequence[float]) -> np.ndarray:
    return np.array([trig_vector(a) for a in layup], dtype=float).mean(axis=0)


def xiD_from_layup(layup: Sequence[float]) -> np.ndarray:
    n = len(layup)
    if n <= 0:
        raise ValueError("layup must not be empty.")
    h = 1.0
    dz = h / n
    z_bot = -h / 2.0
    acc = np.zeros(4, dtype=float)
    for k, angle in enumerate(layup):
        z0 = z_bot + k * dz
        z1 = z0 + dz
        weight = 4.0 * (z1**3 - z0**3)  # 12 * integral(z^2 dz), h=1
        acc += weight * trig_vector(angle)
    return acc


def lamination_parameters_from_layup(layup: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    return xiA_from_layup(layup), xiD_from_layup(layup)


def is_balanced(layup: Sequence[float], tol: float = 1e-9) -> bool:
    counts = {}
    for a in layup:
        key = round(float(a), 8)
        counts[key] = counts.get(key, 0) + 1
    for a, c in list(counts.items()):
        if abs(a) > tol and abs(abs(a) - 90.0) > tol:
            if counts.get(round(-a, 8), 0) != c:
                return False
    return True


def max_consecutive_count(layup: Sequence[float]) -> int:
    if not layup:
        return 0
    best = 1
    cur = 1
    for i in range(1, len(layup)):
        if abs(layup[i] - layup[i - 1]) < 1e-9:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return best


def passes_max_consecutive(layup: Sequence[float], max_consecutive: int | None) -> bool:
    if max_consecutive is None or max_consecutive <= 0:
        return True
    return max_consecutive_count(layup) <= max_consecutive


@dataclass
class ReconstructionSettings:
    nplies: int
    angle_set: list[float]
    target_xiA: np.ndarray
    target_xiD: np.ndarray
    weight_xiA: np.ndarray
    weight_xiD: np.ndarray
    symmetric: bool = True
    balanced: bool = False
    max_consecutive: int | None = None
    top_k: int = 20
    random_samples: int = 20000
    seed: int = 0


def objective_for_layup(layup: Sequence[float], settings: ReconstructionSettings) -> dict:
    xiA, xiD = lamination_parameters_from_layup(layup)
    errA = xiA - settings.target_xiA
    errD = xiD - settings.target_xiD
    objA = float(np.sum(settings.weight_xiA * errA**2))
    objD = float(np.sum(settings.weight_xiD * errD**2))
    penalty = 0.0
    if settings.balanced and not is_balanced(layup):
        penalty += 1e6
    if not passes_max_consecutive(layup, settings.max_consecutive):
        penalty += 1e6
    return {
        "objective": objA + objD + penalty,
        "objective_xiA": objA,
        "objective_xiD": objD,
        "penalty": penalty,
        "xiA": xiA,
        "xiD": xiD,
        "errA": errA,
        "errD": errD,
        "max_abs_errA": float(np.max(np.abs(errA))),
        "max_abs_errD": float(np.max(np.abs(errD))),
        "rms_errA": float(np.sqrt(np.mean(errA**2))),
        "rms_errD": float(np.sqrt(np.mean(errD**2))),
        "balanced": is_balanced(layup),
        "max_consecutive": max_consecutive_count(layup),
    }


def _add_candidate(results: list[dict], layup: list[float], settings: ReconstructionSettings) -> None:
    info = objective_for_layup(layup, settings)
    info["layup"] = layup
    info["layup_string"] = " / ".join(f"{a:g}" for a in layup)
    results.append(info)


def _trim_top(results: list[dict], top_k: int, keep_factor: int = 8) -> list[dict]:
    if len(results) <= top_k * keep_factor:
        return results
    results.sort(key=lambda x: x["objective"])
    return results[: top_k * keep_factor]


def random_reconstruction(settings: ReconstructionSettings) -> list[dict]:
    rng = random.Random(settings.seed)
    results: list[dict] = []
    if settings.symmetric:
        if settings.nplies % 2 != 0:
            raise ValueError("Symmetric reconstruction requires an even number of plies.")
        half_n = settings.nplies // 2
        for i in range(settings.random_samples):
            half = [rng.choice(settings.angle_set) for _ in range(half_n)]
            layup = make_symmetric_layup(half)
            if settings.balanced and not is_balanced(layup):
                continue
            if not passes_max_consecutive(layup, settings.max_consecutive):
                continue
            _add_candidate(results, layup, settings)
            if i % 2000 == 0:
                results = _trim_top(results, settings.top_k)
    else:
        for i in range(settings.random_samples):
            layup = [rng.choice(settings.angle_set) for _ in range(settings.nplies)]
            if settings.balanced and not is_balanced(layup):
                continue
            if not passes_max_consecutive(layup, settings.max_consecutive):
                continue
            _add_candidate(results, layup, settings)
            if i % 2000 == 0:
                results = _trim_top(results, settings.top_k)
    results.sort(key=lambda x: x["objective"])
    return results[: settings.top_k]


def exhaustive_reconstruction(settings: ReconstructionSettings, max_candidates: int = 200000) -> list[dict]:
    search_n = settings.nplies // 2 if settings.symmetric else settings.nplies
    if settings.symmetric and settings.nplies % 2 != 0:
        raise ValueError("Symmetric reconstruction requires an even number of plies.")
    total = len(settings.angle_set) ** search_n
    if total > max_candidates:
        raise ValueError(
            f"Exhaustive search would evaluate {total:,} candidates, exceeding the limit {max_candidates:,}."
        )
    results: list[dict] = []
    for seq in product(settings.angle_set, repeat=search_n):
        layup = make_symmetric_layup(seq) if settings.symmetric else list(seq)
        if settings.balanced and not is_balanced(layup):
            continue
        if not passes_max_consecutive(layup, settings.max_consecutive):
            continue
        _add_candidate(results, layup, settings)
    results.sort(key=lambda x: x["objective"])
    return results[: settings.top_k]


def results_to_rows(results: list[dict]) -> list[dict]:
    rows = []
    for rank, r in enumerate(results, start=1):
        row = {
            "rank": rank,
            "objective": r["objective"],
            "objective_xiA": r["objective_xiA"],
            "objective_xiD": r["objective_xiD"],
            "penalty": r["penalty"],
            "max_abs_errA": r["max_abs_errA"],
            "max_abs_errD": r["max_abs_errD"],
            "rms_errA": r["rms_errA"],
            "rms_errD": r["rms_errD"],
            "balanced": r["balanced"],
            "max_consecutive": r["max_consecutive"],
            "layup": r["layup_string"],
        }
        for i in range(4):
            row[f"xiA{i+1}"] = r["xiA"][i]
            row[f"xiD{i+1}"] = r["xiD"][i]
            row[f"errA{i+1}"] = r["errA"][i]
            row[f"errD{i+1}"] = r["errD"][i]
        rows.append(row)
    return rows
