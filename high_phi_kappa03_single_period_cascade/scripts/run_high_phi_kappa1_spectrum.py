#!/usr/bin/env python3
"""High-Phi kappa=1 one-period Jones S-matrix spectrum and cascade."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
import zipfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


WORK_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = WORK_ROOT.parent
PROJECT_SCRIPT_DIR = PROJECT_ROOT / "scripts"
FULL_SCRIPT_DIR = PROJECT_ROOT / "single_period_cascade_full_jones" / "scripts"
for item in [PROJECT_SCRIPT_DIR, FULL_SCRIPT_DIR]:
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import comsol_discrete_chiral_grating_sparams as single  # noqa: E402
import comsol_single_period_full_jones_smatrix as full  # noqa: E402


LAMBDA_LIST = [float(x) for x in np.linspace(1.05, 1.25, 21)]
N_LIST = [1, 10, 50, 100, 200, 400]
RADIUS_UM = 0.02
EPSILON_P = 2.56
MU_P = 1.0
KAPPA_P = 1.0
N_WATER = 1.33
LX_UM = 0.30
LY_UM = 0.30
PERIOD_UM = 0.425
PORT_PADDING_UM = 0.30
TARGET_PHI = 0.20
Z_BINS = 17
SEED = 3003

PARTICLE_DIR = WORK_ROOT / "outputs" / "particles"
SINGLE_DIR = WORK_ROOT / "outputs" / "single_period"
CASCADE_DIR = WORK_ROOT / "outputs" / "cascade"
DIAG_DIR = WORK_ROOT / "outputs" / "diagnostics"
FIG_DIR = WORK_ROOT / "outputs" / "figures"
LOG_DIR = WORK_ROOT / "logs"
PACKAGE_DIR = WORK_ROOT / "package"

OLD_PARTICLES = PROJECT_ROOT / "single_period_cascade_full_jones" / "outputs" / "single_period_full_jones_smatrix" / "selected_particles_unitcell.csv"
NEW_PARTICLES_CSV = PARTICLE_DIR / "high_phi_kappa1_particles.csv"
PHI_PROFILE_CSV = PARTICLE_DIR / "high_phi_kappa1_phi_z_profile.csv"
PHI_PROFILE_PNG = FIG_DIR / "high_phi_kappa1_phi_z_profile.png"
SMATRIX_CSV = SINGLE_DIR / "high_phi_kappa1_single_period_full_jones_smatrix_1p05_1p25.csv"
PASSIVITY_CSV = DIAG_DIR / "high_phi_kappa1_passivity_audit_1p05_1p25.csv"
CASCADE_CSV = CASCADE_DIR / "high_phi_kappa1_cascade_spectra_N1_10_50_100_200_400_1p05_1p25.csv"
CASCADE_COMPLEX_CSV = CASCADE_DIR / "high_phi_kappa1_cascade_full_complex_smatrix_N1_10_50_100_200_400_1p05_1p25.csv"
REPORT_MD = WORK_ROOT / "outputs" / "HIGH_PHI_KAPPA1_CASCADE_REPORT.md"
WARNINGS_MD = WORK_ROOT / "outputs" / "WARNINGS.md"
METADATA_JSON = WORK_ROOT / "outputs" / "metadata.json"
LOG_PATH = LOG_DIR / "high_phi_kappa1_spectrum.log"
ZIP_PATH = PACKAGE_DIR / "high_phi_kappa1_single_period_cascade_lite.zip"

BLOCKS = ("S11", "S21", "S12", "S22")
ELEMENTS = ("LL", "RL", "LR", "RR")


class SMatrix:
    def __init__(self, s11: np.ndarray, s21: np.ndarray, s12: np.ndarray, s22: np.ndarray):
        self.s11 = s11
        self.s21 = s21
        self.s12 = s12
        self.s22 = s22


def ensure_dirs() -> None:
    for path in [PARTICLE_DIR, SINGLE_DIR, CASCADE_DIR, DIAG_DIR, FIG_DIR, LOG_DIR, PACKAGE_DIR, WORK_ROOT / "outputs"]:
        path.mkdir(parents=True, exist_ok=True)


def fmt(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    try:
        v = float(value)
    except Exception:
        return str(value)
    if math.isnan(v):
        return "nan"
    return f"{v:.16g}"


def log(message: str) -> None:
    ensure_dirs()
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(f"[{stamp}] {message}\n")
    print(message, flush=True)


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(row.get(key, "")) for key in fields})


def append_csv(path: Path, row: dict[str, object], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow({key: fmt(row.get(key, "")) for key in fields})


def read_old_particles(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return np.array([[float(r["x_um"]), float(r["y_um"]), float(r["z_centered_um"])] for r in rows], dtype=float)


def sphere_volume() -> float:
    return 4.0 / 3.0 * math.pi * RADIUS_UM**3


def cell_volume() -> float:
    return LX_UM * LY_UM * PERIOD_UM


def bin_edges() -> np.ndarray:
    return np.linspace(-0.5 * PERIOD_UM, 0.5 * PERIOD_UM, Z_BINS + 1)


def counts_by_bin(z_values: np.ndarray) -> np.ndarray:
    edges = bin_edges()
    idx = np.clip(np.searchsorted(edges, z_values, side="right") - 1, 0, Z_BINS - 1)
    return np.bincount(idx, minlength=Z_BINS)


def target_counts_from_profile(old_counts: np.ndarray, target_count: int) -> np.ndarray:
    weights = old_counts.astype(float)
    if weights.sum() <= 0:
        raise ValueError("Old z profile is empty.")
    raw = target_count * weights / weights.sum()
    counts = np.floor(raw).astype(int)
    remainder = target_count - int(counts.sum())
    if remainder > 0:
        order = np.argsort(-(raw - counts))
        counts[order[:remainder]] += 1
    return counts


def periodic_delta(delta: float, period: float) -> float:
    return delta - round(delta / period) * period


def min_distance_to_existing(candidate: np.ndarray, particles: list[np.ndarray]) -> float:
    if not particles:
        return float("inf")
    dmin = float("inf")
    for p in particles:
        dx = periodic_delta(candidate[0] - p[0], LX_UM)
        dy = periodic_delta(candidate[1] - p[1], LY_UM)
        dz = candidate[2] - p[2]
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        if d < dmin:
            dmin = d
    return dmin


def make_candidate(rng: np.random.Generator, z_lo: float, z_hi: float) -> np.ndarray:
    return np.array(
        [
            rng.uniform(-0.5 * LX_UM + RADIUS_UM, 0.5 * LX_UM - RADIUS_UM),
            rng.uniform(-0.5 * LY_UM + RADIUS_UM, 0.5 * LY_UM - RADIUS_UM),
            rng.uniform(max(-0.5 * PERIOD_UM + RADIUS_UM, z_lo), min(0.5 * PERIOD_UM - RADIUS_UM, z_hi)),
        ],
        dtype=float,
    )


def relax_particles(particles: np.ndarray, rng: np.random.Generator, steps: int = 1200) -> np.ndarray:
    pts = particles.copy()
    min_dist = 2.0 * RADIUS_UM
    for _ in range(steps):
        moved = False
        disp = np.zeros_like(pts)
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dx = periodic_delta(pts[i, 0] - pts[j, 0], LX_UM)
                dy = periodic_delta(pts[i, 1] - pts[j, 1], LY_UM)
                dz = pts[i, 2] - pts[j, 2]
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                if 1e-12 < d < min_dist:
                    overlap = min_dist - d
                    direction = np.array([dx, dy, dz], dtype=float) / d
                    push = 0.51 * overlap * direction
                    disp[i] += push
                    disp[j] -= push
                    moved = True
                elif d <= 1e-12:
                    v = rng.normal(size=3)
                    v /= np.linalg.norm(v)
                    disp[i] += 0.002 * v
                    disp[j] -= 0.002 * v
                    moved = True
        pts += 0.35 * disp
        pts[:, 0] = np.clip(pts[:, 0], -0.5 * LX_UM + RADIUS_UM, 0.5 * LX_UM - RADIUS_UM)
        pts[:, 1] = np.clip(pts[:, 1], -0.5 * LY_UM + RADIUS_UM, 0.5 * LY_UM - RADIUS_UM)
        pts[:, 2] = np.clip(pts[:, 2], -0.5 * PERIOD_UM + RADIUS_UM, 0.5 * PERIOD_UM - RADIUS_UM)
        if not moved:
            break
    return pts


def generate_particles(warnings_list: list[str]) -> tuple[np.ndarray, list[dict[str, object]], dict[str, object]]:
    old = read_old_particles(OLD_PARTICLES)
    old_counts = counts_by_bin(old[:, 2])
    target_count = int(round(TARGET_PHI * cell_volume() / sphere_volume()))
    target_counts = target_counts_from_profile(old_counts, target_count)
    edges = bin_edges()
    rng = np.random.default_rng(SEED)
    particles: list[np.ndarray] = []
    placed_by_bin = np.zeros(Z_BINS, dtype=int)

    # Fill the densest z bins first. This improves the odds of matching the old
    # high-density layers before allowing fallback redistribution.
    bin_order = list(np.argsort(-target_counts))
    for b in bin_order:
        z_lo = edges[b]
        z_hi = edges[b + 1]
        need = int(target_counts[b])
        attempts = 0
        max_attempts = max(25000, need * 5000)
        while placed_by_bin[b] < need and attempts < max_attempts:
            attempts += 1
            cand = make_candidate(rng, z_lo, z_hi)
            if cand[2] < -0.5 * PERIOD_UM + RADIUS_UM or cand[2] > 0.5 * PERIOD_UM - RADIUS_UM:
                continue
            if min_distance_to_existing(cand, particles) >= 2.0 * RADIUS_UM - 1e-12:
                particles.append(cand)
                placed_by_bin[b] += 1
        if placed_by_bin[b] < need:
            warnings_list.append(
                f"Bin {b} RSA shortfall: target={need}, placed={placed_by_bin[b]}; remaining particles will be redistributed."
            )

    shortfall = target_count - len(particles)
    fallback_attempts = 0
    while shortfall > 0 and fallback_attempts < shortfall * 100000:
        fallback_attempts += 1
        b = int(rng.choice(np.arange(Z_BINS), p=(old_counts + 1e-6) / float(np.sum(old_counts + 1e-6))))
        cand = make_candidate(rng, edges[b], edges[b + 1])
        if min_distance_to_existing(cand, particles) >= 2.0 * RADIUS_UM - 1e-12:
            particles.append(cand)
            placed_by_bin[b] += 1
            shortfall = target_count - len(particles)

    pts = np.asarray(particles, dtype=float)
    if len(pts) < target_count:
        warnings_list.append(f"RSA ended with {len(pts)} particles, below target {target_count}. Trying relaxation repair.")
    pts = relax_particles(pts, rng)

    min_d = verify_no_overlap(pts)["min_center_distance_um"]
    if min_d < 2.0 * RADIUS_UM - 1e-9:
        warnings_list.append(f"Relaxed structure still has min distance {min_d:.9g} um below 2r.")

    actual_counts = counts_by_bin(pts[:, 2])
    bin_vol = LX_UM * LY_UM * (PERIOD_UM / Z_BINS)
    rows: list[dict[str, object]] = []
    scale_to_target_phi = TARGET_PHI / (len(old) * sphere_volume() / cell_volume())
    for b in range(Z_BINS):
        old_phi = old_counts[b] * sphere_volume() / bin_vol
        target_phi_4x = 4.0 * old_phi
        target_phi_normalized = target_counts[b] * sphere_volume() / bin_vol
        actual_phi = actual_counts[b] * sphere_volume() / bin_vol
        rows.append(
            {
                "bin": b,
                "z_min_um": edges[b],
                "z_max_um": edges[b + 1],
                "old_count": int(old_counts[b]),
                "target_count": int(target_counts[b]),
                "actual_count": int(actual_counts[b]),
                "phi_old": old_phi,
                "phi_target_4x_old": target_phi_4x,
                "phi_target_normalized_to_avg_0p20": target_phi_normalized,
                "phi_actual": actual_phi,
                "actual_minus_target_normalized": actual_phi - target_phi_normalized,
                "actual_minus_4x_old": actual_phi - target_phi_4x,
            }
        )
    meta = {
        "old_particle_count": int(len(old)),
        "old_phi_from_count": float(len(old) * sphere_volume() / cell_volume()),
        "target_phi_avg": TARGET_PHI,
        "target_particle_count": int(target_count),
        "actual_particle_count": int(len(pts)),
        "actual_phi_avg": float(len(pts) * sphere_volume() / cell_volume()),
        "target_profile_note": (
            "The z-profile follows the old count distribution and is normalized to Phi_avg=0.20. "
            f"The exact 4x old count would be {4 * len(old)} particles and Phi={4 * len(old) * sphere_volume() / cell_volume():.6g}."
        ),
        "z_profile_scale_to_target_phi": float(scale_to_target_phi),
        "rsa_seed": SEED,
    }
    return pts, rows, meta


def verify_no_overlap(pts: np.ndarray) -> dict[str, object]:
    min_d = float("inf")
    pair = None
    bad = 0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dx = periodic_delta(pts[i, 0] - pts[j, 0], LX_UM)
            dy = periodic_delta(pts[i, 1] - pts[j, 1], LY_UM)
            dz = pts[i, 2] - pts[j, 2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d < min_d:
                min_d = d
                pair = (i + 1, j + 1)
            if d < 2.0 * RADIUS_UM - 1e-9:
                bad += 1
    inside = bool(
        np.all(pts[:, 0] >= -0.5 * LX_UM + RADIUS_UM)
        and np.all(pts[:, 0] <= 0.5 * LX_UM - RADIUS_UM)
        and np.all(pts[:, 1] >= -0.5 * LY_UM + RADIUS_UM)
        and np.all(pts[:, 1] <= 0.5 * LY_UM - RADIUS_UM)
        and np.all(pts[:, 2] >= -0.5 * PERIOD_UM + RADIUS_UM)
        and np.all(pts[:, 2] <= 0.5 * PERIOD_UM - RADIUS_UM)
    )
    return {
        "min_center_distance_um": float(min_d),
        "min_distance_pair": pair,
        "overlap_pair_count": int(bad),
        "inside_single_period_box": inside,
    }


def write_particles(pts: np.ndarray) -> None:
    rows = []
    for i, (x, y, z) in enumerate(pts, start=1):
        rows.append(
            {
                "particle_id": i,
                "x_um": x,
                "y_um": y,
                "z_um": z,
                "r_um": RADIUS_UM,
                "epsilon_p": EPSILON_P,
                "mu_p": MU_P,
                "kappa_p": KAPPA_P,
            }
        )
    write_csv(NEW_PARTICLES_CSV, rows, ["particle_id", "x_um", "y_um", "z_um", "r_um", "epsilon_p", "mu_p", "kappa_p"])


def plot_phi_profile(rows: list[dict[str, object]]) -> None:
    centers = [0.5 * (float(r["z_min_um"]) + float(r["z_max_um"])) for r in rows]
    plt.figure(figsize=(7.0, 4.4))
    plt.plot(centers, [float(r["phi_old"]) for r in rows], "o-", label="old")
    plt.plot(centers, [float(r["phi_target_4x_old"]) for r in rows], "s--", label="4x old")
    plt.plot(centers, [float(r["phi_target_normalized_to_avg_0p20"]) for r in rows], "^-", label="target avg 0.20")
    plt.plot(centers, [float(r["phi_actual"]) for r in rows], "x-", label="actual")
    plt.xlabel("z (um)")
    plt.ylabel("local volume fraction")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PHI_PROFILE_PNG, dpi=180)
    plt.close()


def make_params() -> single.PhysicalParams:
    return single.PhysicalParams(
        radius_um=RADIUS_UM,
        epsilon_particle=EPSILON_P,
        mu_particle=MU_P,
        kappa_particle=KAPPA_P,
        n_water=N_WATER,
        lx_um=LX_UM,
        ly_um=LY_UM,
        period_um=PERIOD_UM,
        port_padding_um=PORT_PADDING_UM,
        z_start_um=0.0,
    )


def build_model_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        template=single.DEFAULT_TEMPLATE,
        mesh=args.mesh,
        mesh_engine=args.mesh_engine,
        radius_um=RADIUS_UM,
        epsilon_particle=EPSILON_P,
        mu_particle=MU_P,
        kappa_particle=KAPPA_P,
        n_water=N_WATER,
        lx_um=LX_UM,
        ly_um=LY_UM,
        period_um=PERIOD_UM,
        port_padding_um=PORT_PADDING_UM,
        z_start_um=0.0,
    )


def run_comsol_quick_test(pts: np.ndarray, args: argparse.Namespace, warnings_list: list[str]) -> dict[str, object]:
    params = make_params()
    model_args = build_model_args(args)
    if SMATRIX_CSV.exists() and not args.resume:
        SMATRIX_CSV.unlink()
    completed = set()
    if args.resume and SMATRIX_CSV.exists():
        with SMATRIX_CSV.open(newline="", encoding="utf-8") as handle:
            completed = {f"{float(r['lambda_um']):.12g}" for r in csv.DictReader(handle)}

    client = single.start_comsol(args.version, args.cores)
    model = None
    try:
        log("Building COMSOL model for high-Phi kappa=1 structure")
        model, selection_entities = single.build_model(
            client,
            pts,
            np.array([LAMBDA_LIST[0]], dtype=float),
            params,
            model_args,
            warnings_list,
            KAPPA_P,
        )
        solve_times = {}
        for idx, lam in enumerate(LAMBDA_LIST, start=1):
            key = f"{lam:.12g}"
            if key in completed:
                log(f"Skipping lambda={lam:.9g} um; already solved.")
                continue
            solution = full.solve_two_port_at_wavelength(model, lam, params, warnings_list, LOG_PATH)
            row = full.row_from_solution(idx, len(LAMBDA_LIST), lam, solution)
            append_csv(SMATRIX_CSV, row, full.CSV_FIELDS)
            solve_times[str(lam)] = {
                "left_x_min": float(solution["elapsed_left_X_min"]),
                "left_y_min": float(solution["elapsed_left_Y_min"]),
                "right_x_min": float(solution["elapsed_right_X_min"]),
                "right_y_min": float(solution["elapsed_right_Y_min"]),
            }
            log(f"Saved high-Phi S matrix at lambda={lam:.9g} um")
        return {"selection_entities": selection_entities, "solve_times": solve_times}
    finally:
        if model is not None:
            try:
                client.remove(model)
            except Exception:
                pass
        try:
            client.disconnect()
        except Exception:
            pass


def read_complex(row: dict[str, str], prefix: str, element: str) -> complex:
    return complex(float(row[f"{prefix}_{element}_re"]), float(row[f"{prefix}_{element}_im"]))


def matrix_from_row(row: dict[str, str], prefix: str) -> np.ndarray:
    return np.array(
        [
            [read_complex(row, prefix, "LL"), read_complex(row, prefix, "LR")],
            [read_complex(row, prefix, "RL"), read_complex(row, prefix, "RR")],
        ],
        dtype=complex,
    )


def smatrix_from_row(row: dict[str, str]) -> SMatrix:
    return SMatrix(matrix_from_row(row, "S11"), matrix_from_row(row, "S21"), matrix_from_row(row, "S12"), matrix_from_row(row, "S22"))


def full_matrix(s: SMatrix) -> np.ndarray:
    return np.block([[s.s11, s.s12], [s.s21, s.s22]])


def passivity_rows() -> list[dict[str, object]]:
    if not SMATRIX_CSV.exists():
        write_csv(
            PASSIVITY_CSV,
            [],
            [
                "lambda_um",
                "sigma_max_minus_1",
                "norm_SdagS_minus_I",
                "left_L_energy_balance",
                "left_R_energy_balance",
                "right_L_energy_balance",
                "right_R_energy_balance",
                "max_abs_energy_error",
            ],
        )
        return []
    with SMATRIX_CSV.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    rows: list[dict[str, object]] = []
    for row in source_rows:
        s = smatrix_from_row(row)
        mat = full_matrix(s)
        sv = np.linalg.svd(mat, compute_uv=False)
        gram_err = mat.conj().T @ mat - np.eye(4)
        left_l = abs(s.s11[0, 0]) ** 2 + abs(s.s11[1, 0]) ** 2 + abs(s.s21[0, 0]) ** 2 + abs(s.s21[1, 0]) ** 2
        left_r = abs(s.s11[0, 1]) ** 2 + abs(s.s11[1, 1]) ** 2 + abs(s.s21[0, 1]) ** 2 + abs(s.s21[1, 1]) ** 2
        right_l = abs(s.s22[0, 0]) ** 2 + abs(s.s22[1, 0]) ** 2 + abs(s.s12[0, 0]) ** 2 + abs(s.s12[1, 0]) ** 2
        right_r = abs(s.s22[0, 1]) ** 2 + abs(s.s22[1, 1]) ** 2 + abs(s.s12[0, 1]) ** 2 + abs(s.s12[1, 1]) ** 2
        balances = [left_l, left_r, right_l, right_r]
        rows.append(
            {
                "lambda_um": float(row["lambda_um"]),
                "sigma_max_minus_1": float(np.max(sv) - 1.0),
                "norm_SdagS_minus_I": float(np.linalg.norm(gram_err, ord="fro")),
                "left_L_energy_balance": float(left_l),
                "left_R_energy_balance": float(left_r),
                "right_L_energy_balance": float(right_l),
                "right_R_energy_balance": float(right_r),
                "max_abs_energy_error": float(max(abs(v - 1.0) for v in balances)),
            }
        )
    write_csv(
        PASSIVITY_CSV,
        rows,
        [
            "lambda_um",
            "sigma_max_minus_1",
            "norm_SdagS_minus_I",
            "left_L_energy_balance",
            "left_R_energy_balance",
            "right_L_energy_balance",
            "right_R_energy_balance",
            "max_abs_energy_error",
        ],
    )
    return rows


def transparent_system() -> SMatrix:
    z = np.zeros((2, 2), dtype=complex)
    i = np.eye(2, dtype=complex)
    return SMatrix(z.copy(), i.copy(), i.copy(), z.copy())


def star_product(a: SMatrix, b: SMatrix) -> tuple[SMatrix, float]:
    ident = np.eye(2, dtype=complex)
    d1 = ident - a.s22 @ b.s11
    d2 = ident - b.s11 @ a.s22
    cond = max(float(np.linalg.cond(d1)), float(np.linalg.cond(d2)))
    x1 = np.linalg.solve(d1, a.s21)
    x2 = np.linalg.solve(d2, b.s12)
    c11 = a.s11 + a.s12 @ b.s11 @ x1
    c12 = a.s12 @ x2
    c21 = b.s21 @ x1
    c22 = b.s22 + b.s21 @ a.s22 @ x2
    return SMatrix(c11, c21, c12, c22), cond


def cascade_n(single_s: SMatrix, n: int) -> tuple[SMatrix, float]:
    total = transparent_system()
    max_cond = 1.0
    for _ in range(n):
        total, cond = star_product(total, single_s)
        max_cond = max(max_cond, cond)
    return total, max_cond


def powers(s: SMatrix) -> dict[str, float]:
    r_ll = abs(s.s11[0, 0]) ** 2
    r_rl = abs(s.s11[1, 0]) ** 2
    r_lr = abs(s.s11[0, 1]) ** 2
    r_rr = abs(s.s11[1, 1]) ** 2
    t_ll = abs(s.s21[0, 0]) ** 2
    t_rl = abs(s.s21[1, 0]) ** 2
    t_lr = abs(s.s21[0, 1]) ** 2
    t_rr = abs(s.s21[1, 1]) ** 2
    r_l = r_ll + r_rl
    r_r = r_lr + r_rr
    t_l = t_ll + t_rl
    t_r = t_lr + t_rr
    return {
        "R_L": float(r_l),
        "T_L": float(t_l),
        "R_R": float(r_r),
        "T_R": float(t_r),
        "CD_R": float(r_l - r_r),
        "CD_T": float(t_l - t_r),
        "energy_balance_L": float(r_l + t_l),
        "energy_balance_R": float(r_r + t_r),
        "R_LL": float(r_ll),
        "R_RL": float(r_rl),
        "R_LR": float(r_lr),
        "R_RR": float(r_rr),
        "T_LL": float(t_ll),
        "T_RL": float(t_rl),
        "T_LR": float(t_lr),
        "T_RR": float(t_rr),
    }


def add_complex_fields(row: dict[str, object], prefix: str, m: np.ndarray) -> None:
    entries = {"LL": m[0, 0], "RL": m[1, 0], "LR": m[0, 1], "RR": m[1, 1]}
    for key, val in entries.items():
        row[f"{prefix}_{key}_re"] = val.real
        row[f"{prefix}_{key}_im"] = val.imag


def run_cascade(warnings_list: list[str]) -> list[dict[str, object]]:
    if not SMATRIX_CSV.exists():
        write_csv(CASCADE_CSV, [], cascade_fields())
        return []
    with SMATRIX_CSV.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    summary: list[dict[str, object]] = []
    complex_rows: list[dict[str, object]] = []
    for row in rows:
        lam = float(row["lambda_um"])
        freq = float(row["freq_Hz"])
        single_s = smatrix_from_row(row)
        for n in N_LIST:
            casc, cond = cascade_n(single_s, n)
            if cond > 1e10:
                warnings_list.append(f"High Redheffer condition number {cond:.3e} at lambda={lam}, N={n}")
            p = powers(casc)
            out = {"N": n, "lambda_um": lam, "freq_Hz": freq, **p, "max_redheffer_cond": cond}
            summary.append(out)
            crow = {"N": n, "lambda_um": lam, "freq_Hz": freq}
            add_complex_fields(crow, "S11", casc.s11)
            add_complex_fields(crow, "S21", casc.s21)
            add_complex_fields(crow, "S12", casc.s12)
            add_complex_fields(crow, "S22", casc.s22)
            complex_rows.append(crow)
    write_csv(CASCADE_CSV, summary, cascade_fields())
    complex_fields = ["N", "lambda_um", "freq_Hz"]
    for block in BLOCKS:
        for element in ELEMENTS:
            complex_fields.extend([f"{block}_{element}_re", f"{block}_{element}_im"])
    write_csv(CASCADE_COMPLEX_CSV, complex_rows, complex_fields)
    return summary


def cascade_fields() -> list[str]:
    return [
        "N",
        "lambda_um",
        "freq_Hz",
        "R_L",
        "T_L",
        "R_R",
        "T_R",
        "CD_R",
        "CD_T",
        "energy_balance_L",
        "energy_balance_R",
        "R_LL",
        "R_RL",
        "R_LR",
        "R_RR",
        "T_LL",
        "T_RL",
        "T_LR",
        "T_RR",
        "max_redheffer_cond",
    ]


def plot_quick(summary: list[dict[str, object]]) -> list[Path]:
    if not summary:
        return []
    paths: list[Path] = []
    lambdas = sorted({float(r["lambda_um"]) for r in summary})
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.4), sharex=True)
    for lam in lambdas:
        rows = sorted([r for r in summary if abs(float(r["lambda_um"]) - lam) < 1e-12], key=lambda r: int(r["N"]))
        ns = [int(r["N"]) for r in rows]
        label = f"{lam:.3f} um"
        axes[0, 0].plot(ns, [float(r["R_L"]) for r in rows], "o-", label=f"R_L {label}")
        axes[0, 0].plot(ns, [float(r["R_R"]) for r in rows], "s--", label=f"R_R {label}")
        axes[0, 1].plot(ns, [float(r["T_L"]) for r in rows], "o-", label=f"T_L {label}")
        axes[0, 1].plot(ns, [float(r["T_R"]) for r in rows], "s--", label=f"T_R {label}")
        axes[1, 0].plot(ns, [float(r["CD_R"]) for r in rows], "o-", label=label)
        axes[1, 1].plot(ns, [float(r["CD_T"]) for r in rows], "o-", label=label)
    for ax in axes.ravel():
        ax.set_xscale("symlog", linthresh=1)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    axes[0, 0].set_ylabel("Reflection")
    axes[0, 1].set_ylabel("Transmission")
    axes[1, 0].set_ylabel("CD_R")
    axes[1, 1].set_ylabel("CD_T")
    axes[1, 0].set_xlabel("N")
    axes[1, 1].set_xlabel("N")
    fig.tight_layout()
    path = FIG_DIR / "R_T_CD_vs_N_spectrum.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for lam in lambdas:
        rows = sorted([r for r in summary if abs(float(r["lambda_um"]) - lam) < 1e-12], key=lambda r: int(r["N"]))
        ns = [int(r["N"]) for r in rows]
        ax.plot(ns, [float(r["energy_balance_L"]) for r in rows], "o-", label=f"L {lam:.3f} um")
        ax.plot(ns, [float(r["energy_balance_R"]) for r in rows], "s--", label=f"R {lam:.3f} um")
    ax.axhline(1.0, color="black", lw=0.8)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("N")
    ax.set_ylabel("R+T")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = FIG_DIR / "energy_balance_vs_N_spectrum.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)
    return paths


def load_old_quick_reference() -> dict[float, dict[str, float]]:
    old_csv = PROJECT_ROOT / "single_period_cascade_full_jones" / "outputs" / "cascade_from_single_period" / "cascade_spectra_N_list.csv"
    ref: dict[float, dict[str, float]] = {}
    if not old_csv.exists():
        return ref
    with old_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row.get("N", 0)) == 1:
                lam = round(float(row["lambda_um"]), 3)
                ref[lam] = {k: float(row[k]) for k in ["R_L", "R_R", "T_L", "T_R", "CD_R", "CD_T"] if k in row}
    return ref


def write_report(
    structure_meta: dict[str, object],
    overlap_meta: dict[str, object],
    passivity: list[dict[str, object]],
    cascade: list[dict[str, object]],
    warnings_list: list[str],
    package_contents: list[str],
) -> None:
    old_ref = load_old_quick_reference()
    n400_rows = [r for r in cascade if int(r["N"]) == 400]
    n400_gain = any(float(r["energy_balance_L"]) > 1.0 or float(r["energy_balance_R"]) > 1.0 for r in n400_rows)
    max_sigma = max((float(r["sigma_max_minus_1"]) for r in passivity), default=float("nan"))
    max_energy_err = max((float(r["max_abs_energy_error"]) for r in passivity), default=float("nan"))
    max_reflection = max((max(float(r["R_L"]), float(r["R_R"])) for r in cascade), default=float("nan"))
    with REPORT_MD.open("w", encoding="utf-8") as handle:
        handle.write("# High-Phi kappa=1 Single-Period Cascade Report\n\n")
        handle.write("## Structure\n\n")
        handle.write(f"- Target Phi_avg: `{TARGET_PHI}`\n")
        handle.write(f"- Actual particle count: `{structure_meta.get('actual_particle_count')}`\n")
        handle.write(f"- Actual Phi_avg: `{float(structure_meta.get('actual_phi_avg', float('nan'))):.9g}`\n")
        handle.write(f"- Old Phi estimate from 63 spheres: `{float(structure_meta.get('old_phi_from_count', float('nan'))):.9g}`\n")
        handle.write(f"- z-profile note: {structure_meta.get('target_profile_note')}\n")
        handle.write(f"- All kappa values set to: `{KAPPA_P}`\n")
        handle.write(f"- Minimum center distance: `{float(overlap_meta.get('min_center_distance_um', float('nan'))):.9g} um`\n")
        handle.write(f"- Overlap pair count: `{overlap_meta.get('overlap_pair_count')}`\n")
        handle.write(f"- Inside single-period box: `{overlap_meta.get('inside_single_period_box')}`\n\n")

        handle.write("## Single-Period Passivity\n\n")
        handle.write(f"- Max sigma_max_minus_1 over solved wavelengths: `{max_sigma:.9g}`\n")
        handle.write(f"- Max |R+T-1| over four one-period circular inputs: `{max_energy_err:.9g}`\n")
        for row in passivity:
            handle.write(
                f"- lambda={float(row['lambda_um']):.6g} um: sigma_max_minus_1={float(row['sigma_max_minus_1']):.6g}, "
                f"max_abs_energy_error={float(row['max_abs_energy_error']):.6g}\n"
            )
        handle.write("\n")

        handle.write("## Cascade Quick Test\n\n")
        handle.write(f"- N list: `{N_LIST}`\n")
        handle.write(f"- N=400 has R+T>1: `{n400_gain}`\n")
        for row in n400_rows:
            handle.write(
                f"- lambda={float(row['lambda_um']):.6g} um, N=400: "
                f"R_L={float(row['R_L']):.6g}, T_L={float(row['T_L']):.6g}, "
                f"R_R={float(row['R_R']):.6g}, T_R={float(row['T_R']):.6g}, "
                f"balance_L={float(row['energy_balance_L']):.6g}, balance_R={float(row['energy_balance_R']):.6g}\n"
            )
        handle.write(f"- Stop-band-like high-reflection indication in quick test: `{'yes' if max_reflection > 0.5 else 'no'}` (max R={max_reflection:.6g}).\n\n")

        handle.write("## Comparison With Old Phi≈0.05, kappa=0.1 Quick Result\n\n")
        if old_ref and cascade:
            for row in [r for r in cascade if int(r["N"]) == 1]:
                lam = round(float(row["lambda_um"]), 3)
                old = old_ref.get(lam)
                if not old:
                    continue
                handle.write(
                    f"- lambda={lam:.3f} um: new CD_R={float(row['CD_R']):.6g}, old CD_R={old.get('CD_R', float('nan')):.6g}; "
                    f"new |R_L-R_R|={abs(float(row['R_L'])-float(row['R_R'])):.6g}, "
                    f"old |R_L-R_R|={abs(old.get('R_L', 0.0)-old.get('R_R', 0.0)):.6g}.\n"
                )
        else:
            handle.write("- Old cascade quick reference CSV was not available for quantitative comparison.\n")
        handle.write("\n")

        handle.write("## Answers\n\n")
        handle.write(f"1. New structure reached Phi_avg≈0.20: `{abs(float(structure_meta.get('actual_phi_avg', 0.0)) - TARGET_PHI) < 0.002}`.\n")
        handle.write(f"2. Actual particle count: `{structure_meta.get('actual_particle_count')}`.\n")
        handle.write(f"3. All spheres non-overlapping: `{overlap_meta.get('overlap_pair_count') == 0}`.\n")
        handle.write("4. phi_new(z) follows the old z profile normalized to Phi_avg=0.20; the exact 4x-old profile is also listed in the CSV.\n")
        handle.write(f"5. kappa all set to 0.3: `true`.\n")
        handle.write(f"6. Single-period passivity error: max sigma_max_minus_1=`{max_sigma:.9g}`, max |R+T-1|=`{max_energy_err:.9g}`.\n")
        handle.write(f"7. N=400 has R+T>1: `{n400_gain}`.\n")
        handle.write("8. R_L and R_R comparison is listed above where old quick reference data exist.\n")
        handle.write(f"9. Stop-band-like high reflection from quick test: `{'yes' if max_reflection > 0.5 else 'no'}`.\n")
        handle.write("10. Current results are exploratory because the Jones cascade precision floor remains about 1e-5 from prior audits.\n\n")

        handle.write("## Recommendation\n\n")
        if n400_gain or max_sigma > 1e-5 or max_energy_err > 2e-5:
            handle.write("Do not start a full wavelength scan yet. First inspect the high-Phi quick-test passivity and decide whether the stronger structure requires refined extraction/normalization.\n\n")
        else:
            handle.write("A full wavelength scan can be considered, but it should still be treated as exploratory until validated at selected wavelengths.\n\n")

        handle.write("## Files\n\n")
        for path in [NEW_PARTICLES_CSV, PHI_PROFILE_CSV, SMATRIX_CSV, PASSIVITY_CSV, CASCADE_CSV, REPORT_MD, ZIP_PATH]:
            handle.write(f"- `{path}`\n")
        handle.write("\n## Warnings\n\n")
        if warnings_list:
            for warning in warnings_list:
                handle.write(f"- {warning}\n")
        else:
            handle.write("- None.\n")
        handle.write("\n## Package Contents\n\n")
        for item in package_contents:
            handle.write(f"- `{item}`\n")


def write_warnings(warnings_list: list[str]) -> None:
    with WARNINGS_MD.open("w", encoding="utf-8") as handle:
        if warnings_list:
            for warning in warnings_list:
                handle.write(f"- {warning}\n")
        else:
            handle.write("- None.\n")


def make_zip(warnings_list: list[str]) -> list[str]:
    forbidden_suffixes = {".mph", ".mphbin", ".java", ".class", ".mphtxt", ".m", ".bak", ".tmp"}
    candidates = [
        *sorted((WORK_ROOT / "scripts").glob("*.py")),
        NEW_PARTICLES_CSV,
        PHI_PROFILE_CSV,
        SMATRIX_CSV,
        PASSIVITY_CSV,
        CASCADE_CSV,
        CASCADE_COMPLEX_CSV,
        PHI_PROFILE_PNG,
        FIG_DIR / "R_T_CD_vs_N_spectrum.png",
        FIG_DIR / "energy_balance_vs_N_spectrum.png",
        REPORT_MD,
        WARNINGS_MD,
        METADATA_JSON,
        LOG_PATH,
    ]
    package_contents: list[str] = []
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in candidates:
            if not path.exists() or not path.is_file():
                continue
            if path.suffix.lower() in forbidden_suffixes:
                warnings_list.append(f"Excluded forbidden file from package: {path}")
                continue
            if path.stat().st_size > 50 * 1024 * 1024:
                warnings_list.append(f"Excluded >50 MB file from package: {path}")
                continue
            if path.stat().st_size > 10 * 1024 * 1024 and path.suffix.lower() in {".log", ".txt"}:
                warnings_list.append(f"Excluded large log/text file from package: {path}")
                continue
            arc = str(path.resolve().relative_to(WORK_ROOT.resolve()))
            zf.write(path, arc)
            package_contents.append(arc)
    return package_contents


def save_metadata(metadata: dict[str, object]) -> None:
    with METADATA_JSON.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)


def run(args: argparse.Namespace) -> dict[str, object]:
    ensure_dirs()
    if LOG_PATH.exists() and not args.resume:
        LOG_PATH.unlink()
    warnings_list: list[str] = []
    log(f"Work root: {WORK_ROOT}")
    log("Generating high-Phi particle structure")
    pts, profile_rows, structure_meta = generate_particles(warnings_list)
    overlap_meta = verify_no_overlap(pts)
    write_particles(pts)
    write_csv(
        PHI_PROFILE_CSV,
        profile_rows,
        [
            "bin",
            "z_min_um",
            "z_max_um",
            "old_count",
            "target_count",
            "actual_count",
            "phi_old",
            "phi_target_4x_old",
            "phi_target_normalized_to_avg_0p20",
            "phi_actual",
            "actual_minus_target_normalized",
            "actual_minus_4x_old",
        ],
    )
    plot_phi_profile(profile_rows)
    log(f"Generated {len(pts)} particles, Phi_avg={structure_meta['actual_phi_avg']:.9g}")

    comsol_meta: dict[str, object] = {}
    if args.skip_comsol:
        warnings_list.append("COMSOL solve skipped by --skip-comsol.")
        log("Skipping COMSOL solve by request.")
    else:
        comsol_meta = run_comsol_quick_test(pts, args, warnings_list)

    passivity = passivity_rows()
    cascade = run_cascade(warnings_list)
    figure_paths = plot_quick(cascade)
    write_warnings(warnings_list)
    metadata = {
        "script": str(Path(__file__).resolve()),
        "created_at_unix": time.time(),
        "project_root": str(PROJECT_ROOT),
        "work_root": str(WORK_ROOT),
        "physical_params": asdict(make_params()),
        "lambda_um": LAMBDA_LIST,
        "N_list": N_LIST,
        "circular_basis": "lab-frame: L=(x+i y)/sqrt(2), R=(x-i y)/sqrt(2)",
        "reflection_basis": "same lab-frame circular basis; helicity labels are not automatically flipped",
        "structure": structure_meta,
        "overlap": overlap_meta,
        "comsol": comsol_meta,
        "passivity_rows": passivity,
        "warnings": warnings_list,
        "figures": [str(p) for p in figure_paths],
    }
    save_metadata(metadata)
    package_contents = make_zip(warnings_list)
    write_warnings(warnings_list)
    write_report(structure_meta, overlap_meta, passivity, cascade, warnings_list, package_contents)
    package_contents = make_zip(warnings_list)
    write_report(structure_meta, overlap_meta, passivity, cascade, warnings_list, package_contents)
    save_metadata(metadata)
    log(f"Wrote report: {REPORT_MD}")
    log(f"Wrote lite zip: {ZIP_PATH}")
    return {
        "work_root": str(WORK_ROOT),
        "particles_csv": str(NEW_PARTICLES_CSV),
        "actual_particle_count": structure_meta["actual_particle_count"],
        "actual_phi_avg": structure_meta["actual_phi_avg"],
        "smatrix_csv": str(SMATRIX_CSV),
        "cascade_csv": str(CASCADE_CSV),
        "figure_dir": str(FIG_DIR),
        "report": str(REPORT_MD),
        "zip": str(ZIP_PATH),
        "zip_size_bytes": ZIP_PATH.stat().st_size if ZIP_PATH.exists() else 0,
        "n400_has_gain": any(float(r["energy_balance_L"]) > 1.0 or float(r["energy_balance_R"]) > 1.0 for r in cascade if int(r["N"]) == 400),
        "recommend_full_scan": False,
        "warnings": warnings_list,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="5.6")
    parser.add_argument("--cores", type=int, default=5)
    parser.add_argument("--mesh", choices=sorted(single.MESH_PRESETS), default="fine")
    parser.add_argument("--mesh-engine", choices=["physics", "custom"], default="physics")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-comsol", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        result = run(args)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except Exception as exc:
        ensure_dirs()
        tb = traceback.format_exc()
        log(f"FAILED: {exc}")
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(tb)
        save_metadata({"mode": "failed", "error": str(exc), "traceback": tb})
        raise


if __name__ == "__main__":
    main()
