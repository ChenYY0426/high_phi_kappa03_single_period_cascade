#!/usr/bin/env python3
"""Compute a full two-port lab-frame circular Jones S matrix for one period.

This script is intentionally isolated under ``single_period_cascade_full_jones``
but reuses the validated COMSOL geometry, periodic x/y boundaries, scattering
z boundaries, monitor-plane projection, and de-embedding helpers from the
project's existing ``scripts/comsol_discrete_chiral_grating_sparams.py``.

The output S matrix uses the port ordering

    [b_left, b_right]^T = [[S11, S12], [S21, S22]] [a_left, a_right]^T

where each block is a 2x2 Jones matrix in the lab-frame circular basis
L=(x+i y)/sqrt(2), R=(x-i y)/sqrt(2).  Helicity labels are not flipped for
reflected waves.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np


WORK_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = WORK_ROOT.parent
PROJECT_SCRIPT_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_SCRIPT_DIR))

import comsol_discrete_chiral_grating_sparams as single  # noqa: E402


DEFAULT_OUTPUT_DIR = WORK_ROOT / "outputs" / "single_period_full_jones_smatrix"
DEFAULT_CSV = DEFAULT_OUTPUT_DIR / "single_period_full_jones_smatrix.csv"
DEFAULT_METADATA = DEFAULT_OUTPUT_DIR / "run_metadata.json"
DEFAULT_LOG = WORK_ROOT / "logs" / "single_period_full_jones_smatrix.log"

CIRC = np.array([[1.0, 1.0], [1j, -1j]], dtype=complex) / np.sqrt(2.0)
CIRC_INV = CIRC.conj().T
POLARIZATION_LABELS = ("L", "R")
BLOCK_LABELS = ("S11", "S21", "S12", "S22")
ELEMENT_LABELS = ("LL", "RL", "LR", "RR")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def log_message(path: Path, message: str) -> None:
    ensure_dir(path.parent)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"[{stamp}] {message}\n")
    print(message, flush=True)


def complex_fields(prefix: str) -> list[str]:
    fields: list[str] = []
    for element in ELEMENT_LABELS:
        fields.extend([f"{prefix}_{element}_re", f"{prefix}_{element}_im"])
    return fields


CSV_FIELDS = [
    "point_index",
    "point_count",
    "lambda_um",
    "freq_Hz",
    *complex_fields("S11"),
    *complex_fields("S21"),
    *complex_fields("S12"),
    *complex_fields("S22"),
    "R_L_1",
    "T_L_1",
    "R_R_1",
    "T_R_1",
    "CD_R_1",
    "CD_T_1",
    "energy_balance_L_1",
    "energy_balance_R_1",
]


def wavelength_grid_from_args(args: argparse.Namespace) -> np.ndarray:
    if args.lambda_list:
        values = np.array(args.lambda_list, dtype=float)
    else:
        if args.points < 1:
            raise ValueError("--points must be at least 1")
        if args.points == 1:
            values = np.array([args.lambda_min], dtype=float)
        else:
            values = np.linspace(args.lambda_min, args.lambda_max, args.points)
    if np.any(values <= 0):
        raise ValueError("All wavelengths must be positive")
    return np.array(sorted(dict.fromkeys(float(x) for x in values)), dtype=float)


def make_params(args: argparse.Namespace) -> single.PhysicalParams:
    return single.PhysicalParams(
        radius_um=args.radius_um,
        epsilon_particle=args.epsilon_particle,
        mu_particle=args.mu_particle,
        kappa_particle=args.kappa_particle,
        n_water=args.n_water,
        lx_um=args.lx_um,
        ly_um=args.ly_um,
        period_um=args.period_um,
        port_padding_um=args.port_padding_um,
        z_start_um=args.z_start_um,
    )


def configure_background_excitation(
    model,
    side: str,
    excitation: str,
    warnings_list: list[str],
) -> np.ndarray:
    """Configure one linear background plane wave and return its lab vector.

    The project uses COMSOL's phasor convention consistently with the existing
    script.  Left incidence propagates along +z with exp(-j*k*z).  Right
    incidence propagates along -z with exp(+j*k*z).
    """

    emw = model.java.component("comp1").physics("emw")
    if side == "left":
        phase = "exp(-j*emw.k0*nbkg*z)"
    elif side == "right":
        phase = "exp(j*emw.k0*nbkg*z)"
    else:
        raise ValueError(f"Unsupported side {side!r}")

    if excitation == "X":
        eb = [phase, "0", "0"]
        incident = np.array([1.0 + 0j, 0.0 + 0j], dtype=complex)
    elif excitation == "Y":
        eb = ["0", phase, "0"]
        incident = np.array([0.0 + 0j, 1.0 + 0j], dtype=complex)
    else:
        raise ValueError(f"Unsupported excitation {excitation!r}")

    single.set_if_present(emw.prop("BackgroundField"), "SolveFor", "scatteredField", warnings_list)
    single.set_if_present(emw.prop("BackgroundField"), "Eb", eb, warnings_list)
    return incident


def solve_linear_incidence(
    model,
    side: str,
    excitation: str,
    lam_um: float,
    params: single.PhysicalParams,
    warnings_list: list[str],
    log_path: Path,
) -> dict[str, np.ndarray | float]:
    incident = configure_background_excitation(model, side, excitation, warnings_list)
    log_message(log_path, f"Solving {side} {excitation} incidence at lambda={lam_um:.9g} um")
    t0 = time.time()
    model.solve()
    elapsed_min = (time.time() - t0) / 60.0

    k_bg = 2.0 * math.pi * params.n_water / lam_um
    z_left_monitor = -(0.5 * params.period_um + params.port_padding_um)
    z_right_monitor = 0.5 * params.period_um + params.port_padding_um
    phase_cell = np.exp(-1j * k_bg * params.period_um)

    e_left = np.array(
        [
            single.average_field(model, "emw.Ex", "int_zneg", warnings_list),
            single.average_field(model, "emw.Ey", "int_zneg", warnings_list),
        ],
        dtype=complex,
    )
    e_right = np.array(
        [
            single.average_field(model, "emw.Ex", "int_zpos", warnings_list),
            single.average_field(model, "emw.Ey", "int_zpos", warnings_list),
        ],
        dtype=complex,
    )

    if side == "left":
        inc_left = np.exp(-1j * k_bg * z_left_monitor)
        out_right = np.exp(-1j * k_bg * z_right_monitor)
        refl_left = np.exp(1j * k_bg * z_left_monitor)
        transmit_lab = (e_right / out_right) * phase_cell
        reflect_lab = ((e_left - incident * inc_left) / refl_left) * phase_cell
    elif side == "right":
        inc_right = np.exp(1j * k_bg * z_right_monitor)
        out_left = np.exp(1j * k_bg * z_left_monitor)
        refl_right = np.exp(-1j * k_bg * z_right_monitor)
        transmit_lab = (e_left / out_left) * phase_cell
        reflect_lab = ((e_right - incident * inc_right) / refl_right) * phase_cell
    else:
        raise ValueError(f"Unsupported side {side!r}")

    log_message(log_path, f"Solved {side} {excitation} in {elapsed_min:.3f} min")
    return {
        "transmit_lab": transmit_lab,
        "reflect_lab": reflect_lab,
        "elapsed_min": elapsed_min,
    }


def solve_two_port_at_wavelength(
    model,
    lam_um: float,
    params: single.PhysicalParams,
    warnings_list: list[str],
    log_path: Path,
) -> dict[str, np.ndarray | float]:
    single.configure_study(model, np.array([lam_um], dtype=float), warnings_list)

    left_x = solve_linear_incidence(model, "left", "X", lam_um, params, warnings_list, log_path)
    left_y = solve_linear_incidence(model, "left", "Y", lam_um, params, warnings_list, log_path)
    right_x = solve_linear_incidence(model, "right", "X", lam_um, params, warnings_list, log_path)
    right_y = solve_linear_incidence(model, "right", "Y", lam_um, params, warnings_list, log_path)

    left_t_linear = np.column_stack([left_x["transmit_lab"], left_y["transmit_lab"]])
    left_r_linear = np.column_stack([left_x["reflect_lab"], left_y["reflect_lab"]])
    right_t_linear = np.column_stack([right_x["transmit_lab"], right_y["transmit_lab"]])
    right_r_linear = np.column_stack([right_x["reflect_lab"], right_y["reflect_lab"]])

    s21 = CIRC_INV @ left_t_linear @ CIRC
    s11 = CIRC_INV @ left_r_linear @ CIRC
    s12 = CIRC_INV @ right_t_linear @ CIRC
    s22 = CIRC_INV @ right_r_linear @ CIRC

    return {
        "S11": s11,
        "S21": s21,
        "S12": s12,
        "S22": s22,
        "elapsed_left_X_min": float(left_x["elapsed_min"]),
        "elapsed_left_Y_min": float(left_y["elapsed_min"]),
        "elapsed_right_X_min": float(right_x["elapsed_min"]),
        "elapsed_right_Y_min": float(right_y["elapsed_min"]),
    }


def powers_from_left_incidence(blocks: dict[str, np.ndarray]) -> dict[str, float]:
    s11 = blocks["S11"]
    s21 = blocks["S21"]
    r_l = abs(s11[0, 0]) ** 2 + abs(s11[1, 0]) ** 2
    t_l = abs(s21[0, 0]) ** 2 + abs(s21[1, 0]) ** 2
    r_r = abs(s11[0, 1]) ** 2 + abs(s11[1, 1]) ** 2
    t_r = abs(s21[0, 1]) ** 2 + abs(s21[1, 1]) ** 2
    return {
        "R_L_1": float(r_l),
        "T_L_1": float(t_l),
        "R_R_1": float(r_r),
        "T_R_1": float(t_r),
        "CD_R_1": float(r_l - r_r),
        "CD_T_1": float(t_l - t_r),
        "energy_balance_L_1": float(r_l + t_l),
        "energy_balance_R_1": float(r_r + t_r),
    }


def add_matrix_to_row(row: dict[str, str], prefix: str, matrix: np.ndarray) -> None:
    entries = {
        "LL": matrix[0, 0],
        "RL": matrix[1, 0],
        "LR": matrix[0, 1],
        "RR": matrix[1, 1],
    }
    for label, value in entries.items():
        row[f"{prefix}_{label}_re"] = f"{value.real:.16g}"
        row[f"{prefix}_{label}_im"] = f"{value.imag:.16g}"


def row_from_solution(
    point_index: int,
    point_count: int,
    lam_um: float,
    solution: dict[str, np.ndarray | float],
) -> dict[str, str]:
    blocks = {label: np.asarray(solution[label], dtype=complex) for label in BLOCK_LABELS}
    row = {
        "point_index": str(point_index),
        "point_count": str(point_count),
        "lambda_um": f"{lam_um:.16g}",
        "freq_Hz": f"{single.C0 / (lam_um * 1e-6):.16g}",
    }
    for label in BLOCK_LABELS:
        add_matrix_to_row(row, label, blocks[label])
    powers = powers_from_left_incidence(blocks)
    for key, value in powers.items():
        row[key] = f"{value:.16g}"
    return row


def append_row(path: Path, row: dict[str, str]) -> None:
    ensure_dir(path.parent)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def save_metadata(path: Path, metadata: dict) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)


def completed_lambdas(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as handle:
        return {f"{float(row['lambda_um']):.12g}" for row in csv.DictReader(handle) if row.get("lambda_um")}


def build_metadata(args: argparse.Namespace, params: single.PhysicalParams, lambda_um: np.ndarray, output_csv: Path) -> dict:
    z_left = -0.5 * params.period_um
    z_right = 0.5 * params.period_um
    z_left_monitor = z_left - params.port_padding_um
    z_right_monitor = z_right + params.port_padding_um
    water_lambda = lambda_um / params.n_water
    zero_order_only = bool(params.lx_um < np.min(water_lambda) and params.ly_um < np.min(water_lambda))
    return {
        "script": Path(__file__).name,
        "script_path": str(Path(__file__).resolve()),
        "reused_project_script": str((PROJECT_SCRIPT_DIR / "comsol_discrete_chiral_grating_sparams.py").resolve()),
        "project_root": str(PROJECT_ROOT),
        "output_csv": str(output_csv.resolve()),
        "created_at_unix": time.time(),
        "physical_params": asdict(params),
        "period_um": params.period_um,
        "port_padding_um": params.port_padding_um,
        "Lx": params.lx_um,
        "Ly": params.ly_um,
        "n_background": params.n_water,
        "wavelength_grid_um": [float(x) for x in lambda_um],
        "circular_basis": "lab-frame: L=(x+i y)/sqrt(2), R=(x-i y)/sqrt(2)",
        "reflection_basis": "same lab-frame circular basis; helicity labels are not automatically flipped for reflected waves",
        "left_incidence_phase": "exp(-j*emw.k0*nbkg*z), propagating along +z",
        "right_incidence_phase": "exp(+j*emw.k0*nbkg*z), propagating along -z",
        "deembedding_reference_planes": {
            "left_true_period_boundary_um": z_left,
            "right_true_period_boundary_um": z_right,
            "left_monitor_um": z_left_monitor,
            "right_monitor_um": z_right_monitor,
        },
        "deembedding_applied": True,
        "deembedding_note": (
            "COMSOL monitor/scattering planes include water padding. Output S blocks are referenced to "
            "z=-period/2 and z=+period/2, so cascaded periods represent A+A+A without padding duplication."
        ),
        "only_zero_diffraction_order_assumed": zero_order_only,
        "zero_order_condition": "normal incidence and Lx,Ly < min(lambda0/n_background) for the sampled wavelengths",
        "comsol_version": args.version,
        "cores": args.cores,
        "mesh": args.mesh,
        "mesh_engine": args.mesh_engine,
        "run_mode": "precheck_only" if args.precheck_only else "solve",
    }


def run(args: argparse.Namespace) -> dict:
    ensure_dir(args.output_dir)
    ensure_dir(args.log_path.parent)
    if not args.resume and args.output_csv.exists() and not args.precheck_only:
        args.output_csv.unlink()
    if not args.resume and args.log_path.exists():
        args.log_path.unlink()

    params = make_params(args)
    lambda_um = wavelength_grid_from_args(args)
    positions = single.load_positions(args.positions)
    particles, selection_meta = single.select_unit_cell_particles(positions, params)
    single.save_selected_particles(args.output_dir / "selected_particles_unitcell.csv", particles)

    metadata = build_metadata(args, params, lambda_um, args.output_csv)
    metadata["positions"] = str(args.positions.resolve())
    metadata["template"] = str(args.template.resolve())
    metadata["selection"] = selection_meta
    metadata["selected_particles_csv"] = str((args.output_dir / "selected_particles_unitcell.csv").resolve())
    metadata["warnings"] = []
    save_metadata(args.metadata, metadata)

    if args.precheck_only:
        log_message(args.log_path, "Precheck complete; COMSOL was not started.")
        return metadata

    warnings_list: list[str] = []
    client = single.start_comsol(args.version, args.cores)
    model = None
    try:
        model, selection_entities = single.build_model(
            client,
            particles,
            lambda_um[:1],
            params,
            args,
            warnings_list,
            None,
        )
        metadata["selection_entities"] = selection_entities
        save_metadata(args.metadata, metadata)

        completed = completed_lambdas(args.output_csv) if args.resume else set()
        for point_index, lam_um in enumerate(lambda_um, start=1):
            lam_key = f"{float(lam_um):.12g}"
            if lam_key in completed:
                log_message(args.log_path, f"Skipping lambda={lam_um:.9g} um; already in CSV.")
                continue
            solution = solve_two_port_at_wavelength(model, float(lam_um), params, warnings_list, args.log_path)
            row = row_from_solution(point_index, len(lambda_um), float(lam_um), solution)
            append_row(args.output_csv, row)
            metadata["completed_points"] = point_index
            metadata["last_lambda_um"] = float(lam_um)
            metadata["warnings"] = warnings_list
            save_metadata(args.metadata, metadata)
            log_message(args.log_path, f"Saved lambda={lam_um:.9g} um to {args.output_csv}")

        metadata["mode"] = "solved"
        metadata["completed_points"] = len(list(csv.DictReader(args.output_csv.open(newline="", encoding="utf-8"))))
        metadata["warnings"] = warnings_list
        save_metadata(args.metadata, metadata)
        return metadata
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=single.DEFAULT_POSITIONS)
    parser.add_argument("--template", type=Path, default=single.DEFAULT_TEMPLATE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--log-path", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--version", default="5.6")
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--lambda-list", nargs="*", type=float, default=None)
    parser.add_argument("--lambda-min", type=float, default=1.0)
    parser.add_argument("--lambda-max", type=float, default=1.1)
    parser.add_argument("--points", type=int, default=51)
    parser.add_argument("--mesh", choices=sorted(single.MESH_PRESETS), default="coarse")
    parser.add_argument("--mesh-engine", choices=["physics", "custom"], default="physics")
    parser.add_argument("--radius-um", type=float, default=0.02)
    parser.add_argument("--epsilon-particle", type=float, default=2.56)
    parser.add_argument("--mu-particle", type=float, default=1.0)
    parser.add_argument("--kappa-particle", type=float, default=0.1)
    parser.add_argument("--n-water", type=float, default=1.33)
    parser.add_argument("--lx-um", type=float, default=0.30)
    parser.add_argument("--ly-um", type=float, default=0.30)
    parser.add_argument("--period-um", type=float, default=0.425)
    parser.add_argument("--port-padding-um", type=float, default=0.30)
    parser.add_argument("--z-start-um", type=float, default=0.0)
    parser.add_argument("--precheck-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            metadata = run(args)
        print(json.dumps({"mode": metadata.get("mode", metadata.get("run_mode")), "output_csv": str(args.output_csv)}, indent=2))
    except Exception as exc:
        ensure_dir(args.log_path.parent)
        tb = traceback.format_exc()
        log_message(args.log_path, f"FAILED: {exc}")
        with args.log_path.open("a", encoding="utf-8") as handle:
            handle.write(tb)
        failure_metadata = {
            "script": Path(__file__).name,
            "script_path": str(Path(__file__).resolve()),
            "mode": "failed",
            "error": str(exc),
            "traceback": tb,
            "output_csv": str(args.output_csv),
        }
        save_metadata(args.metadata, failure_metadata)
        raise


if __name__ == "__main__":
    main()
