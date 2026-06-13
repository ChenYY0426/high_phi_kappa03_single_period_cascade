#!/usr/bin/env python3
"""Build and solve a COMSOL unit cell from the BD chiral-particle grating.

The model is intentionally script-first:

* Read the final Brownian-dynamics particle snapshot.
* Select one z-period and a finite x/y supercell, dropping particles that cross
  the unit-cell boundaries.
* Load the previously validated chiral-sphere COMSOL template.
* Replace its geometry with a water block plus the selected chiral spheres.
* Add x/y periodic boundaries and scattering boundaries on padded z faces.
* Solve x/y linear plane-wave excitations, project the zero-order Jones
  matrices, and transform them to LCP/RCP S parameters and Bloch k.

This is a first-principles discrete-particle check.  The Bloch result is
retrieved from single-cell S parameters, not from an eigenfrequency study.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mph
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE = ROOT / "comsol_templates" / "ChiralSphere_20210817.mph"

DEFAULT_POSITIONS = ROOT / "data" / "positions_step_25000.npy"
LEGACY_OUTPUT_DIR = ROOT / "outputs" / "comsol_discrete_grating_sparams"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "comsol_discrete_grating_sparams_fixed_ports"

C0 = 299_792_458.0


@dataclass(frozen=True)
class PhysicalParams:
    radius_um: float = 0.02
    epsilon_particle: float = 2.56
    mu_particle: float = 1.0
    kappa_particle: float = 0.1
    n_water: float = 1.33
    lx_um: float = 0.30
    ly_um: float = 0.30
    period_um: float = 0.425
    port_padding_um: float = 0.30
    z_start_um: float = 0.0


@dataclass(frozen=True)
class MeshPreset:
    hmax_um: float
    hmin_um: float
    hgrad: float
    auto_size: int


MESH_PRESETS = {
    # Optical transmission does not need the tight near-sphere mesh used for
    # Maxwell-stress force integration.  Use "fast" only for smoke tests, keep
    # "coarse" as the default full-band sweep, then compare with "medium"
    # around any interesting spectral feature.
    "fast": MeshPreset(hmax_um=0.090, hmin_um=0.012, hgrad=1.80, auto_size=5),
    "coarse": MeshPreset(hmax_um=0.070, hmin_um=0.010, hgrad=1.65, auto_size=4),
    "medium": MeshPreset(hmax_um=0.045, hmin_um=0.006, hgrad=1.45, auto_size=3),
    "fine": MeshPreset(hmax_um=0.030, hmin_um=0.004, hgrad=1.30, auto_size=2),
}


def as_um(value: float) -> str:
    return f"{value:.12g}[um]"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def warn(warnings_list: list[str], message: str) -> None:
    warnings_list.append(message)
    print(f"WARNING: {message}", file=sys.stderr)


def java_tags(obj) -> list[str]:
    try:
        return [str(x) for x in obj.tags()]
    except Exception:
        return []


def set_if_present(java_obj, prop: str, value, warnings_list: list[str] | None = None) -> bool:
    try:
        java_obj.set(prop, value)
        return True
    except Exception as exc:
        if warnings_list is not None:
            warn(warnings_list, f"Could not set {prop} on {java_obj}: {exc}")
        return False


def remove_if_present(container, tag: str) -> None:
    try:
        container.remove(tag)
    except Exception:
        pass


def load_positions(path: Path) -> np.ndarray:
    positions = np.load(path)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"Expected positions with shape (N, 3), got {positions.shape}")
    return np.asarray(positions, dtype=float)


def select_unit_cell_particles(
    positions_um: np.ndarray, params: PhysicalParams
) -> tuple[np.ndarray, dict[str, float | int]]:
    z0 = params.z_start_um
    z1 = z0 + params.period_um
    half_x = 0.5 * params.lx_um
    half_y = 0.5 * params.ly_um
    in_z_cell = (positions_um[:, 2] >= z0) & (positions_um[:, 2] < z1)
    in_xy_cell = (np.abs(positions_um[:, 0]) < half_x) & (np.abs(positions_um[:, 1]) < half_y)
    in_cell = in_z_cell & in_xy_cell
    candidates = positions_um[in_cell].copy()

    margin = params.radius_um
    keep = (
        (candidates[:, 2] - z0 >= margin)
        & (z1 - candidates[:, 2] >= margin)
        & (half_x - np.abs(candidates[:, 0]) >= margin)
        & (half_y - np.abs(candidates[:, 1]) >= margin)
    )
    selected = candidates[keep].copy()
    dropped = candidates[~keep].copy()

    selected[:, 2] -= z0 + 0.5 * params.period_um

    sphere_volume = 4.0 / 3.0 * math.pi * params.radius_um**3
    cell_volume = params.lx_um * params.ly_um * params.period_um
    metadata = {
        "input_particle_count": int(len(positions_um)),
        "z_candidate_count": int(np.count_nonzero(in_z_cell)),
        "xy_center_candidate_count": int(np.count_nonzero(in_xy_cell)),
        "candidate_count": int(len(candidates)),
        "selected_count": int(len(selected)),
        "dropped_boundary_crossing_count": int(len(dropped)),
        "selected_phi_estimate": float(len(selected) * sphere_volume / cell_volume),
        "x_input_min_um": float(-half_x),
        "x_input_max_um": float(half_x),
        "y_input_min_um": float(-half_y),
        "y_input_max_um": float(half_y),
        "z_input_min_um": float(z0),
        "z_input_max_um": float(z1),
        "x_selected_min_um": float(selected[:, 0].min()) if len(selected) else float("nan"),
        "x_selected_max_um": float(selected[:, 0].max()) if len(selected) else float("nan"),
        "y_selected_min_um": float(selected[:, 1].min()) if len(selected) else float("nan"),
        "y_selected_max_um": float(selected[:, 1].max()) if len(selected) else float("nan"),
        "z_centered_min_um": float(selected[:, 2].min()) if len(selected) else float("nan"),
        "z_centered_max_um": float(selected[:, 2].max()) if len(selected) else float("nan"),
    }
    return selected, metadata


def save_selected_particles(path: Path, particles_um: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "x_um", "y_um", "z_centered_um"])
        for i, row in enumerate(particles_um, start=1):
            writer.writerow([i, f"{row[0]:.16g}", f"{row[1]:.16g}", f"{row[2]:.16g}"])


def wavelength_grid(lambda_min_um: float, lambda_max_um: float, points: int) -> np.ndarray:
    if points < 2:
        raise ValueError("--points must be at least 2")
    if lambda_min_um <= 0 or lambda_max_um <= 0 or lambda_max_um <= lambda_min_um:
        raise ValueError("Require 0 < lambda_min < lambda_max")
    return np.linspace(lambda_min_um, lambda_max_um, points)


def frequency_grid_hz(lambda_um: np.ndarray) -> np.ndarray:
    return C0 / (lambda_um * 1e-6)


def start_comsol(version: str, cores: int):
    mph.option("session", "client-server")
    return mph.start(cores=cores, version=version)


def validate_template(model, warnings_list: list[str]) -> None:
    required = [
        ("component", "comp1"),
        ("geometry", "geom1"),
        ("physics", "emw"),
        ("material", "mat1"),
        ("material", "mat3"),
        ("study", "std1"),
    ]
    java = model.java
    comp = java.component("comp1")
    for kind, tag in required:
        try:
            if kind == "component":
                java.component(tag)
            elif kind == "geometry":
                comp.geom(tag)
            elif kind == "physics":
                comp.physics(tag)
            elif kind == "material":
                comp.material(tag)
            elif kind == "study":
                java.study(tag)
        except Exception as exc:
            raise RuntimeError(f"Template is missing {kind} {tag}: {exc}") from exc

    emw_features = java_tags(comp.physics("emw").feature())
    if "wee2" not in emw_features:
        raise RuntimeError("Template is missing emw/wee2, the chiral particle wave equation.")
    if "wee1" not in emw_features:
        raise RuntimeError("Template is missing emw/wee1, the background wave equation.")
    try:
        model.parameter("kappaP")
    except Exception:
        warn(warnings_list, "Template parameter kappaP was not readable.")


def clear_geometry(geom) -> None:
    for tag in list(java_tags(geom.feature())):
        remove_if_present(geom.feature(), tag)


def clear_component_selections(comp, prefixes: Iterable[str]) -> None:
    for tag in list(java_tags(comp.selection())):
        if any(tag.startswith(prefix) for prefix in prefixes):
            remove_if_present(comp.selection(), tag)


def build_geometry(model, particles_um: np.ndarray, params: PhysicalParams) -> None:
    comp = model.java.component("comp1")
    geom = comp.geom("geom1")
    geom.lengthUnit("um")
    clear_geometry(geom)

    geom.feature().create("blk_cell", "Block")
    block = geom.feature("blk_cell")
    block.set("base", "center")
    total_z_um = params.period_um + 2.0 * params.port_padding_um
    block.set("size", [f"{params.lx_um:.12g}", f"{params.ly_um:.12g}", f"{total_z_um:.12g}"])

    for i, (x_um, y_um, z_um) in enumerate(particles_um, start=1):
        tag = f"sph{i:04d}"
        geom.feature().create(tag, "Sphere")
        sph = geom.feature(tag)
        sph.set("r", f"{params.radius_um:.12g}")
        sph.set("pos", [f"{x_um:.12g}", f"{y_um:.12g}", f"{z_um:.12g}"])

    geom.run()


def create_coordinate_selections(model, particles_um: np.ndarray, params: PhysicalParams) -> dict[str, list[int]]:
    comp = model.java.component("comp1")
    clear_component_selections(comp, ["sel_", "ball_", "particle_domains", "background_probe"])

    half_x = 0.5 * params.lx_um
    half_y = 0.5 * params.ly_um
    half_z = 0.5 * params.period_um + params.port_padding_um
    tol = 1e-6

    face_specs = {
        "sel_xneg": (-half_x - tol, -half_x + tol, -math.inf, math.inf, -math.inf, math.inf),
        "sel_xpos": (half_x - tol, half_x + tol, -math.inf, math.inf, -math.inf, math.inf),
        "sel_yneg": (-math.inf, math.inf, -half_y - tol, -half_y + tol, -math.inf, math.inf),
        "sel_ypos": (-math.inf, math.inf, half_y - tol, half_y + tol, -math.inf, math.inf),
        "sel_zneg": (-math.inf, math.inf, -math.inf, math.inf, -half_z - tol, -half_z + tol),
        "sel_zpos": (-math.inf, math.inf, -math.inf, math.inf, half_z - tol, half_z + tol),
    }
    for tag, limits in face_specs.items():
        comp.selection().create(tag, "Box")
        sel = comp.selection(tag)
        sel.set("entitydim", "2")
        sel.set("condition", "inside")
        for prop, value in zip(["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"], limits):
            sel.set(prop, "-Inf" if value == -math.inf else "Inf" if value == math.inf else f"{value:.12g}")

    if len(particles_um) == 0:
        comp.selection().create("particle_domains", "Box")
        pd = comp.selection("particle_domains")
        pd.set("entitydim", "3")
        pd.set("condition", "inside")
        pd.set("xmin", "1")
        pd.set("xmax", "0")
        pd.set("ymin", "1")
        pd.set("ymax", "0")
        pd.set("zmin", "1")
        pd.set("zmax", "0")
    else:
        ball_tags = []
        for i, (x_um, y_um, z_um) in enumerate(particles_um, start=1):
            tag = f"ball_{i:04d}"
            ball_tags.append(tag)
            comp.selection().create(tag, "Ball")
            sel = comp.selection(tag)
            sel.set("entitydim", "3")
            sel.set("condition", "intersects")
            sel.set("posx", f"{x_um:.12g}")
            sel.set("posy", f"{y_um:.12g}")
            sel.set("posz", f"{z_um:.12g}")
            sel.set("r", f"{1.05 * params.radius_um:.12g}")

        comp.selection().create("sel_particle_union_raw", "Union")
        raw = comp.selection("sel_particle_union_raw")
        raw.set("entitydim", "3")
        raw.set("input", ball_tags)

        comp.selection().create("background_probe", "Ball")
        bg = comp.selection("background_probe")
        bg.set("entitydim", "3")
        bg.set("condition", "intersects")
        bg.set("posx", f"{0.45 * params.lx_um:.12g}")
        bg.set("posy", f"{0.45 * params.ly_um:.12g}")
        bg.set("posz", "0")
        bg.set("r", f"{0.01 * min(params.lx_um, params.ly_um):.12g}")

        comp.selection().create("particle_domains", "Difference")
        pd = comp.selection("particle_domains")
        pd.set("entitydim", "3")
        pd.set("add", ["sel_particle_union_raw"])
        pd.set("subtract", ["background_probe"])

    entities = {}
    for tag in ["sel_xneg", "sel_xpos", "sel_yneg", "sel_ypos", "sel_zneg", "sel_zpos", "particle_domains"]:
        entities[tag] = [int(x) for x in comp.selection(tag).entities()]
    return entities


def configure_parameters(model, params: PhysicalParams, kappa_override: float | None = None) -> None:
    kappa = params.kappa_particle if kappa_override is None else kappa_override
    values = {
        "lam": "1064",
        "nbkg": f"{params.n_water:.12g}",
        "epsilonr": "nbkg^2",
        "mulr": "1",
        "nP": f"sqrt({params.epsilon_particle:.12g})",
        "kappaP": f"{kappa:.12g}",
        "rs": as_um(params.radius_um),
        "spherePz": "0[um]",
        "inten": "1[W/m^2]",
        "Lx_cell": as_um(params.lx_um),
        "Ly_cell": as_um(params.ly_um),
        "Lambda_cell": as_um(params.period_um),
    }
    for name, value in values.items():
        model.parameter(name, value)


def configure_materials_and_physics(model, warnings_list: list[str]) -> None:
    comp = model.java.component("comp1")
    emw = comp.physics("emw")

    for tag in ["pec1", "port1", "port2", "port3", "port4", "sctr1"]:
        remove_if_present(emw.feature(), tag)

    set_if_present(emw.prop("BackgroundField"), "SolveFor", "scatteredField", warnings_list)
    set_if_present(emw.prop("BackgroundField"), "Eb", ["0", "0", "0"], warnings_list)

    mat1 = comp.material("mat1")
    mat3 = comp.material("mat3")
    mat1.label("Background")
    mat3.label("ParticleSphere")
    try:
        mat1.selection().all()
    except Exception as exc:
        warn(warnings_list, f"Could not assign background material to all domains: {exc}")
    try:
        mat3.selection().named("particle_domains")
    except Exception:
        try:
            mat3.selection().set(comp.selection("particle_domains").entities())
        except Exception as exc:
            warn(warnings_list, f"Could not assign particle material selection: {exc}")

    try:
        mat1.propertyGroup("def").set("relpermittivity", ["nbkg^2"])
        mat1.propertyGroup("def").set("relpermeability", ["1"])
        mat1.propertyGroup("def").set("electricconductivity", ["0"])
    except Exception as exc:
        warn(warnings_list, f"Could not set background material properties: {exc}")
    try:
        mat3.propertyGroup("def").set("relpermittivity", ["nP^2"])
        mat3.propertyGroup("def").set("relpermeability", ["1"])
        mat3.propertyGroup("def").set("electricconductivity", ["0"])
    except Exception as exc:
        warn(warnings_list, f"Could not set particle material properties: {exc}")

    try:
        emw.feature("wee1").selection().all()
    except Exception as exc:
        warn(warnings_list, f"Could not assign wee1 to all domains: {exc}")
    try:
        emw.feature("wee2").selection().named("particle_domains")
    except Exception:
        try:
            emw.feature("wee2").selection().set(comp.selection("particle_domains").entities())
        except Exception as exc:
            warn(warnings_list, f"Could not assign chiral wee2 to particle domains: {exc}")


def create_or_replace_feature(container, tag: str, feature_type: str, dim: int | None = None):
    remove_if_present(container, tag)
    if dim is None:
        container.create(tag, feature_type)
    else:
        container.create(tag, feature_type, dim)
    try:
        return container(tag)
    except TypeError:
        # COMSOL feature-list clients are not callable through JPype.  Keep
        # this helper for geometry-like containers, but physics features are
        # retrieved from their parent explicitly in the callers below.
        return None


def configure_periodic_boundaries(model, warnings_list: list[str]) -> None:
    comp = model.java.component("comp1")
    emw = comp.physics("emw")

    pairs = [("per_x", ["sel_xneg", "sel_xpos"]), ("per_y", ["sel_yneg", "sel_ypos"])]
    for tag, sels in pairs:
        remove_if_present(emw.feature(), tag)
        emw.feature().create(tag, "PeriodicCondition", 2)
        feature = emw.feature(tag)
        try:
            feature.selection().set([int(x) for sel in sels for x in comp.selection(sel).entities()])
        except Exception as exc:
            warn(warnings_list, f"Could not set periodic boundary selection for {tag}: {exc}")
        set_if_present(feature, "PeriodicType", "Continuity", warnings_list)
        set_if_present(feature, "Floquet_source", "UserDefined", None)
        set_if_present(feature, "kFloquet", ["0", "0", "0"], None)


def configure_scattering_boundaries(model, warnings_list: list[str]) -> None:
    comp = model.java.component("comp1")
    emw = comp.physics("emw")
    for tag in ["port1", "port2", "port3", "port4"]:
        remove_if_present(emw.feature(), tag)
    remove_if_present(emw.feature(), "sctr1")

    emw.feature().create("sctr1", "Scattering", 2)
    feature = emw.feature("sctr1")
    try:
        feature.selection().set([int(x) for sel in ["sel_zneg", "sel_zpos"] for x in comp.selection(sel).entities()])
    except Exception as exc:
        warn(warnings_list, f"Could not set scattering boundary selection: {exc}")
    set_if_present(feature, "WaveType", "PlaneWave", warnings_list)


def configure_background_excitation(model, excitation: str, warnings_list: list[str]) -> None:
    emw = model.java.component("comp1").physics("emw")
    phase = "exp(-j*emw.k0*nbkg*z)"
    if excitation == "X":
        eb = [phase, "0", "0"]
    elif excitation == "Y":
        eb = ["0", phase, "0"]
    else:
        raise ValueError(f"Unsupported excitation {excitation!r}")
    set_if_present(emw.prop("BackgroundField"), "SolveFor", "scatteredField", warnings_list)
    set_if_present(emw.prop("BackgroundField"), "Eb", eb, warnings_list)


def configure_projection_couplings(model, warnings_list: list[str]) -> None:
    comp = model.java.component("comp1")
    for tag in ["int_zneg", "int_zpos"]:
        remove_if_present(comp.cpl(), tag)
    for tag, selection in [("int_zneg", "sel_zneg"), ("int_zpos", "sel_zpos")]:
        comp.cpl().create(tag, "Integration")
        cpl = comp.cpl(tag)
        try:
            cpl.selection().named(selection)
        except Exception as exc:
            warn(warnings_list, f"Could not set integration coupling {tag}: {exc}")


def configure_study(model, lambda_um: np.ndarray, warnings_list: list[str]) -> None:
    java = model.java
    study = java.study("std1")
    if "param" in java_tags(study.feature()):
        remove_if_present(study.feature(), "param")
    if "freq" not in java_tags(study.feature()):
        study.feature().create("freq", "Frequency")
    freq = study.feature("freq")
    freqs = frequency_grid_hz(lambda_um)
    plist = " ".join(f"{f:.12g}" for f in freqs)
    set_if_present(freq, "plist", plist, warnings_list)
    set_if_present(freq, "punit", "Hz", None)
    set_if_present(freq, "usefrequnit", "on", None)


def configure_mesh(model, mesh_name: str, mesh_engine: str, warnings_list: list[str]) -> None:
    preset = MESH_PRESETS[mesh_name]
    comp = model.java.component("comp1")
    if "mesh1" not in java_tags(comp.mesh()):
        comp.mesh().create("mesh1")
    mesh = comp.mesh("mesh1")

    if mesh_engine == "physics":
        for tag in list(java_tags(mesh.feature())):
            remove_if_present(mesh.feature(), tag)
        try:
            mesh.automatic(True)
            mesh.autoMeshSize(int(preset.auto_size))
        except Exception as exc:
            raise RuntimeError(f"Could not configure physics-controlled mesh: {exc}") from exc
        return

    if mesh_engine != "custom":
        raise ValueError(f"Unsupported mesh engine {mesh_engine!r}")

    try:
        mesh.automatic(False)
    except Exception:
        pass
    for tag in list(java_tags(mesh.feature())):
        if tag != "size":
            remove_if_present(mesh.feature(), tag)
    if "size" not in java_tags(mesh.feature()):
        mesh.feature().create("size", "Size")
    size = mesh.feature("size")
    for prop, value in {
        "custom": "on",
        "hmaxactive": "on",
        "hminactive": "on",
        "hgradactive": "on",
        "hmax": f"{preset.hmax_um:.12g}",
        "hmin": f"{preset.hmin_um:.12g}",
        "hgrad": f"{preset.hgrad:.12g}",
    }.items():
        set_if_present(size, prop, value, None)
    remove_if_present(mesh.feature(), "ftet1")
    mesh.feature().create("ftet1", "FreeTet")
    try:
        mesh.run()
    except Exception as exc:
        warn(warnings_list, f"Mesh generation failed at configure time: {exc}")
        raise


def safe_evaluate(model, expression: str, dataset: str, warnings_list: list[str]) -> np.ndarray:
    try:
        value = model.evaluate(expression, dataset=dataset)
        return np.asarray(value, dtype=complex).reshape(-1)
    except Exception as exc:
        warn(warnings_list, f"Could not evaluate {expression}: {exc}")
        return np.full(0, np.nan + 1j * np.nan, dtype=complex)


def align_result_length(values: np.ndarray, count: int) -> np.ndarray:
    if len(values) == count:
        return values
    if len(values) == 1 and count > 1:
        return np.repeat(values, count)
    out = np.full(count, np.nan + 1j * np.nan, dtype=complex)
    out[: min(count, len(values))] = values[: min(count, len(values))]
    return out


def average_field(model, expression: str, coupling: str, warnings_list: list[str]) -> complex:
    values = safe_evaluate(model, f"{coupling}({expression})/{coupling}(1)", "Study 1//Solution 1", warnings_list)
    return complex(values[0]) if len(values) else np.nan + 1j * np.nan


def solve_linear_excitation(
    model,
    excitation: str,
    lam_um: float,
    params: PhysicalParams,
    warnings_list: list[str],
) -> dict[str, np.ndarray]:
    configure_background_excitation(model, excitation, warnings_list)
    print(f"Solving {excitation} linear excitation...", flush=True)
    t0 = time.time()
    model.solve()
    elapsed_min = (time.time() - t0) / 60.0
    print(f"Solved {excitation} linear excitation in {elapsed_min:.2f} min", flush=True)

    k_bg = 2.0 * math.pi * params.n_water / lam_um
    z_in = -(0.5 * params.period_um + params.port_padding_um)
    z_out = 0.5 * params.period_um + params.port_padding_um
    fwd_phase_in = np.exp(-1j * k_bg * z_in)
    fwd_phase_out = np.exp(-1j * k_bg * z_out)
    back_phase_in = np.exp(1j * k_bg * z_in)

    esc_out = np.array(
        [
            average_field(model, "emw.Ex", "int_zpos", warnings_list),
            average_field(model, "emw.Ey", "int_zpos", warnings_list),
        ],
        dtype=complex,
    )
    esc_in = np.array(
        [
            average_field(model, "emw.Ex", "int_zneg", warnings_list),
            average_field(model, "emw.Ey", "int_zneg", warnings_list),
        ],
        dtype=complex,
    )

    incident = np.array([1.0 + 0j, 0.0 + 0j], dtype=complex) if excitation == "X" else np.array([0.0 + 0j, 1.0 + 0j], dtype=complex)
    phase_cell = np.exp(-1j * k_bg * params.period_um)
    # In this template emw.Ex/Ey evaluate to total fields even in scattered
    # field formulation. Project the zero diffraction order and subtract the
    # known incident plane wave on the input side to isolate reflection.
    t_col = (esc_out / fwd_phase_out) * phase_cell
    r_col = ((esc_in - incident * fwd_phase_in) / back_phase_in) * phase_cell
    return {"t_col": t_col, "r_col": r_col, "elapsed_min": elapsed_min}


def compute_outputs_from_linear(
    lambda_um: np.ndarray,
    x_s: dict[str, np.ndarray],
    y_s: dict[str, np.ndarray],
    period_um: float,
):
    n = len(lambda_um)
    s_ll = np.full(n, np.nan + 1j * np.nan, dtype=complex)
    s_rl = np.full(n, np.nan + 1j * np.nan, dtype=complex)
    s_rr = np.full(n, np.nan + 1j * np.nan, dtype=complex)
    s_lr = np.full(n, np.nan + 1j * np.nan, dtype=complex)
    r_ll = np.full(n, np.nan + 1j * np.nan, dtype=complex)
    r_rl = np.full(n, np.nan + 1j * np.nan, dtype=complex)
    r_rr = np.full(n, np.nan + 1j * np.nan, dtype=complex)
    r_lr = np.full(n, np.nan + 1j * np.nan, dtype=complex)

    circ = np.array([[1.0, 1.0], [1j, -1j]], dtype=complex) / np.sqrt(2.0)
    circ_inv = circ.conj().T
    for i in range(n):
        t_linear = np.column_stack([x_s["t_col"][i], y_s["t_col"][i]])
        r_linear = np.column_stack([x_s["r_col"][i], y_s["r_col"][i]])
        t_circ = circ_inv @ t_linear @ circ
        r_circ = circ_inv @ r_linear @ circ
        s_ll[i] = t_circ[0, 0]
        s_rl[i] = t_circ[1, 0]
        s_lr[i] = t_circ[0, 1]
        s_rr[i] = t_circ[1, 1]
        r_ll[i] = r_circ[0, 0]
        r_rl[i] = r_circ[1, 0]
        r_lr[i] = r_circ[0, 1]
        r_rr[i] = r_circ[1, 1]

    t_l = np.abs(s_ll) ** 2 + np.abs(s_rl) ** 2
    t_r = np.abs(s_rr) ** 2 + np.abs(s_lr) ** 2
    refl_l = np.abs(r_ll) ** 2 + np.abs(r_rl) ** 2
    refl_r = np.abs(r_rr) ** 2 + np.abs(r_lr) ** 2

    k_l = bloch_k_from_s(s11=r_ll, s21=s_ll, period_um=period_um)
    k_r = bloch_k_from_s(s11=r_rr, s21=s_rr, period_um=period_um)

    return {
        "S_LL": s_ll,
        "S_RL": s_rl,
        "S_RR": s_rr,
        "S_LR": s_lr,
        "R_LL_amp": r_ll,
        "R_RL_amp": r_rl,
        "R_RR_amp": r_rr,
        "R_LR_amp": r_lr,
        "T_L": t_l.real,
        "T_R": t_r.real,
        "R_L": refl_l.real,
        "R_R": refl_r.real,
        "CD_T": (t_l - t_r).real,
        "CD_R": (refl_l - refl_r).real,
        "K_L": k_l,
        "K_R": k_r,
    }


def bloch_k_from_s(s11: np.ndarray, s21: np.ndarray, period_um: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        arg = (1.0 - s11 * s11 + s21 * s21) / (2.0 * s21)
        return np.arccos(arg) / period_um


def complex_to_str(value: complex) -> str:
    if not np.isfinite(value.real) or not np.isfinite(value.imag):
        return ""
    sign = "+" if value.imag >= 0 else "-"
    return f"{value.real:.16g}{sign}{abs(value.imag):.16g}j"


SPARAM_FIELDS = [
    "point_index",
    "point_count",
    "lambda_um",
    "freq_Hz",
    "T_L",
    "T_R",
    "R_L",
    "R_R",
    "CD_T",
    "CD_R",
    "S_LL",
    "S_RL",
    "S_RR",
    "S_LR",
    "K_L_real",
    "K_L_imag",
    "K_R_real",
    "K_R_imag",
    "elapsed_X_min",
    "elapsed_Y_min",
]


def output_row(
    lambda_um: np.ndarray,
    outputs: dict[str, np.ndarray],
    index: int,
    count: int,
    elapsed_x_min: float = float("nan"),
    elapsed_y_min: float = float("nan"),
) -> dict[str, str]:
    freq_hz = frequency_grid_hz(lambda_um)
    i = 0
    return {
        "point_index": str(index),
        "point_count": str(count),
        "lambda_um": f"{lambda_um[i]:.16g}",
        "freq_Hz": f"{freq_hz[i]:.16g}",
        "T_L": f"{outputs['T_L'][i]:.16g}",
        "T_R": f"{outputs['T_R'][i]:.16g}",
        "R_L": f"{outputs['R_L'][i]:.16g}",
        "R_R": f"{outputs['R_R'][i]:.16g}",
        "CD_T": f"{outputs['CD_T'][i]:.16g}",
        "CD_R": f"{outputs['CD_R'][i]:.16g}",
        "S_LL": complex_to_str(outputs["S_LL"][i]),
        "S_RL": complex_to_str(outputs["S_RL"][i]),
        "S_RR": complex_to_str(outputs["S_RR"][i]),
        "S_LR": complex_to_str(outputs["S_LR"][i]),
        "K_L_real": f"{outputs['K_L'][i].real:.16g}",
        "K_L_imag": f"{outputs['K_L'][i].imag:.16g}",
        "K_R_real": f"{outputs['K_R'][i].real:.16g}",
        "K_R_imag": f"{outputs['K_R'][i].imag:.16g}",
        "elapsed_X_min": f"{elapsed_x_min:.16g}",
        "elapsed_Y_min": f"{elapsed_y_min:.16g}",
    }


def append_sparams_row(path: Path, row: dict[str, str]) -> None:
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SPARAM_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def append_bloch_row(path: Path, row: dict[str, str]) -> None:
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["lambda_um", "K_L_real_1_per_um", "K_L_imag_1_per_um", "K_R_real_1_per_um", "K_R_imag_1_per_um"])
        writer.writerow([row["lambda_um"], row["K_L_real"], row["K_L_imag"], row["K_R_real"], row["K_R_imag"]])


def save_sparams_csv(path: Path, lambda_um: np.ndarray, outputs: dict[str, np.ndarray]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SPARAM_FIELDS)
        writer.writeheader()
        for i in range(len(lambda_um)):
            row = output_row(lambda_um[i : i + 1], {k: v[i : i + 1] for k, v in outputs.items()}, i + 1, len(lambda_um))
            writer.writerow(row)


def save_bloch_csv(path: Path, lambda_um: np.ndarray, outputs: dict[str, np.ndarray]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["lambda_um", "K_L_real_1_per_um", "K_L_imag_1_per_um", "K_R_real_1_per_um", "K_R_imag_1_per_um"])
        for i in range(len(lambda_um)):
            writer.writerow(
                [
                    f"{lambda_um[i]:.16g}",
                    f"{outputs['K_L'][i].real:.16g}",
                    f"{outputs['K_L'][i].imag:.16g}",
                    f"{outputs['K_R'][i].real:.16g}",
                    f"{outputs['K_R'][i].imag:.16g}",
                ]
            )


def float_or_nan(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def complex_or_nan(value: str) -> complex:
    if not value:
        return np.nan + 1j * np.nan
    try:
        return complex(value)
    except ValueError:
        return np.nan + 1j * np.nan


def completed_lambdas_from_csv(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open("r", newline="", encoding="utf-8") as handle:
        return {f"{float_or_nan(row.get('lambda_um', '')):.12g}" for row in csv.DictReader(handle)}


def load_outputs_from_sparams_csv(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: float_or_nan(row.get("lambda_um", "")))
    lambda_um = np.array([float_or_nan(row.get("lambda_um", "")) for row in rows], dtype=float)
    outputs = {
        "S_LL": np.array([complex_or_nan(row.get("S_LL", "")) for row in rows], dtype=complex),
        "S_RL": np.array([complex_or_nan(row.get("S_RL", "")) for row in rows], dtype=complex),
        "S_RR": np.array([complex_or_nan(row.get("S_RR", "")) for row in rows], dtype=complex),
        "S_LR": np.array([complex_or_nan(row.get("S_LR", "")) for row in rows], dtype=complex),
        "T_L": np.array([float_or_nan(row.get("T_L", "")) for row in rows], dtype=float),
        "T_R": np.array([float_or_nan(row.get("T_R", "")) for row in rows], dtype=float),
        "R_L": np.array([float_or_nan(row.get("R_L", "")) for row in rows], dtype=float),
        "R_R": np.array([float_or_nan(row.get("R_R", "")) for row in rows], dtype=float),
        "CD_T": np.array([float_or_nan(row.get("CD_T", "")) for row in rows], dtype=float),
        "CD_R": np.array([float_or_nan(row.get("CD_R", "")) for row in rows], dtype=float),
        "K_L": np.array(
            [complex(float_or_nan(row.get("K_L_real", "")), float_or_nan(row.get("K_L_imag", ""))) for row in rows],
            dtype=complex,
        ),
        "K_R": np.array(
            [complex(float_or_nan(row.get("K_R_real", "")), float_or_nan(row.get("K_R_imag", ""))) for row in rows],
            dtype=complex,
        ),
    }
    return lambda_um, outputs


def plot_transmission(path: Path, lambda_um: np.ndarray, outputs: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True)
    axes[0].plot(lambda_um, outputs["T_L"], label="T LCP", color="#2563eb")
    axes[0].plot(lambda_um, outputs["T_R"], label="T RCP", color="#dc2626")
    axes[0].plot(lambda_um, outputs["R_L"], label="R LCP", color="#2563eb", ls="--")
    axes[0].plot(lambda_um, outputs["R_R"], label="R RCP", color="#dc2626", ls="--")
    axes[0].set_ylabel("power")
    axes[0].legend(frameon=False, ncol=2)
    axes[0].grid(alpha=0.25)

    axes[1].plot(lambda_um, outputs["CD_T"], label="T_L - T_R", color="#111827")
    axes[1].plot(lambda_um, outputs["CD_R"], label="R_L - R_R", color="#6b7280", ls="--")
    axes[1].axhline(0, color="0.5", lw=0.8)
    axes[1].set_xlabel("vacuum wavelength (um)")
    axes[1].set_ylabel("circular difference")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_bloch(path: Path, lambda_um: np.ndarray, outputs: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True)
    axes[0].plot(lambda_um, outputs["K_L"].real, label="Re K LCP", color="#2563eb")
    axes[0].plot(lambda_um, outputs["K_R"].real, label="Re K RCP", color="#dc2626")
    axes[0].set_ylabel("Re K (1/um)")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25)

    axes[1].plot(lambda_um, np.abs(outputs["K_L"].imag), label="|Im K| LCP", color="#2563eb")
    axes[1].plot(lambda_um, np.abs(outputs["K_R"].imag), label="|Im K| RCP", color="#dc2626")
    axes[1].set_xlabel("vacuum wavelength (um)")
    axes[1].set_ylabel("|Im K| (1/um)")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def save_metadata(path: Path, metadata: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)


def mark_legacy_outputs_invalid() -> None:
    if not LEGACY_OUTPUT_DIR.exists():
        return
    note = (
        "INVALID RESULTS\n"
        "===============\n\n"
        "The S-parameter CSV files and PNG plots in this legacy output directory\n"
        "were generated with a degenerate circular multi-port setup. An empty-water\n"
        "sanity check produced large artificial reflection/circular dichroism, so\n"
        "these results must not be used for manuscript analysis.\n\n"
        "Use outputs/comsol_discrete_grating_sparams_fixed_ports instead.\n"
    )
    (LEGACY_OUTPUT_DIR / "INVALID_PORT_RESULTS.txt").write_text(note, encoding="utf-8")


def port_validation_metrics(outputs: dict[str, np.ndarray]) -> dict[str, float | bool]:
    max_r = float(np.nanmax([np.nanmax(outputs["R_L"]), np.nanmax(outputs["R_R"])]))
    max_t_err = float(
        np.nanmax(
            [
                np.nanmax(np.abs(outputs["T_L"] - 1.0)),
                np.nanmax(np.abs(outputs["T_R"] - 1.0)),
            ]
        )
    )
    max_cd = float(np.nanmax(np.abs(outputs["CD_T"])))
    passed = bool(max_r < 1e-4 and max_t_err < 1e-4 and max_cd < 1e-4)
    return {
        "port_validation_passed": passed,
        "empty_water_max_R": max_r,
        "empty_water_max_abs_T_minus_1": max_t_err,
        "empty_water_max_abs_CD_T": max_cd,
    }


def solve_one_wavelength(
    model,
    lam_um: float,
    point_index: int,
    point_count: int,
    params: PhysicalParams,
    warnings_list: list[str],
) -> tuple[dict[str, str], dict[str, np.ndarray], float, float]:
    one_lambda = np.array([lam_um], dtype=float)
    configure_study(model, one_lambda, warnings_list)
    print(f"Wavelength {point_index}/{point_count}: lambda0={lam_um:.6g} um", flush=True)

    x_s = solve_linear_excitation(model, "X", lam_um, params, warnings_list)
    y_s = solve_linear_excitation(model, "Y", lam_um, params, warnings_list)
    outputs_one = compute_outputs_from_linear(
        one_lambda,
        {"t_col": np.array([x_s["t_col"]], dtype=complex), "r_col": np.array([x_s["r_col"]], dtype=complex)},
        {"t_col": np.array([y_s["t_col"]], dtype=complex), "r_col": np.array([y_s["r_col"]], dtype=complex)},
        params.period_um,
    )
    row = output_row(one_lambda, outputs_one, point_index, point_count, x_s["elapsed_min"], y_s["elapsed_min"])
    return row, outputs_one, float(x_s["elapsed_min"]), float(y_s["elapsed_min"])


def validate_empty_water_ports(client, params: PhysicalParams, args, warnings_list: list[str]) -> dict[str, float | bool]:
    validation_lambda = np.array([args.lambda_min, 0.5 * (args.lambda_min + args.lambda_max), args.lambda_max], dtype=float)
    model = None
    try:
        model, _ = build_model(client, np.empty((0, 3), dtype=float), validation_lambda[:1], params, args, warnings_list, None)
        rows_outputs = []
        for index, lam_um in enumerate(validation_lambda, start=1):
            _, outputs_one, _, _ = solve_one_wavelength(model, float(lam_um), index, len(validation_lambda), params, warnings_list)
            rows_outputs.append(outputs_one)
        outputs = {
            key: np.concatenate([item[key] for item in rows_outputs])
            for key in rows_outputs[0]
        }
        return port_validation_metrics(outputs)
    finally:
        if model is not None:
            try:
                client.remove(model)
            except Exception:
                pass


def build_model(
    client,
    particles_um: np.ndarray,
    lambda_um: np.ndarray,
    params: PhysicalParams,
    args,
    warnings_list: list[str],
    kappa_override: float | None = None,
):
    model = client.load(args.template)
    validate_template(model, warnings_list)
    configure_parameters(model, params, kappa_override=kappa_override)
    build_geometry(model, particles_um, params)
    selection_entities = create_coordinate_selections(model, particles_um, params)
    configure_materials_and_physics(model, warnings_list)
    configure_periodic_boundaries(model, warnings_list)
    configure_scattering_boundaries(model, warnings_list)
    configure_projection_couplings(model, warnings_list)
    configure_study(model, lambda_um, warnings_list)
    configure_mesh(model, args.mesh, args.mesh_engine, warnings_list)
    return model, selection_entities


def run_pipeline(args) -> dict:
    warnings_list: list[str] = []
    params = PhysicalParams(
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
    ensure_dir(args.output_dir)
    mark_legacy_outputs_invalid()

    positions = load_positions(args.positions)
    particles, selection_meta = select_unit_cell_particles(positions, params)
    if len(particles) == 0:
        raise RuntimeError("No particles selected for the unit cell.")
    save_selected_particles(args.output_dir / "selected_particles_unitcell.csv", particles)

    lambda_um = wavelength_grid(args.lambda_min, args.lambda_max, args.points)
    metadata = {
        "script": Path(__file__).name,
        "created_at_unix": time.time(),
        "positions": str(args.positions),
        "template": str(args.template),
        "output_dir": str(args.output_dir),
        "physical_params": asdict(params),
        "lambda_min_um": args.lambda_min,
        "lambda_max_um": args.lambda_max,
        "points": args.points,
        "mesh": args.mesh,
        "mesh_engine": args.mesh_engine,
        "mesh_auto_size": MESH_PRESETS[args.mesh].auto_size if args.mesh_engine == "physics" else None,
        "comsol_version": args.version,
        "cores": args.cores,
        "jones_vectors": {
            "note": "COMSOL solves X/Y linear incident plane waves; L/R are obtained by Jones-basis transform in post-processing.",
            "L": "(x + i y)/sqrt(2)",
            "R": "(x - i y)/sqrt(2)",
            "reflection_basis": "same lab-frame x/y circular basis is used for reflected fields; helicity labels are not flipped automatically.",
        },
        "selection": selection_meta,
        "warnings": warnings_list,
    }

    if args.precheck_only:
        metadata["mode"] = "precheck_only"
        save_metadata(args.output_dir / "run_metadata.json", metadata)
        return metadata

    sparams_path = args.output_dir / "sparams_lcp_rcp.csv"
    bloch_path = args.output_dir / "bloch_k_from_sparams.csv"
    progress_path = args.output_dir / "run_progress.json"
    if not args.resume:
        for stale_path in [
            sparams_path,
            bloch_path,
            progress_path,
            args.output_dir / "transmission_reflection_cd.png",
            args.output_dir / "bloch_stopband_lcp_rcp.png",
        ]:
            stale_path.unlink(missing_ok=True)

    client = start_comsol(args.version, args.cores)
    model = None
    try:
        kappa_override = 0.0 if args.kappa_zero_check else None
        if not args.empty_water_check and not args.build_only:
            validation = validate_empty_water_ports(client, params, args, warnings_list)
            metadata.update(validation)
            metadata["warnings"] = warnings_list
            save_metadata(args.output_dir / "run_metadata.json", metadata)
            if not validation["port_validation_passed"]:
                raise RuntimeError(f"Empty-water port validation failed: {validation}")

        if args.empty_water_check:
            particles_for_model = np.empty((0, 3), dtype=float)
        else:
            particles_for_model = particles
        model, selection_entities = build_model(client, particles_for_model, lambda_um[:1], params, args, warnings_list, kappa_override)
        metadata["selection_entities"] = selection_entities

        if args.build_only:
            metadata["mode"] = "build_only"
            mph_path = args.output_dir / "discrete_chiral_grating_unitcell.mph"
            model.save(mph_path)
            metadata["mph_model"] = str(mph_path)
            save_metadata(args.output_dir / "run_metadata.json", metadata)
            return metadata

        completed = completed_lambdas_from_csv(sparams_path) if args.resume else set()
        metadata["mode"] = "running"
        metadata["resume"] = bool(args.resume)
        metadata["completed_points"] = len(completed)
        save_metadata(args.output_dir / "run_metadata.json", metadata)

        for point_index, lam_um in enumerate(lambda_um, start=1):
            lam_key = f"{lam_um:.12g}"
            if lam_key in completed:
                print(f"Skipping wavelength {point_index}/{len(lambda_um)}: {lam_um:.6g} um already in CSV", flush=True)
                continue

            row, outputs_one, elapsed_x_min, elapsed_y_min = solve_one_wavelength(
                model, float(lam_um), point_index, len(lambda_um), params, warnings_list
            )
            append_sparams_row(sparams_path, row)
            append_bloch_row(bloch_path, row)

            completed.add(lam_key)
            progress = {
                "mode": "running",
                "completed_points": len(completed),
                "point_count": len(lambda_um),
                "last_point_index": point_index,
                "last_lambda_um": float(lam_um),
                "last_elapsed_X_min": elapsed_x_min,
                "last_elapsed_Y_min": elapsed_y_min,
                "updated_at_unix": time.time(),
                "sparams_csv": str(sparams_path),
                "bloch_csv": str(bloch_path),
            }
            save_metadata(progress_path, progress)
            metadata["completed_points"] = len(completed)
            metadata["last_lambda_um"] = float(lam_um)
            metadata["warnings"] = warnings_list
            save_metadata(args.output_dir / "run_metadata.json", metadata)
            print(f"Saved point {len(completed)}/{len(lambda_um)} to {sparams_path}", flush=True)

        solved_lambda_um, outputs = load_outputs_from_sparams_csv(sparams_path)
        if args.empty_water_check:
            validation = port_validation_metrics(outputs)
            metadata.update(validation)
            if not validation["port_validation_passed"]:
                metadata["mode"] = "empty_water_validation_failed"
                metadata["warnings"] = warnings_list
                save_metadata(args.output_dir / "run_metadata.json", metadata)
                raise RuntimeError(f"Empty-water port validation failed: {validation}")

        save_bloch_csv(bloch_path, solved_lambda_um, outputs)
        plot_transmission(args.output_dir / "transmission_reflection_cd.png", solved_lambda_um, outputs)
        plot_bloch(args.output_dir / "bloch_stopband_lcp_rcp.png", solved_lambda_um, outputs)

        mph_path = args.output_dir / "discrete_chiral_grating_unitcell.mph"
        model.save(mph_path)
        metadata["mode"] = "solved"
        metadata["mph_model"] = str(mph_path)
        metadata["completed_points"] = int(len(solved_lambda_um))
        metadata["max_cross_pol_transmission_L_input"] = float(np.nanmax(np.abs(outputs["S_RL"]) ** 2))
        metadata["max_cross_pol_transmission_R_input"] = float(np.nanmax(np.abs(outputs["S_LR"]) ** 2))
        metadata["warnings"] = warnings_list
        save_metadata(args.output_dir / "run_metadata.json", metadata)
        save_metadata(
            progress_path,
            {
                "mode": "solved",
                "completed_points": int(len(solved_lambda_um)),
                "point_count": len(lambda_um),
                "updated_at_unix": time.time(),
                "sparams_csv": str(sparams_path),
                "bloch_csv": str(bloch_path),
            },
        )
        return metadata
    finally:
        if model is not None:
            try:
                client.remove(model)
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=DEFAULT_POSITIONS)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--version", default="5.6")
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--lambda-min", type=float, default=0.8)
    parser.add_argument("--lambda-max", type=float, default=1.5)
    parser.add_argument("--points", type=int, default=101)
    parser.add_argument("--mesh", choices=sorted(MESH_PRESETS), default="coarse")
    parser.add_argument(
        "--mesh-engine",
        choices=["physics", "custom"],
        default="physics",
        help=(
            "physics uses COMSOL physics-controlled meshing so periodic faces are matched; "
            "custom keeps the old explicit global size controls and is mainly for diagnostics."
        ),
    )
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
    parser.add_argument("--precheck-only", action="store_true", help="Only select particles and write metadata; do not start COMSOL.")
    parser.add_argument("--build-only", action="store_true", help="Build and save the COMSOL model; do not solve.")
    parser.add_argument("--empty-water-check", action="store_true", help="Build/solve an empty water cell instead of particle cell.")
    parser.add_argument("--kappa-zero-check", action="store_true", help="Override particle chirality with kappaP=0.")
    parser.add_argument("--resume", action="store_true", help="Skip wavelengths already present in sparams_lcp_rcp.csv.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        metadata = run_pipeline(args)
    print(json.dumps({"mode": metadata.get("mode"), "output_dir": str(args.output_dir), "warnings": metadata.get("warnings", [])}, indent=2))


if __name__ == "__main__":
    main()
