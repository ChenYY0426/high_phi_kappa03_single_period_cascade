# High-Phi kappa=0.3 Single-Period Cascade

This repository is a portable, minimal COMSOL/Python project for the generated high-volume-fraction sample:

- `Phi_avg ≈ 0.20`
- `kappa_p = 0.3`
- `Lx = Ly = 0.30 um`
- `period_z = 0.425 um`
- `sphere_radius = 0.02 um`
- water background
- generated particle count: `228`

It keeps the original project layout expected by the scripts:

- `scripts/comsol_discrete_chiral_grating_sparams.py`
- `single_period_cascade_full_jones/scripts/comsol_single_period_full_jones_smatrix.py`
- `single_period_cascade_full_jones/outputs/single_period_full_jones_smatrix/selected_particles_unitcell.csv`
- `high_phi_kappa03_single_period_cascade/scripts/run_high_phi_kappa03_quick_test.py`

## What It Runs

The main script builds the generated high-Phi one-period chiral-sphere geometry, computes the full two-port lab-frame circular Jones S matrix at:

```text
lambda_um = [1.018, 1.064]
```

and cascades it with Redheffer star product for:

```text
N = [1, 50, 100, 200, 400]
```

The circular basis is:

```text
L = (x + i y)/sqrt(2)
R = (x - i y)/sqrt(2)
```

Reflection labels are not helicity-flipped.

## Run On Another Windows Machine

Recommended command:

```powershell
git clone https://github.com/ChenYY0426/high_phi_kappa03_single_period_cascade.git; cd high_phi_kappa03_single_period_cascade; powershell -ExecutionPolicy Bypass -File .\run_high_phi_kappa03.ps1 -Cores 6 -Mesh medium
```

If the COMSOL Python environment is not at the default path, pass it explicitly:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_high_phi_kappa03.ps1 -Python "E:\path\to\python.exe" -Cores 6 -Mesh medium
```

To continue an interrupted run without deleting existing S-matrix rows:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_high_phi_kappa03.ps1 -Cores 6 -Mesh medium -Resume
```

## Notes

- The earlier `fine` mesh attempt on this high-Phi geometry failed on this machine after a long solve; `medium` completed.
- The included prior quick-test output is exploratory. The single-period passivity error was about `1e-4`, and N=400 showed artificial gain in the RCP channel.
- Do not interpret the included N=400 cascade as fully physical without checking `R+T` energy balance.

## Main Outputs

- `high_phi_kappa03_single_period_cascade/outputs/particles/high_phi_kappa03_particles.csv`
- `high_phi_kappa03_single_period_cascade/outputs/single_period/high_phi_kappa03_single_period_full_jones_smatrix.csv`
- `high_phi_kappa03_single_period_cascade/outputs/cascade/high_phi_kappa03_cascade_spectra.csv`
- `high_phi_kappa03_single_period_cascade/outputs/diagnostics/high_phi_kappa03_passivity_audit.csv`
- `high_phi_kappa03_single_period_cascade/outputs/HIGH_PHI_KAPPA03_CASCADE_REPORT.md`
