# High-Phi kappa=1 Single-Period Cascade

This repository is a portable COMSOL/Python project for a generated high-volume-fraction chiral-sphere unit cell:

- `Phi_avg ~= 0.20`
- `kappa_p = 1.0`
- `Lx = Ly = 0.30 um`
- `period_z = 0.425 um`
- `sphere_radius = 0.02 um`
- water background, `n = 1.33`

## What This Program Does

The program generates a one-period high-Phi chiral-sphere structure, uses COMSOL to compute the full two-port Jones S-matrix for that single period, then cascades the single-period S-matrix with the Redheffer star product to estimate multi-period reflection and transmission spectra.

The default scan is:

```text
lambda_um = 1.05 ... 1.25, 21 equally spaced points
N = [1, 10, 50, 100, 200, 400]
```

The circular basis is the fixed lab-frame basis:

```text
L = (x + i y)/sqrt(2)
R = (x - i y)/sqrt(2)
```

Reflection labels are not helicity-flipped for the reflected propagation direction. Interpret `R_L` and `R_R` as lab-frame circular-basis results unless you explicitly transform to a propagation-direction helicity basis.

## Run On Another Windows Machine

Recommended 16-core command:

```powershell
git clone https://github.com/ChenYY0426/high_phi_kappa03_single_period_cascade.git; cd high_phi_kappa03_single_period_cascade; powershell -ExecutionPolicy Bypass -File .\run_high_phi_kappa1.ps1 -Cores 16 -Mesh medium -Resume
```

If the COMSOL Python environment is not at the default path, pass it explicitly:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_high_phi_kappa1.ps1 -Python "E:\path\to\python.exe" -Cores 16 -Mesh medium -Resume
```

For a no-COMSOL packaging/plotting dry run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_high_phi_kappa1.ps1 -SkipComsol
```

## Main Outputs

- `high_phi_kappa03_single_period_cascade/outputs/particles/high_phi_kappa1_particles.csv`
- `high_phi_kappa03_single_period_cascade/outputs/single_period/high_phi_kappa1_single_period_full_jones_smatrix_1p05_1p25.csv`
- `high_phi_kappa03_single_period_cascade/outputs/cascade/high_phi_kappa1_cascade_spectra_N1_10_50_100_200_400_1p05_1p25.csv`
- `high_phi_kappa03_single_period_cascade/outputs/diagnostics/high_phi_kappa1_passivity_audit_1p05_1p25.csv`
- `high_phi_kappa03_single_period_cascade/outputs/HIGH_PHI_KAPPA1_CASCADE_REPORT.md`

## Notes

- This is a cascade workflow, not a direct `N=400` COMSOL solve.
- Check `energy_balance_L` and `energy_balance_R` before treating large-N spectra as physical.
- The high-Phi particle structure is regenerated deterministically from the included low-Phi unit-cell particle file.
