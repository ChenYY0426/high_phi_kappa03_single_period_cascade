# High-Phi kappa=0.3 Single-Period Cascade Report

## Structure

- Target Phi_avg: `0.2`
- Actual particle count: `228`
- Actual Phi_avg: `0.1997478`
- Old Phi estimate from 63 spheres: `0.0551934709`
- z-profile note: The z-profile follows the old count distribution and is normalized to Phi_avg=0.20. The exact 4x old count would be 252 particles and Phi=0.220774.
- All kappa values set to: `0.3`
- Minimum center distance: `0.040021035 um`
- Overlap pair count: `0`
- Inside single-period box: `True`

## Single-Period Passivity

- Max sigma_max_minus_1 over solved wavelengths: `7.48577651e-05`
- Max |R+T-1| over four one-period circular inputs: `0.000118324744`
- lambda=1.018 um: sigma_max_minus_1=7.48578e-05, max_abs_energy_error=0.000118325
- lambda=1.064 um: sigma_max_minus_1=6.09176e-05, max_abs_energy_error=8.39984e-05

## Cascade Quick Test

- N list: `[1, 50, 100, 200, 400]`
- N=400 has R+T>1: `True`
- lambda=1.018 um, N=400: R_L=0.00828345, T_L=0.983519, R_R=0.00827374, T_R=1.04073, balance_L=0.991803, balance_R=1.04901
- lambda=1.064 um, N=400: R_L=0.0116294, T_L=0.979709, R_R=0.0116567, T_R=1.02471, balance_L=0.991339, balance_R=1.03637
- Stop-band-like high-reflection indication in quick test: `no` (max R=0.0116567).

## Comparison With Old Phi≈0.05, kappa=0.1 Quick Result

- lambda=1.018 um: new CD_R=5.65364e-06, old CD_R=4.01206e-06; new |R_L-R_R|=5.65364e-06, old |R_L-R_R|=4.01206e-06.
- lambda=1.064 um: new CD_R=4.42664e-06, old CD_R=-2.33165e-07; new |R_L-R_R|=4.42664e-06, old |R_L-R_R|=2.33165e-07.

## Answers

1. New structure reached Phi_avg≈0.20: `True`.
2. Actual particle count: `228`.
3. All spheres non-overlapping: `True`.
4. phi_new(z) follows the old z profile normalized to Phi_avg=0.20; the exact 4x-old profile is also listed in the CSV.
5. kappa all set to 0.3: `true`.
6. Single-period passivity error: max sigma_max_minus_1=`7.48577651e-05`, max |R+T-1|=`0.000118324744`.
7. N=400 has R+T>1: `True`.
8. R_L and R_R comparison is listed above where old quick reference data exist.
9. Stop-band-like high reflection from quick test: `no`.
10. Current results are exploratory because the Jones cascade precision floor remains about 1e-5 from prior audits.

## Recommendation

Do not start a full wavelength scan yet. First inspect the high-Phi quick-test passivity and decide whether the stronger structure requires refined extraction/normalization.

## Files

- `E:\CYY\codex\Fortran 2\bd_chiral_grating_I0_100_phi_0p05\high_phi_kappa03_single_period_cascade\outputs\particles\high_phi_kappa03_particles.csv`
- `E:\CYY\codex\Fortran 2\bd_chiral_grating_I0_100_phi_0p05\high_phi_kappa03_single_period_cascade\outputs\particles\high_phi_kappa03_phi_z_profile.csv`
- `E:\CYY\codex\Fortran 2\bd_chiral_grating_I0_100_phi_0p05\high_phi_kappa03_single_period_cascade\outputs\single_period\high_phi_kappa03_single_period_full_jones_smatrix.csv`
- `E:\CYY\codex\Fortran 2\bd_chiral_grating_I0_100_phi_0p05\high_phi_kappa03_single_period_cascade\outputs\diagnostics\high_phi_kappa03_passivity_audit.csv`
- `E:\CYY\codex\Fortran 2\bd_chiral_grating_I0_100_phi_0p05\high_phi_kappa03_single_period_cascade\outputs\cascade\high_phi_kappa03_cascade_spectra.csv`
- `E:\CYY\codex\Fortran 2\bd_chiral_grating_I0_100_phi_0p05\high_phi_kappa03_single_period_cascade\outputs\HIGH_PHI_KAPPA03_CASCADE_REPORT.md`
- `E:\CYY\codex\Fortran 2\bd_chiral_grating_I0_100_phi_0p05\high_phi_kappa03_single_period_cascade\package\high_phi_kappa03_single_period_cascade_lite.zip`

## Warnings

- Bin 7 RSA shortfall: target=32, placed=30; remaining particles will be redistributed.
- Bin 9 RSA shortfall: target=25, placed=10; remaining particles will be redistributed.
- Bin 6 RSA shortfall: target=18, placed=9; remaining particles will be redistributed.
- Could not assign wee1 to all domains: Exception:
	com.comsol.util.exceptions.FlException: Selection is not editable
Messages:
	不可编辑选择。


## Package Contents

- `scripts\run_high_phi_kappa03_quick_test.py`
- `outputs\particles\high_phi_kappa03_particles.csv`
- `outputs\particles\high_phi_kappa03_phi_z_profile.csv`
- `outputs\single_period\high_phi_kappa03_single_period_full_jones_smatrix.csv`
- `outputs\diagnostics\high_phi_kappa03_passivity_audit.csv`
- `outputs\cascade\high_phi_kappa03_cascade_spectra.csv`
- `outputs\cascade\high_phi_kappa03_cascade_full_complex_smatrix.csv`
- `outputs\figures\high_phi_kappa03_phi_z_profile.png`
- `outputs\figures\R_T_CD_vs_N_quick_test.png`
- `outputs\figures\energy_balance_vs_N_quick_test.png`
- `outputs\HIGH_PHI_KAPPA03_CASCADE_REPORT.md`
- `outputs\WARNINGS.md`
- `outputs\metadata.json`
- `logs\high_phi_kappa03_quick_test.log`
