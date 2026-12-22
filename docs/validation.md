# Validation calculations

The paper compares direct Auger coefficients of InAs, InSb and PbSe with published values. This page lists the settings of these calculations, so that they can be repeated. The `WAVECAR` files are too large to distribute.

## Common settings

| Setting | Value |
|---------|-------|
| pyAuger version | 1.1.1 |
| VASP functional | PBE, non-spin-polarized, without spin–orbit coupling |
| Temperature `T` | 300 K |
| Doping `nd` | 0 (undoped) |
| Approach | `nscf_kpoints` |
| Energy windows `CB_window`, `VB_window` | automatic, from `calculate_energy_cutoffs` (99 % of carriers) |
| Delta function | Gaussian, FWHM = 0.1 eV |
| Reported value | C_n + C_p (eeh + ehh) |

## Material settings and results

| Material | k-grid | `force_gap` (eV) | ε∞ (`dielectric`) | `delta_n` (cm⁻³) | C_n + C_p (cm⁶ s⁻¹) |
|----------|--------|------------------|-------------------|------------------|---------------------|
| InAs | 52 × 52 × 52 | 0.40 | 12.3 | 10¹⁸ | 2.1 × 10⁻²⁷ |
| InSb | 48 × 48 × 48 | 0.23 | 15.7 | 10¹⁷ | 1 × 10⁻²⁶ |
| PbSe | 50 × 50 × 50 | 0.27 | 22.9 | 10¹⁷ | 2 × 10⁻²⁹ |

`force_gap` sets the band gap by a scissor shift of the conduction bands (see `AugerCalculator.parse_BS_data`).

As in any Auger calculation, the coefficients depend on the k-point grid, the band gap, the dielectric screening, the energy windows and the broadening of the delta function. Check the convergence with these settings before you compare with these values.
