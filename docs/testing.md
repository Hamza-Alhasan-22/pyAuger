# Testing pyAuger

This guide describes the supported test and validation levels in the repository.
Run commands from the repository root unless noted otherwise.

## 1. Test suite

Install the dependencies and pytest, then run the tests:

```bash
python -m pip install -r requirements.txt
python -m pip install "pytest>=8"
python -m pytest
```

The suite takes about one minute and does not need VASP. It contains:

| File | Content |
|------|---------|
| `test_constants.py`, `test_utilities.py`, `test_calculator.py`, `test_pairs.py`, `test_matrix_elements.py`, `test_integration.py` | Functions, file handling, pair generation, full workflow and restart on synthetic band structures |
| `test_physics.py` | A coefficient compared with a hand calculation; matrix elements, with and without umklapp, compared with an independent calculation on synthetic and real InAs wavefunctions; the shipped reference coefficients |
| `test_safeguards.py` | Warnings and checks: repeated pairs, missing matrix elements, symmetry-reduced grids, inconsistent NSCF runs, unsupported VASP settings |

The C++ tests in `test_physics.py` (marker `cpp`) run when the C++ programs are compiled (see below) and are skipped otherwise.

If pytest raises a temporary-directory permission error, add `--basetemp .pytest-tmp`:

```bash
python -m pytest --basetemp .pytest-tmp
```

## 2. C++ comparison and validation

The repository includes a manual C++ matrix-element comparison script:

```bash
python tests/validate_cpp_matrix_elements.py --help
```

This validation compares Python matrix elements with the standalone C++ matrix
element executable for a selected set of pairs. It shows that both give the same
result; `test_physics.py` checks the result itself.

Requirements:

- the Python package dependencies from `requirements.txt`;
- a compiled `auger/cpp/matrix_element_calc` executable
  (`auger/cpp/matrix_element_calc.exe` on Windows);
- parsed pyAuger results containing `band_info.txt`, `Egrid_*.npy`,
  `kgrid_*.npy`, and `kw_*.npy`;
- one or more pair CSV files;
- the corresponding `WAVECAR` file or files.

Build the C++ executables with a C++17 compiler and OpenMP support:

```bash
cd auger/cpp
make
cd ../..
```

On Windows, run `mingw32-make` in `auger/cpp` instead of `make`.

Example validation command using the provided InAs files:

```bash
python tests/validate_cpp_matrix_elements.py \
  --results_folder test-files/InAs/results/full_grid \
  --wavecar_files test-files/InAs/full-grid-scf-3/WAVECAR \
  --pairs_csv test-files/InAs/results/full_grid/auger_eeh_pairs_27_1.csv \
  --auger_type eeh \
  --dielectric 12.3 \
  --firstCB_index 9 \
  --lastVB_index 8 \
  --cpp_executable auger/cpp/matrix_element_calc \
  --output_dir test-output/cpp_validation \
  --num_matrix_elements 5
```

The `\` at the end of a line works only in Linux and macOS shells. On Windows, type the command on one line and use the `.exe` file:

```powershell
python tests/validate_cpp_matrix_elements.py --results_folder test-files/InAs/results/full_grid --wavecar_files test-files/InAs/full-grid-scf-3/WAVECAR --pairs_csv test-files/InAs/results/full_grid/auger_eeh_pairs_27_1.csv --auger_type eeh --dielectric 12.3 --firstCB_index 9 --lastVB_index 8 --cpp_executable auger/cpp/matrix_element_calc.exe --output_dir test-output/cpp_validation --num_matrix_elements 5
```

The script writes validation outputs under `--output_dir`.

## 3. Tutorial check

The repository provides VASP-derived InAs example files under `test-files/InAs/`. The tutorial scripts use them and write to `tutorial-output/`, so the reference files stay unchanged.

```bash
cd tutorials
python example_full_grid.py
python example_nscf_kpoints_step1.py
python example_nscf_kpoints_step2.py
```

Step 1 of the `nscf_kpoints` workflow writes the NSCF input folders. Step 2 reads finished NSCF runs. By default it reads the ones shipped in `test-files`, so VASP is not needed.

Expected results for eeh at 300 K, Δn = 10¹⁷ cm⁻³, forced gap 0.4 eV, ε∞ = 12.3:

| Workflow | Pairs | C_n, Lorentzian, FWHM = 0.05 eV (cm⁶/s) |
|----------|-------|------------------------------------------|
| `full_grid`, Python and C++ | 2 | 3.3948 × 10⁻³⁴ |
| `nscf_kpoints`, Python and C++ | 2 | 3.772 × 10⁻³³ |

The complete tables are in `test-files/InAs/results/`. These numbers check the installation. They are not converged and have no physical meaning.

> The shipped NSCF example was run with a different As potential (`As 06Sep2000`) than its SCF calculation (`As 22Sep2009`). pyAuger therefore prints a warning in step 2, and the two approaches do not give the same number here. With consistent VASP runs they should agree on a uniform grid.
