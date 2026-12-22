# pyAuger — ab-initio Auger Recombination Calculator

[![Tests](https://github.com/Hamza-Alhasan-22/pyAuger/actions/workflows/tests.yml/badge.svg)](https://github.com/Hamza-Alhasan-22/pyAuger/actions/workflows/tests.yml)
![Version](https://img.shields.io/badge/version-1.1.1-blue?style=flat-square)
![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)

A Python package for calculating direct Auger recombination coefficients
(**C_n** and **C_p**) for semiconductors using first-principles VASP data.

<p align="center">
  <img src="icon.png" alt="pyAuger icon" width="200"/>
</p>

---

## Installation

pyAuger needs Python 3.10 or newer. The dependencies are listed in `requirements.txt`, make sure you have them installed. They are not automatically installed with pyAuger. We recommend a new environment:

```bash
conda create -n pyauger python=3.12
conda activate pyauger
```

Then install the dependencies and pyAuger:

```bash
git clone https://github.com/Hamza-Alhasan-22/pyAuger
cd pyAuger
pip install -r requirements.txt    # dependencies
pip install -e .                   # pyAuger
python -c "import auger; print(auger.__version__)"
```

Without cloning the repository:

```bash
pip install -r https://raw.githubusercontent.com/Hamza-Alhasan-22/pyAuger/main/requirements.txt
pip install git+https://github.com/Hamza-Alhasan-22/pyAuger
```

**Dependencies:** `numpy`, `scipy`, `pandas`, `matplotlib`, [`pymatgen`](https://github.com/materialsproject/pymatgen), and [`pyvaspwfc`](https://github.com/QijingZheng/VaspBandUnfolding). The test suite passes with Python 3.10 to 3.13.

VASP is needed to produce the input data of your own material, but not to run the examples and tests. The C++ programs are optional and are compiled separately (see the C++ tutorial).

---

## Concepts

Most of the background theory can be found in [Kioupakis et al., 2015](https://doi.org/10.1103/PhysRevB.92.035207).

### Auger types

| Type | Notation | Physical process | Output |
|------|----------|-----------------|--------|
| **eeh** | electron–electron–hole | Two CB electrons scatter; one recombines with a VB hole | C_n |
| **ehh** | electron–hole–hole | A CB electron recombines with two VB holes scattering | C_p |

The Auger recombination rate is **R = C_n n²p + C_p p²n**. When n = p, the total Auger coefficient is **C_Auger = C_n + C_p**. The eeh and the ehh Auger recombinations and the carrier indices used in the code are shown in this figure:

<p align="center">
  <img src="eeh_ehh_auger.png" alt="EEH and EHH Auger recombination processes" width="400"/>
</p>


### Auger coefficient equation

The Auger coefficient is evaluated via Fermi's Golden Rule:

$$C_n = \frac{4\pi}{\hbar} \frac{1}{n^2 p} \sum_{\text{pairs}} P \cdot |M|^2 \cdot \delta(\Delta E)$$

and C_p follows with p²n in place of n²p. Here **P** is the Fermi–Dirac occupation-weighted probability, **|M|²** is the screened Coulomb matrix element, and **δ(ΔE)** enforces energy conservation (approximated by Gaussian, Lorentzian, or Rectangular broadening). The details, including the screening model, are in [`docs/conventions.md`](docs/conventions.md).

### Two approaches for the 4th state

When three states (1, 2, 3) are chosen, the 4th state must satisfy
**momentum conservation**: **k₁ + k₃ = k₂ + k₄** for eeh and **k₂ + k₃ = k₁ + k₄** for ehh, up to a reciprocal-lattice vector (umklapp).

| Approach | Description | NSCF needed? |
|----------|-------------|-------------|
| `full_grid` | Takes the 4th state from the SCF grid, which must cover the full Brillouin zone (`ISYM = -1`) | No |
| `nscf_kpoints` | Starts from a symmetry-reduced SCF grid and runs NSCF calculations only at the k-points that are needed | Yes |

On a **uniform** k-grid, the required k-point always falls on a grid point, so both approaches use the same k-points and both are valid options. `full_grid` needs the wavefunctions of the full grid but no additional NSCF calculations, while `nscf_kpoints` needs the wavefunctions of only those of the selected states by running additional NSCF calculations. pyAuger prints a warning when `full_grid` is used with a symmetry-reduced grid.

### Delta function approximations

Energy conservation is enforced via broadened delta functions. Three are available:

| Name | Character |
|------|-----------|
| `Gaussian` | Smooth, most commonly used |
| `Lorentzian` | Longer tails |
| `Rectangular` | Sharp cutoff |

### k-grid convergence:
Auger recombination coefficients are sensitive to the density of the k-point grid used in the DFT calculation. Converged results typically require dense k-grids (depending on the material). It is recommended to repeat the full Auger calculation at several k-grid sizes using the same settings and verify that the computed coefficients have converged before reporting final values.

### Supported calculations and limitations

- Direct eeh and ehh Auger recombination. Phonon-assisted processes are not included yet.
- Semilocal functionals (GGA-type, such as PBE), with an optional scissor shift for the band gap. Hybrid functionals are not supported yet.
- Non-spin-polarized calculations without spin–orbit coupling.
- The matrix elements use the plane-wave part of the PAW wavefunctions. The augmentation charges are not included.
- Screening uses a model dielectric function and neglects local-field effects.

Support for more of these cases is planned for later versions. pyAuger prints a warning when it reads a spin-polarized, spin–orbit or hybrid calculation.

---

### How to use pyAuger?

The tutorials use the small InAs example in `test-files/` and run without VASP. They write to `tutorial-output/` (so the reference files stay unchanged). The example uses a 3×3×3 grid, which is far from converged; it only shows the workflow.

The recommended starting point is the full notebook tutorial:

- [`tutorials/main_tutorial.ipynb`](tutorials/main_tutorial.ipynb)
  Walks through the complete Python workflow: parsing VASP data, choosing carrier/energy-window settings, generating Auger pairs, calculating matrix elements, and computing Auger coefficients.

For quick, script-based examples, use:

- [`tutorials/example_full_grid.py`](tutorials/example_full_grid.py)
  Simple and complete workflow for the `full_grid` approach.
- [`tutorials/example_nscf_kpoints_step1.py`](tutorials/example_nscf_kpoints_step1.py)
  Step 1 of the `nscf_kpoints` workflow: list the required k-points and prepare the NSCF folders.
- [`tutorials/example_nscf_kpoints_step2.py`](tutorials/example_nscf_kpoints_step2.py)
  Step 2 of the `nscf_kpoints` workflow: after NSCF VASP runs finish, generate pairs, calculate matrix elements, and compute rates.

All classes and functions are described in the [API reference](docs/api.md). The settings of the InAs, InSb and PbSe calculations cited in the paper are in [`docs/validation.md`](docs/validation.md).

For larger calculations, pyAuger also provides standalone C++ executables for pair generation and matrix-element calculation:

- [`tutorials/cpp_workflow/full_cpp_tutorial.ipynb`](tutorials/cpp_workflow/full_cpp_tutorial.ipynb)
  Full C++ workflow tutorial, including how to build the C++ executables and how to run both `full_grid` and `nscf_kpoints` workflows.
- [`tutorials/cpp_workflow/example_cpp_full_grid.py`](tutorials/cpp_workflow/example_cpp_full_grid.py)
  Quick script for the C++ `full_grid` workflow.
- [`tutorials/cpp_workflow/example_cpp_nscf_kpoints_step1.py`](tutorials/cpp_workflow/example_cpp_nscf_kpoints_step1.py)
  C++ nscf-kpoints step 1: list the required k-points and prepare the NSCF folders.
- [`tutorials/cpp_workflow/example_cpp_nscf_kpoints_step2.py`](tutorials/cpp_workflow/example_cpp_nscf_kpoints_step2.py)
  C++ nscf-kpoints step 2: generate final pairs, calculate matrix elements, and compute rates.

General workflow:

1. Prepare a VASP SCF calculation with the required files: `EIGENVAL`, `vasprun.xml`, `KPOINTS`, `POSCAR`, and `WAVECAR`.
2. Choose either `full_grid` or `nscf_kpoints`.
3. Run the matching tutorial or quick script.
4. For `nscf_kpoints`, run the generated NSCF VASP calculations before continuing to step 2 of the workflow.
5. Check k-grid convergence before using final Auger coefficients.

---

# Tests

See [`docs/testing.md`](docs/testing.md) for the full testing guide.

Run the test suite (about one minute, no VASP needed):

```bash
python -m pip install "pytest>=8"
python -m pytest
```

---

## How to cite pyAuger

A paper on pyAuger is in preparation. Until it is published, please cite this repository, using the "Cite this repository" button on GitHub or [`CITATION.cff`](CITATION.cff). Please also cite [Kioupakis et al., 2015](https://doi.org/10.1103/PhysRevB.92.035207) for the method.

---

## Contributing and support

Questions, bug reports and suggestions are welcome in the [GitHub issues](https://github.com/Hamza-Alhasan-22/pyAuger/issues). See [`CONTRIBUTING.md`](CONTRIBUTING.md) for how to report a problem or contribute code. The changes in each version are listed in [`CHANGELOG.md`](CHANGELOG.md).

---

## License

This project is licensed under the [MIT License](LICENSE).
