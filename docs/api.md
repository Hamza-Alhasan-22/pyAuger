# API reference

Generated from the docstrings by `tools/generate_api_docs.py`. Do not edit by hand.

## `AugerCalculator`

```text
Main driver for calculating Auger recombination coefficients.

Parameters
----------
T : float
    Temperature in Kelvin (e.g. 300).
nd : float
    Doping concentration in cm⁻³.
    Positive → n-type, negative → p-type, zero → intrinsic.

Examples
--------
>>> calc = AugerCalculator(T=300, nd=1e17)
>>> calc.parse_BS_data(folder_path="./vasp_scf", write_path="./parsed")
>>> calc.import_parsed_BS_data(from_folder="./parsed")
>>> calc.calculate_carrier_concentrations(delta_n=1e17)
```

### `AugerCalculator.assign_firstCB_and_lastVB`

```python
AugerCalculator.assign_firstCB_and_lastVB(self, firstCB_index: int, lastVB_index: int) -> None
```

```text
Manually specify the first conduction-band and last valence-band indices.

Call this **before** :meth:`parse_BS_data` or :meth:`import_parsed_BS_data`
when the automatic detection would fail (e.g. zero-gap materials).
```

### `AugerCalculator.parse_BS_data`

```python
AugerCalculator.parse_BS_data(self, folder_path: Union[str, List[str]] = '.', write_path: str = '', scissor_shift: float = 0.0, force_gap: Optional[float] = None, expand_first_folder_to_full_bz: bool = False, expansion_poscar_path: Optional[str] = None, expansion_kgrid: Optional[Union[int, str, Sequence[int]]] = None, expansion_match_tolerance: float = 0.05) -> None
```

```text
Parse VASP output files and write band-structure arrays to disk.

Reads ``KPOINTS``, ``EIGENVAL``, and ``vasprun.xml`` from *folder_path*
and produces ``kgrid_X_XX.npy``, ``Egrid_X_XX.npy``, ``kw_X_XX.npy``,
and ``band_info.txt`` in *write_path*.

Parameters
----------
folder_path : str or list[str]
    Directory (or list of directories) containing VASP output files.
    When a list is given, each folder is read independently and the
    resulting k-points, energies, and weights are concatenated into a
    single combined dataset.  Indices from the first folder are kept
    as-is; subsequent folders are shifted so the output looks as if it
    came from one VASP run.
write_path : str
    Where to save parsed data (created if needed).
scissor_shift : float
    Rigid shift (eV) applied to conduction bands.
force_gap : float or None
    If given, overrides *scissor_shift* to enforce this exact gap.
expand_first_folder_to_full_bz : bool
    If ``True``, expand the first folder's symmetry-reduced k-points
    to the full BZ before concatenating folders and before rewriting
    adaptive-mode k-point weights. Use this for adaptive nscf-kpoints
    parsing when the first folder is the main VASP calculation and it
    was not run with ``ISYM=-1``.
expansion_poscar_path : str or None
    POSCAR used for the first-folder symmetry expansion. Defaults to
    ``folder_path[0]/POSCAR``.
expansion_kgrid : int, sequence of 3 ints, str, or None
    K-point mesh dimensions used for the first-folder expansion. If
    omitted, the mesh is inferred from the first folder's KPOINTS.
expansion_match_tolerance : float
    Fractional-coordinate tolerance for matching the first folder's
    stored irreducible k-points to the symmetry-reduced mesh.
```

### `AugerCalculator.import_parsed_BS_data`

```python
AugerCalculator.import_parsed_BS_data(self, from_folder: str) -> None
```

```text
Load band-structure arrays and metadata written by :meth:`parse_BS_data`.

Parameters
----------
from_folder : str
    Directory containing ``band_info.txt`` and the ``.npy`` files.
```

### `AugerCalculator.calculate_carrier_concentrations`

```python
AugerCalculator.calculate_carrier_concentrations(self, delta_n: float = 0.0, start_Ef: Optional[float] = None, end_Ef: Optional[float] = None, Nsteps_Ef: int = 500) -> Tuple[interp1d, interp1d]
```

```text
Compute carrier concentrations and (quasi-) Fermi levels.

Parameters
----------
delta_n : float
    Injected excess carrier density (cm⁻³). Zero = equilibrium.
start_Ef, end_Ef : float or None
    Search bounds for Fermi level.  Defaults to VBM / CBM.
Nsteps_Ef : int
    Number of interpolation points.

Returns
-------
fn, fp : interp1d
    Interpolators for n(Ef) and p(Ef).
```

### `AugerCalculator.calculate_energy_cutoffs`

```python
AugerCalculator.calculate_energy_cutoffs(self, charge_threshold: float = 0.99, max_M: int = 30) -> Tuple[float, float]
```

```text
Determine CB_window and VB_window that capture *charge_threshold* of carriers.

Returns ``(CB_window, VB_window)`` in eV, measured from CBM / VBM.
```

### `AugerCalculator.create_exact_kpoint_list`

```python
AugerCalculator.create_exact_kpoint_list(self, CB_window: float, VB_window: float, auger_type: str, poscar_path: str, search_mode: str = 'Max_Heap', num_kpoints: Union[int, str] = 'all', is_expanded_from_irreducible: bool = True, vasp_folder_to_expand: Union[int, str] = 'all', continue_from_files: Union[str, List[str]] = []) -> None
```

```text
Generate the list of k-points required for the ``nscf_kpoints``
approach.  Must be called *before* running NSCF calculations.

Parameters
----------
continue_from_files : str or list[str], optional
    Previous exact-kpoint CSV files to load read-only. Existing
    ``partial_pair_id`` values are skipped, and newly generated CSV
    chunks start at the next numeric suffix.
vasp_folder_to_expand : int or 'all', optional
    Used only when ``is_expanded_from_irreducible=True``. ``'all'``
    preserves the previous behavior. An integer expands only the
    selected 0-based folder from ``self.vasp_folders``.
```

### `AugerCalculator.create_auger_pairs`

```python
AugerCalculator.create_auger_pairs(self, CB_window: float, VB_window: float, auger_type: str, *, approach: str = 'full_grid', search_mode: str = 'Max_Heap', nscf_folders: Optional[Union[str, List[str]]] = None, num_top_pairs: Union[int, str] = 'all', continue_from_files: Union[str, List[str]] = [], multiplier: int = 1, table_name_suffix: str = '', poscar_path: Optional[str] = None, exact_kpoints_csv: Optional[Union[str, List[str]]] = None) -> PairGenerator
```

```text
Identify Auger scattering channels and rank them by occupation probability.

Parameters
----------
CB_window, VB_window : float
    Energy windows above CBM / below VBM (eV).
auger_type : {'eeh', 'ehh'}
approach : {'full_grid', 'nscf_kpoints'}
search_mode : {'Max_Heap', 'Brute_Force'}
nscf_folders : str or list[str]
    Required when *approach* = ``nscf_kpoints``.
num_top_pairs : int or 'all'
continue_from_files : str or list[str]
    Resume from a previous pairs CSV.
multiplier : int
    Heap expansion factor (only for ``Max_Heap``).
table_name_suffix : str
    Appended to output file names.
poscar_path : str or None
    Path to the VASP POSCAR file. Not needed here: symmetry expansion
    is done in :meth:`create_exact_kpoint_list`.
exact_kpoints_csv : str, list[str], or None
    Path(s) to the ``exact_kpoints_<type>_<XX>.csv`` file(s).
    Pass a list when the k-points are split across several CSVs.
    If *None* and *approach* = ``nscf_kpoints``, the path is
    auto-discovered from ``results_folder``.

Returns
-------
PairGenerator
```

### `AugerCalculator.read_auger_pairs`

```python
AugerCalculator.read_auger_pairs(self, file_paths: Union[str, List[str]]) -> Tuple[List[Dict], str]
```

```text
Read pairs from CSV file(s).  Returns ``(pairs_list, auger_type)``.

``*_completed.csv`` files are ignored when they are listed next to the
original pair tables, and repeated pairs are read only once.
```

### `AugerCalculator.read_matrix_elements`

```python
AugerCalculator.read_matrix_elements(self, file_path: Union[str, List[str]]) -> List[Dict]
```

```text
Read matrix elements from one JSONL file or a list of JSONL files.
```

### `AugerCalculator.set_kpoints_mapping`

```python
AugerCalculator.set_kpoints_mapping(self, mapping_csv: str, auger_type: str = 'eeh') -> None
```

```text
Assign ``k*_wc_index`` (1-based) to every pair so that each
k-point maps to the correct WAVECAR file, and convert the global
``k*_index`` to a local (within-WAVECAR) index.

Call this **after** pairs have been generated or read back from CSV,
and **before** :meth:`calculate_matrix_elements`.

This is required to call when parsing multiple VASP folders in the 'expanded around CBM/VBM' mode AND approach = 'full_grid',
because 'nscf_kpoints' approach generates its own NSCF WAVECARs.

The mapping CSV is produced by
:func:`utilities._create_kpoints_mapping` (called automatically
inside :func:`utilities.generate_adaptive_nscf_inputs`).  It has
three columns:

* ``kpoint_first_index(included)`` — first global k-index in the range
* ``kpoint_last_index(excluded)``  — one past the last global k-index
* ``wavecar_path``                 — path to the WAVECAR file

Parameters
----------
mapping_csv : str
    Path to the mapping CSV file.
auger_type : {'eeh', 'ehh'}
    Which pair set to update.
```

### `AugerCalculator.calculate_matrix_elements`

```python
AugerCalculator.calculate_matrix_elements(self, auger_type: str, wavecar_files: Union[str, List[str]] = 'WAVECAR', dielectric_constant=None, num_matrix_elements: Union[int, str] = 'all', continue_from_files: Union[str, List[str]] = [], add_suffix_name: str = '') -> MatrixElements
```

```text
Compute Coulomb matrix elements |M|² in parallel.

Parameters
----------
auger_type : {'eeh', 'ehh'}
wavecar_files : str or list[str]
    WAVECAR path(s).  For ``full_grid`` provide a single
    SCF WAVECAR.  For ``nscf_kpoints`` provide
    ``['NSCF_1/WAVECAR', 'NSCF_2/WAVECAR', ...]``.
dielectric_constant : float, 3x3 array-like, or None
    Dielectric constant or Cartesian dielectric tensor used for the
    screened Coulomb interaction.
    If omitted, falls back only to a value previously stored in
    ``band_info.txt`` as ``dielectric_constant_used_in_matrix_elements``.
num_matrix_elements : int or 'all'
continue_from_files : str or list[str]
    JSONL file(s) with previously computed elements.
add_suffix_name : str

Returns
-------
MatrixElements
```

### `AugerCalculator.calculate_auger_rates`

```python
AugerCalculator.calculate_auger_rates(self, auger_type: str, delta_function: Sequence[str] = ('Gaussian', 'Lorentzian', 'Rectangular'), FWHM: Sequence[float] = (0.001, 0.005, 0.01, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2), add_suffix_name: str = '') -> List[Dict]
```

```text
Evaluate Auger recombination coefficients C_n / C_p.

Parameters
----------
auger_type : {'eeh', 'ehh'}
delta_function : sequence of str
    Names of delta-function approximations.
FWHM : sequence of float
    Broadening widths (eV) for each delta function.
add_suffix_name : str
    Suffix for output file names.

Returns
-------
list[dict]
    Rows with keys ``'Delta function'``, ``'FWHM'``, ``'Auger coefficient'``.
```

## `PairGenerator`

```text
Generate and rank Auger scattering pairs.

Parameters
----------
auger_type : {'eeh', 'ehh'}
arg : tuple or None
    ``(auger_instance, CB_window, VB_window, approach, search_mode,
    num_top_pairs, table_name_suffix, poscar_path, is_Expand,
    is_initialize, vasp_folder_to_expand)``
    or *None* when constructing from stored CSV data.
```

### `PairGenerator.exclude_calculated_pairs`

```python
PairGenerator.exclude_calculated_pairs(self, calculated_pairs: List[dict])
```

```text
Remove pairs whose ``pair_id`` appears in *calculated_pairs*.
```

### `PairGenerator.find_closest_energy`

```python
PairGenerator.find_closest_energy(self, energy: float, energies) -> Tuple[int, int, float]
```

```text
Return ``(band_index, k_index, energy)`` of the closest state.
```

### `PairGenerator.nearest_kpoint`

```python
PairGenerator.nearest_kpoint(self, k_diff: np.ndarray, E_diff: float, actual_Bcell: np.ndarray) -> dict
```

```text
Find the nearest SCF k-point to the momentum-conserving vector
and then the closest band energy at that k-point.
```

### `PairGenerator.exact_kpoint`

```python
PairGenerator.exact_kpoint(self, k_diff: np.ndarray, actual_Bcell: np.ndarray) -> dict
```

```text
Fold the momentum-conserving k-point to the first BZ.
```

### `PairGenerator.generate_exact_kpoint_list`

```python
PairGenerator.generate_exact_kpoint_list(self, search_mode: str = 'Brute_Force', num_kpoints: Union[int, str] = 'all', skip_partial_pair_ids: Optional[set] = None) -> List[dict]
```

```text
Build the list of k-points needed for the ``nscf_kpoints``
approach.  Writes partial pair info so the NSCF results can later be
matched back.

Parameters
----------
search_mode : {'Brute_Force', 'Max_Heap'}
    ``Brute_Force`` enumerates every combination (safe but O(N³)).
    ``Max_Heap`` walks combinations in descending probability order
    using a priority queue — only the top *num_kpoints* are generated,
    avoiding the full combinatorial explosion.
num_kpoints : int or 'all'
    How many combinations to keep (sorted by probability).  With
    ``Max_Heap``, this controls how many the heap pops (not a
    post-filter), so memory stays bounded.
```

### `PairGenerator.brute_force_pairs`

```python
PairGenerator.brute_force_pairs(self, partial_ids: Optional[dict] = None, existing_pair_ids: Optional[set] = None)
```

```text
Enumerate **all** triple combinations and resolve the fourth state
using the ``full_grid`` approach.
```

### `PairGenerator.max_heap_pairs`

```python
PairGenerator.max_heap_pairs(self, multiplier_top_k: int = 1, existing_pair_ids: Optional[set] = None)
```

```text
Priority-queue walk: retrieve the *top-N* most probable pairs
without enumerating all combinations.
```

### `PairGenerator.create_pairs`

```python
PairGenerator.create_pairs(self, multiplier: int = 1, nscf_folders: Optional[Union[str, List[str]]] = None, continue_from_files: Union[str, List[str]] = [], exact_kpoints_csv: Optional[Union[str, List[str]]] = None)
```

```text
Route pair generation to the appropriate algorithm.

Parameters
----------
multiplier : int
    Expansion factor for Max_Heap (higher → more candidates explored).
nscf_folders : str or list[str]
    Required for ``nscf_kpoints`` approach.
continue_from_files : str or list[str]
    CSV file(s) of previously-generated pairs. Supported for both
    Brute_Force and Max_Heap, and for full_grid and nscf_kpoints.
exact_kpoints_csv : str or None
    Explicit path to the ``exact_kpoints_<type>_<XX>.csv`` file.
    If *None*, the path is auto-discovered from ``results_folder``.
    Only used when *approach* = ``nscf_kpoints``.
```

## `MatrixElements`

```text
Manages parallel computation of Coulomb matrix elements for Auger pairs.

Parameters
----------
auger_instance : AugerCalculator
    The parent calculator (provides band data, volume, etc.).
auger_type : {'eeh', 'ehh'}
dielectric : float or 3x3 array-like
    Macroscopic dielectric constant or Cartesian dielectric tensor. Tensor
    input uses directional q-dependent model dielectric screening.
wavecar_files : str or list[str]
    Path(s) to WAVECAR files.
```

### `MatrixElements.read_matrix_elements_from_file`

```python
MatrixElements.read_matrix_elements_from_file(file_path: Union[str, List[str]]) -> List[dict]
```

```text
Read one JSONL file or a list of JSONL files of matrix elements.
```

### `MatrixElements.calculate_matrix_elements_parallel`

```python
MatrixElements.calculate_matrix_elements_parallel(self, wavecar_files: Union[str, List[str]], num_matrix_elements: Union[int, str] = 'all', add_suffix_name: str = '', continue_from_files: Union[str, List[str]] = []) -> List[dict]
```

```text
Compute |M|² for all (or top-N) pairs in parallel.

Parameters
----------
wavecar_files : str or list[str]
num_matrix_elements : int or 'all'
add_suffix_name : str
continue_from_files : str or list[str]
    JSONL files with previously computed elements (to skip).

Returns
-------
list[dict]
    Each dict has ``"pair_id"`` plus total, G=0, direct, and exchange
    matrix-element fields. All matrix-element fields are in eV^2.
```

## `auger.utilities`

### `get_firstCB_and_lastVB`

```python
get_firstCB_and_lastVB(data_energies: np.ndarray, Ef: float) -> Tuple[int, int]
```

```text
Identify the first conduction-band and last valence-band indices.

Parameters
----------
data_energies : ndarray, shape (nbands, nkpoints)
    Band energies at every k-point.
Ef : float
    Reference Fermi level (eV), usually the VASP ``EFERMI``.

Returns
-------
first_CB_index, last_VB_index : int
    Zero-based band indices.

Raises
------
ValueError
    If the gap is zero and the heuristic slope-change detection fails.
```

### `read_band_info`

```python
read_band_info(file_path: str) -> Dict
```

```text
Read the ``band_info.txt`` key-value file into a dictionary.
```

### `write_to_csv`

```python
write_to_csv(dict_array: List[Dict], file_name: str, folder_to_save: str = '') -> None
```

```text
Write a list of dictionaries to one or more CSV files.

Automatically splits into multiple files when the list exceeds 1 M rows
(with suffixes ``_1.csv``, ``_2.csv``, …).
```

### `current_approach_name`

```python
current_approach_name(approach: str) -> str
```

```text
Translate an earlier name of a k-point approach to the current one.
```

### `warn_unsupported_settings`

```python
warn_unsupported_settings(parameters: Dict) -> None
```

```text
Warn about VASP settings that this version of pyAuger does not support.
```

### `skip_completed_pair_files`

```python
skip_completed_pair_files(file_paths: Sequence[str]) -> List[str]
```

```text
Remove ``*_completed*.csv`` files from a list of pair tables.

``calculate_auger_rates`` writes the pairs again, with their contributions, to
``auger_<type>_pairs_<XX>_completed.csv``. A pattern such as
``auger_eeh_pairs_27_*.csv`` also matches that file, and reading it together
with the original table would count every pair twice. Completed files are kept
only when nothing else is given.
```

### `read_csv`

```python
read_csv(file_paths: Union[str, List[str]]) -> List[Dict]
```

```text
Read one or more CSV pair-table files and return a combined list of dicts.

Automatically deserialises columns that store Python lists as strings
(``k1``, ``k2``, …, ``k2_mapped``, etc.).
```

### `fermi_dirac`

```python
fermi_dirac(E: float, E_Fermi: float, T: float = 300.0) -> float
```

```text
Fermi–Dirac distribution *f(E)* at temperature *T* (K).
```

### `fold_kpoint_to_first_bz`

```python
fold_kpoint_to_first_bz(kpoint: np.ndarray, convention: str = 'vasp_centered') -> np.ndarray
```

```text
Fold a fractional k-point back into the first Brillouin zone.

Parameters
----------
kpoint : array-like, shape (3,)
    Fractional coordinates.
convention : {'zero_to_one', 'centered', 'vasp_centered'}
    - ``zero_to_one`` →  [0, 1)
    - ``centered``    → [-0.5, 0.5)
    - ``vasp_centered`` → (-0.5, 0.5]   *(default)*

Returns
-------
ndarray, shape (3,)
```

### `to_fractional_coordinate`

```python
to_fractional_coordinate(kpoint: np.ndarray, reciprocal_lattice: np.ndarray) -> np.ndarray
```

```text
Convert Cartesian k-point to fractional coordinates.
```

### `to_cartesian_coordinate`

```python
to_cartesian_coordinate(kpoint_frac: np.ndarray, reciprocal_lattice: np.ndarray) -> np.ndarray
```

```text
Convert fractional k-point to Cartesian coordinates.
```

### `delta_Gaussian`

```python
delta_Gaussian(x: float, FWHM: float = 0.05) -> float
```

```text
Gaussian approximation to the Dirac delta function.
```

### `delta_Lorentzian`

```python
delta_Lorentzian(x: float, FWHM: float = 0.03) -> float
```

```text
Lorentzian approximation to the Dirac delta function.
```

### `delta_Rectangular`

```python
delta_Rectangular(x: float, FWHM: float = 0.2) -> float
```

```text
Rectangular (box) approximation to the Dirac delta function.
```

### `I_ab`

```python
I_ab(G, Ga, dicta, dictb)
```

```text
Plane-wave overlap integral ⟨u_{a,k}|u_{b,k'}⟩ via a G-vector sum.

Parameters
----------
G : array-like
    Reciprocal-lattice vector (fractional).
Ga : ndarray
    G-vectors of wavefunction *a*.
dicta, dictb : dict
    Plane-wave coefficient dictionaries  {tuple(G): C_G}.

Returns
-------
complex
    The overlap integral.
```

### `calculate_epsilon`

```python
calculate_epsilon(q: np.ndarray, a: float, b: float, c: float) -> float
```

```text
k-dependent dielectric function:

.. math::
    \varepsilon(q) = 1 + \frac{1}{a + b\,q^2 + c\,q^4}

Parameters
----------
q : array-like
    Wave-vector (Å⁻¹), 3-D vector or scalar magnitude.
a, b, c : float
    Fitting parameters.
```

### `W`

```python
W(q_mag: float, epsilon: float, lam: float) -> float
```

```text
Screened Coulomb interaction (without the :math:`4\pi e^2` prefactor).

.. math::
    W(q) = \frac{1}{\varepsilon(q)\,(q^2 + \lambda^2)}

Parameters
----------
q_mag : float
    |q| in Å⁻¹.
epsilon : float
    Dielectric function at *q*.
lam : float
    Inverse Debye screening length (Å⁻¹).
```

### `normalize_dielectric_input`

```python
normalize_dielectric_input(dielectric) -> Tuple[Union[float, List[List[float]]], bool, float, Optional[np.ndarray]]
```

```text
Validate and normalize a scalar dielectric constant or 3x3 tensor.

Returns
-------
normalized, is_tensor, scalar_for_screening, tensor
    ``normalized`` is JSON-serializable. ``scalar_for_screening`` is the
    scalar dielectric used by existing scalar-only pieces such as Debye
    screening. For tensor input this is ``trace(tensor) / 3``.
```

### `directional_epsilon`

```python
directional_epsilon(q_vector: np.ndarray, epsilon_tensor: np.ndarray, *, assume_valid: bool = False) -> float
```

```text
Directional high-frequency longitudinal dielectric value.

``q_vector`` must be in Cartesian reciprocal coordinates. If ``|q|`` is
numerically zero, the direction is undefined; this helper uses
``trace(eps) / 3`` as the isotropic directional average for that limit.
```

### `directional_dependent_epsilon`

```python
directional_dependent_epsilon(q_vector: np.ndarray, epsilon_tensor: np.ndarray, b: float, c: float, *, assume_valid: bool = False) -> float
```

```text
Directional q-dependent model dielectric function for tensor input.

The scalar model is retained, but its scalar ``epsilon_inf`` is replaced by
the longitudinal value

.. math::
    \epsilon_{\infty,L}(\hat Q) = \hat Q^T \epsilon_\infty \hat Q

before evaluating

.. math::
    \epsilon(Q) = 1 + \left[
        (\epsilon_{\infty,L} - 1)^{-1} + b |Q|^2 + c |Q|^4
    \right]^{-1}

with the same unit convention as :func:`calculate_epsilon`.
```

### `directional_dependent_W`

```python
directional_dependent_W(q_vector: np.ndarray, epsilon_tensor: np.ndarray, lam: float, b: float = 0.0, c: float = 0.0, *, assume_valid: bool = False) -> float
```

```text
Directionally screened Coulomb interaction for a dielectric tensor.

This follows the same reduced convention as :func:`W`; the global Coulomb
prefactor used by matrix-element calculations is applied elsewhere.
Matrix-element callers supply ``b`` and ``c`` so tensor input uses the same
q-dependent model as the scalar dielectric path, with only
``epsilon_inf`` made directional. The ``b=c=0`` defaults are kept only for
backward-compatible direct helper calls.

.. math::
    W(Q) = \frac{1}{\epsilon_{\mathrm{model}}(Q)(|Q|^2 + \lambda^2)}

where ``epsilon_model`` is built from
``epsilon_inf_L = Qhat.T @ epsilon_tensor @ Qhat``.
```

### `convert_seconds`

```python
convert_seconds(seconds: float) -> Tuple[int, int, int, int]
```

```text
Convert *seconds* to ``(days, hours, minutes, seconds)``.
```

### `calculate_kpoints`

```python
calculate_kpoints(poscar_path, kspacing)
```

```text
Calculate the number of k-points in each reciprocal lattice direction based on a given KSPACING.

Parameters:
    poscar_path (str): Path to the POSCAR file.
    kspacing (float): Value of KSPACING in Å^-1.

Returns:
    tuple: A tuple containing the number of k-points (Ni1, Ni2, Ni3).
```

### `read_nscf_results`

```python
read_nscf_results(nscf_folders: Union[str, List[str]]) -> Tuple[np.ndarray, list, list, list]
```

```text
Read band-structure data from one or more completed NSCF folders.

Returns
-------
data_energies, kpoints_cart, kpoints_frac, kpoints_weights
```

### `create_nscf_inputs`

```python
create_nscf_inputs(scf_folder: str, nscf_folder: str, exact_kpoints_table: Union[str, List[str]], auger_type: str = 'eeh', num_kpoints_per_file: Union[int, str] = 'all', nscf_settings: Optional[Dict[str, Union[int, str]]] = None, efermi: Optional[float] = None, continue_from_folders: Union[str, List[str]] = []) -> None
```

```text
Generate VASP NSCF input files from an SCF folder and exact-kpoint table.

Collects all physically unique k-points needed across all Auger pairs.
Target k-points and SCF-side k-points are deduplicated together by folded
fractional coordinate, so the same coordinate is never written twice just
because it appears in different pair roles. The unique coordinates are
distributed globally across NSCF folders, exactly
``num_kpoints_per_file`` k-points per folder.  No k-point is ever listed
twice across the NSCF KPOINTS files.

Each CSV row is updated with per-k-point location fields:

* ``k#_wc_index``   — which NSCF folder (1-based) the k-point lives in
* ``k#_nscf_index`` — its 0-based position within that folder's KPOINTS

Parameters
----------
scf_folder : str
    Path to the completed SCF calculation.
nscf_folder : str
    Base output path for NSCF folder(s).
exact_kpoints_table : str or list[str]
    CSV file(s) generated by ``create_exact_kpoint_list()``.
auger_type : {'eeh', 'ehh'}
    Determines which k-points are "target" vs "SCF-side".
num_kpoints_per_file : int or 'all'
    Split into multiple folders if int; single folder if ``'all'``.
nscf_settings : dict, optional
    Additional INCAR settings to override defaults.
efermi : float, optional
    Fermi level to use for the NSCF calculation as a reference level.
continue_from_folders : str or list[str], optional
    Previous ``NSCF_<type>_<N>`` folders to reuse read-only. New folders
    start after the largest previous suffix, and existing KPOINTS rows are
    reused when exact-kpoint table rows require an already generated
    k-point.
```

### `generate_adaptive_nscf_inputs`

```python
generate_adaptive_nscf_inputs(vasp_folder: str, output_base: str, firstCB_index: int, dense_grid: Union[int, Tuple[int, int, int]] = 5, radius_frac: float = 0.15, n_extrema: int = 1, num_kpoints_per_file: Union[int, str] = 'all', chgcar_path: Optional[str] = None, nscf_settings: Optional[Dict[str, Union[int, str]]] = None, nscf_kpoints_mode: bool = False, poscar_path: Optional[str] = None, kgrid: Optional[Union[int, str, Sequence[int]]] = None, match_tolerance: float = 0.05) -> List[str]
```

```text
Read a coarse VASP calculation, sample k-points densely around CBM/VBM,
and create NSCF input folders ready for VASP.

The resulting NSCF folders, once computed by VASP, can be fed directly
into ``AugerCalculator.parse_BS_data(folder_path=[...])`` together
with the original coarse folder. For full-grid workflows, the source
calculation should already contain the full BZ grid (typically
``ISYM=-1``). For nscf-kpoints workflows, set ``nscf_kpoints_mode=True``
to expand a symmetry-reduced source mesh to the full BZ before locating
extrema.

Parameters
----------
vasp_folder : str
    Path to a completed (coarse) VASP calculation with at least
    ``vasprun.xml``, ``EIGENVAL``, ``KPOINTS``, ``POSCAR``, and
    ``POTCAR``.
output_base : str
    Base directory where NSCF folders will be created
    (``NSCF_adaptive_1/``, ``NSCF_adaptive_2/``, …).
firstCB_index : int
    Index of the first conduction band in the VASP output.  This is
    needed to identify which bands correspond to the CBM and VBM.
dense_grid : int or (int, int, int)
    Number of sampling points per direction around each extremum
    in fractional coordinates.  A scalar is broadcast to all three
    directions.
radius_frac : float
    Half-width of the sampling cube around each extremum in
    fractional reciprocal-space units (e.g. 0.15 means ±0.15
    around the extremum in each direction).
n_extrema : int
    How many CBM / VBM extrema to refine around (sorted by energy).
    Use >1 if the material has degenerate pockets (e.g. L-point
    valleys in PbSe).
num_kpoints_per_file : int or 'all'
    Maximum k-points per NSCF folder.  ``'all'`` puts everything in
    one folder.
chgcar_path : str or None
    Path to a converged ``CHGCAR`` to copy into each NSCF folder.
    If ``None``, defaults to ``vasp_folder/CHGCAR``.
nscf_settings : dict or None
    INCAR overrides for NSCF mode.  Defaults to standard NSCF
    settings (ICHARG=11, ISYM=-1, LWAVE=True, etc.).
nscf_kpoints_mode : bool
    If ``True``, treat ``vasp_folder`` as a symmetry-reduced calculation
    and expand its irreducible k-points to the full BZ for the extrema
    search. This mode requires a regular VASP k-mesh and a POSCAR.
poscar_path : str or None
    Structure file used for symmetry expansion when
    ``nscf_kpoints_mode=True``. Defaults to ``vasp_folder/POSCAR``.
kgrid : int, sequence of 3 ints, str, or None
    K-point mesh dimensions used for symmetry expansion. If ``None``,
    the mesh is inferred from the source KPOINTS read by ``vasprun.xml``.
match_tolerance : float
    Fractional-coordinate tolerance for matching stored irreducible
    k-points to the symmetry-reduced mesh.

Returns
-------
list[str]
    Paths to the created NSCF folders, ready for VASP execution.
```

## C++ input preparation

### `prepare_pair_generation_input.prepare`

```python
prepare_pair_generation_input.prepare(*, results_folder: str, output: str, task: str, auger_type: str, approach: str, CB_window: float, VB_window: float, num_to_keep: str, search_mode: str = 'Max_Heap', multiplier: int = 1, T: float = 300.0, nd: float = 0.0, delta_n: float = 0.0, force_recompute_carriers: bool = False, poscar_path: str | None = None, is_expanded_from_irreducible: bool = False, vasp_folder_to_expand: Union[int, str] = 'all', nscf_folders: Sequence[str] | None = None, exact_kpoints_csv: Sequence[str] | None = None, continue_from_files: Sequence[str] | None = None) -> None
```

```text
Prepare binary input for the standalone C++ Auger pair generator.

This bridge keeps the existing Python parsing, carrier-concentration, NSCF
reading, and symmetry-expansion logic in one place, then exports the initialized
PairGenerator state to a compact binary file consumed by ``pair_generation_calc``.

Examples
--------
Generate exact-kpoint table input::

    python -m auger.cpp.prepare_pair_generation_input \
        --task exact_kpoints \
        --results_folder /path/to/results \
        --auger_type eeh \
        --CB_window 0.5 \
        --VB_window 0.5 \
        --num_to_keep 100000 \
        --poscar_path /path/to/POSCAR \
        --is_expanded_from_irreducible \
        --output cpp_pair_input.bin

Generate full-grid pair-table input::

    python -m auger.cpp.prepare_pair_generation_input \
        --task pairs \
        --approach full_grid \
        --results_folder /path/to/results \
        --auger_type eeh \
        --CB_window 0.5 \
        --VB_window 0.5 \
        --num_to_keep all \
        --output cpp_pair_input.bin

Then run::

    ./pair_generation_calc cpp_pair_input.bin output_pairs.csv
```

### `prepare_cpp_input.prepare`

```python
prepare_cpp_input.prepare(results_folder: str, wavecar_files: List[str], pairs_csv: List[str], auger_type: str, dielectric, firstCB_index: int, lastVB_index: int, output_path: str, mapping_csv: str | None = None, num_matrix_elements: str | int = 'all', continue_from_files: str | List[str] | None = None, T: float = 300.0, nd: float = 0.0)
```

```text
Prepare a binary input file for the standalone C++ matrix-element calculator.

This script extracts all needed wavefunction data from WAVECAR files and pair
information from the AugerCalculator, writing a single ``.bin`` file that the
C++ executable reads.

Usage (from your job script)::

    python -m auger.cpp.prepare_cpp_input \
        --results_folder  /path/to/results/nscf_kpoints \
        --wavecar_files   /path/to/VASP1/WAVECAR /path/to/NSCF_1/WAVECAR ... \
        --pairs_csv       /path/to/auger_eeh_pairs_47.csv \
        --auger_type      eeh \
        --dielectric      15.7 \
        --firstCB_index   10 \
        --lastVB_index    9 \
        --mapping_csv     /path/to/kpoints_mapping.csv \
        --output          cpp_input.bin

Then run the C++ calculator::

    ./matrix_element_calc cpp_input.bin output_1.jsonl [num_threads]

The output JSONL chunks have the same format as the Python version and can be
loaded back with ``AugerCalculator.read_matrix_elements()``.

``--dielectric`` may be a scalar or a JSON 3x3 tensor such as
``'[[16,0,0],[0,15,0],[0,0,14]]'``. Tensor input is passed to the C++
calculator for directional q-dependent model dielectric screening.
```
