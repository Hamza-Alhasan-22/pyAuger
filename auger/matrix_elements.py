"""
MatrixElements — Coulomb matrix element |M|² calculation.

Computes the screened Coulomb interaction matrix elements for Auger
transitions using plane-wave coefficients read from VASP WAVECAR files
(via *pyvaspwfc*).

The heavy lifting runs in a multiprocessing ``Pool`` (spawn context) so that
each worker loads its own WAVECAR handle.  Three caches (G-vectors, plane-wave
coefficients, and coefficient dictionaries) are kept per-worker to avoid
redundant I/O.

Direct, exchange, and interference terms are all included::

    |M|² = |M_d|² + |M_x|² + |M_d - M_x|²  (× prefactor)
"""

from __future__ import annotations

import json
import os
import glob
from multiprocessing import cpu_count, get_context
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import vaspwfc as vwfc
# from pyvaspwfc import vaspwfc as vwfc

from . import utilities as ut
from .constants import (
    ALPHA_PENN,
    ANGSTROM,
    EPSILON_0,
    HBAR,
    M_E,
    MATRIX_FACTOR,
    eV,
)


# ======================================================================
# Worker-level globals (initialised once per spawned process)
# ======================================================================
_wfcs: list = []
_Gvec_cache: Dict = {}
_Cg_cache: Dict = {}
_Dict_cache: Dict = {}


def _init_worker(wavecar_files: List[str]):
    """Initialiser for each Pool worker — opens WAVECAR handles."""
    global _wfcs
    _wfcs = [vwfc.vaspwfc(f) for f in wavecar_files]


def _get_Gvec(ikpt: int, wc_idx: int = 0) -> np.ndarray:
    key = (ikpt, wc_idx)
    if key not in _Gvec_cache:
        _Gvec_cache[key] = _wfcs[wc_idx].gvectors(ikpt=ikpt + 1)
    return _Gvec_cache[key]


def _get_Cg(ikpt: int, iband: int, wc_idx: int = 0) -> np.ndarray:
    key = (ikpt, iband, wc_idx)
    if key not in _Cg_cache:
        _Cg_cache[key] = _wfcs[wc_idx].readBandCoeff(
            ispin=1, ikpt=ikpt + 1, iband=iband + 1, norm=True
        )
    return _Cg_cache[key]


def _get_coeff_dict(ikpt: int, iband: int, wc_idx: int = 0) -> dict:
    key = (ikpt, iband, wc_idx)
    if key not in _Dict_cache:
        G = _get_Gvec(ikpt, wc_idx)
        C = _get_Cg(ikpt, iband, wc_idx)
        _Dict_cache[key] = {tuple(G[n]): C[n] for n in range(len(G))}
    return _Dict_cache[key]


def wavecar_k_vectors(pair: dict, wavecars: Sequence, true_Bcell: np.ndarray, auger_type: str):
    """
    Return the four k-points as stored in the WAVECAR, and the umklapp vector.

    The plane-wave coefficients of a state belong to the k-point written in the
    WAVECAR, which is folded into the first Brillouin zone. The momentum-conserving
    fourth k-point can lie outside the zone, so the four stored k-points satisfy

        eeh:  k1 + k3 - k2 - k4 = Delta
        ehh:  k2 + k3 - k1 - k4 = Delta

    where Delta is a reciprocal-lattice vector (zero when nothing was folded).
    The second overlap integral is then evaluated at ``G_prime - G`` with
    ``G_prime = -Delta``.

    Parameters
    ----------
    pair : dict
        Auger pair with ``k#``, ``k#_index`` and, for NSCF folders, the 1-based
        ``k#_wc_index``.
    wavecars : sequence of vaspwfc
        Open WAVECAR readers, in ``k#_wc_index`` order.
    true_Bcell : (3, 3) array
        Reciprocal lattice (rows, 1/Angstrom, including 2*pi).
    auger_type : {'eeh', 'ehh'}

    Returns
    -------
    k_cart : list of 4 arrays
        Cartesian k-points (1/Angstrom) as stored in the WAVECAR.
    G_prime : (3,) int array

    Raises
    ------
    ValueError
        If a k-point of the pair is not the one stored at that WAVECAR index,
        for example because the WAVECAR comes from an older run.
    """
    k_frac = []
    for i in range(1, 5):
        wc_index = pair.get(f"k{i}_wc_index")
        wavecar = wavecars[0 if wc_index is None else int(wc_index) - 1]
        stored = np.asarray(wavecar._kvecs[int(pair[f"k{i}_index"])], dtype=float)
        listed = np.asarray(ut.to_fractional_coordinate(pair[f"k{i}"], true_Bcell), dtype=float)
        shift = listed - stored
        if not np.allclose(shift, np.rint(shift), rtol=0, atol=1e-4):
            raise ValueError(
                f"k{i} = {np.round(listed, 5).tolist()} of this pair does not match the "
                f"WAVECAR k-point {np.round(stored, 5).tolist()} at the same index. "
                "Check that the WAVECAR belongs to the current KPOINTS file."
            )
        k_frac.append(stored)

    k1, k2, k3, k4 = k_frac
    if auger_type == "eeh":
        delta = k1 + k3 - k2 - k4
    else:
        delta = k2 + k3 - k1 - k4
    G_prime = -np.rint(delta).astype(int)
    return [np.dot(k, true_Bcell) for k in k_frac], G_prime


def _screened_W(
    q_vec: np.ndarray,
    dielectric_mode: str,
    dielectric_tensor,
    inv_debye: float,
    a_fit: float,
    b_fit: float,
    c_fit: float,
) -> float:
    """Dispatch scalar/Penn or tensor directional q-dependent screening."""
    q_mag = float(np.linalg.norm(q_vec))
    if dielectric_mode == "tensor":
        return ut.directional_dependent_W(
            q_vec, dielectric_tensor, inv_debye, b_fit, c_fit, assume_valid=True
        )
    eps_q = ut.calculate_epsilon(q_mag, a_fit, b_fit, c_fit)
    return ut.W(q_mag, eps_q, inv_debye)


def _overlap_table(Ga: np.ndarray, Ca: np.ndarray, Gb: np.ndarray, Cb: np.ndarray):
    """
    All nonzero overlaps I_ab(G) = sum_G1 conj(c_a(G1)) c_b(G1 - G).

    I_ab is nonzero only for G = G1 - G2 with G1 in Ga and G2 in Gb, so the
    table is built from all plane-wave pairs. It also covers G-vectors that
    are in none of the four G-vector sets of the pair.

    Returns
    -------
    (lower, shape, values, present)
        ``values`` and ``present`` are arrays of the given shape, indexed by
        G - lower. ``present`` marks the G-vectors that occur as a difference.
    """
    lower = Ga.min(axis=0) - Gb.max(axis=0)
    shape = tuple(int(n) for n in Ga.max(axis=0) - Gb.min(axis=0) - lower + 1)
    values = np.zeros(shape, dtype=complex)
    present = np.zeros(shape, dtype=bool)
    conj_Ca = np.conj(Ca)
    # One plane wave of b at a time: the differences Ga - g_b are all distinct.
    for g_b, c_b in zip(Gb, Cb):
        index = tuple((Ga - g_b - lower).T)
        values[index] += conj_Ca * c_b
        present[index] = True
    return lower, shape, values, present


def _coulomb_sum(first, second, G_prime, k_a, k_b, true_Bcell, screen):
    """
    Sum of I_first(G) * I_second(G' - G) * W(k_a - k_b + G) over all G where
    both overlaps are nonzero. Also returns the G = 0 term.
    """
    lower1, shape1, values1, present1 = first
    lower2, shape2, values2, present2 = second
    G = np.argwhere(present1) + lower1
    H = G_prime - G
    inside = np.all((H >= lower2) & (H < lower2 + np.array(shape2)), axis=1)
    G, H = G[inside], H[inside]
    keep = present2[tuple((H - lower2).T)]
    G, H = G[keep], H[keep]
    I1 = values1[tuple((G - lower1).T)]
    I2 = values2[tuple((H - lower2).T)]
    total = 0.0 + 0.0j
    G0_term = 0.0 + 0.0j
    for g, a, b in zip(G, I1, I2):
        term = a * b * screen(k_a - k_b + np.dot(g, true_Bcell))
        total += term
        if not g.any():
            G0_term = term
    return total, G0_term


# ======================================================================
# Worker function  (top-level so it can be pickled)
# ======================================================================
def _calc_matrix_element(args) -> dict:
    """
    Compute |M|² for one pair.  Runs inside a Pool worker.

    Returns ``{"pair_id": ..., "|M|^2": ...}`` on success,
    or ``{"pair_id": ..., "error": ...}`` on failure.
    """
    (pair_dict, auger_type, dielectric_mode, dielectric_scalar, dielectric_tensor,
     inv_debye, matrix_factor, V_m3, a_fit, b_fit, c_fit, true_Bcell) = args

    try:
        pid = pair_dict["pair_id"]
        # Determine per-k WAVECAR indices (0-based for _wfcs list)
        if pair_dict.get("k1_wc_index") is not None:
            # Nscf-kpoints path: k#_wc_index is 1-based → convert to 0-based
            wc_k1 = int(pair_dict["k1_wc_index"]) - 1
            wc_k2 = int(pair_dict["k2_wc_index"]) - 1
            wc_k3 = int(pair_dict["k3_wc_index"]) - 1
            wc_k4 = int(pair_dict["k4_wc_index"]) - 1
        else:
            # Non-exact pairs (full-grid): all k-points come from first WAVECAR
            wc_k1 = wc_k2 = wc_k3 = wc_k4 = 0
        for _lbl, _wi in (("k1", wc_k1), ("k2", wc_k2), ("k3", wc_k3), ("k4", wc_k4)):
            if _wi >= len(_wfcs):
                return {"pair_id": pid,
                        "error": f"{_lbl}_wc_index={_wi+1} >= {len(_wfcs)} WAVECAR files"}

        # k-points as stored in the WAVECAR, and the umklapp vector between them
        (k1, k2, k3, k4), G_prime = wavecar_k_vectors(
            pair_dict, _wfcs, true_Bcell, auger_type
        )

        k1_i = pair_dict["k1_index"]
        k2_i = pair_dict["k2_index"]
        k3_i = pair_dict["k3_index"]
        k4_i = pair_dict["k4_index"]
        E1_i = pair_dict["E1_index"]
        E2_i = pair_dict["E2_index"]
        E3_i = pair_dict["E3_index"]
        E4_i = pair_dict["E4_index"]

        # Each k-point reads from its own WAVECAR folder (wc_k1..wc_k4 already set above)
        G1 = _get_Gvec(k1_i, wc_k1)
        G2 = _get_Gvec(k2_i, wc_k2)
        G3 = _get_Gvec(k3_i, wc_k3)
        G4 = _get_Gvec(k4_i, wc_k4)

        C1 = _get_Cg(k1_i, E1_i, wc_k1)
        C2 = _get_Cg(k2_i, E2_i, wc_k2)
        C3 = _get_Cg(k3_i, E3_i, wc_k3)
        C4 = _get_Cg(k4_i, E4_i, wc_k4)

        def screen(q):
            return _screened_W(q, dielectric_mode, dielectric_tensor, inv_debye, a_fit, b_fit, c_fit)

        # Direct term:   sum_G I_34(G) I_12(G'-G) W(k3-k4+G)   (eeh)
        #                sum_G I_21(G) I_34(G'-G) W(k2-k1+G)   (ehh)
        # Exchange term: states 2 and 4 exchanged
        if auger_type == "eeh":
            Md_sum, Md_G0 = _coulomb_sum(_overlap_table(G3, C3, G4, C4), _overlap_table(G1, C1, G2, C2),
                                         G_prime, k3, k4, true_Bcell, screen)
            Mx_sum, Mx_G0 = _coulomb_sum(_overlap_table(G3, C3, G2, C2), _overlap_table(G1, C1, G4, C4),
                                         G_prime, k3, k2, true_Bcell, screen)
        else:
            Md_sum, Md_G0 = _coulomb_sum(_overlap_table(G2, C2, G1, C1), _overlap_table(G3, C3, G4, C4),
                                         G_prime, k2, k1, true_Bcell, screen)
            Mx_sum, Mx_G0 = _coulomb_sum(_overlap_table(G2, C2, G4, C4), _overlap_table(G3, C3, G1, C1),
                                         G_prime, k2, k4, true_Bcell, screen)

        prefactor = matrix_factor ** 2 / (V_m3 ** 2 * eV ** 2)

        Md2 = np.abs(Md_sum) ** 2
        Mx2 = np.abs(Mx_sum) ** 2
        Mdx2 = np.abs(Md_sum - Mx_sum) ** 2
        M2 = float((Md2 + Mx2 + Mdx2) * prefactor)

        Md2_0 = np.abs(Md_G0) ** 2
        Mx2_0 = np.abs(Mx_G0) ** 2
        Mdx2_0 = np.abs(Md_G0 - Mx_G0) ** 2
        M2_0 = float((Md2_0 + Mx2_0 + Mdx2_0) * prefactor)

        return {"pair_id": pid, "|M|^2": M2, "|M(G=0)|^2": M2_0,
                "|Md|^2": float(Md2 * prefactor), "|Mx|^2": float(Mx2 * prefactor),
                "|Md(G=0)|^2": float(Md2_0 * prefactor),
                "|Mx(G=0)|^2": float(Mx2_0 * prefactor)}

    except Exception as exc:  # noqa: BLE001
        return {"pair_id": pair_dict.get("pair_id", "unknown"), "error": str(exc)}


# ======================================================================
# MatrixElements class
# ======================================================================
class MatrixElements:
    """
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
    """

    def __init__(
        self,
        auger_instance,
        auger_type: str,
        dielectric,
        wavecar_files: Union[str, List[str]] = "WAVECAR",
    ):
        self.auger_type = auger_type
        self.auger = auger_instance
        (
            self.dielectric,
            self.dielectric_is_tensor,
            self.dielectric_scalar,
            self.dielectric_tensor,
        ) = ut.normalize_dielectric_input(dielectric)

        if isinstance(wavecar_files, str):
            wavecar_files = [wavecar_files]
        for wf in wavecar_files:
            if not os.path.exists(wf):
                raise FileNotFoundError(f"WAVECAR not found: {wf}")
        self.wavecar_files = wavecar_files

        self.V_m3 = auger_instance.volume * 1e-30
        self.inverse_debye = self._compute_debye_screening()

    # ---- Debye screening ----
    def _compute_debye_screening(self) -> float:
        """Compute combined electron + hole inverse Debye length (Å⁻¹)."""
        ai = self.auger
        kB_T = 8.617333262145e-5 * ai.T  # eV
        q = eV

        # Electron contribution
        dE_n = ai.Efn - ai.CBM
        if dE_n < 0 or dE_n < 1.5 * kB_T:
            lam_e = np.sqrt(self.dielectric_scalar * EPSILON_0 * kB_T * q
                            / ((ai.n * 1e6) * q ** 2)) * 1e10
        else:
            lam_e = np.sqrt(self.dielectric_scalar * EPSILON_0 * dE_n * eV
                            / (1.5 * (ai.n * 1e6) * q ** 2)) * 1e10

        # Hole contribution
        dE_p = ai.VBM - ai.Efp
        if dE_p < 0 or dE_p < 1.5 * kB_T:
            lam_h = np.sqrt(self.dielectric_scalar * EPSILON_0 * kB_T * q
                            / ((ai.p * 1e6) * q ** 2)) * 1e10
        else:
            lam_h = np.sqrt(self.dielectric_scalar * EPSILON_0 * dE_p * eV
                            / (1.5 * (ai.p * 1e6) * q ** 2)) * 1e10

        inv = np.sqrt(1.0 / lam_e ** 2 + 1.0 / lam_h ** 2)
        if self.dielectric_is_tensor:
            print(
                "  Dielectric tensor mode: Debye screening uses "
                f"trace(epsilon)/3 = {self.dielectric_scalar:.6g}"
            )
        print(f"  Inverse Debye length: {inv:.6f} Å⁻¹")
        return inv

    # ---- I/O ----
    @staticmethod
    def read_matrix_elements_from_file(file_path: Union[str, List[str]]) -> List[dict]:
        """Read one JSONL file or a list of JSONL files of matrix elements."""
        if isinstance(file_path, str):
            file_paths = [file_path]
        else:
            file_paths = list(file_path)
        rows: List[dict] = []
        for fp in file_paths:
            with open(fp, "r") as f:
                rows.extend(json.loads(line.strip()) for line in f if line.strip())
        return rows

    # ---- Main parallel calculation ----
    def calculate_matrix_elements_parallel(
        self,
        wavecar_files: Union[str, List[str]],
        num_matrix_elements: Union[int, str] = "all",
        add_suffix_name: str = "",
        continue_from_files: Union[str, List[str]] = [],
    ) -> List[dict]:
        """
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
        """
        if isinstance(wavecar_files, str):
            wavecar_files = [wavecar_files]
        if isinstance(continue_from_files, str):
            continue_from_files = [continue_from_files]

        suffix = f"_{add_suffix_name}" if add_suffix_name else ""
        out_dir = self.auger.results_folder.rstrip("/")
        output_base = os.path.join(
            out_dir, f"{self.auger_type}_matrix_elements_{self.auger.XX}{suffix}"
        )
        output_files_existing = sorted(
            glob.glob(f"{output_base}_*.jsonl"),
            key=lambda p: int(os.path.splitext(p)[0].rsplit("_", 1)[-1])
            if os.path.splitext(p)[0].rsplit("_", 1)[-1].isdigit()
            else 10**12,
        )
        output_files_resolved = {os.path.realpath(p) for p in output_files_existing}
        not_continued = [p for p in output_files_existing if os.path.realpath(p)
                         not in {os.path.realpath(cf) for cf in continue_from_files}]
        if not_continued:
            names = ", ".join(os.path.basename(p) for p in not_continued)
            print(f"  Warning: {names} already exist(s) in {out_dir}. New matrix elements are "
                  "added to the end of these files, so pairs that are already in them will "
                  "appear twice. Pass the files as continue_from_files to skip the pairs "
                  "already computed, or remove them to start again.")

        sorted_pairs = sorted(
            self.auger.auger_pairs_dicts[self.auger_type],
            key=lambda x: x["probability"], reverse=True,
        )

        # ---- Skip already-computed pairs ----
        calculated: List[dict] = []
        calculated_to_write: List[dict] = []
        if continue_from_files:
            done_ids: set = set()
            for cf in continue_from_files:
                if not os.path.exists(cf):
                    print(f"  Warning: {cf} not found, skipping.")
                    continue
                data = self.read_matrix_elements_from_file(cf)
                is_output_file = os.path.realpath(cf) in output_files_resolved
                for m in data:
                    if m.get("error") is None:
                        done_ids.add(m["pair_id"])
                        resumed = dict(m)
                        calculated.append(resumed)
                        if not is_output_file:
                            calculated_to_write.append(resumed)
            sorted_pairs = [p for p in sorted_pairs if p["pair_id"] not in done_ids]
            print(f"  {len(sorted_pairs):,} pairs remaining after skipping {len(done_ids):,}")

        if num_matrix_elements != "all":
            sorted_pairs = sorted_pairs[:max(0, num_matrix_elements)]

        # ---- Validate WAVECAR configuration ----
        if sorted_pairs and sorted_pairs[0].get("k1_wc_index") is not None:
            # Nscf-kpoints path: k#_wc_index is 1-based; find highest folder index used
            max_wc_1based = max(
                (int(p.get(f"k{i}_wc_index", 1) or 1)
                 for p in sorted_pairs for i in range(1, 5)),
                default=1,
            )
            if max_wc_1based > len(wavecar_files):
                raise ValueError(
                    f"Pairs require k#_wc_index up to {max_wc_1based}, but only "
                    f"{len(wavecar_files)} WAVECAR file(s) provided."
                )

        n_workers = max(1, cpu_count() - 1)
        print(f"\n  Computing {len(sorted_pairs):,} matrix elements on {n_workers} cores …")

        # ---- Penn-model dielectric fit parameters ----
        if self.dielectric_is_tensor and abs(self.dielectric_scalar - 1.0) <= 1e-14:
            a = np.inf
        else:
            a = (self.dielectric_scalar - 1) ** -1
        b = ALPHA_PENN / self.auger.q_TF ** 2
        c = HBAR ** 2 / (4 * M_E ** 2 * self.auger.omega_p ** 2)

        wfc0 = vwfc.vaspwfc(self.wavecar_files[0])
        true_Bcell = wfc0._Bcell * (2 * np.pi)

        args_list = [
            (d, self.auger_type,
             "tensor" if self.dielectric_is_tensor else "scalar",
             self.dielectric_scalar, self.dielectric_tensor,
             self.inverse_debye,
             MATRIX_FACTOR, self.V_m3, a, b, c, true_Bcell)
            for d in sorted_pairs
        ]

        # ---- Chunked JSONL writer ----
        chunk_size = 1_000_000
        written_files: List[str] = []
        part_index = 1
        rows_in_part = 0
        writer = None

        def _count_lines(path: str) -> int:
            if not os.path.exists(path):
                return 0
            with open(path, "r") as fh:
                return sum(1 for _ in fh)

        def _open_next_part():
            nonlocal part_index, rows_in_part, writer
            if writer is not None:
                writer.close()
            while True:
                path = f"{output_base}_{part_index}.jsonl"
                rows_in_part = _count_lines(path)
                if rows_in_part < chunk_size:
                    break
                part_index += 1
            writer = open(path, "a")
            if path not in written_files:
                written_files.append(path)

        def _write_row(row: dict):
            nonlocal part_index, rows_in_part, writer
            if writer is None or rows_in_part >= chunk_size:
                if writer is not None:
                    part_index += 1
                _open_next_part()
            writer.write(json.dumps(row) + "\n")
            writer.flush()
            rows_in_part += 1

        # ---- Write previously-known elements first ----
        for row in calculated_to_write:
            _write_row(row)

        # ---- Pool execution ----
        results: List[dict] = []
        total = len(args_list)
        try:
            ctx = get_context("spawn")
            with ctx.Pool(processes=n_workers,
                          initializer=_init_worker,
                          initargs=(wavecar_files,)) as pool:
                for result in pool.imap_unordered(_calc_matrix_element, args_list):
                    _write_row(result)
                    results.append(result)
                    done = len(results)
                    if done % 100 == 0 or done == total:
                        pct = done / total * 100
                        avg = np.mean([r.get("|M|^2", 0) for r in results[-100:]])
                        print(f"    [{done:6d}/{total}] {pct:5.1f}%  avg |M|²={avg:.4e} eV²",
                              end="\r")
                    # Check: if the result has an error, stop and raise an error:
                    if result.get("error") is not None:
                        raise RuntimeError(f"Error in pair {result['pair_id']}: {result['error']}")
        finally:
            if writer is not None:
                writer.close()

        if written_files:
            print("\n  Saved matrix elements:")
            for path in written_files:
                print(f"    {path}")
        return results + calculated
