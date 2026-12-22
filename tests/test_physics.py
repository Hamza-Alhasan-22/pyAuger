"""
Physics tests: values that can be checked independently of the pyAuger code.

1. The Auger coefficient of a single pair against a hand calculation.
2. The Coulomb matrix element, with and without umklapp, against a calculation
   that labels every plane wave by its absolute momentum k + G. That reference
   needs no umklapp vector and no sign convention.
3. The same check on the real InAs WAVECAR of the repository.
4. The InAs reference coefficients against a recalculation from the shipped
   pairs and matrix elements.
"""

import itertools
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from auger import AugerCalculator
from auger import matrix_elements as me
from auger.constants import ALPHA_PENN, HBAR, M_E, MATRIX_FACTOR, eV

REPO = Path(__file__).resolve().parents[1]
INAS = REPO / "test-files" / "InAs"
SCF = INAS / "full-grid-scf-3"


def assert_close(value, expected, rtol):
    """Relative comparison only: these numbers are far below pytest.approx's default abs=1e-12."""
    np.testing.assert_allclose(value, expected, rtol=rtol, atol=0)


# ======================================================================
# 1. One pair, by hand
# ======================================================================
class TestSinglePairCoefficient:
    """
    C = (4 pi / hbar) (1 / V) P |M|^2 delta(0) w^3 / (n^2 p)

    P = 0.01, |M|^2 = 0.5 eV^2, V = 100 A^3, w = 1/64,
    n = 2e17 cm^-3, p = 1e17 cm^-3, Gaussian with FWHM = 0.05 eV at dE = 0:

    delta(0)       = 2 sqrt(ln 2 / pi) / FWHM = 18.7887 eV^-1
    P |M|^2 delta  = 0.0939437 eV      = 1.505144e-20 J
    4 pi / hbar    = 1.19161e35 J^-1 s^-1
    w^3            = 3.81470e-6
    1 / V          = 1e28 m^-3
    numerator      = 6.841825e37 m^-3 s^-1
    n^2 p          = 4e69 m^-9
    C_n            = 1.710456e-32 m^6/s = 1.710456e-20 cm^6/s
    C_p uses p^2 n = 2e69 m^-9, so it is twice as large.
    """

    @pytest.mark.parametrize("auger_type, expected", [("eeh", 1.710456e-20), ("ehh", 3.420913e-20)])
    def test_matches_hand_calculation(self, loaded_calculator, tmp_path, auger_type, expected):
        calc = loaded_calculator
        calc.results_folder = str(tmp_path)
        calc.n, calc.p = 2e17, 1e17
        energies = (dict(E1=1.0, E2=2.0, E3=1.0, E4=0.0) if auger_type == "eeh"
                    else dict(E1=1.0, E2=0.0, E3=0.0, E4=-1.0))
        pair = dict(pair_id="one", probability=0.01, kw1=1/64, kw2=1/64, kw3=1/64, kw4=1/64, **energies)
        calc.auger_pairs_dicts[auger_type] = [pair]
        calc.matrix_elements_dicts[auger_type] = [{"pair_id": "one", "|M|^2": 0.5}]
        calc.is_matrix_elements_calculated[auger_type] = True

        rows = calc.calculate_auger_rates(auger_type, delta_function=("Gaussian",), FWHM=(0.05,))
        assert_close(rows[0]["Auger coefficient"], expected, rtol=1e-5)


# ======================================================================
# 2. Matrix element with synthetic plane waves
# ======================================================================
N = 4  # k-points are multiples of 1/4


class FakeWavecar:
    """Minimal stand-in for pyvaspwfc: random states on a 4x4x4 mesh."""

    _Bcell = np.array([[0.20, 0.01, 0.00], [0.00, 0.22, 0.02], [0.01, 0.00, 0.25]])

    def __init__(self, seed=7, padded=True):
        axis = [-1, 0, 1, 2]
        self.mesh = np.array(list(itertools.product(axis, axis, axis)))
        self._kvecs = self.mesh / N
        # Coefficients are non-zero for |G| <= 1. A padded table reaches |G| <= 2,
        # so that every difference G - G' of two such vectors is in it. An
        # unpadded table, as in a real WAVECAR, holds only the vectors of the state.
        reach = 2 if padded else 1
        self.G = np.array(list(itertools.product(range(-reach, reach + 1), repeat=3)))
        self.inner = np.abs(self.G).max(axis=1) <= 1
        self.rng_seed = seed

    def gvectors(self, ikpt=1):
        return self.G

    def readBandCoeff(self, ispin=1, ikpt=1, iband=1, norm=True):
        rng = np.random.default_rng([self.rng_seed, ikpt, iband])
        c = (rng.normal(size=len(self.G)) + 1j * rng.normal(size=len(self.G))) * self.inner
        return c / np.linalg.norm(c)


EPS, LAM, VOLUME = 12.0, 0.05, 60e-30
A_FIT, B_FIT = 1 / (EPS - 1), ALPHA_PENN / 2.0**2
C_FIT = HBAR**2 / (4 * M_E**2 * 3e16**2)


def reference_M2(wavecar, auger_type, k_index, bands, Bcell):
    """(|Md|^2, |Mx|^2, |Md - Mx|^2) from absolute momenta p = N (k + G)."""
    states = []
    for k, b in zip(k_index, bands):
        c = wavecar.readBandCoeff(ikpt=k + 1, iband=b + 1)
        states.append({tuple(wavecar.mesh[k] + N * g): x for g, x in zip(wavecar.G, c) if x != 0})

    def density(a, b):
        rho = {}
        for p, x in a.items():
            for q, y in b.items():
                key = (p[0] - q[0], p[1] - q[1], p[2] - q[2])
                rho[key] = rho.get(key, 0) + np.conj(x) * y
        return rho

    def coulomb(a, b, c, d):
        rho1, rho2 = density(a, b), density(c, d)
        total = 0
        for p, x in rho1.items():
            y = rho2.get((-p[0], -p[1], -p[2]))
            if y is not None:
                q2 = float(np.sum((np.array(p) / N @ Bcell) ** 2))
                eps_q = 1 + 1 / (A_FIT + B_FIT * q2 + C_FIT * (q2 * 1e20) ** 2)
                total += x * y / (eps_q * (q2 + LAM**2))
        return total

    s1, s2, s3, s4 = states
    if auger_type == "eeh":
        md, mx = coulomb(s3, s4, s1, s2), coulomb(s3, s2, s1, s4)
    else:
        md, mx = coulomb(s2, s1, s3, s4), coulomb(s2, s4, s3, s1)
    prefactor = MATRIX_FACTOR**2 / (VOLUME**2 * eV**2)
    return np.array([abs(md)**2, abs(mx)**2, abs(md - mx)**2]) * prefactor


def fold(n):
    return (np.asarray(n) + N // 2 - 1) % N - (N // 2 - 1)


class TestMatrixElementUmklapp:

    # k1, k2 (eeh: k3), k3 (eeh: k4) in units of 1/4, and whether the fourth k-point folds
    CASES = [
        ("eeh", (1, 0, 0), (0, 1, 0), (0, 0, 1), False),
        ("eeh", (2, 0, 1), (1, 0, 2), (0, 0, -1), True),
        ("ehh", (0, 1, 0), (1, 0, 0), (0, 1, 1), False),
        ("ehh", (-1, 0, -1), (2, 1, 2), (1, 2, 0), True),
    ]

    @pytest.mark.parametrize("auger_type, ka, kb, kc, folds", CASES)
    @pytest.mark.parametrize("listed_as", ["folded", "unfolded"])
    @pytest.mark.parametrize("padded", [True, False])
    def test_against_absolute_momenta(self, monkeypatch, auger_type, ka, kb, kc, folds, listed_as, padded):
        w = FakeWavecar(padded=padded)
        Bcell = w._Bcell * 2 * np.pi
        index = {tuple(m): i for i, m in enumerate(w.mesh)}
        ka, kb, kc = map(np.array, (ka, kb, kc))
        if auger_type == "eeh":
            raw = ka + kb - kc                    # k2 = k1 + k3 - k4
            mesh, solved = [ka, fold(raw), kb, kc], 2
            bands = (2, 3, 2, 1)
        else:
            raw = kb + kc - ka                    # k4 = k2 + k3 - k1
            mesh, solved = [ka, kb, kc, fold(raw)], 4
            bands = (2, 1, 1, 0)
        assert bool(np.any(raw != fold(raw))) is folds

        pair = {"pair_id": "x"}
        for i, (m, b) in enumerate(zip(mesh, bands), start=1):
            pair[f"k{i}"] = (m / N @ Bcell).tolist()
            pair[f"k{i}_index"], pair[f"E{i}_index"] = index[tuple(m)], b
        if listed_as == "unfolded":
            pair[f"k{solved}"] = (raw / N @ Bcell).tolist()

        for cache in ("_wfcs", "_Gvec_cache", "_Cg_cache", "_Dict_cache"):
            monkeypatch.setattr(me, cache, [w] if cache == "_wfcs" else {})
        result = me._calc_matrix_element((pair, auger_type, "scalar", EPS, None, LAM,
                                          MATRIX_FACTOR, VOLUME, A_FIT, B_FIT, C_FIT, Bcell))
        assert "error" not in result, result
        expected = reference_M2(w, auger_type, [index[tuple(m)] for m in mesh], bands, Bcell)
        assert_close(result["|Md|^2"], expected[0], rtol=1e-9)
        assert_close(result["|Mx|^2"], expected[1], rtol=1e-9)
        assert_close(result["|M|^2"], expected.sum(), rtol=1e-9)

    def test_wavecar_of_another_run_is_rejected(self):
        """A pair whose k-point is not the one stored in the WAVECAR must fail."""
        w = FakeWavecar()
        Bcell = w._Bcell * 2 * np.pi
        pair = {f"k{i}": [0.0, 0.0, 0.0] for i in range(1, 5)}
        pair.update({f"k{i}_index": 0 for i in range(1, 5)})  # index 0 is (-1/4, -1/4, -1/4)
        with pytest.raises(ValueError, match="does not match the WAVECAR"):
            me.wavecar_k_vectors(pair, [w], Bcell, "eeh")


# ======================================================================
# 3. Real InAs wavefunctions
# ======================================================================
class InAsReference:
    """|M|^2 of InAs states from absolute momenta, with FFT pair densities."""

    size = 96  # FFT box in units of b/3

    def __init__(self, calc, dielectric, inverse_screening_length):
        import vaspwfc

        self.w = vaspwfc.vaspwfc(str(SCF / "WAVECAR"))
        self.Bcell = self.w._Bcell * 2 * np.pi
        n = np.fft.fftfreq(self.size, 1 / self.size)
        q = np.einsum("i...,ij->...j", np.array(np.meshgrid(n, n, n, indexing="ij")) / 3, self.Bcell)
        q2 = np.sum(q**2, axis=-1)
        self.a = 1 / (dielectric - 1)
        self.b = ALPHA_PENN / calc.q_TF**2
        self.c = HBAR**2 / (4 * M_E**2 * calc.omega_p**2)
        self.lam = inverse_screening_length
        eps_q = 1 + 1 / (self.a + self.b * q2 + self.c * (q2 * 1e20) ** 2)
        self.W = 1 / (eps_q * (q2 + self.lam**2))
        self.V = calc.volume * 1e-30

    def _state(self, k, band):
        p = np.rint(3 * (self.w._kvecs[k] + self.w.gvectors(ikpt=k + 1))).astype(int) % self.size
        grid = np.zeros((self.size,) * 3, complex)
        grid[tuple(p.T)] = self.w.readBandCoeff(1, k + 1, band + 1, norm=True)
        return np.fft.fftn(grid)

    def M2(self, pair, auger_type):
        s = [self._state(int(pair[f"k{i}_index"]), int(pair[f"E{i}_index"])) for i in (1, 2, 3, 4)]

        def coulomb(a, b, c, d):
            rho1 = np.conj(np.fft.ifftn(a * np.conj(b)))
            rho2 = np.conj(np.fft.ifftn(c * np.conj(d)))
            minus = np.roll(rho2[::-1, ::-1, ::-1], (1, 1, 1), (0, 1, 2))
            return np.sum(rho1 * minus * self.W)

        if auger_type == "eeh":
            md, mx = coulomb(s[2], s[3], s[0], s[1]), coulomb(s[2], s[1], s[0], s[3])
        else:
            md, mx = coulomb(s[1], s[0], s[2], s[3]), coulomb(s[1], s[3], s[2], s[0])
        return (abs(md)**2 + abs(mx)**2 + abs(md - mx)**2) * MATRIX_FACTOR**2 / (self.V**2 * eV**2)


def umklapp_vector(pair, auger_type, wavecar):
    k = [wavecar._kvecs[int(pair[f"k{i}_index"])] for i in (1, 2, 3, 4)]
    delta = k[0] + k[2] - k[1] - k[3] if auger_type == "eeh" else k[1] + k[2] - k[0] - k[3]
    return np.rint(delta).astype(int)


@pytest.fixture(scope="module")
def inas_pairs(tmp_path_factory):
    """InAs pairs from wide energy windows, so that umklapp pairs are present."""
    out = {}
    for auger_type, cb, vb in (("eeh", 1.2, 0.6), ("ehh", 1.0, 1.2)):
        folder = str(tmp_path_factory.mktemp(auger_type))
        calc = AugerCalculator(T=300, nd=0)
        calc.assign_firstCB_and_lastVB(firstCB_index=9, lastVB_index=8)
        calc.parse_BS_data(folder_path=str(SCF), write_path=folder, force_gap=0.4)
        calc.import_parsed_BS_data(folder)
        calc.calculate_carrier_concentrations(delta_n=1e17)
        calc.create_auger_pairs(cb, vb, auger_type, approach="full_grid")
        screening = me.MatrixElements(calc, auger_type, 12.3, str(SCF / "WAVECAR")).inverse_debye
        reference = InAsReference(calc, 12.3, screening)
        pairs = calc.auger_pairs_dicts[auger_type]
        folded = [bool(np.any(umklapp_vector(p, auger_type, reference.w))) for p in pairs]
        umklapp = [p for p, f in zip(pairs, folded) if f]
        normal = [p for p, f in zip(pairs, folded) if not f]
        assert umklapp and normal
        out[auger_type] = (calc, reference, umklapp[::len(umklapp) // 4][:4] + normal[:2])
    return out


class TestInAsMatrixElements:

    def test_python_umklapp_pair(self, inas_pairs, monkeypatch):
        calc, ref, pairs = inas_pairs["eeh"]
        for cache in ("_wfcs", "_Gvec_cache", "_Cg_cache", "_Dict_cache"):
            monkeypatch.setattr(me, cache, [ref.w] if cache == "_wfcs" else {})
        result = me._calc_matrix_element((pairs[0], "eeh", "scalar", 12.3, None, ref.lam, MATRIX_FACTOR,
                                          ref.V, ref.a, ref.b, ref.c, ref.Bcell))
        assert "error" not in result, result
        assert_close(result["|M|^2"], ref.M2(pairs[0], "eeh"), rtol=1e-7)

    @pytest.mark.cpp
    @pytest.mark.parametrize("auger_type", ["eeh", "ehh"])
    def test_cpp_umklapp_pairs(self, inas_pairs, tmp_path, auger_type):
        executable = shutil.which("matrix_element_calc", path=str(REPO / "auger" / "cpp"))
        if executable is None:
            pytest.skip("C++ executables are not compiled (run make in auger/cpp)")
        from auger.cpp.prepare_cpp_input import prepare

        calc, ref, pairs = inas_pairs[auger_type]
        csv, binary, jsonl = (str(tmp_path / n) for n in ("pairs.csv", "input.bin", "out_1.jsonl"))
        pd.DataFrame(pairs).to_csv(csv, index=False)
        prepare(results_folder=calc.results_folder, wavecar_files=[str(SCF / "WAVECAR")], pairs_csv=[csv],
                auger_type=auger_type, dielectric=12.3, firstCB_index=9, lastVB_index=8, output_path=binary)
        subprocess.run([executable, binary, jsonl, "2", "--overwrite"], check=True, stdout=subprocess.DEVNULL)
        with open(jsonl) as f:
            result = {row["pair_id"]: row["|M|^2"] for row in map(json.loads, f)}
        for pair in pairs:
            assert_close(result[pair["pair_id"]], ref.M2(pair, auger_type), rtol=1e-7)


# ======================================================================
# 4. Shipped reference results
# ======================================================================
@pytest.mark.parametrize("folder", ["full_grid", "cpp_full_grid", "nscf_kpoints", "cpp_nscf_kpoints"])
def test_reference_coefficients_are_current(folder, tmp_path):
    """The shipped coefficients must follow from the shipped pairs and matrix elements."""
    source = INAS / "results" / folder
    calc = AugerCalculator(T=300, nd=0)
    calc.import_parsed_BS_data(str(source))
    calc.results_folder = str(tmp_path)
    calc.read_auger_pairs([str(p) for p in sorted(source.glob("auger_eeh_pairs_*.csv"))])
    calc.read_matrix_elements([str(p) for p in sorted(source.glob("*matrix_elements*.jsonl"))])
    rows = calc.calculate_auger_rates("eeh")

    expected = pd.read_csv(next(source.glob("Auger_coefficients_eeh_*.csv")))
    np.testing.assert_allclose([r["Auger coefficient"] for r in rows],
                               expected["Auger coefficient"], rtol=1e-8)


def test_rerun_warns_about_existing_matrix_element_file(tmp_path, capsys):
    """A second run into the same folder appends rows, so it must say so."""
    source = INAS / "results" / "full_grid"
    for f in source.iterdir():
        if f.suffix in (".npy", ".txt") or f.name.startswith("auger_eeh_pairs_27_1"):
            shutil.copy(f, tmp_path / f.name)
    calc = AugerCalculator(T=300, nd=0)
    calc.import_parsed_BS_data(str(tmp_path))
    calc.read_auger_pairs([str(tmp_path / "auger_eeh_pairs_27_1.csv")])
    run = dict(auger_type="eeh", wavecar_files=str(SCF / "WAVECAR"), dielectric_constant=12.3,
               num_matrix_elements=1)

    calc.calculate_matrix_elements(**run)
    assert "already exist" not in capsys.readouterr().out
    calc.calculate_matrix_elements(**run)
    assert "already exist" in capsys.readouterr().out
    output = str(tmp_path / "eeh_matrix_elements_27_1.jsonl")
    calc.calculate_matrix_elements(**run, continue_from_files=output)
    assert "already exist" not in capsys.readouterr().out
