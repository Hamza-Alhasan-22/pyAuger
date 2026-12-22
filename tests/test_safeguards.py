"""Tests for the checks that protect a calculation from silent mistakes."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from auger import AugerCalculator
from auger import utilities as ut
from auger.constants import APPROACH_ALIASES

INAS = Path(__file__).resolve().parents[1] / "test-files" / "InAs"


# ── Pair tables are never counted twice ───────────────────────────────
class TestPairTables:

    def test_completed_files_are_ignored(self, loaded_calculator, sample_pairs_csv, tmp_path, capsys):
        completed = tmp_path / "pairs_completed.csv"
        shutil.copy(sample_pairs_csv, completed)
        pairs, _ = loaded_calculator.read_auger_pairs([sample_pairs_csv, str(completed)])
        assert len(pairs) == 5
        assert "_completed" in capsys.readouterr().out

    def test_completed_file_alone_can_be_read(self, loaded_calculator, sample_pairs_csv, tmp_path):
        completed = tmp_path / "pairs_completed.csv"
        shutil.copy(sample_pairs_csv, completed)
        assert len(loaded_calculator.read_auger_pairs(str(completed))[0]) == 5

    def test_repeated_pairs_are_read_once(self, loaded_calculator, sample_pairs_csv, tmp_path, capsys):
        copy = tmp_path / "pairs_2.csv"
        shutil.copy(sample_pairs_csv, copy)
        assert len(loaded_calculator.read_auger_pairs([sample_pairs_csv, str(copy)])[0]) == 5
        assert "5 repeated pair(s)" in capsys.readouterr().out


# ── A partial sum is reported ─────────────────────────────────────────
@pytest.mark.parametrize("missing", ["absent", "error"])
def test_missing_matrix_elements_are_reported(loaded_calculator, sample_pairs_csv, tmp_path, capsys, missing):
    calc = loaded_calculator
    calc.calculate_carrier_concentrations(delta_n=1e17)
    calc.results_folder = str(tmp_path)
    pairs, _ = calc.read_auger_pairs(sample_pairs_csv)
    rows = [{"pair_id": p["pair_id"], "|M|^2": 0.1} for p in pairs]
    if missing == "absent":
        rows = rows[:-1]
    else:
        rows[-1] = {"pair_id": pairs[-1]["pair_id"], "error": "failed"}
    calc.matrix_elements_dicts["eeh"] = rows
    calc.is_matrix_elements_calculated["eeh"] = True
    calc.calculate_auger_rates("eeh")
    out = capsys.readouterr().out
    assert "4 of 5" in out and "PARTIAL SUM" in out


# ── Symmetry-reduced grids ────────────────────────────────────────────
class TestGridWarning:

    @pytest.mark.parametrize("uniform", [True, False])
    def test_full_grid_needs_full_grid(self, loaded_calculator, tmp_path, capsys, uniform):
        calc = loaded_calculator
        calc.results_folder = str(tmp_path)
        calc.calculate_carrier_concentrations(delta_n=1e17)
        if not uniform:
            calc.kpoints_weights = calc.kpoints_weights * np.where(np.arange(64) < 32, 0.5, 1.5)
        calc.create_auger_pairs(0.03, 0.03, "eeh", approach="full_grid")
        assert ("not uniform" in capsys.readouterr().out) is (not uniform)


def test_earlier_approach_names_still_work(loaded_calculator, tmp_path, capsys):
    calc = loaded_calculator
    calc.results_folder = str(tmp_path)
    calc.calculate_carrier_concentrations(delta_n=1e17)
    for old, new in APPROACH_ALIASES.items():
        assert ut.current_approach_name(old) == new
        assert ut.current_approach_name(new) == new
    old_name = next(iter(APPROACH_ALIASES))
    generator = calc.create_auger_pairs(0.03, 0.03, "eeh", approach=old_name)
    assert generator.approach == APPROACH_ALIASES[old_name]
    assert "is now called" in capsys.readouterr().out


# ── NSCF inputs and results ───────────────────────────────────────────
def _nscf_kpoints_run(tmp_path):
    results = str(tmp_path / "results")
    scf = str(INAS / "nscf-kpoints-scf-3")
    calc = AugerCalculator(T=300, nd=0)
    calc.assign_firstCB_and_lastVB(firstCB_index=9, lastVB_index=8)
    calc.parse_BS_data(folder_path=scf, write_path=results, force_gap=0.4)
    calc.import_parsed_BS_data(results)
    calc.calculate_carrier_concentrations(delta_n=1e17)
    windows = calc.calculate_energy_cutoffs(0.99)
    calc.create_exact_kpoint_list(*windows, "eeh", poscar_path=scf + "/POSCAR")
    table = results + "/exact_kpoints_eeh_4.csv"
    nscf = tmp_path / "NSCF"

    def write_inputs():
        ut.create_nscf_inputs(scf, str(nscf), table, "eeh", efermi=calc.E_Fermi)

    return calc, windows, table, nscf / "NSCF_eeh_1", write_inputs


def test_existing_wavecar_is_kept(tmp_path, capsys):
    _, _, _, folder, write_inputs = _nscf_kpoints_run(tmp_path)
    write_inputs()
    assert "A WAVECAR already exists" not in capsys.readouterr().out
    (folder / "WAVECAR").write_bytes(b"finished run")
    write_inputs()
    assert (folder / "WAVECAR").read_bytes() == b"finished run"
    assert "A WAVECAR already exists" in capsys.readouterr().out


@pytest.mark.parametrize("shift", [0.0, 0.2])
def test_nscf_energies_are_compared_with_scf(tmp_path, capsys, shift):
    """EIGENVAL and vasprun.xml of a run with other settings must raise a warning."""
    calc, windows, table, folder, write_inputs = _nscf_kpoints_run(tmp_path)
    write_inputs()
    row = pd.read_csv(table).iloc[0]
    energies = np.repeat((calc.data_energies[:, :1] + calc.E_Fermi + shift), 1, axis=1)
    energies[calc.firstCB_index:] -= calc.scissor_shift
    assert int(row["k1_nscf_index"]) == 0

    original = ut.read_nscf_results
    try:
        ut.read_nscf_results = lambda folders: (energies, None, None, np.ones(1))
        calc.create_auger_pairs(*windows, "eeh", approach="nscf_kpoints",
                                nscf_folders=str(folder), exact_kpoints_csv=table)
    finally:
        ut.read_nscf_results = original
    assert ("eigenvalues of the same states differ" in capsys.readouterr().out) is (shift > 0)


# ── Unsupported VASP settings ─────────────────────────────────────────
@pytest.mark.parametrize("parameters, word", [
    ({"ISPIN": 2}, "ISPIN = 2"),
    ({"ISPIN": 1, "LSORBIT": True}, "Spin-orbit"),
    ({"ISPIN": 1, "LNONCOLLINEAR": True}, "Spin-orbit"),
    ({"ISPIN": 1, "LHFCALC": True}, "Hybrid"),
])
def test_unsupported_settings_are_reported(capsys, parameters, word):
    ut.warn_unsupported_settings(parameters)
    assert word in capsys.readouterr().out


def test_supported_settings_are_silent(capsys):
    ut.warn_unsupported_settings({"ISPIN": 1, "LSORBIT": False, "LNONCOLLINEAR": False, "LHFCALC": False})
    assert capsys.readouterr().out == ""
