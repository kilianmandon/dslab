"""Correctness tests for the chemistry logic (run: pytest -q)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import ocdraw as od


def test_fischer_glyceraldehyde_and_glucose():
    d = od.fischer_from_smiles("O=C[C@H](O)CO")            # (R)-glyceraldehyde = D
    assert d.facts["rows_top_to_bottom"] == [("H", "OH")] and d.facts["D_or_L"] == "D"
    d = od.fischer_from_smiles("OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](O)C=O")  # D-glucose
    assert d.facts["rows_top_to_bottom"] == [("H", "OH"), ("HO", "H"), ("H", "OH"), ("H", "OH")]
    assert d.facts["cip_per_row"] == ["R", "S", "R", "R"] and d.facts["D_or_L"] == "D"
    d = od.fischer_from_smiles("O=C[C@@H](O)CO")           # (S) = L
    assert d.facts["rows_top_to_bottom"] == [("HO", "H")] and d.facts["D_or_L"] == "L"


def test_chairs():
    d = od.chairs_from_smiles("C[C@@H]1CCCC[C@H]1C")       # trans-1,2 (R,R): ee / aa
    assert set(d.facts["conformer_A"].values()) in ({"eq"}, {"ax"})
    d = od.chairs_from_smiles("C[C@@H]1CCCC[C@@H]1C")      # cis: ax/eq in both
    assert sorted(d.facts["conformer_A"].values()) == ["ax", "eq"]
    d = od.chairs_from_smiles("OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O")  # beta-D-glucopyranose
    a, b = set(d.facts["conformer_A"].values()), set(d.facts["conformer_B"].values())
    assert {"eq"} in (a, b) and {"ax"} in (a, b)
    d = od.chairs_from_smiles("CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O")  # menthol: one chair all-equatorial
    assert d.facts["sum_A_values_axial_A"] == 0 or d.facts["sum_A_values_axial_B"] == 0


def test_chair_template_flip():
    from ocdraw.chair import chair_template
    _, up = chair_template(False)
    _, up2 = chair_template(True)
    assert all(up == -up2)


def test_mo_and_huckel():
    assert od.diatomic_mo("N", "N").facts["bond_order"] == 3
    assert od.diatomic_mo("N", "N", charge=1).facts["bond_order"] == 2.5
    assert od.diatomic_mo("C", "O").facts["bond_order"] == 3
    assert od.diatomic_mo("N", "O").facts["bond_order"] == 2.5
    assert od.diatomic_mo("O", "O").facts["unpaired_electrons"] == 2
    assert od.diatomic_mo("C", "N", charge=1).facts["bond_order"] == 2
    h = od.huckel(6, cyclic=True, electrons=6)
    assert h.facts["x_values (E = α + xβ)"] == [2.0, 1.0, 1.0, -1.0, -1.0, -2.0]
    assert len(h.facts["HOMO"]) == 2
    assert od.fill([(0, 1), (1, 3)], 4) == [[2], [1, 1, 0]]


def test_molecule_facts():
    d = od.molecule("C[C@H](N)C(=O)O", show_cip=True)
    assert list(d.facts["stereocenters"].values()) == ["S"]          # L-alanine
    assert d.facts["DBE"] == 1 and d.facts["formula"] == "C3H7NO2"


def test_newman_and_profile_render(tmp_path):
    d = od.newman(["CH3", "H", "H"], ["CH3", "H", "H"], 60)
    assert d.facts["relationship_front0_back0"].startswith("gauche")
    p = od.energy_profile([("A", 0), ("TS", 50, "ts"), ("B", 20)])
    assert p.facts["activation_energies"][0]["Ea_forward"] == 50
    assert p.facts["activation_energies"][0]["Ea_backward"] == 30
    p.save(str(tmp_path / "x.png"))
    assert (tmp_path / "x.png").stat().st_size > 1000
