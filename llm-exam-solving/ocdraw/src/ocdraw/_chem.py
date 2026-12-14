"""RDKit helpers: parsing, condensed substituent labels, 3D-based stereo geometry."""
from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors, Descriptors

COMMON = {  # canonical SMILES of a fragment (attachment atom first) -> condensed label
    "O": "OH", "N": "NH2", "C": "CH3", "S": "SH", "F": "F", "Cl": "Cl", "Br": "Br", "I": "I",
    "C=O": "CHO", "CO": "CH2OH", "OC": "OCH3", "O=CO": "COOH", "OC=O": "COOH", "C(=O)O": "COOH",
    "C#N": "CN", "N#C": "CN", "CC": "C2H5", "CCC": "C3H7", "CN": "CH2NH2", "C(N)=O": "CONH2",
    "NC=O": "NHCHO", "C(C)=O": "COCH3", "CC=O": "CH2CHO", "C(=O)OC": "COOCH3", "COC(C)=O": "CH2OAc",
    "OC(C)=O": "OAc", "C(C)C": "iPr", "CC(C)C": "iBu", "C(C)(C)C": "tBu", "c1ccccc1": "Ph",
    "C=C": "CH=CH2", "C#C": "C≡CH", "NC": "NHCH3", "N(C)C": "N(CH3)2", "SC": "SCH3", "[N+](=O)[O-]": "NO2",
    "N(=O)=O": "NO2", "COC": "CH2OCH3", "CCO": "CH2CH2OH", "C(O)=O": "COOH", "C(=O)[O-]": "COO−",
    "[NH3+]": "NH3+", "OCC": "OC2H5", "C(=O)OCC": "COOC2H5", "CS": "CH2SH",
}

A_VALUES = {  # kcal/mol, table used in the ETH OC I exams
    "F": 0.2, "Cl": 0.4, "Br": 0.5, "I": 0.4, "OH": 0.3, "OCH3": 0.7, "OMe": 0.7, "OC2H5": 0.9, "OEt": 0.9,
    "OAc": 0.7, "SH": 0.9, "NH2": 1.2, "NH3+": 1.9, "N(CH3)2": 2.1, "NMe2": 2.1, "CH3": 1.7, "Me": 1.7,
    "C2H5": 1.8, "Et": 1.8, "iPr": 2.1, "C3H7": 2.1, "tBu": 5.5, "Ph": 3.1, "COOH": 1.2, "COO−": 2.3,
    "COOCH3": 1.1, "COOC2H5": 1.1, "CN": 0.2, "C≡CH": 0.2, "CH=CH2": 1.7, "CH2OH": 1.8, "CHO": 0.7,
}


def to_mol(smiles_or_mol, sanitize=True):
    if isinstance(smiles_or_mol, Chem.Mol):
        return Chem.Mol(smiles_or_mol)
    m = Chem.MolFromSmiles(smiles_or_mol, sanitize=sanitize)
    if m is None:
        raise ValueError(f"could not parse SMILES {smiles_or_mol!r}")
    return m


def fragment_label(mol, attach_idx, from_idx):
    """Condensed label of the substituent starting at atom attach_idx (bonded to from_idx)."""
    atom = mol.GetAtomWithIdx(attach_idx)
    if atom.GetAtomicNum() == 1:
        return "H"
    # collect fragment atoms (BFS not crossing from_idx)
    seen, stack = {attach_idx}, [attach_idx]
    while stack:
        a = stack.pop()
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            j = nb.GetIdx()
            if j != from_idx and j not in seen:
                seen.add(j)
                stack.append(j)
    if from_idx in seen:  # ring: no simple label
        return Chem.MolFragmentToSmiles(mol, sorted(seen), rootedAtAtom=attach_idx, canonical=False)
    heavy = [i for i in seen if mol.GetAtomWithIdx(i).GetAtomicNum() > 1]
    smi = Chem.MolFragmentToSmiles(mol, heavy, rootedAtAtom=attach_idx, canonical=True,
                                   isomericSmiles=False) if heavy else "H"
    if smi in COMMON:
        return COMMON[smi]
    if len(heavy) == 1:
        a = mol.GetAtomWithIdx(heavy[0])
        h = a.GetTotalNumHs()
        chg = a.GetFormalCharge()
        s = a.GetSymbol() + ("H" if h else "") + (str(h) if h > 1 else "")
        return s + ("+" if chg > 0 else "−" if chg < 0 else "")
    # try canonical form of the fragment as standalone molecule
    frag = Chem.MolFromSmiles(smi)
    if frag is not None:
        cs = Chem.MolToSmiles(frag)
        if cs in COMMON:
            return COMMON[cs]
    return smi


def embed3d(mol, seed=7):
    mh = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    if AllChem.EmbedMolecule(mh, ps) != 0:
        ps.useRandomCoords = True
        if AllChem.EmbedMolecule(mh, ps) != 0:
            raise RuntimeError("3D embedding failed")
    try:
        AllChem.MMFFOptimizeMolecule(mh, maxIters=500)
    except Exception:
        pass
    return mh


def cip_labels(mol):
    """{atom_idx: 'R'/'S'} and {(i,j): 'E'/'Z'} using the new CIP labeler."""
    from rdkit.Chem import rdCIPLabeler
    m = Chem.Mol(mol)
    rdCIPLabeler.AssignCIPLabels(m)
    centers = {a.GetIdx(): a.GetProp("_CIPCode") for a in m.GetAtoms() if a.HasProp("_CIPCode")}
    bonds = {(b.GetBeginAtomIdx(), b.GetEndAtomIdx()): b.GetProp("_CIPCode")
             for b in m.GetBonds() if b.HasProp("_CIPCode")}
    return centers, bonds


def hybridizations(mol):
    names = {Chem.HybridizationType.SP: "sp", Chem.HybridizationType.SP2: "sp2",
             Chem.HybridizationType.SP3: "sp3", Chem.HybridizationType.S: "s"}
    return {a.GetIdx(): names.get(a.GetHybridization(), str(a.GetHybridization()).lower())
            for a in mol.GetAtoms()}


def basic_facts(mol):
    centers, bonds = cip_labels(mol)
    formula = rdMolDescriptors.CalcMolFormula(mol)
    m = Chem.AddHs(mol)
    c = sum(1 for a in m.GetAtoms() if a.GetSymbol() == "C")
    h = sum(1 for a in m.GetAtoms() if a.GetSymbol() in ("H", "F", "Cl", "Br", "I"))
    n = sum(1 for a in m.GetAtoms() if a.GetSymbol() in ("N", "P"))
    dbe = c - h / 2 + n / 2 + 1
    return {
        "smiles": Chem.MolToSmiles(mol),
        "formula": formula,
        "DBE": dbe,
        "molar_mass": round(Descriptors.MolWt(mol), 2),
        "stereocenters": {f"{mol.GetAtomWithIdx(i).GetSymbol()}{i}": l for i, l in centers.items()},
        "double_bonds_EZ": {f"{i}-{j}": l for (i, j), l in bonds.items()},
        "unassigned_stereocenters": [i for i, l in Chem.FindMolChiralCenters(mol, includeUnassigned=True,
                                                                            useLegacyImplementation=False)
                                     if l == "?"],
    }
