"""ocdraw - drawing primitives for organic-chemistry exam answers.

Every function returns a `Drawing` (matplotlib figure + named anchors + chemically derived `facts`).
Save with `d.save('/out/name.png')`; annotate with d.arrow / d.interaction / d.label / d.circle / d.dipole.
Run `ocdraw.help()` for a compact API overview.
"""
from ._base import Drawing
from .molecule import molecule
from .fischer import fischer, fischer_from_smiles, smiles_from_fischer, fischer_to_wedge
from .newman import newman, newman_series, double_newman
from .chair import chair, boat, twist_boat, half_chair, ring_conformation, chairs_from_smiles
from .energy import energy_profile, level_arrow, dihedral_energy
from .mo import mo_diagram, diatomic_mo, huckel, huckel_solve, fill
from .layout import grid, scheme, arrhenius_plot, maxwell_plot
from ._chem import A_VALUES

__version__ = "0.1.0"

__all__ = ["Drawing", "molecule", "fischer", "fischer_from_smiles", "smiles_from_fischer", "fischer_to_wedge", "newman", "newman_series", "double_newman",
           "chair", "boat", "twist_boat", "half_chair", "ring_conformation", "chairs_from_smiles",
           "energy_profile", "level_arrow", "dihedral_energy", "mo_diagram", "diatomic_mo", "huckel",
           "huckel_solve", "fill", "grid", "scheme", "arrhenius_plot", "maxwell_plot", "A_VALUES", "help"]


def help(name=None):
    """Print the API overview, or the docstring of one function: ocdraw.help('chair')."""
    import inspect
    g = globals()
    if name:
        obj = g[name]
        print(f"{name}{inspect.signature(obj)}\n{inspect.getdoc(obj)}")
        return
    for n in __all__:
        obj = g[n]
        if callable(obj) and n != "help":
            doc = (inspect.getdoc(obj) or "").split("\n")[0]
            print(f"- {n}: {doc}")
