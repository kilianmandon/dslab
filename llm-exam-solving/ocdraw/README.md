# ocdraw

Drawing primitives for answers to organic-chemistry exam questions (ETH AC (OC) I style). Built for LLM tool calls:
a model writes a few lines of Python instead of placing every line with pycairo, and the chemistry-dependent
details (wedges, Fischer left/right, axial/equatorial after a ring flip, Hückel phases, MO filling) are computed
from a chemical specification instead of being guessed.

Every function returns a `Drawing`:

| attribute / method | purpose |
|---|---|
| `d.save('/out/x.png')` | write PNG (tight bounding box, 200 dpi) |
| `d.facts` | derived chemistry: formula, DBE, R/S, E/Z, hybridisation, ax/eq table, A-value sums, bond order, HOMO/LUMO, ... |
| `d.anchors` | named points (atoms `a3`, Newman groups `f0`/`b1`, chair positions `C1ax`, MO levels `MO:σ2p`, ...) |
| `d.arrow`, `d.interaction`, `d.label`, `d.circle`, `d.dipole` | annotations on anchors (gauche / 1,3-diaxial arrows, circled groups, labels, dipole arrows) |
| `d.ax`, `d.fig` | the underlying matplotlib objects for anything else |

## Functions

| area | functions | covers exam task types |
|---|---|---|
| structures | `molecule` | name→structure, isomers, products, hybridisation labels, CIP labels, stars, explicit H (topicity), lone pairs (Lewis), circling groups |
| Fischer | `fischer`, `fischer_from_smiles`, `smiles_from_fischer`, `fischer_to_wedge` | Fischer ↔ wedge conversions, sugars, Kiliani–Fischer, D/L |
| open-chain conformations | `newman`, `newman_series`, `dihedral_energy` | staggered/eclipsed series, gauche marking, energy vs dihedral |
| rings | `chair`, `chairs_from_smiles`, `double_newman`, `boat`, `twist_boat`, `half_chair` | both chairs, chair ↔ wedge, double Newman, boat (flagpole), ring inversion |
| energy | `energy_profile`, `level_arrow`, `arrhenius_plot`, `maxwell_plot` | reaction profiles with Ea/ΔH arrows, catalysed vs uncatalysed, Arrhenius, Maxwell |
| MO | `diatomic_mo`, `mo_diagram`, `huckel`, `huckel_solve`, `fill` | LCAO diagrams (CO, NO, N2+, CN+, OH−, BeH2, XH2), Hückel π orbitals, electron filling |
| layout | `grid`, `scheme` | answers made of several drawings, reaction / resonance / homodesmic schemes |

`ocdraw.help()` prints the overview, `ocdraw.help('chair')` a full docstring.

Known limitations: fused ring chairs (decalin, steroids) and natural-product annotations still need
`molecule()` + manual overlays; twist-boat/half-chair are approximate sketches; `molecule()` has no IUPAC-name
parser (the model writes SMILES; OPSIN could be added if a JRE is available in the sandbox).

## Install into the exam-solving venv

The tool sandbox (`run_python` in `code_execution.py`) runs `python -I` and only binds the venv and `/usr`,
so the package must be installed **non-editable** into that venv:

```toml
# llm-exam-solving/pyproject.toml
dependencies = [ ..., "ocdraw" ]

[tool.uv.sources]
ocdraw = { path = "ocdraw" }          # uv installs path sources non-editable by default
```

then `uv sync` (or `uv pip install ./ocdraw`). After changing the library, reinstall (`uv sync --reinstall-package ocdraw`).

## Tool definition

`TOOL_DEFINITION.py` (copied to the repo root as `ocdraw_tool.py`) contains `OCDRAW_TOOL` and
`OCDRAW_NATIVE_SCHEMA` in the same format as `generate_graphics`. It uses exactly the same execution method:

```python
from ocdraw_tool import OCDRAW_TOOL, OCDRAW_NATIVE_SCHEMA
OCDRAW_TOOL["method"] = generate_graphics
ALL_TOOLS["generate_chem_graphics"] = OCDRAW_TOOL
NATIVE_TOOL_SCHEMAS["generate_chem_graphics"] = OCDRAW_NATIVE_SCHEMA
# pipeline.py: if config.image_generation: available_tools.append(ALL_TOOLS["generate_chem_graphics"])
```

## Tests and examples

- `pytest -q tests` – checks the chemistry logic (Fischer D/L and R/S for glyceraldehyde, glucose; chair ax/eq for
  cis/trans-1,2-dimethylcyclohexane, menthol, β-D-glucopyranose; bond orders of N2, N2+, CO, NO, O2, CN+; benzene Hückel levels).
- `examples/exam_tasks.py` – real exam tasks solved with the library (outputs in `examples/exam_out/`).
- `examples/smoke.py` – one call per primitive (outputs in `examples/out/`).
