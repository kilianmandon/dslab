"""Composition of several drawings (grids with captions, reaction / resonance schemes) and simple plots."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from ._base import Drawing, new_canvas

ARROWS = {"->": "→", "<=>": "⇌", "<->": "↔", "+": "+", "=>": "⟹"}


def _img(item):
    if isinstance(item, Drawing):
        return item.to_array()
    if isinstance(item, np.ndarray):
        return item
    raise TypeError(f"cannot place {type(item)}")


def grid(items, ncols=None, captions=None, title=None, cell_size=(3.0, 2.6), caption_size=10):
    """Arrange drawings in a grid with captions (e.g. 'Isomer 1', 'θ = 60°').

    items : list of Drawing (None leaves a cell empty). Returns a new Drawing (kind 'grid').
    The individual drawings are rasterised; annotate them BEFORE putting them into the grid.
    """
    n = len(items)
    ncols = ncols or min(n, 4)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell_size[0] * ncols, cell_size[1] * nrows))
    axes = np.atleast_1d(axes).ravel()
    for k, ax in enumerate(axes):
        ax.set_axis_off()
        if k < n and items[k] is not None:
            ax.imshow(_img(items[k]))
            if captions and k < len(captions) and captions[k]:
                ax.set_title(captions[k], fontsize=caption_size, y=-0.12, va="top")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return Drawing(fig, axes[0], {}, {"n": n}, kind="grid")


def scheme(items, arrow_labels=None, title=None, height=2.4, fontsize=22, boxes=False, captions=None):
    """Horizontal scheme: drawings interleaved with operators, e.g.
        scheme([mol_a, '+', mol_b, '->', mol_c], arrow_labels={'->': 'NaBH4'})
        scheme([res1, '<->', res2, '<->', res3])            # resonance structures
        scheme([A, '<=>', B])                               # equilibrium
    Operators: '->', '<=>', '<->', '+', '=>', or any short text (e.g. '2', '−H⁺').
    arrow_labels: {position_index or operator: text above the arrow}.
    captions: list (same length as items) of texts under drawings (None for operators).
    """
    widths, arrays = [], []
    for it in items:
        if isinstance(it, str):
            widths.append(0.55 if it in ("+",) or (len(it) <= 2 and it not in ARROWS) else 1.1)
            arrays.append(it)
        else:
            a = _img(it)
            arrays.append(a)
            widths.append(height * a.shape[1] / a.shape[0])
    fig, axes = plt.subplots(1, len(items), figsize=(sum(widths), height + 0.4),
                             gridspec_kw={"width_ratios": widths})
    axes = np.atleast_1d(axes)
    for k, (ax, a) in enumerate(zip(axes, arrays)):
        ax.set_axis_off()
        if isinstance(a, str):
            lab = None
            if arrow_labels:
                lab = arrow_labels.get(k, arrow_labels.get(a))
            if a in ("->", "<=>", "<->", "=>"):
                style = {"->": "-|>", "<->": "<|-|>", "=>": "-|>", "<=>": None}[a]
                if a == "<=>":
                    ax.annotate("", xy=(0.95, 0.54), xytext=(0.05, 0.54), xycoords="axes fraction",
                                arrowprops=dict(arrowstyle="-|>", lw=1.5))
                    ax.annotate("", xy=(0.05, 0.46), xytext=(0.95, 0.46), xycoords="axes fraction",
                                arrowprops=dict(arrowstyle="-|>", lw=1.5))
                else:
                    ax.annotate("", xy=(0.95, 0.5), xytext=(0.05, 0.5), xycoords="axes fraction",
                                arrowprops=dict(arrowstyle=style, lw=2 if a == "=>" else 1.5))
                if lab:
                    ax.text(0.5, 0.6, lab, ha="center", va="bottom", fontsize=11, transform=ax.transAxes)
            else:
                ax.text(0.5, 0.5, a, ha="center", va="center", fontsize=fontsize, transform=ax.transAxes)
        else:
            ax.imshow(a)
            if boxes:
                for sp in ax.spines.values():
                    sp.set_visible(True)
                ax.set_axis_on()
                ax.set_xticks([])
                ax.set_yticks([])
            if captions and k < len(captions) and captions[k]:
                ax.set_title(captions[k], fontsize=10, y=-0.08, va="top")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return Drawing(fig, axes[0], {}, {}, kind="scheme")


def arrhenius_plot(T=None, k=None, Ea=None, A=None, ax=None, sketch=False, figsize=(5, 3.6)):
    """ln k vs 1/T. Either data (T in K, k) -> points + linear fit, or (Ea in J/mol, A) -> line,
    or sketch=True for a qualitative straight line with slope -Ea/R and intercept ln A labelled.
    facts: slope, intercept, Ea (J/mol) from the fit."""
    fig, ax = new_canvas(figsize=figsize, ax=ax, equal=False, axis_off=False)
    R = 8.314
    facts = {}
    if sketch:
        x = np.linspace(0, 1, 10)
        ax.plot(x, 1 - 0.8 * x, color="black", lw=2)
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(0.02, 1.0, "Achsenabschnitt: ln A", fontsize=9, va="bottom")
        ax.text(0.55, 0.62, "Steigung: $-E_a/R$", fontsize=9)
        ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.15)
    else:
        if T is not None and k is not None:
            x, y = 1 / np.asarray(T, float), np.log(np.asarray(k, float))
            m, b = np.polyfit(x, y, 1)
            ax.plot(x, y, "o", color="black")
            xx = np.linspace(x.min(), x.max(), 50)
            ax.plot(xx, m * xx + b, color="#1f5fbf")
            facts = {"slope": m, "intercept_lnA": b, "Ea_J_per_mol": -m * R, "A": float(np.exp(b))}
        elif Ea is not None and A is not None:
            Tg = np.linspace(250, 500, 50)
            x = 1 / Tg
            ax.plot(x, np.log(A) - Ea / (R * Tg), color="black")
            facts = {"slope": -Ea / R, "intercept_lnA": float(np.log(A))}
    ax.set_xlabel("$1/T$ / K$^{-1}$")
    ax.set_ylabel("ln($k$)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    return Drawing(fig, ax, {}, facts, kind="plot")


def maxwell_plot(temperatures=(300, 700), M=0.028, ax=None, labels=None, figsize=(5, 3.6), show_ticks=False):
    """Maxwell-Boltzmann speed distributions f(v) for several temperatures (K); M molar mass in kg/mol.
    facts: most probable speed per temperature."""
    fig, ax = new_canvas(figsize=figsize, ax=ax, equal=False, axis_off=False)
    R = 8.314
    vmax = 4 * np.sqrt(2 * R * max(temperatures) / M)
    v = np.linspace(0, vmax, 400)
    facts = {}
    styles = ["-", "--", "-.", ":"]
    for i, T in enumerate(temperatures):
        a = M / (2 * R * T)
        f = 4 * np.pi * (a / np.pi) ** 1.5 * v ** 2 * np.exp(-a * v ** 2)
        ax.plot(v, f, styles[i % 4], lw=2, label=(labels[i] if labels else f"T = {T} K"))
        facts[f"v_mp(T={T})"] = float(np.sqrt(2 * R * T / M))
    ax.set_xlabel("Geschwindigkeit $v$")
    ax.set_ylabel("$f(v)$")
    if not show_ticks:
        ax.set_xticks([]); ax.set_yticks([])
    ax.legend(frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    return Drawing(fig, ax, {}, facts, kind="plot")
