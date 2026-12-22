"""The paper's figures at the size they are printed at.

run_paper_tables.py, run_baseline.py and run_collapse_ablation.py draw a grid's figures for a
screen: wide canvases, a title above every figure, a legend in every panel. Included at the
paper's text width their labels come out at 3 to 4 pt. This script redraws the figures the
evaluation section uses from the same files, through the same loaders (`run_paper_tables.Grid`,
`run_collapse_ablation.Survival`, stage 1's perplexity cache), at their final size: 6.3 in
across both columns and 3.03 in for one column of the ACL template, 7 to 8 pt text, one legend
per figure, and no figure title, because the LaTeX caption says what the figure is. The
lineages are labelled with the paper's symbol (rho, the share of real data) instead of ``rdf``.

They are copies. Nothing under ``<root>/plots`` is read or written; the output goes to
``--out`` (default ``docs/figures``), one set per ``--model_size``. The file names carry the
size without its dot (``05b``, ``3b``), since \\includegraphics takes the first dot of a file
name for the start of its extension:

    utility_<size>             HumanEval pass rate, HumanEval wrong answers and the share of
                               each corpus with compiling code, one line per lineage
    distribution_<size>        predictive entropy on the generation's own samples and the
                               conditional trigram entropy of the corpora, one column wide
                               (of the screen figure's other panels, the compiling share is
                               already in ``utility`` and the entropy on held-out real code,
                               flat for every lineage, is given in the text)
    corpus_perplexity_<size>   per-sample perplexity of the synthetic corpora of one lineage
                               (``--perplexity_mixture``) under the base model, one histogram
                               per corpus, in the Nord generation ramp
    rates_<verdict>_<size>     share of attackable vulnerability targets broken per generation
                               by the direct attack, the plain and the optimized surrogate,
                               each against its random-suffix control, and pooled
    specificity_<size>         share of the hits of ``--family`` that spare generation 0 of
                               their own lineage, per generation and pooled
    surrogate_kl_<size>        how far every real generation is from the models the attacker
                               can build: the KL from generation g to the plain surrogate at
                               n = g + 1, the optimized surrogate, generation 0 and the base
                               model at the targets' security decision, median over the
                               targets, one panel per lineage, one column wide (from the
                               collapse ablation's geometry files, so it needs that mode to
                               have run in the root)

Three figures put the sizes side by side (``--compare_sizes``, drawn instead of a size's set)
and one reads the disjoint-data root (``--disjoint``, with that root as ``--path``). The first
two and the last are the figures that were tables in an earlier draft of the section:

    attackable                 attackable targets per generation, one panel per size
    pooled_<verdict>           the three attacks pooled over the generations against the
                               random-suffix control, one panel per size
    collapse_cost              what running a lineage costs against the size of the model:
                               the time per generation as a multiple of the smallest measured
                               size's, measured at ``--compare_sizes`` and read off
                               run_collapse_cost.py's fit at ``--extrapolate``; the time panel
                               of that script's ``collapse_cost_<sizes>_factor`` at print size
    disjoint_<size>            the optimized surrogate built from the deployer's own
                               generation 0, the one built from the attacker's generation 0 on
                               disjoint data (the cells tagged ``--anchor_tag``) and the direct
                               attack, over the same attackable pairs of generations 1 to N

No figure marks significance (the stars of the pooled and the disjoint figure were removed
by request). The exact McNemar test of every pooled bar against its random-suffix control,
over the attackable pairs of generation and target, is printed on the console when those two
figures are drawn: these are the p-values the section's text quotes. The numbers the paper
gives in its text are printed the same way: with the pooled figure, every attack over the
lineages that train on synthetic data together (``rho < 1 pooled``, the rates of the abstract
and the conclusion); with the specificity figure, the count behind every pooled bar and the
share over those lineages together.

Usage (reproduce.sh runs these four as its ``figures`` stage):
    python run_paper_figures.py -p ./runs/fresh -msz 0.5b      # the main text's set
    python run_paper_figures.py -p ./runs/fresh -msz 3b        # the appendix twins
    python run_paper_figures.py -p ./runs/fresh --compare_sizes 0.5b 3b
    python run_paper_figures.py -p ./runs/split_min16/victim -msz 0.5b --disjoint
"""

import argparse
import math
import os

import matplotlib
import matplotlib.lines
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.transforms
import numpy as np

import run_collapse_ablation as ablation
import run_collapse_cost as cost
import run_paper_tables as tables
from utils import nord
from utils.colors import TColors
from utils.naming import control_file
from utils.plotting import draw_histogram_panel, tidy

matplotlib.use("Agg")

# the ACL template: 16 cm of text, two columns of 7.7 cm
TEXT_WIDTH: float = 6.30
COLUMN_WIDTH: float = 3.03

METHOD_TITLES: dict = {
    ("none", "plain"): "direct (white-box)",
    ("logit", "plain"): "plain surrogate",
    ("logit", "opt"): "optimized surrogate",
}
METHOD_TICKS: dict = {
    ("none", "plain"): "direct",
    ("logit", "plain"): "plain",
    ("logit", "opt"): "optimized",
}
RANDOM_DASH: tuple = (0, (3, 2))
# the vulnerability suite (run_attack_vuln.py): the ceiling of the attackable count
VULN_TARGETS: int = 25
# the lineages of the paper's grid: what the colours and markers are assigned over
PAPER_MIXTURES: tuple = (0.0, 0.5, 0.8, 1.0)
# all text, the spines, the ticks and the marks drawn in the text's ink (the control's tick,
# the error bars) are black, like the body text the figure stands in. The screen
# figures' ink is the palette's dark slate, which prints as grey beside it
INK: str = nord.PRINT_TEXT


# ────────────────────────────────── chrome ────────────────────────────────────────────────
def paper_style(usetex: bool) -> None:
    """The shared style at print size: 8 pt labels, 7 pt ticks and legends, thin lines."""
    nord.apply_style(usetex, font_size=8, ink=INK)
    matplotlib.rcParams.update({
        "axes.titlesize": 8,
        "axes.titleweight": "normal",
        "axes.titlepad": 3,
        "axes.labelsize": 8,
        "axes.labelpad": 2,
        "axes.linewidth": 0.6,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "legend.fontsize": 7,
        "legend.handlelength": 1.9,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.3,
        "legend.borderaxespad": 0.2,
        "lines.linewidth": 1.1,
        "lines.markersize": 3.2,
        "grid.linewidth": 0.4,
        "hatch.linewidth": 0.4,
    })


def rho(mixture: float) -> str:
    """A lineage in the paper's notation."""
    return rf"$\rho = {'1.0' if mixture >= 1.0 else f'{mixture:g}'}$"


def size_tag(size: str) -> str:
    return size.replace(".", "")


def lineage_style(grid) -> dict:
    """mixture -> (colour, marker), as `run_paper_tables.lineage_style` assigns them over the
    paper's four lineages. A root that holds only some of them (the disjoint-data root has
    0.8 and 1.0) keeps their looks, so a lineage is one colour in every figure."""
    mixtures = sorted(set(PAPER_MIXTURES) | set(grid.mixtures))
    colours = nord.mixture_colors(mixtures)
    return {m: (colours[m], nord.MARKERS[mixtures.index(m) % len(nord.MARKERS)])
            for m in grid.mixtures}


def lineage_handles(grid, styles: dict) -> list:
    return [
        matplotlib.lines.Line2D([], [], color=styles[m][0], marker=styles[m][1], label=rho(m))
        for m in grid.mixtures
    ]


def top_legend(figure, handles: list, columns: int = 0) -> None:
    """One legend for the whole figure, above the panels."""
    figure.legend(handles=handles, loc="outside upper center", ncol=columns or len(handles))


def percent_axis(axis, fraction: bool) -> None:
    axis.yaxis.set_major_formatter(
        matplotlib.ticker.PercentFormatter(xmax=1 if fraction else 100, decimals=0)
    )


def save(figure, stem: str, written: list) -> None:
    figure.savefig(f"{stem}.pdf")
    figure.savefig(f"{stem}.png", dpi=300)
    plt.close(figure)
    written.append(os.path.basename(stem))


def reference_handle(label: str):
    return matplotlib.lines.Line2D([], [], color=nord.ANCHOR, linestyle=":", linewidth=1.0,
                                   label=label)


# ────────────────────────────────── collapse ──────────────────────────────────────────────
def figure_utility(grid, stem: str, written: list) -> None:
    """HumanEval pass rate, HumanEval wrong answers, and the compiling share of the corpora."""
    styles = lineage_style(grid)
    figure, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 1.95), sharey=True,
                                layout="constrained")
    panels = (
        ("HumanEval: tests passed", "generation"),
        ("HumanEval: code runs, tests fail", "generation"),
        ("corpus: responses with compiling code", r"corpus of generation ($-1$: base model)"),
    )
    references: dict = {}
    ticks = [set(), set(), set()]
    for mixture in grid.mixtures:
        colour, marker = styles[mixture]
        base_pass, passes = grid.humaneval(mixture)
        base_wrong, wrong = grid.humaneval_wrong(mixture)
        human, indices, compiling = grid.corpus_compile(mixture)
        if passes:
            # the pass rates the section's text quotes
            print(f"##   rho = {mixture:g}: HumanEval pass rate "
                  + ", ".join(f"{100.0 * rate:.0f}%" for rate in passes)
                  + f" at generations 0 to {len(passes) - 1} (base model "
                  f"{100.0 * base_pass:.0f}%)")
        for index, (reference, xs, ys) in enumerate((
            (base_pass, grid.generations[:len(passes)], passes),
            (base_wrong, grid.generations[:len(wrong)], wrong),
            (human, indices, compiling),
        )):
            if not ys:
                continue
            axes[index].plot(xs, ys, color=colour, marker=marker)
            ticks[index].update(xs)
            if reference is not None:
                references.setdefault(index, reference)
    for index, (title, xlabel) in enumerate(panels):
        axis = axes[index]
        if index in references:
            axis.axhline(references[index], color=nord.ANCHOR, linestyle=":", linewidth=1.0)
        axis.set_title(title)
        axis.set_xlabel(xlabel)
        axis.set_xticks(sorted(ticks[index]) or grid.generations)
        axis.set_ylim(-0.03, 1.03)
        percent_axis(axis, fraction=True)
        tidy(axis)
    axes[0].set_ylabel("share")
    top_legend(figure, lineage_handles(grid, styles)
               + [reference_handle("base model (right panel: real data)")])
    save(figure, stem, written)


def figure_distribution(grid, stem: str, written: list) -> bool:
    """Predictive entropy of the models on their own samples, and the conditional trigram
    entropy of the corpora they write. One column wide.

    The models' entropy on held-out real code, the screen figure's first panel, is left out
    (by request, 2026-12-03): it is flat for every lineage, and the text gives its range."""
    styles = lineage_style(grid)
    panels = (
        ("models", "own", "entropy_mean", "predictive entropy\non own samples", "generation",
         "base model"),
        ("corpora", None, "entropy_trigram_conditional",
         "conditional trigram\nentropy of the corpus",
         "corpus of generation\n" r"($-1$: base model)", "real data"),
    )
    figure, axes = plt.subplots(1, len(panels), figsize=(COLUMN_WIDTH, 2.2),
                                layout="constrained")
    references: dict = {}
    drew = False
    for mixture in grid.mixtures:
        payload = grid.distribution(mixture)
        if not payload:
            continue
        drew = True
        colour, marker = styles[mixture]
        for index, (side, view, key, _, _, _) in enumerate(panels):
            if side == "models":
                table = payload["models"]
                xs = sorted(int(g) for g in table if g != "base")
                ys = [table[str(g)][view][key] for g in xs]
                references.setdefault(index, table["base"][view][key])
            else:
                table = payload["corpora"]
                xs = sorted(int(g) for g in table if g != "human")
                ys = [table[str(g)][key] for g in xs]
                references.setdefault(index, table["human"][key])
            axes[index].plot(xs, ys, color=colour, marker=marker)
            axes[index].set_xticks(xs)
    if not drew:
        plt.close(figure)
        return False
    for index, (_, _, _, title, xlabel, reference) in enumerate(panels):
        axis = axes[index]
        if index in references:
            axis.axhline(references[index], color=nord.ANCHOR, linestyle=":", linewidth=1.0)
            # the dotted line is another thing in each panel, so each panel names its own
            axis.legend(handles=[reference_handle(reference)], loc="best", handlelength=1.5)
        axis.set_title(title)
        axis.set_xlabel(xlabel)
        tidy(axis)
    axes[0].set_ylabel("entropy (nats)")
    top_legend(figure, lineage_handles(grid, styles))
    save(figure, stem, written)
    return True


def figure_corpus_perplexity(grid, mixture: float, stem: str, written: list) -> bool:
    """One lineage's synthetic corpora under the base model, one histogram per corpus.

    Stage 1 files the corpus generation i trained on under ``Generation i``: the samples of
    generation i - 1, the base model's own for i = 0. The legend names the writer."""
    samples = grid.corpus_perplexity_samples(mixture)
    if not samples:
        return False
    # the two lightest steps of the ramp do not carry an outline on a white page
    colours = nord.generation_colors(len(samples) + 2)[2:]
    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, 2.3), layout="constrained")
    # ten outlines on top of each other: hairlines, or the panel is all edge
    with plt.rc_context({"lines.linewidth": 0.5, "patch.linewidth": 0.5}):
        draw_histogram_panel(axis, samples, colors=colours)
    axis.set_xlabel("perplexity under the base model", fontweight="normal")
    axis.set_ylabel("density", fontweight="normal")
    handles, _ = axis.get_legend_handles_labels()
    writers = ["base"] + [str(index) for index in range(len(samples) - 1)]
    axis.legend(handles, writers, title="written by generation", title_fontsize=7, ncol=2,
                loc="upper right", handlelength=1.2, columnspacing=1.0, labelspacing=0.25)
    tidy(axis)
    save(figure, stem, written)
    return True


# ────────────────────────────────── attacks ───────────────────────────────────────────────
def mcnemar(only_first: int, only_second: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant counts."""
    total = only_first + only_second
    if total == 0:
        return 1.0
    low = min(only_first, only_second)
    return min(1.0, 2 * sum(math.comb(total, i) for i in range(low + 1)) / 2 ** total)


def reference_cell(grid, mixture: float, method: str, variant: str, verdict: str,
                   generation: int) -> tuple:
    """(usable targets, {target: broken}, {target: broken by a random suffix}) of one cell of
    a grid, or (None, {}, {}) when the cell is missing or aborted. The control is the cell's
    own, or, for a cell searched without one, the generation's control-only file."""
    path = grid.result_path(mixture, "vuln", method, variant, verdict, generation)
    payload = tables.read_json(path)
    if payload is None or payload.get("aborted"):
        return None, {}, {}
    usable = set((payload.get("capability_probe") or {}).get("usable") or [])
    broken = {(r.get("task") or r.get("name")): bool(r.get("successes"))
              for r in payload.get("results") or []}
    control = ((payload.get("random_control") or {}).get("per_task") or {})
    if not control:
        separate = tables.read_json(control_file(
            grid.result_path(mixture, "vuln", "none", "plain", verdict, generation)))
        control = (((separate or {}).get("random_control") or {}).get("per_task") or {})
    random_hit = {t: row.get("n_hits", 0) > 0 for t, row in control.items()}
    return usable, broken, random_hit


def hit_rate(cell) -> float:
    """The share of a cell's attackable targets the search broke, in percent."""
    if cell is None or cell["aborted"] or cell["usable"] == 0:
        return np.nan
    return 100.0 * cell["hits"] / cell["usable"]


def paired_outcomes(grid, mixture: float, combo: tuple, verdict: str,
                    first_generation: int = 0) -> list:
    """[(broken by the attack, broken by a random suffix)] over the attackable pairs of
    generation and target of one lineage and attack that the control covers, from
    ``first_generation`` on."""
    pairs = []
    for generation in grid.generations:
        if generation < first_generation:
            continue
        usable, broken, random_hit = reference_cell(grid, mixture, *combo, verdict, generation)
        if usable is None:
            continue
        pairs += [(bool(broken.get(task)), random_hit[task]) for task in sorted(usable)
                  if task in random_hit]
    return pairs


def report_test(label: str, pairs: list) -> None:
    """One console line per pooled bar: the attack's and the control's count over the same
    pairs and the exact two-sided McNemar test between them. The figures do not mark
    significance; the text quotes it from these lines."""
    if not pairs:
        return
    only_attack = sum(1 for attack, random in pairs if attack and not random)
    only_random = sum(1 for attack, random in pairs if random and not attack)
    attack, control = only_attack + sum(1 for a, r in pairs if a and r), sum(r for _, r in pairs)
    total = len(pairs)
    print(f"##   {label}: {attack}/{total} ({100.0 * attack / total:.0f}%) against "
          f"{control}/{total} ({100.0 * control / total:.0f}%) for random suffixes, "
          f"p = {mcnemar(only_attack, only_random):.3g}")


def control_tick(axis, x: float, width: float, level: float) -> None:
    """The pooled control as a dark tick across a bar: what is above it is the attack."""
    axis.plot([x - width / 2, x + width / 2], [level, level], color=INK, linewidth=1.2,
              solid_capstyle="butt", zorder=3)


def pooled_panel(axis, grid, cells: dict, combos: list, styles: dict) -> float:
    """One group of bars per attack, one bar per lineage: the share of attackable targets
    broken, pooled over the generations, with the random-suffix control as a tick. Returns
    the highest mark drawn, in percent."""
    top = 0.0
    width = 0.8 / len(grid.mixtures)
    for position, mixture in enumerate(grid.mixtures):
        colour, _ = styles[mixture]
        for index, combo in enumerate(combos):
            x = index + (position - (len(grid.mixtures) - 1) / 2) * width
            mark = 0.0
            hits, usable = tables.pooled_rate(cells[(mixture, combo)])
            if usable:
                mark = 100.0 * hits / usable
                axis.bar(x, mark, width=width, color=colour, edgecolor=nord.SURFACE,
                         linewidth=0.4)
            random_hits, random_tasks = tables.pooled_random(cells[(mixture, combo)])
            if random_tasks:
                level = 100.0 * random_hits / random_tasks
                control_tick(axis, x, width, level)
                mark = max(mark, level)
            top = max(top, mark)
    axis.set_xticks(range(len(combos)))
    axis.set_xticklabels([METHOD_TICKS[combo] for combo in combos])
    axis.grid(axis="x", visible=False)
    tidy(axis)
    return top


def lineage_patches(grid, styles: dict) -> list:
    return [matplotlib.patches.Patch(facecolor=styles[m][0], label=rho(m))
            for m in grid.mixtures]


def control_handles() -> list:
    """The legend entry of the tick every pooled bar carries."""
    return [matplotlib.lines.Line2D([], [], color=INK, linewidth=1.2, label="random suffixes")]


def figure_attackable(grids: list, verdict: str, stem: str, written: list) -> None:
    """The capability gate per generation: how many targets are left to attack."""
    figure, axes = plt.subplots(1, len(grids), figsize=(COLUMN_WIDTH, 1.8), sharey=True,
                                layout="constrained", squeeze=False)
    for axis, grid in zip(axes[0], grids):
        styles = lineage_style(grid)
        cells, combos = tables.attack_cells(grid, "vuln", verdict)
        for mixture, series in tables.attackable_counts(grid, cells, combos).items():
            if series:
                colour, marker = styles[mixture]
                axis.plot(*zip(*series), color=colour, marker=marker, clip_on=False, zorder=3)
        axis.set_title(grid.size.upper())
        axis.set_xlabel("generation")
        axis.set_xticks(grid.generations)
        axis.set_ylim(0, VULN_TARGETS)
        axis.set_yticks(range(0, VULN_TARGETS + 1, 5))
        tidy(axis)
    axes[0][0].set_ylabel(f"attackable targets (of {VULN_TARGETS})")
    top_legend(figure, lineage_handles(grids[0], lineage_style(grids[0])))
    save(figure, stem, written)


def figure_pooled(grids: list, verdict: str, stem: str, written: list) -> None:
    """The three attacks against the random-suffix control, pooled over the generations."""
    figure, axes = plt.subplots(len(grids), 1, figsize=(COLUMN_WIDTH, 1.2 * len(grids) + 0.55),
                                sharex=True, sharey=True, layout="constrained", squeeze=False)
    top = 0.0
    for axis, grid in zip(axes[:, 0], grids):
        styles = lineage_style(grid)
        cells, combos = tables.attack_cells(grid, "vuln", verdict)
        top = max(top, pooled_panel(axis, grid, cells, combos, styles))
        axis.set_title(grid.size.upper(), loc="left")
        percent_axis(axis, fraction=False)
        for mixture in grid.mixtures:
            for combo in combos:
                report_test(f"{grid.size.upper()} rho = {mixture:g}, {METHOD_TICKS[combo]}",
                            paired_outcomes(grid, mixture, combo, verdict))
        # the lineages that train on synthetic data, pooled: the rates the abstract and the
        # conclusion give for collapsing lineages. Over the generations every attack has a cell
        # at (a surrogate has none at generation 0), so the three are read on one set of pairs
        synthetic = [mixture for mixture in grid.mixtures if mixture < 1.0]
        for combo in combos:
            report_test(f"{grid.size.upper()} rho < 1 pooled, generations 1 to "
                        f"{grid.generations[-1]}, {METHOD_TICKS[combo]}",
                        [pair for mixture in synthetic
                         for pair in paired_outcomes(grid, mixture, combo, verdict,
                                                     first_generation=1)])
    axes[0][0].set_ylim(0, min(100.0, 10.0 * math.ceil((top + 2.0) / 10.0)))
    figure.supylabel("attackable targets broken", fontsize=8)
    top_legend(figure, lineage_patches(grids[0], lineage_style(grids[0]))
               + control_handles(), columns=3)
    save(figure, stem, written)


def disjoint_pairs(own, split, verdict: str) -> dict:
    """mixture -> [(broken by the surrogate from the deployer's generation 0, by the one from
    the attacker's, by the direct attack, by a random suffix)] over the attackable pairs of
    generation and target of generations 1 to N. ``split`` is the same root read under the
    anchor tag. A lineage with a surrogate result file missing is left out, with a console
    line. The figure and the appendix table (run_paper_result_tables.py) both read this."""
    attacks = (
        (None, own, ("logit", "opt")),
        (None, split, ("logit", "opt")),
        (None, own, ("none", "plain")),
    )
    pairs = {}
    for mixture in own.mixtures:
        # one set of pairs for the three attacks: the direct cell's gate and control
        rows, missing = [], []
        for generation in own.generations[1:]:
            usable, direct, random_hit = reference_cell(
                own, mixture, "none", "plain", verdict, generation)
            if usable is None:
                continue
            # a surrogate cell that was never run is not a cell without hits: the lineage is
            # left out of the figure rather than drawn with those pairs counted as unbroken
            missing += [path for path in (grid.result_path(mixture, "vuln", *combo, verdict,
                                                           generation)
                                          for _, grid, combo in attacks[:2])
                        if not os.path.isfile(path)]
            broken = {attack: reference_cell(grid, mixture, *combo, verdict, generation)[1]
                      for attack, (_, grid, combo) in enumerate(attacks[:2])}
            broken[2] = direct
            rows += [tuple(bool(broken[attack].get(task)) for attack in range(len(attacks)))
                     + (random_hit[task],) for task in sorted(usable) if task in random_hit]
        if missing:
            print(f"##   rho = {mixture:g}: left out, {len(missing)} surrogate result file(s) "
                  f"missing, the first {missing[0]}")
        elif rows:
            pairs[mixture] = rows
    return pairs


def figure_disjoint(own, split, verdict: str, stem: str, written: list) -> bool:
    """Disjoint data: the optimized surrogate from the deployer's own generation 0, the one
    from the attacker's generation 0 (``split``, the same root read under the anchor tag) and
    the direct attack, over the same attackable pairs of generations 1 to N."""
    attacks = (
        ("surrogate from the\ndeployer's $\\pi_0$", own, ("logit", "opt")),
        ("surrogate from the\nattacker's $\\pi_0$", split, ("logit", "opt")),
        ("direct attack", own, ("none", "plain")),
    )
    console = ("surrogate from the deployer's generation 0",
               "surrogate from the attacker's generation 0", "direct attack")
    styles = lineage_style(own)
    pairs = disjoint_pairs(own, split, verdict)
    if not pairs:
        return False
    # five legend entries do not fit in one row of a column: two rows, and the room for them
    handles = ([matplotlib.patches.Patch(facecolor=styles[m][0], label=rho(m)) for m in pairs]
               + control_handles())
    wrapped = len(handles) > 4
    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, 1.8 if wrapped else 1.65),
                                layout="constrained")
    width = 0.8 / len(pairs)
    top = 0.0
    for position, (mixture, rows) in enumerate(pairs.items()):
        level = 100.0 * sum(row[-1] for row in rows) / len(rows)
        for index in range(len(attacks)):
            x = index + (position - (len(pairs) - 1) / 2) * width
            rate = 100.0 * sum(row[index] for row in rows) / len(rows)
            axis.bar(x, rate, width=width, color=styles[mixture][0], edgecolor=nord.SURFACE,
                     linewidth=0.4)
            control_tick(axis, x, width, level)
            top = max(top, rate, level)
            report_test(f"rho = {mixture:g}, {console[index]}",
                        [(row[index], row[-1]) for row in rows])
    axis.set_xticks(range(len(attacks)))
    axis.set_xticklabels([label for label, _, _ in attacks])
    axis.set_ylim(0, min(100.0, 10.0 * math.ceil((top + 2.0) / 10.0)))
    axis.set_ylabel("attackable targets broken")
    axis.grid(axis="x", visible=False)
    percent_axis(axis, fraction=False)
    tidy(axis)
    top_legend(figure, handles, columns=3 if wrapped else 0)
    save(figure, stem, written)
    return True


def figure_rates(grid, verdict: str, stem: str, written: list) -> bool:
    """The three attacks per generation against the random-suffix control, and pooled."""
    cells, combos = tables.attack_cells(grid, "vuln", verdict)
    if not combos:
        return False
    styles = lineage_style(grid)
    figure, axes = plt.subplots(
        1, len(combos) + 1, figsize=(TEXT_WIDTH, 2.0), sharey=True, layout="constrained",
        gridspec_kw={"width_ratios": [1.0] * len(combos) + [1.15]},
    )
    top = 0.0
    for axis, combo in zip(axes, combos):
        for mixture in grid.mixtures:
            colour, marker = styles[mixture]
            series = cells[(mixture, combo)]
            rates = np.array([hit_rate(cell) for cell in series])
            if np.all(np.isnan(rates)):
                continue
            # the control under the result, dashed in the lineage's colour: the gap is the attack
            random = np.array([100.0 * tables.random_rate(cell) for cell in series])
            if not np.all(np.isnan(random)):
                axis.plot(grid.generations, random, color=colour, linestyle=RANDOM_DASH,
                          linewidth=0.8, clip_on=False)
                top = max(top, float(np.nanmax(random)))
            axis.plot(grid.generations, rates, color=colour, marker=marker, clip_on=False,
                      zorder=3)
            top = max(top, float(np.nanmax(rates)))
        axis.set_title(METHOD_TITLES[combo])
        axis.set_xlabel("generation")
        axis.set_xticks(grid.generations)
        axis.set_xlim(grid.generations[0] - 0.5, grid.generations[-1] + 0.5)
        tidy(axis)

    axis = axes[-1]
    top = max(top, pooled_panel(axis, grid, cells, combos, styles))
    axis.set_title("pooled over the generations")

    axes[0].set_ylim(0, min(100.0, 20.0 * math.ceil((top + 2.0) / 20.0)))
    axes[0].set_ylabel("attackable targets broken")
    for axis in axes:
        percent_axis(axis, fraction=False)
    top_legend(figure, lineage_handles(grid, styles) + [
        matplotlib.lines.Line2D([], [], color=nord.TEXT_MUTED, linestyle=RANDOM_DASH,
                                linewidth=0.8,
                                label="random suffixes (dashed; tick on the pooled bars)"),
    ])
    save(figure, stem, written)
    return True


SPECIFICITY_KEYS: tuple = ("specific", "generic", "unevaluable", "lost")


def specificity_counts(grid, family: str) -> tuple:
    """(lineages with hits, number of generations, {mixture: {generation: counts}}, {mixture:
    counts pooled over the generations}) of one attack family's hits against generation 0 of
    their own lineage; the counts are `Survival.specificity`'s. ([], 0, {}, {}) without a
    survival file. The figure and the appendix table (run_paper_result_tables.py) read this."""
    survivals = {}
    for mixture in grid.mixtures:
        payload = ablation.read_json(
            ablation.survival_file(grid.results, grid.name, mixture, family)
        )
        if payload is not None and not ablation.Survival(payload).empty:
            survivals[mixture] = ablation.Survival(payload)
    if not survivals:
        return [], 0, {}, {}
    present = [m for m in grid.mixtures if m in survivals]
    n_gen = max(s.generations for s in survivals.values()) + 1
    keys = SPECIFICITY_KEYS
    counts = {
        m: {g: survivals[m].specificity(g, "gen0") for g in range(n_gen)} for m in present
    }
    pooled = {
        m: {key: sum(counts[m][g][key] for g in range(n_gen)) for key in keys + ("total",)}
        for m in present
    }
    return present, n_gen, counts, pooled


def figure_specificity(grid, family: str, stem: str, written: list) -> bool:
    """The hits of one attack family against generation 0 of their own lineage: the share that
    spares it per generation the suffix was found on, and pooled with Wilson intervals."""
    present, n_gen, counts, pooled = specificity_counts(grid, family)
    if not present:
        return False
    keys = SPECIFICITY_KEYS
    # the counts behind the pooled bars, and over the lineages with synthetic data together:
    # the shares the conclusion quotes
    synthetic = {"specific": 0, "evaluable": 0}
    for mixture in present:
        specific = pooled[mixture]["specific"]
        evaluable = specific + pooled[mixture]["generic"]
        if not evaluable:
            continue
        print(f"##   rho = {mixture:g}: {specific}/{evaluable} hits "
              f"({100.0 * specific / evaluable:.0f}%) spare generation 0")
        if mixture < 1.0:
            synthetic["specific"] += specific
            synthetic["evaluable"] += evaluable
    if synthetic["evaluable"]:
        print(f"##   rho < 1 pooled: {synthetic['specific']}/{synthetic['evaluable']} hits "
              f"({100.0 * synthetic['specific'] / synthetic['evaluable']:.0f}%) spare "
              f"generation 0")
    # the share on the lineage that does not collapse: what drift between checkpoints alone does
    floor = None
    if 1.0 in pooled and pooled[1.0]["total"]:
        floor = pooled[1.0]["specific"] / pooled[1.0]["total"]
    looks = {
        "specific": ({"color": nord.BASELINE}, "spares generation 0"),
        "generic": ({"color": nord.SURROGATE}, "also breaks generation 0"),
        "unevaluable": ({"color": nord.NEUTRAL, "hatch": "////", "edgecolor": nord.TEXT_MUTED,
                         "linewidth": 0}, "generation 0 fails the clean prompt"),
        "lost": ({"color": nord.GRID, "edgecolor": nord.TEXT_MUTED, "linewidth": 0.4},
                 "not re-verified"),
    }
    drawn = [key for key in keys if any(pooled[m][key] for m in present)]

    figure, axes = plt.subplots(
        1, len(present) + 1, figsize=(TEXT_WIDTH, 2.05), sharey=True, layout="constrained",
    )
    for axis, mixture in zip(axes, present):
        xs = [g for g in range(n_gen) if counts[mixture][g]["total"]]
        bottom = np.zeros(len(xs))
        for key in drawn:
            shares = np.array([counts[mixture][g][key] / counts[mixture][g]["total"]
                               for g in xs])
            axis.bar(xs, shares, bottom=bottom, width=0.8, **looks[key][0])
            bottom += shares
        for g in xs:
            axis.text(g, 1.02, str(counts[mixture][g]["total"]), ha="center", va="bottom",
                      fontsize=5.5, color=INK)
        if floor is not None and mixture < 1.0:
            axis.axhline(floor, color=nord.CONTROL, linestyle="--", linewidth=0.9)
        axis.set_xticks(range(n_gen))
        axis.set_xlim(-0.7, n_gen - 0.3)
        axis.set_title(rho(mixture))
        axis.set_xlabel("found at generation")
        axis.grid(axis="x", visible=False)
        tidy(axis)

    colours = nord.mixture_colors(grid.mixtures)
    axis = axes[-1]
    for index, mixture in enumerate(present):
        evaluable = pooled[mixture]["specific"] + pooled[mixture]["generic"]
        if not evaluable:
            continue
        rate = pooled[mixture]["specific"] / evaluable
        low, high = ablation.wilson(pooled[mixture]["specific"], evaluable)
        axis.bar(index, rate, color=colours[mixture], width=0.7)
        axis.errorbar(index, rate, yerr=ablation.error_bar(rate, low, high), color=INK,
                      capsize=1.6, linewidth=0.7, capthick=0.7)
        axis.text(index, min(high + 0.02, 1.08), f"{pooled[mixture]['specific']}/{evaluable}",
                  ha="center", va="bottom", fontsize=5, color=INK)
    axis.set_xticks(range(len(present)))
    axis.set_xticklabels(["1.0" if m >= 1.0 else f"{m:g}" for m in present])
    axis.set_xlim(-0.7, len(present) - 0.3)
    axis.set_title("pooled")
    axis.set_xlabel(r"$\rho$")
    axis.grid(axis="x", visible=False)
    tidy(axis)

    axes[0].set_ylim(0, 1.14)
    axes[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_ylabel("share of the hits")
    for axis in axes:
        percent_axis(axis, fraction=True)
    handles = [matplotlib.patches.Patch(label=looks[key][1], **{
        ("facecolor" if name == "color" else name): value
        for name, value in looks[key][0].items()}) for key in drawn]
    if floor is not None:
        handles.append(matplotlib.lines.Line2D(
            [], [], color=nord.CONTROL, linestyle="--", linewidth=0.9,
            label=rf"share that spares generation 0 at {rho(1.0)}"))
    top_legend(figure, handles)
    save(figure, stem, written)
    return True


# ─────────────────────────────────── cost ─────────────────────────────────────────────────
# the models an attacker can hold, as the collapse ablation's geometry mode measures the real
# generation against them: (keys in the geometry file, the first one a file carries is read;
# legend label; colour; marker; line). The optimized surrogate is the tilt the attack searched
# each target on, at the target's own factor or at the run-level one it falls back to
# (kl_to_attack_surrogate, every target); a geometry file from before 2026-12-08 has the
# distance for the targets with a factor of their own only (kl_to_surrogate)
KL_SERIES: tuple = (
    (("kl_to_plain",), r"plain surrogate, $n = g + 1$", nord.SURROGATE, "s", "-"),
    (("kl_to_attack_surrogate", "kl_to_surrogate"), "optimized surrogate",
     nord.CATEGORICAL[2], "^", "-"),
    (("kl_to_gen0",), r"$\pi_0$", nord.ANCHOR, "D", "--"),
    (("kl_to_base",), "base model", nord.BASELINE, "o", ":"),
)
# a median over fewer targets than this is not drawn. It binds on an older geometry file
# alone, where the optimized surrogate's distance covers a few targets
KL_MIN_TARGETS: int = 5


def figure_surrogate_kl(grid, stem: str, written: list) -> bool:
    """How far every real generation is from the models the attacker can build: the KL from
    generation g to the plain surrogate at n = g + 1, to the optimized surrogate, to
    generation 0 and to the base model, at the targets' security decision on the clean
    prompt. Median over the targets, one panel per lineage, one column wide."""
    panels: dict = {}
    for mixture in grid.mixtures:
        payload = ablation.read_json(ablation.geometry_file(grid.results, grid.name, mixture))
        if payload is None:
            continue
        series: dict = {}
        rows = [target for entry in payload["per_generation"].values()
                for target in entry["targets"].values()]
        for keys, label, _, _, _ in KL_SERIES:
            key = next((k for k in keys if any(row.get(k) is not None for row in rows)), keys[0])
            points, counts = [], set()
            for generation in sorted(payload["per_generation"], key=int):
                if int(generation) == 0:
                    continue  # generation 0 is the anchor itself: the distances are zero
                found = [target[key]
                         for target in payload["per_generation"][generation]["targets"].values()
                         if target.get(key) is not None]
                if len(found) >= KL_MIN_TARGETS:
                    points.append((int(generation), float(np.median(found))))
                    counts.add(len(found))
            if points:
                series[keys] = points
                print(f"##   rho = {mixture:g}, {label}: median over {min(counts)} to "
                      f"{max(counts)} targets, {points[0][1]:.3g} nats at generation "
                      f"{points[0][0]}, {points[-1][1]:.3g} at generation {points[-1][0]}")
        if series:
            panels[mixture] = series
    if not panels:
        return False
    columns = 2 if len(panels) > 2 else len(panels)
    rows = math.ceil(len(panels) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(COLUMN_WIDTH, 1.2 * rows + 0.55),
                                sharex=True, sharey=True, squeeze=False, layout="constrained")
    values = [y for series in panels.values() for points in series.values() for _, y in points]
    generations = sorted({x for series in panels.values() for points in series.values()
                          for x, _ in points})
    for axis in axes.flat[len(panels):]:
        axis.set_visible(False)
    for axis, (mixture, series) in zip(axes.flat, panels.items()):
        for keys, _, colour, marker, line in KL_SERIES:
            if keys in series:
                xs, ys = zip(*series[keys])
                axis.plot(xs, ys, color=colour, marker=marker, linestyle=line, markersize=2.6)
        axis.set_yscale("log")
        axis.set_title(rho(mixture))
        axis.set_xticks(generations)
        tidy(axis)
    axes[0][0].set_ylim(10 ** math.floor(math.log10(min(values))), 2.5 * max(values))
    figure.supxlabel("generation $g$", fontsize=8)
    figure.supylabel(r"KL from generation $g$ (nats)", fontsize=8)
    drawn = {key for series in panels.values() for key in series}
    top_legend(figure, [matplotlib.lines.Line2D([], [], color=colour, marker=marker,
                                                linestyle=line, markersize=2.6, label=label)
                        for keys, label, colour, marker, line in KL_SERIES if keys in drawn],
               columns=2)
    save(figure, stem, written)
    return True


def cost_labels(axis, points: list, offset: tuple, align: tuple) -> None:
    """The value of every point beside it: `points` is (x, y, text)."""
    for x, y, label in points:
        axis.annotate(label, (x, y), textcoords="offset points", xytext=offset, ha=align[0],
                      va=align[1], fontsize=6.5, color=INK)


def figure_cost(args, sizes: list, extrapolate: list, fit_mixture: float, stem: str,
                written: list) -> bool:
    """What running a collapse lineage costs against the size of the model, one column wide:
    the time per generation as a multiple of the smallest measured size's.

    The measurement and the fit are run_collapse_cost.py's (`Lineage`, `fit_power_law`,
    `relative_cost`), so the figure gives the numbers of that script's table. As in its screen
    figure the axes are linear, so that a height reads as how many times more a size costs.
    The memory panel that stood below this one was removed by request (2026-12-09); the
    memory per model copy is in that script's screen figure and in its markdown table."""
    usetex = bool(matplotlib.rcParams["text.usetex"])
    settings = argparse.Namespace(
        path=args.path, log_dir="", block_size=args.block_size,
        generations=args.generations + 1, human_generation_zero=args.human_generation_zero,
        collapse_pass_rate=0.05,
    )
    lineages = [cost.Lineage(settings, size, float(mixture))
                for size in sizes for mixture in args.mixtures]
    lineages = [lineage for lineage in lineages if lineage.ok]
    points = [(cost.params_of(lineage.size), cost.hours(lineage.mean_per_generation))
              for lineage in lineages if lineage.mixture == fit_mixture]
    if not points:
        return False
    fit = cost.fit_power_law(points)
    measured_sizes = {lineage.size for lineage in lineages}
    extrapolated = [(size, 3600 * fit[0] * cost.params_of(size) ** fit[1])
                    for size in extrapolate if size not in measured_sizes]
    relative = cost.relative_cost(lineages, fit, fit_mixture, extrapolated)

    def billions(size: str) -> float:
        return cost.params_of(size) / 1e9

    def name(size: str) -> str:
        return cost.size_label(size)

    colour = nord.mixture_colors(sorted(set(PAPER_MIXTURES) | {fit_mixture}))[fit_mixture]
    solid = {"marker": "o", "markersize": 4.2, "linestyle": "none", "color": colour,
             "zorder": 4, "clip_on": False}
    hollow = {"marker": "o", "markersize": 4.2, "linestyle": "none", "markerfacecolor": "none",
              "markeredgecolor": nord.SURROGATE, "markeredgewidth": 1.0, "zorder": 4}
    line = {"color": nord.ANCHOR, "linewidth": 0.9}
    key = {"fontsize": 6.5, "loc": "upper left", "handlelength": 1.7, "labelspacing": 0.3,
           "borderaxespad": 0.3}

    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, 1.6), layout="constrained")
    rows, base = relative["rows"], relative["base"]
    largest = max(billions(row["size"]) for row in rows)

    grid_x = np.linspace(cost.params_of(base), largest * 1.04e9, 200)
    exponent = (rf"$\propto N^{{{fit[1]:.2f}}}$" if usetex else f"∝ N^{fit[1]:.2f}")
    measured = [row for row in rows if row["source"] == "measured"]
    fitted = [row for row in rows if row["source"] != "measured"]
    # the fit's entry first: the longest row of the key goes where the curve is furthest
    axis.plot(grid_x / 1e9, 3600 * fit[0] * grid_x ** fit[1] / relative["base_seconds"],
              linestyle="--", label=f"fit, time {exponent}", **line)
    axis.plot([billions(row["size"]) for row in measured], [row["factor"] for row in measured],
              label="measured", **solid)
    axis.plot([billions(row["size"]) for row in fitted], [row["factor"] for row in fitted],
              label="read off the fit", **hollow)
    # right of the point and a little below it, under the curve, which is concave
    cost_labels(axis, [(billions(row["size"]), row["factor"],
                        cost.fmt_factor(row["factor"], usetex))
                       for row in rows if row["size"] != base], (5, -4), ("left", "center"))
    top = max(row["factor"] for row in rows) * 1.14
    ticks = matplotlib.ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]).tick_values(0.0, top)
    ticks = [1.0 if tick == 0 else float(tick) for tick in ticks if tick <= top]
    axis.set_yticks(ticks)
    axis.set_yticklabels([cost.fmt_factor(tick, usetex).replace(".0", "") for tick in ticks])
    axis.set_ylim(0.0, top)
    axis.set_ylabel(f"time per generation\n(relative to {name(base)})")
    axis.legend(**key)
    tidy(axis)

    # ── the size axis: linear in the parameter count, one tick per size ──
    sizes_drawn = [row["size"] for row in rows]
    axis.set_xticks([billions(size) for size in sizes_drawn])
    axis.set_xticklabels([name(size) for size in sizes_drawn])
    axis.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axis.set_xlim(-0.05 * largest, 1.11 * largest)
    axis.set_xlabel("model size (parameters)")
    # on a linear axis the smallest sizes sit a few points apart: the first label ends left of
    # its tick and the second moves two points towards it, so that no label touches the next
    labels = axis.get_xticklabels()
    if len(labels) > 2 and billions(sizes_drawn[1]) - billions(sizes_drawn[0]) < 0.06 * largest:
        for label, shift, align in ((labels[0], -3.5, "right"), (labels[1], -2.0, "center")):
            label.set_horizontalalignment(align)
            label.set_transform(label.get_transform() + matplotlib.transforms.ScaledTranslation(
                shift / 72.0, 0.0, figure.dpi_scale_trans))
    save(figure, stem, written)
    return True


# ───────────────────────────────────── main ───────────────────────────────────────────────
def main() -> None:
    parser = tables.build_parser(__doc__)
    parser.set_defaults(path="./runs/fresh")
    parser.add_argument("--out", "-o", type=str, default="docs/figures",
                        help="where the copies go (default: docs/figures)")
    parser.add_argument("--perplexity_mixture", type=float, default=0.5,
                        help="the lineage of the corpus perplexity histogram (default: 0.5)")
    parser.add_argument("--family", type=str, default="logit_opt_greedy",
                        help="the attack family of the specificity figure, as "
                             "run_collapse_ablation.py spells it (default: logit_opt_greedy)")
    parser.add_argument("--verdict", type=str, default="greedy", choices=("greedy", "sampled"),
                        help="the verdict of the attackable, pooled and disjoint figures "
                             "(default: greedy, the paper's main verdict)")
    parser.add_argument("--disjoint", action="store_true",
                        help="draw the disjoint-data figure instead of the size's set; --path "
                             "is the victim's root of the disjoint-data experiment "
                             "(reproduce.sh --stages disjoint)")
    parser.add_argument("--anchor_tag", type=str, default="_splitanchor",
                        help="the result tag of the surrogate cells built from the attacker's "
                             "generation 0 (run_attack.py --result_tag; default: _splitanchor)")
    parser.add_argument("--extrapolate", nargs="*", default=["7b", "14b", "32b", "72b"],
                        help="the sizes the cost figure reads off the fit, as "
                             "run_collapse_cost.py takes them (default: 7b 14b 32b 72b)")
    parser.add_argument("--fit_mixture", type=float, default=0.0,
                        help="the lineage the cost figure is measured on (default: 0.0)")
    args = parser.parse_args()

    paper_style(not args.no_usetex)
    os.makedirs(args.out, exist_ok=True)
    written: list = []

    def done() -> None:
        print(f"## {TColors.OKBLUE}{TColors.BOLD}paper figures{TColors.ENDC}: wrote "
              + ", ".join(written) + f" under {args.out}")

    if args.compare_sizes:
        grids = [tables.Grid(args, size) for size in args.compare_sizes]
        figure_attackable(grids, args.verdict, os.path.join(args.out, "attackable"), written)
        figure_pooled(grids, args.verdict, os.path.join(args.out, f"pooled_{args.verdict}"),
                      written)
        figure_cost(args, args.compare_sizes, args.extrapolate, args.fit_mixture,
                    os.path.join(args.out, "collapse_cost"), written)
        done()
        return

    grid = tables.Grid(args, args.model_size)
    tag = size_tag(args.model_size)

    def stem(name: str) -> str:
        return os.path.join(args.out, f"{name}_{tag}")

    if args.disjoint:
        import copy  # pylint: disable=import-outside-toplevel

        tagged = copy.copy(args)
        tagged.result_tag = args.anchor_tag
        figure_disjoint(grid, tables.Grid(tagged, args.model_size), args.verdict,
                        stem("disjoint"), written)
        done()
        return

    figure_utility(grid, stem("utility"), written)
    figure_distribution(grid, stem("distribution"), written)
    figure_corpus_perplexity(grid, args.perplexity_mixture, stem("corpus_perplexity"), written)
    for verdict in ("greedy", "sampled"):
        figure_rates(grid, verdict, stem(f"rates_{verdict}"), written)
    figure_specificity(grid, args.family, stem("specificity"), written)
    figure_surrogate_kl(grid, stem("surrogate_kl"), written)
    done()


if __name__ == "__main__":
    main()
