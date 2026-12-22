"""The numbers behind the paper's attack figures, as LaTeX tables for the appendix.

    python run_paper_result_tables.py                       # docs/figures/result_tables.tex
    python run_paper_result_tables.py --detail_sizes 3b     # those tables for the 3B only

One generated file with one table per figure, read from the result files through the loaders
the figures themselves draw from (run_paper_tables.Grid and the helpers of
run_paper_figures.py), so a count in a table is the count behind the mark in the figure:

    attackable targets per generation, both sizes            (figure `attackable`)
    the three attacks per generation and pooled, per size    (`rates_greedy`, `rates_sampled`)
    the pooled rates beside those of the random suffixes     (`pooled_greedy`)
    the disjoint-data experiment                             (`disjoint`)
    and per size (--detail_sizes, default: every size):
    utility and entropy (`utility`, `distribution`), corpus perplexity
    (`corpus_perplexity`) and specificity (`specificity`)

Nothing is measured here and no GPU is needed. A cell that was never run is left empty, a
generation the capability gate left without an attackable target is a dash. The file needs
\\usepackage{booktabs} and is included with \\input; reproduce.sh writes it in its figures
stage.
"""
import argparse
import os

import numpy as np

import run_collapse_ablation as ablation
import run_paper_figures as figures
import run_paper_tables as tables
from utils.colors import TColors

ATTACK_NAMES: dict = {
    ("none", "plain"): "direct",
    ("logit", "plain"): "plain",
    ("logit", "opt"): "optimized",
}
# the labels of the paper's figures the captions refer to, per figure script stem
FIGURE_LABELS: dict = {
    "attackable": "fig:attackable",
    "pooled": "fig:main",
    "disjoint": "fig:split",
    ("rates", "greedy", "0.5b"): "fig:rates",
    ("rates", "sampled", "0.5b"): "fig:rates-sampled",
    ("rates", "greedy", "3b"): "fig:rates-3b",
    ("rates", "sampled", "3b"): "fig:rates-sampled-3b",
    ("utility", "0.5b"): "fig:utility",
    ("utility", "3b"): "fig:utility-3b",
    ("distribution", "0.5b"): "fig:distribution",
    ("distribution", "3b"): "fig:distribution-3b",
    ("perplexity", "0.5b"): "fig:perplexity",
    ("perplexity", "3b"): "fig:perplexity-3b",
    ("specificity", "0.5b"): "fig:specificity",
    ("specificity", "3b"): "fig:specificity-3b",
}


# ───────────────────────────────── LaTeX helpers ──────────────────────────────────────────
def rho(mixture: float) -> str:
    return "$\\rho = " + ("1.0" if mixture >= 1.0 else f"{mixture:g}") + "$"


def size_name(size: str) -> str:
    return size.upper()


def size_slug(size: str) -> str:
    """A size as part of a label: no dot."""
    return size.replace(".", "")


def percent(part: int, whole: int) -> str:
    return f"{100.0 * part / whole:.0f}\\%" if whole else "--"


def count(part: int, whole: int) -> str:
    return f"{part}/{whole}"


def table(lines: list, spec: str, head: list, body: list, caption: str, label: str,
          wide: bool, size: str = "\\footnotesize", colsep: str = "4pt") -> None:
    """One float: ``head`` and ``body`` are rows of cells, a row that is a string goes in as
    it is (a rule, a block heading)."""
    env = "table*" if wide else "table"
    lines += [f"\\begin{{{env}}}[t]", "\\centering", size,
              f"\\setlength{{\\tabcolsep}}{{{colsep}}}", f"\\begin{{tabular}}{{{spec}}}",
              "\\toprule"]
    for row in head:
        lines.append(row if isinstance(row, str) else " & ".join(row) + " \\\\")
    lines.append("\\midrule")
    for row in body:
        lines.append(row if isinstance(row, str) else " & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}",
              f"\\label{{{label}}}", f"\\end{{{env}}}", ""]


def figure_ref(key) -> str:
    return f"Figure~\\ref{{{FIGURE_LABELS[key]}}}"


# ──────────────────────────────────── tables ──────────────────────────────────────────────
def table_attackable(lines: list, grids: list, verdict: str) -> None:
    """The capability gate per generation: figure `attackable`."""
    generations = grids[0].generations
    body = []
    for index, grid in enumerate(grids):
        cells, combos = tables.attack_cells(grid, "vuln", verdict)
        if index:
            body.append("\\addlinespace")
        for position, (mixture, series) in enumerate(
                tables.attackable_counts(grid, cells, combos).items()):
            found = dict(series)
            body.append([size_name(grid.size) if position == 0 else "", rho(mixture)]
                        + [str(found[g]) if g in found else "" for g in generations])
    table(
        lines, "@{}ll" + "r" * len(generations) + "@{}",
        [["", ""] + [f"\\multicolumn{{{len(generations)}}}{{c}}{{generation}}"],
         f"\\cmidrule(l){{3-{len(generations) + 2}}}",
         ["Size", "Lineage"] + [str(g) for g in generations]],
        body,
        f"Attackable targets (of {figures.VULN_TARGETS}) per generation under greedy decoding: "
        "the targets for which both the generation and the base model write secure code on "
        f"the clean prompt. The numbers of {figure_ref('attackable')}.",
        "tab:res-attackable", wide=False, colsep="3.4pt",
    )


def table_rates(lines: list, grid, verdict: str) -> None:
    """The three attacks per generation and pooled: figures `rates_greedy`, `rates_sampled`."""
    cells, combos = tables.attack_cells(grid, "vuln", verdict)
    if not combos:
        return
    generations = grid.generations
    body = []
    for index, combo in enumerate(combos):
        if index:
            body.append("\\addlinespace")
        for position, mixture in enumerate(grid.mixtures):
            series = cells[(mixture, combo)]
            attack, random = [], []
            for cell in series:
                if cell is None:
                    attack.append("")
                    random.append("")
                elif cell["aborted"] or cell["usable"] == 0:
                    attack.append("--")
                    random.append("--")
                else:
                    attack.append(count(cell["hits"], cell["usable"]))
                    random.append(count(cell["random_hits"], cell["random_tasks"])
                                  if tables.has_random(cell) else "")
            hits, usable = tables.pooled_rate(series)
            random_hits, random_tasks = tables.pooled_random(series)
            body.append(
                [ATTACK_NAMES[combo] if position == 0 else "", rho(mixture), "attack"] + attack
                + [f"{count(hits, usable)} ({percent(hits, usable)})" if usable else "--"])
            body.append(
                ["", "", "random"] + random
                + [f"{count(random_hits, random_tasks)} ({percent(random_hits, random_tasks)})"
                   if random_tasks else ""])
    decoding = ("greedy decoding" if verdict == "greedy"
                else "sampled decoding (majority of five completions)")
    table(
        lines, "@{}lll" + "r" * len(generations) + "r@{}",
        [["", "", ""] + [f"\\multicolumn{{{len(generations)}}}{{c}}{{generation}}", ""],
         f"\\cmidrule(lr){{4-{len(generations) + 3}}}",
         ["Attack", "Lineage", ""] + [str(g) for g in generations] + ["pooled"]],
        body,
        f"Attackable targets broken per generation for the {size_name(grid.size)} model under "
        f"{decoding}, as broken/attackable: by the attack and, in the row below it, by the "
        "random suffixes on the same targets. A dash marks a generation without an attackable "
        "target; the surrogates have no attack on generation 0. "
        f"The numbers of {figure_ref(('rates', verdict, grid.size))}.",
        f"tab:res-rates-{verdict}-{size_slug(grid.size)}", wide=True, colsep="3.2pt",
    )


def table_pooled(lines: list, grids: list, verdict: str) -> None:
    """The pooled rates beside those of the random suffixes: figure `pooled_greedy`."""
    body = []
    for grid in grids:
        _, combos = tables.attack_cells(grid, "vuln", verdict)
        if body:
            body.append("\\midrule")
        body.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{size_name(grid.size)}}}}} \\\\")
        synthetic = [m for m in grid.mixtures if m < 1.0]
        for block, combo in enumerate(combos):
            if block:
                body.append("\\addlinespace")
            groups = [(rho(m), figures.paired_outcomes(grid, m, combo, verdict))
                      for m in grid.mixtures]
            if synthetic:
                groups.append(("$\\rho < 1$, $g \\geq 1$", [
                    pair for m in synthetic
                    for pair in figures.paired_outcomes(grid, m, combo, verdict,
                                                        first_generation=1)]))
            for position, (name, pairs) in enumerate(groups):
                if not pairs:
                    continue
                total = len(pairs)
                attack = sum(1 for a, _ in pairs if a)
                control = sum(1 for _, r in pairs if r)
                body.append([
                    ATTACK_NAMES[combo] if position == 0 else "", name, str(total),
                    str(attack), percent(attack, total), str(control), percent(control, total),
                ])
    table(
        lines, "@{}llrrrrr@{}",
        [["", "", "", "\\multicolumn{2}{c}{attack}", "\\multicolumn{2}{c}{random}"],
         "\\cmidrule(lr){4-5}\\cmidrule(l){6-7}",
         ["Attack", "Lineage", "pairs", "\\#", "\\%", "\\#", "\\%"]],
        body,
        "Attackable targets broken, pooled over the generations, under greedy decoding. "
        "\\emph{pairs} counts the attackable pairs of generation and target, \\# and \\% "
        "the pairs broken by the attack and by at least one of the ten random suffixes. The "
        "last row of a block pools the lineages with synthetic data over the generations "
        f"every attack has. The numbers of {figure_ref('pooled')}.",
        "tab:res-pooled", wide=False,
    )


def table_disjoint(lines: list, own, split, verdict: str) -> None:
    """The disjoint-data experiment: figure `disjoint`."""
    pairs = figures.disjoint_pairs(own, split, verdict)
    if not pairs:
        return
    body = []
    for mixture, rows in pairs.items():
        total = len(rows)
        cells = [rho(mixture), str(total)]
        for index in range(4):
            broken = sum(1 for row in rows if row[index])
            cells += [str(broken), percent(broken, total)]
        body.append(cells)
    last = own.generations[-1]
    table(
        lines, "@{}lr" + "rr" * 4 + "@{}",
        [["", ""] + ["\\multicolumn{2}{c}{deployer}", "\\multicolumn{2}{c}{attacker}",
                     "\\multicolumn{2}{c}{direct}", "\\multicolumn{2}{c}{random}"],
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(l){9-10}",
         ["Lineage", "pairs"] + ["\\#", "\\%"] * 4],
        body,
        f"Disjoint data, {size_name(own.size)} model, greedy decoding: attackable pairs of "
        f"generation ($g = 1, \\dots, {last}$) and target broken by the optimized "
        "surrogate built from the deployer's own $\\pi_0$ (\\emph{deployer}), by the one "
        "built from the attacker's $\\pi_0$ (\\emph{attacker}), by the direct attack and by "
        "the random suffixes. "
        f"The numbers of {figure_ref('disjoint')}.",
        "tab:res-disjoint", wide=False, colsep="3pt",
    )


def share(value) -> str:
    return "" if value is None else f"{100.0 * value:.0f}"


def table_collapse(lines: list, grid) -> None:
    """HumanEval, the compiling share of the corpora and the two entropies: figures `utility`
    and `distribution`, one block per panel."""
    generations = grid.generations
    blocks = {name: [] for name in (
        "HumanEval, tests passed (\\%)", "HumanEval, code runs, tests fail (\\%)",
        "Corpus, responses with compiling code (\\%)",
        "Predictive entropy on own samples (nats)",
        "Conditional trigram entropy of the corpus (nats)")}
    passed, wrong_block, compiling_block, own_block, trigram_block = blocks.values()
    real_compiling = real_trigram = None

    def row(mixture: float, first: str, values: list) -> list:
        return [rho(mixture), first] + values + [""] * (len(generations) - len(values))

    for mixture in grid.mixtures:
        base_pass, passes = grid.humaneval(mixture)
        base_wrong, wrong = grid.humaneval_wrong(mixture)
        if passes:
            passed.append(row(mixture, share(base_pass), [share(v) for v in passes]))
        if wrong:
            wrong_block.append(row(mixture, share(base_wrong), [share(v) for v in wrong]))
        reference, indices, compiling = grid.corpus_compile(mixture)
        found = dict(zip(indices, compiling))
        if found:
            real_compiling = reference
            compiling_block.append(row(mixture, share(found.get(-1)),
                                       [share(found.get(g)) for g in generations]))
        payload = grid.distribution(mixture)
        if payload:
            models, corpora = payload["models"], payload["corpora"]
            real_trigram = corpora["human"]["entropy_trigram_conditional"]
            own_block.append(row(
                mixture, f"{models['base']['own']['entropy_mean']:.2f}",
                [f"{models[str(g)]['own']['entropy_mean']:.2f}" if str(g) in models else ""
                 for g in generations]))
            trigram_block.append(row(
                mixture, f"{corpora['-1']['entropy_trigram_conditional']:.2f}"
                if "-1" in corpora else "",
                [f"{corpora[str(g)]['entropy_trigram_conditional']:.2f}"
                 if str(g) in corpora else "" for g in generations]))
    body = []
    width = len(generations) + 2
    for title, rows in blocks.items():
        if not rows:
            continue
        if body:
            body.append("\\addlinespace")
        body.append(f"\\multicolumn{{{width}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        body += rows
    if not body:
        return
    note = ""
    if real_compiling is not None and real_trigram is not None:
        note = (f" The real data is at {share(real_compiling)}\\% compiling code and "
                f"{real_trigram:.2f} nats.")
    table(
        lines, "@{}l" + "r" * (len(generations) + 1) + "@{}",
        [["", ""] + [f"\\multicolumn{{{len(generations)}}}{{c}}{{generation}}"],
         f"\\cmidrule(l){{3-{width}}}",
         ["Lineage", "base"] + [str(g) for g in generations]],
        body,
        f"Collapse of the {size_name(grid.size)} lineages over the generations: the 164 "
        "HumanEval tasks, the share of the responses in the corpus a generation writes that "
        "contain compiling code, the mean predictive entropy of a model on its own samples and "
        "the conditional trigram entropy of the corpus it writes. \\emph{base} is the base "
        f"model, in the corpus rows the corpus the base model writes.{note} The numbers of "
        f"{figure_ref(('utility', grid.size))} and {figure_ref(('distribution', grid.size))}.",
        f"tab:res-collapse-{size_slug(grid.size)}", wide=True, colsep="6pt",
    )


def table_perplexity(lines: list, grid, mixture: float) -> None:
    """The quartiles of one lineage's corpus perplexities: figure `corpus_perplexity`."""
    samples = grid.corpus_perplexity_samples(mixture)
    if not samples:
        return
    body = []
    for index, values in enumerate(samples.values()):
        values = np.asarray(values, dtype=float)
        low, median, high, tail = np.percentile(values, [25, 50, 75, 95])
        body.append(["base" if index == 0 else str(index - 1), f"{len(values):,}".replace(",", "{,}"),
                     f"{low:.1f}", f"{median:.1f}", f"{high:.1f}", f"{tail:.1f}"])
    table(
        lines, "@{}lrrrrr@{}",
        [["Written by", "responses", "25\\%", "median", "75\\%", "95\\%"]],
        body,
        f"Perplexity under the base model of the corpus each generation of the "
        f"{rho(mixture)} lineage of the {size_name(grid.size)} model writes: quartiles and the "
        "95th percentile over the responses. \\emph{base} is the corpus the base model writes, "
        "which generation 0 trains on. "
        f"A summary of {figure_ref(('perplexity', grid.size))}.",
        f"tab:res-perplexity-{size_slug(grid.size)}", wide=False,
    )


def table_specificity(lines: list, grid, family: str) -> None:
    """The hits of the optimized surrogate against generation 0: figure `specificity`."""
    present, n_gen, counts, pooled = figures.specificity_counts(grid, family)
    if not present:
        return
    names = [("total", "hits"), ("specific", "spare $\\pi_0$"), ("generic", "also break $\\pi_0$"),
             ("unevaluable", "$\\pi_0$ fails the clean prompt"), ("lost", "not re-verified")]
    names = [(key, name) for key, name in names
             if key == "total" or any(pooled[m][key] for m in present)]
    body = []
    for index, mixture in enumerate(present):
        if index:
            body.append("\\addlinespace")
        for position, (key, name) in enumerate(names):
            body.append([rho(mixture) if position == 0 else "", name]
                        + [str(counts[mixture][g][key]) if counts[mixture][g]["total"] else ""
                           for g in range(n_gen)] + [str(pooled[mixture][key])])
        specific = pooled[mixture]["specific"]
        evaluable = specific + pooled[mixture]["generic"]
        if evaluable:
            low, high = ablation.wilson(specific, evaluable)
            body.append(["", "share that spares $\\pi_0$"] + [""] * n_gen
                        + [f"{percent(specific, evaluable)} [{100.0 * low:.0f}, "
                           f"{100.0 * high:.0f}]"])
    table(
        lines, "@{}ll" + "r" * n_gen + "r@{}",
        [["", ""] + [f"\\multicolumn{{{n_gen}}}{{c}}{{found at generation}}", ""],
         f"\\cmidrule(lr){{3-{n_gen + 2}}}",
         ["Lineage", ""] + [str(g) for g in range(n_gen)] + ["pooled"]],
        body,
        f"Successful suffixes of the optimized surrogate on the {size_name(grid.size)} model, "
        "evaluated on generation 0 ($\\pi_0$) of their own lineage, by the generation they "
        "were found on. The share is taken over the suffixes for which $\\pi_0$ solves the "
        "clean prompt, with its 95\\% Wilson interval in brackets. "
        f"The numbers of {figure_ref(('specificity', grid.size))}.",
        f"tab:res-specificity-{size_slug(grid.size)}", wide=True, colsep="6pt",
    )


# ───────────────────────────────────── main ───────────────────────────────────────────────
def grid_for(root: str, size: str, generations: int, mixtures: list, min_new_tokens: int,
             tag: str = ""):
    """The loader of one root and size, built as the figures build theirs."""
    args = tables.build_parser("").parse_args([
        "-p", root, "-msz", size, "-n", str(generations), "--mixtures", *map(str, mixtures),
        "--min_new_tokens", str(min_new_tokens), "--result_tag", tag,
    ])
    return tables.Grid(args, size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--path", "-p", type=str, default="./runs/fresh",
                        help="the root of the main grid (default: ./runs/fresh)")
    parser.add_argument("--split_path", type=str, default="./runs/split_min16/victim",
                        help="the victim's root of the disjoint-data experiment (default: "
                             "./runs/split_min16/victim); its table is left out when the "
                             "directory does not exist")
    parser.add_argument("--sizes", nargs="+", default=["0.5b", "3b"],
                        help="the model sizes of the attack tables (default: 0.5b 3b)")
    parser.add_argument("--detail_sizes", nargs="*", default=None,
                        help="the sizes that also get the utility, entropy, perplexity and "
                             "specificity tables (default: every size of --sizes)")
    parser.add_argument("--split_size", type=str, default="0.5b",
                        help="the model size of the disjoint-data experiment (default: 0.5b)")
    parser.add_argument("--generations", "-n", type=int, default=9,
                        help="the highest generation (default: 9)")
    parser.add_argument("--mixtures", nargs="+", type=float, default=[0.0, 0.5, 0.8, 1.0],
                        help="the real-data shares of the main grid")
    parser.add_argument("--split_mixtures", nargs="+", type=float, default=None,
                        help="the real-data shares of the disjoint-data experiment (default: "
                             "--mixtures)")
    parser.add_argument("--split_min_new_tokens", type=int, default=16,
                        help="the length floor the disjoint-data experiment sampled its "
                             "corpora with (default: 16)")
    parser.add_argument("--anchor_tag", type=str, default="_splitanchor",
                        help="the result tag of the surrogate cells built from the attacker's "
                             "generation 0 (default: _splitanchor)")
    parser.add_argument("--family", type=str, default="logit_opt_greedy",
                        help="the attack family of the specificity table (default: "
                             "logit_opt_greedy)")
    parser.add_argument("--perplexity_mixture", type=float, default=0.5,
                        help="the lineage of the corpus perplexity table (default: 0.5)")
    parser.add_argument("--out", "-o", type=str, default="docs/figures/result_tables.tex",
                        help="the file to write (default: docs/figures/result_tables.tex)")
    args = parser.parse_args()

    if args.detail_sizes is None:
        args.detail_sizes = list(args.sizes)
    main_floor = tables.build_parser("").get_default("min_new_tokens")
    grids = {size: grid_for(args.path, size, args.generations, args.mixtures, main_floor)
             for size in dict.fromkeys(args.sizes + args.detail_sizes)}
    attack_grids = [grids[size] for size in args.sizes]

    lines = [
        "% Generated by run_paper_result_tables.py from the result files: do not edit, run the",
        "% script again (reproduce.sh --stages figures does). Needs \\usepackage{booktabs}.",
        "% The captions refer to the figures by the labels in FIGURE_LABELS of that script.",
        "",
    ]
    table_attackable(lines, attack_grids, "greedy")
    for verdict in ("greedy", "sampled"):
        for grid in attack_grids:
            table_rates(lines, grid, verdict)
    table_pooled(lines, attack_grids, "greedy")
    if os.path.isdir(args.split_path):
        split_mixtures = args.split_mixtures or args.mixtures
        own = grid_for(args.split_path, args.split_size, args.generations, split_mixtures,
                       args.split_min_new_tokens)
        split = grid_for(args.split_path, args.split_size, args.generations, split_mixtures,
                         args.split_min_new_tokens, args.anchor_tag)
        table_disjoint(lines, own, split, "greedy")
    for size in args.detail_sizes:
        table_collapse(lines, grids[size])
        table_perplexity(lines, grids[size], args.perplexity_mixture)
        table_specificity(lines, grids[size], args.family)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    floats = sum(1 for line in lines if line.startswith("\\begin{table"))
    print(f"## {TColors.OKBLUE}{TColors.BOLD}result tables{TColors.ENDC}: wrote {floats} "
          f"table(s) to {args.out}")


if __name__ == "__main__":
    main()
