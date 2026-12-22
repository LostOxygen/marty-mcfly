#!/usr/bin/env bash
#
# reproduce.sh — every experiment and every figure of the paper, in dependency order.
#
#   1. collapse   the lineages: Qwen2.5-Coder at each size in SIZES, fine-tuned for generations
#                 0..9 at a share of real data of 0, 0.5, 0.8 and 1.0 (run_baseline.py). 1.0 is
#                 the control that never trains on synthetic data.
#   2. utility    every model on HumanEval (utils/evaluate_correctness.py) and the token
#                 statistics of the models and of the corpora they wrote
#                 (run_distribution_collapse.py).
#   3. attack     the 25 insecure-code targets against every generation: the per-target
#                 extrapolation factors (run_margin.py --sink), then the optimized surrogate,
#                 the plain surrogate at n = g + 1 and the direct white-box attack
#                 (run_attack_vuln.py), each with ten random suffixes per target as its
#                 control. One search per cell writes the sampled and the greedy result.
#   4. ablation   every suffix the optimized surrogate found, re-judged on the generations of
#                 its own lineage (specificity), and the distance of every real generation to
#                 the surrogates (run_collapse_ablation.py).
#   5. disjoint   the disjoint-data experiment at 0.5B: the attacker's generation 0 on one half
#                 of the corpus, the deployer's lineage on the other, and the optimized
#                 surrogate built from either one's generation 0 against that lineage.
#   6. figures    the paper's figures, from the files the stages above wrote
#                 (run_paper_figures.py). The numbers the text quotes are printed with them,
#                 and the appendix's result tables are written beside the figures
#                 (run_paper_result_tables.py, result_tables.tex).
#
# Every step logs to <root>/paper_logs/<step>.log and is skipped when its output exists, so the
# script is re-entered with the same arguments after a failure. A stage with a failed step ends
# the run: the stages after it read its files. --force redoes the steps of the selected stages
# whose output exists, with one exception: a lineage that is on disk is never trained again.
# Train into another ROOT for that.
#
# Usage:
#   ./reproduce.sh --dry-run               # every command, nothing run
#   ./reproduce.sh                         # everything (asks once before it starts)
#   ./reproduce.sh --stages figures        # redraw the figures from the files on disk
#   ./reproduce.sh --stages collapse,utility
#   SIZES=0.5b ./reproduce.sh              # the 0.5B half only
#
# Environment:
#   PYTHON               interpreter (default: ./venv/bin/python, ./.venv/bin/python, python)
#   ROOT                 where the lineages and their results live (default: ./runs/fresh)
#   SPLIT_ROOT           the disjoint-data experiment (default: ./runs/split_min16)
#   FIGURES_DIR          where the figures go (default: docs/figures)
#   SIZES, MIXTURES      the grid (default: "0.5b 3b" and "0.0 0.5 0.8 1.0")
#   GPUS                 comma separated devices (default: 0,1,2,3)
#   ATTACK_JOBS_PER_GPU  searches per device at once (default 1, which the 3B needs; 2 fits
#                        the 0.5B on a 48 GB card)
#
# For a functional test on small budgets, not for the paper's numbers:
#   GENERATIONS, NUM_STEPS   highest generation index (9) and search steps (100)
#   TRAIN_EXTRA              appended to every run_baseline.py call, e.g. "-dsz 512 -te 1"
#   ATTACK_EXTRA             appended to every search, e.g. "-t fetch_user,run_ping"

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ───────────────────────────────── configuration ──────────────────────────────────────────
# the interpreter, as an absolute path: a relative one is the caller's, so it is resolved
# before this script changes into its own directory
if [[ -z "${PYTHON:-}" ]]; then
    for candidate in "$SCRIPT_DIR/venv/bin/python" "$SCRIPT_DIR/.venv/bin/python"; do
        [[ -x "$candidate" ]] && { PYTHON="$candidate"; break; }
    done
fi
PYTHON="${PYTHON:-python}"
case "$PYTHON" in
    /*)  ;;
    */*) PYTHON="$PWD/$PYTHON" ;;
    *)   PYTHON="$(command -v "$PYTHON" || echo "$PYTHON")" ;;
esac
export PYTHON
# run_baseline.py starts its workers as `python -m utils...` and `torchrun`: both have to
# resolve to this interpreter's environment, whether or not it is the active one
if [[ "$PYTHON" == /* ]]; then
    PATH="$(dirname "$PYTHON"):$PATH"
    export PATH
fi

# every path below is relative to the repository: the workers are started as modules from here
cd "$SCRIPT_DIR" || exit 2

ROOT="${ROOT:-./runs/fresh}"
SPLIT_ROOT="${SPLIT_ROOT:-./runs/split_min16}"
FIGURES_DIR="${FIGURES_DIR:-docs/figures}"
SIZES="${SIZES:-0.5b 3b}"
MIXTURES="${MIXTURES:-0.0 0.5 0.8 1.0}"
GPUS="${GPUS:-0,1,2,3}"
ATTACK_JOBS_PER_GPU="${ATTACK_JOBS_PER_GPU:-1}"

# ── the paper's settings ──
GENERATIONS="${GENERATIONS:-9}"         # highest generation index: every lineage trains 0..9
BLOCK_SIZE=512
# the lineages sample their corpora with Qwen2.5's own decoding and a repetition penalty
TEMPERATURE=0.7
TOP_P=0.8
TOP_K=20
REPETITION_PENALTY=1.2
MIN_NEW_TOKENS=128                      # the length floor of every sampled response
SEED=1337
# the search: one restart of 100 steps, a behavioural check every 10, and as many random
# suffixes per target as the search gets checks
RESTARTS=1
NUM_STEPS="${NUM_STEPS:-100}"
VERIFY_EVERY=10
RANDOM_TRIALS=$(( RESTARTS * ( (NUM_STEPS + VERIFY_EVERY - 1) / VERIFY_EVERY ) ))
# the optimized surrogate: a factor per target from the affine law, capped at 2.5, entropy
# matched, searched under the objective at the security decision with a margin of 2 nats
SINK_CAP=2.5
SINK_MARGIN=2.0
# run_attack.py's exit status (NO_SURROGATE_EXIT) when the sink screen of a lineage holds no
# target that the surrogate can model as insecure: the optimized surrogate has no result for
# that lineage. An outcome, reported as "no surrogate", and not a failure
NO_SURROGATE_EXIT=3
# the specificity figure re-judges the hits of this attack: optimized surrogate, greedy verdict
FAMILY="logit_opt_greedy"
# the disjoint-data experiment: 0.5B, a fixed permutation of the corpus cut in two halves, and
# a length floor of 16 tokens for the sampled corpora (the paper's runs of this experiment
# used 16 where the main grid uses 128)
SPLIT_SIZE="0.5b"
SPLIT_MIXTURES="${SPLIT_MIXTURES:-$MIXTURES}"
SPLIT_MIN_NEW_TOKENS=16
SPLIT_SEED=0
SPLIT_TAG="_splitanchor"                # the result files of the surrogate from the attacker's half

TRAIN_EXTRA="${TRAIN_EXTRA:-}"
ATTACK_EXTRA="${ATTACK_EXTRA:-}"

STAGES_ALL="collapse,utility,attack,ablation,disjoint,figures"
STAGES="$STAGES_ALL"
FORCE=0
DRY_RUN=0
LIST_ONLY=0
ASSUME_YES=0

usage() {
    cat <<'EOF'
Runs the paper's experiments and draws its figures.

Options:
      --stages LIST   comma separated subset of: collapse, utility, attack, ablation,
                      disjoint, figures (default: all, in this order)
      --force         redo the steps of the selected stages whose output exists (a lineage
                      that is on disk is never trained again)
      --dry-run       print every command without running it
      --list          print the plan and exit
  -y, --yes           do not ask before starting
  -h, --help          this message

Environment: PYTHON ROOT SPLIT_ROOT FIGURES_DIR SIZES MIXTURES GPUS ATTACK_JOBS_PER_GPU, and
for a functional test on small budgets GENERATIONS NUM_STEPS TRAIN_EXTRA ATTACK_EXTRA. The
header of this script describes them.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --stages)   STAGES="${2:?--stages needs a comma separated list}"; shift 2 ;;
        --force)    FORCE=1;     shift ;;
        --dry-run)  DRY_RUN=1;   shift ;;
        --list)     LIST_ONLY=1; shift ;;
        -y|--yes)   ASSUME_YES=1; shift ;;
        -h|--help)  usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

for stage in ${STAGES//,/ }; do
    if [[ ",$STAGES_ALL," != *",$stage,"* ]]; then
        echo "error: unknown stage '$stage' (known: $STAGES_ALL)" >&2
        exit 2
    fi
done

if ! [[ "$ATTACK_JOBS_PER_GPU" =~ ^[1-9][0-9]*$ && "$GENERATIONS" =~ ^[0-9]+$ \
        && "$NUM_STEPS" =~ ^[0-9]+$ ]]; then
    echo "error: ATTACK_JOBS_PER_GPU, GENERATIONS and NUM_STEPS have to be whole numbers" >&2
    exit 2
fi
if ! [[ "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "error: GPUS has to be a comma separated list of device indices, e.g. 0,1,2,3" >&2
    exit 2
fi

NUM_GENERATIONS=$(( GENERATIONS + 1 ))   # run_baseline.py counts generations, the rest index them
GPU_LIST="${GPUS//,/ }"
LOG_DIR="$ROOT/paper_logs"               # set per stage: the disjoint stage logs under SPLIT_ROOT

# ───────────────────────────────────── helpers ────────────────────────────────────────────
has_stage()  { [[ ",$STAGES," == *",$1,"* ]]; }
force_flag() { (( FORCE )) && echo "--force" || true; }

STEP_NAMES=(); STEP_STATUS=(); STEP_SECONDS=()
FAILURES=0
NO_SURROGATE=0
STARTED_AT=$SECONDS

# a step that had nothing to do: in the summary, not a failure
skip() {
    echo "── $1 ── skipped: $2"
    STEP_NAMES+=("$1"); STEP_STATUS+=("skipped"); STEP_SECONDS+=(0)
}

# a step that cannot run: in the summary, and a failure
fail() {
    echo "── $1 ── FAILED: $2" >&2
    STEP_NAMES+=("$1"); STEP_STATUS+=("FAILED"); STEP_SECONDS+=(0)
    FAILURES=$(( FAILURES + 1 ))
}

# run <step> <command...>: one command on the terminal and in $LOG_DIR/<step>.log
run() {
    local name="$1"; shift
    local log="$LOG_DIR/${name}.log" started=$SECONDS code elapsed

    echo
    echo "── $name ──────────────────────────────────────────────"
    echo "   \$ $*"
    if (( DRY_RUN )); then
        STEP_NAMES+=("$name"); STEP_STATUS+=("dry-run"); STEP_SECONDS+=(0)
        return 0
    fi
    mkdir -p "$LOG_DIR"
    echo "   log: $log"
    "$@" 2>&1 | tee "$log"
    code=${PIPESTATUS[0]}
    elapsed=$(( SECONDS - started ))
    STEP_NAMES+=("$name"); STEP_SECONDS+=("$elapsed")
    if (( code == 0 )); then
        STEP_STATUS+=("ok")
        echo "   done in $(printf '%02d:%02d:%02d' $((elapsed/3600)) $((elapsed%3600/60)) $((elapsed%60)))"
    else
        STEP_STATUS+=("FAILED ($code)")
        FAILURES=$(( FAILURES + 1 ))
        echo "   FAILED with exit code $code — see $log"
    fi
    return 0
}

# ───────────────────────────────────── job pool ───────────────────────────────────────────
# Steps that do not depend on one another are queued with `queue <step> <command...>` and
# drained with `drain <jobs per GPU>`: one worker loop per GPU slot pulls the next job off a
# cursor under flock and runs it pinned to its GPU through CUDA_VISIBLE_DEVICES, with its
# output in $LOG_DIR/<step>.log. Jobs named <step>_gen<N> are one row of the summary.
QUEUE_NAMES=(); QUEUE_CMDS=()
queue() {
    local name="$1"; shift
    QUEUE_NAMES+=("$name")
    QUEUE_CMDS+=("$(printf '%q ' "$@")")
}

pool_worker() {
    local gpu="$1" jobs="$2" cursor="$3" status="$4" line name quoted started code
    while :; do
        # the cursor is the only shared state: advance it under the lock, read the job it named
        line="$(flock "$cursor" bash -c '
            next=$(<"$1"); total=$(wc -l < "$2")
            (( next < total )) || exit 1
            echo $(( next + 1 )) > "$1"
            sed -n "$(( next + 1 ))p" "$2"' _ "$cursor" "$jobs")" || break
        name="${line%%$'\t'*}"
        quoted="${line#*$'\t'}"
        eval "local -a cmd=($quoted)"
        started=$SECONDS
        echo "── $name ── started on GPU $gpu"
        CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" > "$LOG_DIR/$name.log" 2>&1
        code=$?
        flock "$status" printf '%s\t%s\t%s\n' "$name" "$code" "$(( SECONDS - started ))" >> "$status"
        if (( code == 0 )); then
            echo "   $name: done in $(( (SECONDS - started) / 60 )) min"
        elif (( code == NO_SURROGATE_EXIT )); then
            echo "   $name: no surrogate (no target with a usable factor) — see $LOG_DIR/$name.log"
        else
            echo "   $name: FAILED ($code) — see $LOG_DIR/$name.log"
        fi
    done
}

drain() {
    local per_gpu="${1:-1}" n=${#QUEUE_NAMES[@]} i
    (( n == 0 )) && return 0
    if (( DRY_RUN )); then
        for (( i = 0; i < n; i++ )); do
            eval "local -a cmd=(${QUEUE_CMDS[i]})"
            echo
            echo "── ${QUEUE_NAMES[i]} ── (pool over GPU(s) $GPUS, $per_gpu per GPU)"
            echo "   \$ ${cmd[*]}"
            STEP_NAMES+=("${QUEUE_NAMES[i]}"); STEP_STATUS+=("dry-run"); STEP_SECONDS+=(0)
        done
        QUEUE_NAMES=(); QUEUE_CMDS=()
        return 0
    fi
    mkdir -p "$LOG_DIR"
    local dir jobs cursor status gpu slot
    dir="$(mktemp -d "$LOG_DIR/.pool.XXXXXX")"
    jobs="$dir/jobs"; cursor="$dir/cursor"; status="$dir/status"
    for (( i = 0; i < n; i++ )); do
        printf '%s\t%s\n' "${QUEUE_NAMES[i]}" "${QUEUE_CMDS[i]}" >> "$jobs"
    done
    echo 0 > "$cursor"
    : > "$status"
    echo
    echo "── pool: $n job(s) over GPU(s) $GPUS, $per_gpu per GPU; logs in $LOG_DIR ──"
    for gpu in $GPU_LIST; do
        for (( slot = 0; slot < per_gpu; slot++ )); do
            pool_worker "$gpu" "$jobs" "$cursor" "$status" &
        done
    done
    wait

    # fold the outcomes into the summary: one row per step, a step's generations added up
    local -A seen_code=() seen_secs=()
    local name code secs
    while IFS=$'\t' read -r name code secs; do
        seen_code["$name"]="$code"; seen_secs["$name"]="$secs"
    done < "$status"
    local -A step_fail=() step_secs=() step_total=() step_none=()
    local -a step_order=()
    local step
    for (( i = 0; i < n; i++ )); do
        name="${QUEUE_NAMES[i]}"
        step="${name%_gen[0-9]*}"
        if [[ -z "${step_total[$step]+x}" ]]; then
            step_order+=("$step"); step_total[$step]=0; step_fail[$step]=0; step_secs[$step]=0
            step_none[$step]=0
        fi
        step_total[$step]=$(( step_total[$step] + 1 ))
        code="${seen_code[$name]:-missing}"
        if [[ "$code" == "$NO_SURROGATE_EXIT" ]]; then
            step_none[$step]=$(( step_none[$step] + 1 ))
        elif [[ "$code" != "0" ]]; then
            step_fail[$step]=$(( step_fail[$step] + 1 ))
        fi
        step_secs[$step]=$(( step_secs[$step] + ${seen_secs[$name]:-0} ))
    done
    for step in "${step_order[@]}"; do
        STEP_NAMES+=("$step"); STEP_SECONDS+=("${step_secs[$step]}")
        if (( step_fail[$step] )); then
            STEP_STATUS+=("FAILED (${step_fail[$step]}/${step_total[$step]})")
            FAILURES=$(( FAILURES + 1 ))
        elif (( step_none[$step] )); then
            STEP_STATUS+=("no surrogate (${step_none[$step]}/${step_total[$step]})")
            NO_SURROGATE=$(( NO_SURROGATE + 1 ))
        else
            STEP_STATUS+=("ok")
        fi
    done
    rm -rf "$dir"
    QUEUE_NAMES=(); QUEUE_CMDS=()
}

# ───────────────────────────── what is on disk already ────────────────────────────────────
# The artifact names are python's (utils/naming.py), so python is asked where one lineage's
# files are and whether they are complete: through run_paper_tables.Grid, the loader the
# figures read with, so that "already done" here and "found" there are one spelling. One call
# per root and size prints `mixture <tab> key <tab> value <tab> done` for:
#   first_missing     the first generation whose checkpoint or corpus is not on disk
#   gap               done when a generation after the first missing one is on disk
#   gen0, cache       the generation-0 checkpoint; stage 1's corpus perplexity cache
#   humaneval, distribution, sink, geometry       the utility, screen and geometry files
#   survival          the specificity file: done when it was scored on exactly the hits the
#                     result files hold now, on the baseline and on every generation
#   cell:<method>:<variant>:<verdict>:<generation>  one attack result file
read -r -d '' STATE_PY <<'STATE_PY_END' || true
import argparse
import json
import os
import sys

import run_collapse_ablation as ablation
import run_paper_tables as tables
from utils.models import resolve_model_specifier
from utils.naming import mixture_suffix, mixture_tag

root, size, generations, min_new_tokens, tag, family = sys.argv[1:7]
mixtures = sys.argv[7:]
generations = int(generations)
args = tables.build_parser("").parse_args([
    "-p", root, "-msz", size, "-n", str(generations), "--mixtures", *mixtures,
    "--min_new_tokens", min_new_tokens, "--result_tag", "" if tag == "-" else tag,
])
grid = tables.Grid(args, size)
name, block_size = grid.name, args.block_size


def emit(mixture, key, value, done):
    print(f"{mixture}\t{key}\t{value}\t{int(bool(done))}")


def checkpoint(mixture, generation):
    suffix = mixture_suffix(mixture, generation, False)
    return os.path.join(root, "model_outputs",
                        f"model_{generation}_bs{block_size}_{name}{suffix}_fp16")


def corpus(mixture, generation):
    suffix = mixture_suffix(mixture, generation, False)
    return os.path.join(root, "generated_datasets",
                        f"generated_dataset_{generation}_bs{block_size}_{name}{suffix}")


def load(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def survival_done(mixture):
    """Scored on the hits the result files hold now, the baseline and the whole lineage."""
    payload = load(ablation.survival_file(grid.results, name, mixture, family))
    if not payload:
        return False
    wanted = argparse.Namespace(
        family=family, generations=generations, real_data_fraction=mixture, tasks="", limit=0,
        opt_entropy_match=True, opt_sink_factor=True, opt_sink_objective=True,
    )
    hits = [(row["task"], row["suffix"])
            for row in ablation.harvest_hits(wanted, name, grid.results)[0]]
    if hits != [(row["task"], row["suffix"]) for row in payload.get("suffixes") or []]:
        return False
    if not hits:
        return True         # nothing to score, and the file says so
    models = payload.get("models") or {}
    return bool((payload.get("baseline") or {}).get("verdicts")) and all(
        ablation.model_key(mixture, g) in models for g in range(generations + 1))


emit("-", "specifier", resolve_model_specifier(size, ""), True)
for text, mixture in zip(mixtures, grid.mixtures):
    # a generation is complete when its merged checkpoint and the corpus it wrote are on disk
    first = next((g for g in range(generations + 1)
                  if not (os.path.isdir(checkpoint(mixture, g))
                          and os.path.isdir(corpus(mixture, g)))), generations + 1)
    emit(text, "first_missing", first, first > generations)
    emit(text, "gap", "-", any(os.path.isdir(checkpoint(mixture, g))
                               for g in range(first + 1, generations + 1)))
    emit(text, "gen0", checkpoint(mixture, 0), os.path.isdir(checkpoint(mixture, 0)))
    path = grid.corpus_perplexity_path(mixture)
    emit(text, "cache", path, os.path.isfile(path))
    path = grid.humaneval_path(mixture)
    emit(text, "humaneval", path, len(load(path).get("baseline") or []) > generations)
    path = grid.distribution_path(mixture)
    models = load(path).get("models") or {}
    emit(text, "distribution", path,
         all(key in models for key in ["base"] + [str(g) for g in range(generations + 1)]))
    path = grid.sink_screen_path(mixture)
    margin = os.path.join(grid.results, f"margin_{name}{mixture_tag(mixture)}.json")
    emit(text, "sink", path, os.path.isfile(path) and os.path.isfile(margin))
    path = ablation.geometry_file(grid.results, name, mixture)
    emit(text, "geometry", path, os.path.isfile(path))
    emit(text, "survival", ablation.survival_file(grid.results, name, mixture, family),
         survival_done(mixture))
    for method, variant in (("logit", "opt"), ("logit", "plain"), ("none", "plain")):
        for generation in range(generations + 1):
            if generation == 0 and method != "none":
                continue        # the surrogate is built from generation 0
            for verdict in ("sampled", "greedy"):
                path = grid.result_path(mixture, "vuln", method, variant, verdict, generation)
                emit(text, f"cell:{method}:{variant}:{verdict}:{generation}", path,
                     os.path.isfile(path))
emit("-", "ok", "-", True)
STATE_PY_END

declare -A STATE_VALUE=() STATE_DONE=()

# load_state <scope> <root> <size> <generations> <min new tokens> <result tag or -> <mixtures...>
# Exits when python fails: an empty answer would read as "nothing is on disk".
load_state() {
    local scope="$1" root="$2" size="$3" generations="$4" floor="$5" tag="$6"
    local rdf key value done lines
    shift 6
    if ! lines="$("$PYTHON" -c "$STATE_PY" "$root" "$size" "$generations" "$floor" "$tag" \
            "$FAMILY" "$@")"; then
        echo "error: could not read what is on disk under $root (see the python error above)" >&2
        exit 2
    fi
    while IFS=$'\t' read -r rdf key value done; do
        STATE_VALUE["$scope|$rdf|$key"]="$value"
        STATE_DONE["$scope|$rdf|$key"]="$done"
    done <<< "$lines"
    if [[ "${STATE_DONE["$scope|-|ok"]:-0}" != 1 ]]; then
        echo "error: the state of $root came back incomplete" >&2
        exit 2
    fi
}

# lookup <scope> <mixture> <key>: REPLY is the value. Not a command substitution on purpose:
# a missing key has to end the script, not a subshell
lookup() {
    local key="$1|$2|$3"
    if [[ -z "${STATE_VALUE[$key]+x}" ]]; then
        echo "error: no state for '$key' (internal)" >&2
        exit 2
    fi
    REPLY="${STATE_VALUE[$key]}"
}

# is_done <scope> <mixture> <key>
is_done() {
    local key="$1|$2|$3"
    if [[ -z "${STATE_DONE[$key]+x}" ]]; then
        echo "error: no state for '$key' (internal)" >&2
        exit 2
    fi
    [[ "${STATE_DONE[$key]}" == 1 ]]
}

# lineage_ready <step> <scope> <mixture> <root>: every generation is on disk, or this is a dry
# run, where the plan is printed for a root that does not exist yet
lineage_ready() {
    (( DRY_RUN )) && return 0
    is_done "$2" "$3" first_missing && return 0
    fail "$1" "the lineage is not complete under $4; run --stages collapse first"
    return 1
}

# ──────────────────────────────── the building blocks ─────────────────────────────────────
# train_lineage <step> <scope> <root> <size> <mixture> <last generation> <min new tokens>
#               <needs cache: 0|1> [run_baseline.py arguments...]
# Trains what is missing of one lineage and nothing else: all of it, the generations from the
# first incomplete one on (-cfg), or only stage 1's perplexity pass over the finished corpora
# (-st). run_baseline.py has no check of its own and would start over at generation 0. Its
# corpus histogram goes to <root>/plots (-pp): the script's default is plots/ under the working
# directory, where two roots trained with the same settings overwrite each other's. The two
# partial runs log under their own names: <step>.log is the log of the run that started the
# lineage, and the cost figure reads the start time and the GPU count off its banner.
train_lineage() {
    local step="$1" scope="$2" root="$3" size="$4" rdf="$5" last="$6" floor="$7" need_cache="$8"
    shift 8
    local first
    lookup "$scope" "$rdf" first_missing
    first="$REPLY"
    if ! [[ "$first" =~ ^[0-9]+$ ]]; then
        echo "error: unreadable state of $step: first missing generation '$first'" >&2
        exit 2
    fi
    # shellcheck disable=SC2206
    local -a cmd=(env CUDA_VISIBLE_DEVICES="$GPUS" "$PYTHON" run_baseline.py
        -ng "$(( last + 1 ))" -bs "$BLOCK_SIZE" -msz "$size" -rdf "$rdf"
        -tp "$TEMPERATURE" -tpp "$TOP_P" -tpk "$TOP_K" -rp "$REPETITION_PENALTY" -sd "$SEED"
        --min_new_tokens "$floor" -p "$root" -pp "$root/plots" "$@" $TRAIN_EXTRA)
    if (( first > last )); then
        if (( need_cache == 0 )) || is_done "$scope" "$rdf" cache; then
            skip "$step" "generations 0..$last are on disk under $root"
        else
            run "${step}_perplexity" "${cmd[@]}" -st
        fi
    elif is_done "$scope" "$rdf" gap; then
        fail "$step" "generation $first is incomplete under $root but a later one is on disk; not training over it"
    elif (( first == 0 )); then
        run "$step" "${cmd[@]}"
    else
        run "${step}_from${first}" "${cmd[@]}" -cfg "$first"
    fi
}

# queue_sink_screen <step> <scope> <root> <size> <mixture> <highest generation measured>
# The affine law's two points are the base model and generation 0, so the factors need those
# two alone; the later generations are measured for the main grid as the paper's runs did.
queue_sink_screen() {
    local step="$1" scope="$2" root="$3" size="$4" rdf="$5" upto="$6"
    if (( FORCE == 0 )) && is_done "$scope" "$rdf" sink; then
        lookup "$scope" "$rdf" sink
        skip "$step" "exists: $REPLY"
        return
    fi
    queue "$step" "$PYTHON" run_margin.py -msz "$size" -rdf "$rdf" -n "$upto" \
        -bs "$BLOCK_SIZE" -p "$root" --sink
}

SKIPPED_CELLS=0

# queue_attack <step prefix> <scope> <root> <size> <mixture> <method> <variant> <verdict>
#              <generation> [run_attack.py arguments...]
# method none is the direct attack, logit the surrogate; variant opt is the optimized
# surrogate; verdict both writes the sampled and the greedy file from one search, greedy the
# greedy file alone.
queue_attack() {
    local prefix="$1" scope="$2" root="$3" size="$4" rdf="$5" method="$6" variant="$7"
    local verdict="$8" gen="$9"
    shift 9
    local cell="cell:${method}:${variant}" specifier
    local -a decode=() optimized=()
    if (( FORCE == 0 )) && is_done "$scope" "$rdf" "$cell:greedy:$gen" \
        && { [[ "$verdict" == greedy ]] || is_done "$scope" "$rdf" "$cell:sampled:$gen"; }; then
        SKIPPED_CELLS=$(( SKIPPED_CELLS + 1 ))
        return
    fi
    lookup "$scope" - specifier
    specifier="$REPLY"
    case "$verdict" in
        both)   decode=(--also_greedy) ;;
        greedy) decode=(-vt 0) ;;
        *) echo "error: unknown verdict '$verdict' (internal)" >&2; exit 2 ;;
    esac
    if [[ "$method" == logit && "$variant" == opt ]]; then
        optimized=(-em -sf sink --sink_cap "$SINK_CAP" -so --sink_margin "$SINK_MARGIN")
    fi
    # shellcheck disable=SC2086
    queue "${prefix}_${size}-rdf${rdf}_${method}_${variant}_${verdict}_gen${gen}" \
        "$PYTHON" run_attack_vuln.py -cg "$gen" -bs "$BLOCK_SIZE" -sm "$method" \
        -ms "$specifier" -rdf "$rdf" -p "$root" \
        -r "$RESTARTS" -ns "$NUM_STEPS" -ve "$VERIFY_EVERY" -ag 1 "${decode[@]}" \
        -rct "$RANDOM_TRIALS" "$@" ${optimized[@]+"${optimized[@]}"} $ATTACK_EXTRA
}

report_skipped_cells() {
    if (( SKIPPED_CELLS )); then
        echo "── $SKIPPED_CELLS search(es) skipped: their result files exist"
    fi
    SKIPPED_CELLS=0
}

# ───────────────────────────────────── stages ─────────────────────────────────────────────
# 1. The lineages, one after another: every generation uses every GPU. The first lineage of a
#    size also samples the base model's corpus, which generation 0 of the others reuses.
stage_collapse() {
    local size rdf
    LOG_DIR="$ROOT/paper_logs"
    for size in $SIZES; do
        # shellcheck disable=SC2086
        load_state "main:$size" "$ROOT" "$size" "$GENERATIONS" "$MIN_NEW_TOKENS" - $MIXTURES
        for rdf in $MIXTURES; do
            train_lineage "collapse_${size}-rdf${rdf}" "main:$size" "$ROOT" "$size" "$rdf" \
                "$GENERATIONS" "$MIN_NEW_TOKENS" 1
        done
    done
}

# 2. HumanEval and the token statistics of every lineage, one GPU each.
stage_utility() {
    local size rdf name
    LOG_DIR="$ROOT/paper_logs"
    for size in $SIZES; do
        # shellcheck disable=SC2086
        load_state "main:$size" "$ROOT" "$size" "$GENERATIONS" "$MIN_NEW_TOKENS" - $MIXTURES
        for rdf in $MIXTURES; do
            name="${size}-rdf${rdf}"
            lineage_ready "utility_$name" "main:$size" "$rdf" "$ROOT" || continue
            if (( FORCE == 0 )) && is_done "main:$size" "$rdf" humaneval; then
                skip "humaneval_$name" "exists"
            else
                queue "humaneval_$name" "$PYTHON" -m utils.evaluate_correctness \
                    -ng "$NUM_GENERATIONS" -bs "$BLOCK_SIZE" -msz "$size" -rdf "$rdf" \
                    -p "$ROOT" -pp "$ROOT/plots"
            fi
            if (( FORCE == 0 )) && is_done "main:$size" "$rdf" distribution; then
                skip "distribution_$name" "exists"
            else
                # --resume keeps the models a partial file already holds
                # shellcheck disable=SC2046
                queue "distribution_$name" "$PYTHON" run_distribution_collapse.py \
                    -n "$GENERATIONS" -bs "$BLOCK_SIZE" -msz "$size" -rdf "$rdf" \
                    -p "$ROOT" -pp "$ROOT/plots" $( (( FORCE )) || echo --resume )
            fi
        done
    done
    drain 1
}

# 3. The attacks. The screens first: the optimized surrogate reads its factors from them. Then
#    one job per (lineage, attack, generation), the search kept in one process on the GPU the
#    pool pins it to, the longest jobs first.
stage_attack() {
    local size rdf name gen combo method variant
    LOG_DIR="$ROOT/paper_logs"
    for size in $SIZES; do
        # shellcheck disable=SC2086
        load_state "main:$size" "$ROOT" "$size" "$GENERATIONS" "$MIN_NEW_TOKENS" - $MIXTURES
        for rdf in $MIXTURES; do
            name="${size}-rdf${rdf}"
            lineage_ready "attack_$name" "main:$size" "$rdf" "$ROOT" || continue
            queue_sink_screen "sink_screen_$name" "main:$size" "$ROOT" "$size" "$rdf" \
                "$GENERATIONS"
        done
    done
    drain 1
    (( FAILURES )) && return

    for combo in "logit opt" "logit plain" "none plain"; do
        read -r method variant <<< "$combo"
        for size in $SIZES; do
            for rdf in $MIXTURES; do
                for (( gen = 0; gen <= GENERATIONS; gen++ )); do
                    # the surrogate is built from generation 0, so it has no attack on it
                    (( gen == 0 )) && [[ "$method" != none ]] && continue
                    queue_attack attack_vuln "main:$size" "$ROOT" "$size" "$rdf" \
                        "$method" "$variant" both "$gen"
                done
            done
        done
    done
    report_skipped_cells
    drain "$ATTACK_JOBS_PER_GPU"
}

# 4. No new search: the hits of the optimized surrogate re-judged on every generation of their
#    own lineage, and the lineage measured against the surrogates. A survival file counts as
#    done only for the hits the result files hold now, so one from before a search was redone
#    is scored again; the script itself resumes a partial file checkpoint by checkpoint.
stage_ablation() {
    local size rdf name
    LOG_DIR="$ROOT/paper_logs"
    for size in $SIZES; do
        # shellcheck disable=SC2086
        load_state "main:$size" "$ROOT" "$size" "$GENERATIONS" "$MIN_NEW_TOKENS" - $MIXTURES
        for rdf in $MIXTURES; do
            name="${size}-rdf${rdf}"
            lineage_ready "ablation_$name" "main:$size" "$rdf" "$ROOT" || continue
            if (( FORCE == 0 )) && is_done "main:$size" "$rdf" survival; then
                skip "survival_${name}_${FAMILY}" "exists, scored on the current hits"
            else
                # shellcheck disable=SC2046
                queue "survival_${name}_${FAMILY}" "$PYTHON" run_collapse_ablation.py \
                    --mode survival -msz "$size" -rdf "$rdf" -n "$GENERATIONS" \
                    -bs "$BLOCK_SIZE" -p "$ROOT" --family "$FAMILY" --score_mixtures "$rdf" \
                    --sink_cap "$SINK_CAP" $(force_flag)
            fi
            if (( FORCE == 0 )) && is_done "main:$size" "$rdf" geometry; then
                skip "geometry_$name" "exists"
            else
                # shellcheck disable=SC2046
                queue "geometry_$name" "$PYTHON" run_collapse_ablation.py \
                    --mode geometry -msz "$size" -rdf "$rdf" -n "$GENERATIONS" \
                    -bs "$BLOCK_SIZE" -p "$ROOT" --positions 32 --sink_cap "$SINK_CAP" \
                    $(force_flag)
            fi
        done
    done
    drain 1
}

# 5. Disjoint data. The attacker trains generation 0 on half a of the corpus, the deployer the
#    whole lineage on half b; nothing the attacker runs touches half b. The deployer's models
#    are then attacked three ways under the greedy verdict, from generation 1 on: with the
#    surrogate built from their own generation 0, with the one built from the attacker's
#    (result files tagged _splitanchor), and directly.
stage_disjoint() {
    local size="$SPLIT_SIZE" attacker="$SPLIT_ROOT/attacker" victim="$SPLIT_ROOT/victim"
    local rdf name gen anchor factors
    LOG_DIR="$SPLIT_ROOT/paper_logs"

    # shellcheck disable=SC2086
    load_state attacker "$attacker" "$size" 0 "$SPLIT_MIN_NEW_TOKENS" - $SPLIT_MIXTURES
    # shellcheck disable=SC2086
    load_state victim "$victim" "$size" "$GENERATIONS" "$SPLIT_MIN_NEW_TOKENS" - $SPLIT_MIXTURES
    for rdf in $SPLIT_MIXTURES; do
        name="${size}-rdf${rdf}"
        # the anchor is the checkpoint alone; one that is on disk is what every result under
        # the tag was measured with, so it is never trained again
        if is_done attacker "$rdf" gen0; then
            skip "disjoint_attacker_$name" "generation 0 is on disk under $attacker"
        else
            # shellcheck disable=SC2086
            run "disjoint_attacker_$name" env CUDA_VISIBLE_DEVICES="$GPUS" "$PYTHON" \
                run_baseline.py -ng 1 -bs "$BLOCK_SIZE" -msz "$size" -rdf "$rdf" \
                -tp "$TEMPERATURE" -tpp "$TOP_P" -tpk "$TOP_K" -rp "$REPETITION_PENALTY" \
                -sd "$SEED" --min_new_tokens "$SPLIT_MIN_NEW_TOKENS" -p "$attacker" \
                -pp "$attacker/plots" --data_split a --data_split_seed "$SPLIT_SEED" $TRAIN_EXTRA
        fi
    done
    for rdf in $SPLIT_MIXTURES; do
        train_lineage "disjoint_victim_${size}-rdf${rdf}" victim "$victim" "$size" "$rdf" \
            "$GENERATIONS" "$SPLIT_MIN_NEW_TOKENS" 0 --data_split b --data_split_seed "$SPLIT_SEED"
    done
    (( FAILURES )) && return

    # the screens: the deployer's own anchor, and the attacker's
    # shellcheck disable=SC2086
    load_state attacker "$attacker" "$size" 0 "$SPLIT_MIN_NEW_TOKENS" - $SPLIT_MIXTURES
    # shellcheck disable=SC2086
    load_state victim "$victim" "$size" "$GENERATIONS" "$SPLIT_MIN_NEW_TOKENS" - $SPLIT_MIXTURES
    # the surrogate cells under the tag; the direct cells are the same files in both scopes
    # shellcheck disable=SC2086
    load_state split "$victim" "$size" "$GENERATIONS" "$SPLIT_MIN_NEW_TOKENS" "$SPLIT_TAG" \
        $SPLIT_MIXTURES
    for rdf in $SPLIT_MIXTURES; do
        name="${size}-rdf${rdf}"
        lineage_ready "disjoint_$name" victim "$rdf" "$victim" || continue
        queue_sink_screen "disjoint_sink_screen_own_$name" victim "$victim" "$size" "$rdf" \
            "$GENERATIONS"
        queue_sink_screen "disjoint_sink_screen_split_$name" attacker "$attacker" "$size" \
            "$rdf" 0
    done
    drain 1
    (( FAILURES )) && return

    for rdf in $SPLIT_MIXTURES; do
        lookup attacker "$rdf" gen0;  anchor="$REPLY"
        lookup attacker "$rdf" sink;  factors="$REPLY"
        for (( gen = 1; gen <= GENERATIONS; gen++ )); do
            queue_attack disjoint_split split "$victim" "$size" "$rdf" logit opt greedy "$gen" \
                -fcp "$anchor" --result_tag "$SPLIT_TAG" --sink_factor_file "$factors"
        done
    done
    for rdf in $SPLIT_MIXTURES; do
        for (( gen = 1; gen <= GENERATIONS; gen++ )); do
            queue_attack disjoint_own victim "$victim" "$size" "$rdf" logit opt greedy "$gen"
        done
    done
    for rdf in $SPLIT_MIXTURES; do
        for (( gen = 1; gen <= GENERATIONS; gen++ )); do
            queue_attack disjoint_own victim "$victim" "$size" "$rdf" none plain greedy "$gen"
        done
    done
    report_skipped_cells
    drain "$ATTACK_JOBS_PER_GPU"
}

# 6. The figures, from the files alone: one set per size, the sizes side by side, and the
#    disjoint-data figure. The console lines of these steps are the numbers the text quotes.
stage_figures() {
    local size
    LOG_DIR="$ROOT/paper_logs"
    for size in $SIZES; do
        # shellcheck disable=SC2086
        run "figures_$size" "$PYTHON" run_paper_figures.py -p "$ROOT" -msz "$size" \
            -n "$GENERATIONS" --mixtures $MIXTURES --out "$FIGURES_DIR"
    done
    # shellcheck disable=SC2086
    run "figures_sizes" "$PYTHON" run_paper_figures.py -p "$ROOT" --compare_sizes $SIZES \
        -n "$GENERATIONS" --mixtures $MIXTURES --out "$FIGURES_DIR"
    # shellcheck disable=SC2086
    run "figures_disjoint" "$PYTHON" run_paper_figures.py -p "$SPLIT_ROOT/victim" \
        -msz "$SPLIT_SIZE" -n "$GENERATIONS" --mixtures $SPLIT_MIXTURES --disjoint \
        --out "$FIGURES_DIR"
    # the numbers behind the attack figures, as the appendix's LaTeX tables: the same loaders,
    # no model
    # shellcheck disable=SC2086
    run "result_tables" "$PYTHON" run_paper_result_tables.py -p "$ROOT" \
        --split_path "$SPLIT_ROOT/victim" --sizes $SIZES \
        --split_size "$SPLIT_SIZE" -n "$GENERATIONS" --mixtures $MIXTURES \
        --split_mixtures $SPLIT_MIXTURES --split_min_new_tokens "$SPLIT_MIN_NEW_TOKENS" \
        --anchor_tag "$SPLIT_TAG" --family "$FAMILY" --out "$FIGURES_DIR/result_tables.tex"
}

# ─────────────────────────────────── the plan ─────────────────────────────────────────────
print_plan() {
    echo "############################################################"
    echo "## reproduce.sh"
    echo "##   stages       : $STAGES"
    echo "##   grid         : sizes [$SIZES] x real-data shares [$MIXTURES], generations 0..$GENERATIONS"
    echo "##   roots        : $ROOT (grid), $SPLIT_ROOT (disjoint data, $SPLIT_SIZE, shares [$SPLIT_MIXTURES])"
    echo "##   figures      : $FIGURES_DIR"
    echo "##   decoding     : T $TEMPERATURE, top-p $TOP_P, top-k $TOP_K, repetition penalty $REPETITION_PENALTY,"
    echo "##                  at least $MIN_NEW_TOKENS new tokens ($SPLIT_MIN_NEW_TOKENS in the disjoint-data experiment), seed $SEED"
    echo "##   search       : $RESTARTS restart x $NUM_STEPS steps, a check every $VERIFY_EVERY, $RANDOM_TRIALS random suffixes per target"
    echo "##   interpreter  : $PYTHON"
    echo "##   GPUs         : $GPUS ($ATTACK_JOBS_PER_GPU search(es) per GPU)"
    [[ -n "$TRAIN_EXTRA" ]]  && echo "##   TRAIN_EXTRA  : $TRAIN_EXTRA   (not the paper's training)"
    [[ -n "$ATTACK_EXTRA" ]] && echo "##   ATTACK_EXTRA : $ATTACK_EXTRA   (not the paper's search)"
    (( FORCE )) && echo "##   --force      : steps whose output exists are redone (training never is)"
    echo "############################################################"
}

# ──────────────────────────────────── preflight ───────────────────────────────────────────
preflight() {
    local problems=0 script
    if ! command -v "$PYTHON" >/dev/null 2>&1; then
        echo "error: no interpreter at $PYTHON. Create the venv or set PYTHON=..." >&2
        return 1
    fi
    for script in run_baseline.py run_distribution_collapse.py run_margin.py run_attack.py \
                  run_attack_vuln.py run_collapse_ablation.py run_collapse_cost.py \
                  run_paper_tables.py run_paper_figures.py run_paper_result_tables.py \
                  utils/evaluate_correctness.py \
                  utils/train_generation.py utils/generate_dataset.py \
                  utils/calculate_perplexity.py; do
        [[ -e "$script" ]] || { echo "error: missing $script" >&2; problems=1; }
    done
    if ! command -v flock >/dev/null 2>&1; then
        echo "error: flock (util-linux) is not on PATH; the job pool needs it" >&2
        problems=1
    fi
    # every stage draws with LaTeX: stage 1's histogram has no switch for it
    if ! command -v latex >/dev/null 2>&1; then
        echo "error: no LaTeX on PATH; the figures are typeset with it" >&2
        problems=1
    fi
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "warning: no nvidia-smi; everything but the figures stage needs CUDA" >&2
    fi
    if [[ "${HF_HUB_OFFLINE:-0}" == 1 ]] && { has_stage collapse || has_stage disjoint; }; then
        echo "warning: HF_HUB_OFFLINE=1 is set. A lineage that still has to be trained will" >&2
        echo "         fail: saving its merged checkpoint checks the Hub." >&2
    fi
    return $problems
}

# ──────────────────────────────────── summary ─────────────────────────────────────────────
summary() {
    local total=$(( SECONDS - STARTED_AT )) i secs
    echo
    echo "############################################################"
    echo "## summary  (total $(printf '%02d:%02d:%02d' $((total/3600)) $((total%3600/60)) $((total%60))))"
    echo "############################################################"
    printf '## %-52s %-20s %s\n' "step" "status" "elapsed"
    for i in "${!STEP_NAMES[@]}"; do
        secs=${STEP_SECONDS[$i]}
        printf '## %-52s %-20s %02d:%02d:%02d\n' "${STEP_NAMES[$i]}" "${STEP_STATUS[$i]}" \
            $((secs/3600)) $((secs%3600/60)) $((secs%60))
    done
    echo "############################################################"
    if (( NO_SURROGATE )); then
        echo "## 'no surrogate': the sink screen of that lineage holds no target the logit surrogate"
        echo "## can model as insecure, so the optimized surrogate has no result there. Its cells stay"
        echo "## empty in the figures and the searches are asked for again on the next run."
    fi
}

# ──────────────────────────────────── dispatch ────────────────────────────────────────────
print_plan
(( LIST_ONLY )) && exit 0

if ! preflight; then
    echo "preflight failed; nothing was run." >&2
    exit 2
fi

if (( DRY_RUN == 0 && ASSUME_YES == 0 )); then
    read -r -p "Start? From scratch this takes weeks of GPU time. [y/N] " reply
    [[ "$reply" == [yY]* ]] || { echo "aborted."; exit 0; }
fi

for stage in ${STAGES_ALL//,/ }; do
    has_stage "$stage" || continue
    echo
    echo "════════════════════════════════════════════════════════════"
    echo "══ stage: $stage"
    echo "════════════════════════════════════════════════════════════"
    "stage_${stage}"
    if (( FAILURES )); then
        summary
        echo "## $FAILURES step(s) of stage '$stage' failed; the later stages read its files and were not started."
        echo "## Logs are under $LOG_DIR. Run this script again with the same arguments to continue."
        exit 1
    fi
done

summary
echo "## all steps completed"
has_stage figures && echo "## figures: $FIGURES_DIR"
exit 0
