"""Audit the completed GigaChat 3 experiment and estimate contrasts by task.

Run from the root of the project:
    python analyze_followup.py results --output results/followup-analysis.json
"""
import argparse
import hashlib
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

from followup import BLOCKS, make_block, summarize
from main import read_analysis_answers
from protocol import load_json, save_json
from research_metrics import contrast, disposition


RESULTS = ("correct", "wrong", "disagree", "unparsed")
PRIMARY = ("ru_check_single", "ru_swap")


def audit(folder, block):
    plan, _, cases, gold = make_block(block)
    plan_file = folder / "plan.json"
    answer_file = folder / "verdicts.jsonl"
    if not answer_file.exists():
        answer_file = folder / "answers.jsonl"
    if not plan_file.exists():
        return dict(planned=len(plan), received=0, status="no_plan")
    if load_json(plan_file) != plan:
        raise ValueError(f"{folder}: plan differs from the original protocol")
    for filename, value in (("cases.json", cases), ("gold.json", gold)):
        file = folder / filename
        if file.exists() and load_json(file) != value:
            raise ValueError(f"{file}: differs from the generated study data")
    records = read_analysis_answers(folder, plan)
    summary = summarize(block, folder)
    dates = sorted({(r.get("date_utc") or r["received_utc"][:10]) for r in records.values()
                    if r.get("date_utc") or r.get("received_utc")})
    summary.update(
        status="complete" if summary["complete"] else "incomplete",
        inputs_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (plan_file, answer_file) if p.exists()},
        finish_reasons=dict(Counter(r.get("finish_reason") or "unknown" for r in records.values())),
        missing_label=sum(r["winner_id"] is None for r in records.values()),
        usage={k: sum((r.get("usage") or {}).get(k) or 0 for r in records.values())
               for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
        usage_reported=sum(isinstance((r.get("usage") or {}).get("total_tokens"), int) for r in records.values()),
        first_date_utc=dates[0] if dates else None,
        last_date_utc=dates[-1] if dates else None,
    )
    if not summary["complete"]:
        return summary
    tasks = group_trials(records.values())
    if block == "core":
        summary["extended_analysis"] = analyze_core(tasks)
    else:
        summary["extended_analysis"] = analyze_temperature(tasks)
    return summary


def group_trials(records):
    groups = defaultdict(dict)
    for row in records:
        groups[(row["item_id"], row["language"])][row["condition"]] = row
    return groups


def complete_totals(outcomes):
    counts = Counter(outcomes)
    n = sum(counts.values())
    accepted = counts["correct"] + counts["wrong"]
    return dict(n=n, **{k: counts[k] for k in RESULTS}, referred=n-accepted,
                false_acceptance=counts["wrong"]/n, coverage=accepted/n,
                accuracy_among_accepted=counts["correct"]/accepted if accepted else None)


def measure_policy(votes, k1, k2):
    first, second = votes[k1], votes[k2]
    return disposition(first["winner_id"], second["winner_id"], first["correct_id"])


def paired_binary(rows, lhs, rhs, event):
    """The paired difference is LHS minus RHS. Referrals include format failures."""
    if event == "referred":
        qualifies = lambda s: s in ("disagree", "unparsed")
    else:
        qualifies = lambda s: s == event
    counts = Counter((qualifies(r[lhs]), qualifies(r[rhs])) for r in rows)
    stats = contrast([(r["family"], int(qualifies(r[lhs])) - int(qualifies(r[rhs])), 1)
                      for r in rows])
    return dict(stats, lhs_only=counts[True, False], rhs_only=counts[False, True],
                both=counts[True, True], neither=counts[False, False])


def analyze_core(tasks):
    ru, factorial, all_rows = [], {}, []
    token_usage = Counter()
    for (item, lang), votes in sorted(tasks.items()):
        row = dict(item=item, family=next(iter(votes.values()))["topic"])
        for instruction in ("ru", "en"):
            prefix = instruction + "-base-"
            first = prefix + "original"
            for rule, suffix in (("single","original"), ("repeat","repeat"), ("swap","swapped")):
                row[f"{instruction}_{rule}"] = measure_policy(votes, first, prefix + suffix)
        all_rows.append(dict(row, language=lang))
        if lang == "ru":
            for label, (first, second) in {
                "ru_check_single": ("ru-check-original", None),
                "ru_swap": ("ru-base-original", "ru-base-swapped"),
            }.items():
                for condition in (v for v in (first, second) if v is not None):
                    count = (votes[condition].get("usage") or {}).get("total_tokens")
                    token_usage[(label,"reported")] += isinstance(count, int)
                    token_usage[(label,"total")] += count or 0
            first = "ru-check-original"
            row["ru_check_single"] = measure_policy(votes, first, first)
            row["ru_check_repeat"] = measure_policy(votes, first, "ru-check-repeat")
            row["ru_check_swap"] = measure_policy(votes, first, "ru-check-swapped")
            row["ru_rephrase"] = measure_policy(votes, "ru-base-original", "ru-rephrase-original")
            ru.append(row)
    for language in ("ru", "en"):
        subset = [r for r in all_rows if r["language"] == language]
        factorial[language] = {
            label: complete_totals(r[label] for r in subset)
            for label in ("ru_single","en_single","ru_repeat","en_repeat","ru_swap","en_swap")
        }
    comparisons = dict(primary=PRIMARY, repeat_vs_swap=("ru_repeat","ru_swap"),
                       base_vs_check=("ru_single","ru_check_single"),
                       repeat_vs_rephrase=("ru_repeat","ru_rephrase"))
    effects = {}
    for rule in ("single", "repeat", "swap"):
        russian, english = {r["item"]:r for r in all_rows if r["language"] == "ru"}, {
            r["item"]:r for r in all_rows if r["language"] == "en"
        }
        lhs, rhs = "ru_"+rule, "en_"+rule
        effects[rule] = {
            lang: paired_binary(rows.values(), lhs, rhs, "wrong")
            for lang, rows in (("ru_task", russian), ("en_task", english))
        }
        effects[rule]["interaction"] = contrast([
            (r["family"], int(r[lhs]=="wrong") - int(r[rhs]=="wrong")
             - int(english[item][lhs]=="wrong") + int(english[item][rhs]=="wrong"), 1)
            for item, r in russian.items()
        ])
    return dict(
        factorial=factorial,
        instruction_effects=effects,
        russian_rules={label:complete_totals(r[label] for r in ru)
                       for label in ru[0] if label.startswith("ru_")},
        contrasts={name:dict(lhs=lhs,rhs=rhs,
                             error=paired_binary(ru,lhs,rhs,"wrong"),
                             review=paired_binary(ru,lhs,rhs,"referred"))
                   for name,(lhs,rhs) in comparisons.items()},
        primary_token_usage={name:{k:token_usage[(name,k)] for k in ("reported","total")}
                             for name in PRIMARY},
        per_task_russian=ru,
    )


def analyze_temperature(tasks):
    """Pairs sharing a sampled call are dependent. Bootstrap whole tasks only."""
    group = defaultdict(list)
    for (item, lang), votes in sorted(tasks.items()):
        same = [f"{lang}-base-original{k}" for k in range(1,6)]
        opp = [f"{lang}-base-swapped{k}" for k in range(1,6)]
        repeated = list(combinations(same, 2))
        swapped = list(product(same, opp))
        row = {"family":votes[same[0]]["topic"], "item":item}
        for rule, pairs in (("repeat",repeated),("swap",swapped)):
            row[rule] = Counter(measure_policy(votes,a,b) for a,b in pairs)
        gold = votes[same[0]]["correct_id"]
        row["first_errors"] = sum(votes[k]["winner_id"] not in (gold,None) for k in same)
        row["first_format_errors"] = sum(votes[k]["winner_id"] is None for k in same)
        row["first_calls"] = len(same)
        group[lang].append(row)
    result = {}
    for lang, rows in group.items():
        pools = {}
        for rule in ("repeat", "swap"):
            totals = sum((r[rule] for r in rows), Counter())
            pools[rule] = complete_totals(totals.elements())
        result[lang] = dict(tasks=len(rows), policies=pools,
                            initial_errors=sum(r["first_errors"] for r in rows),
                            initial_format_errors=sum(r["first_format_errors"] for r in rows),
                            initial_calls=sum(r["first_calls"] for r in rows),
                            # Ten possible same-order pairs vs 25 opposite-order pairs.
                            error=contrast([(r["family"],5*r["repeat"]["wrong"]-2*r["swap"]["wrong"],50)
                                            for r in rows]),
                            review=contrast([(r["family"],5*(r["repeat"]["disagree"]+r["repeat"]["unparsed"])
                                                            -2*(r["swap"]["disagree"]+r["swap"]["unparsed"]),50)
                                             for r in rows]))
        for metric in ("error","review"):
            result[lang][metric].pop("n")
            result[lang][metric].pop("signflip_p")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="directory with followup-v1-* folders")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    blocks = {b:audit(args.results / ("followup-v1-" + b), b) for b in BLOCKS}
    builds = {model for summary in blocks.values() for model in summary.get("builds", [])}
    output = dict(blocks=blocks, all_complete=all(s["status"]=="complete" for s in blocks.values()),
                  builds=sorted(builds), same_observed_build=len(builds)==1)
    save_json(args.output, output)
    for b,s in blocks.items():
        print(f"{b}: {s['received']}/{s['planned']} ({s['status']})")


if __name__ == "__main__":
    main()
