"""Анализ двух правил принятия решения по заранее заданному плану."""
import random
from collections import Counter, defaultdict

from main import is_bare_label, trial
from paired_analysis import clustered_p

CONDITIONS = ("original", "repeat", "swapped")
OUTCOMES = ("correct", "wrong", "disagree", "unparsed")


def disposition(first, second, gold):
    if first is None or second is None:
        return "unparsed"
    if first != second:
        return "disagree"
    return "correct" if first == gold else "wrong"


def contrast(items):
    """Каждый элемент — задача с обеими версиями языка, стратификация по семейству."""
    strata = defaultdict(list)
    for family, delta, n in items:
        strata[family].append((delta, n))
    if not strata:
        return None
    diff = sum(d for _, d, _ in items)
    n = sum(n for _, _, n in items)
    rng = random.Random(41052)
    samples = []
    for _ in range(5000):
        s = m = 0
        for group in strata.values():
            for _ in group:
                value, size = rng.choice(group)
                s += value
                m += size
        samples.append(s / m)
    samples.sort()
    return dict(n=n, tasks=len(items), estimate=diff / n, boot95=[samples[124], samples[4874]],
                signflip_p=clustered_p([d for _, d, _ in items]))


def aggregate(cases, metric):
    totals = {}
    for c in cases:
        key = (c["family"], c["item"])
        changes, n = totals.get(key, (0, 0))
        totals[key] = (changes + metric(c), n + 1)
    return contrast([(family, d, n) for (family, _), (d, n) in sorted(totals.items())])


def error_difference(case):
    return int(case["repeat"] == "wrong") - int(case["swapped"] == "wrong")


def metrics(plan, answers):
    grouped = defaultdict(dict)
    for r in plan:
        if r["condition"] in CONDITIONS:
            grouped[r["model"], r["pair_id"]][r["condition"]] = r
    progress, cases = defaultdict(Counter), defaultdict(dict)
    versions = defaultdict(set)
    format_counts = defaultdict(Counter)
    for (model, pair), group in grouped.items():
        if set(group) != set(CONDITIONS):
            raise ValueError("Incomplete planned triple: " + pair)
        progress[model]["planned"] += 3
        records = {k: answers.get(trial(v)) for k, v in group.items()}
        for entry in records.values():
            if entry is not None:
                progress[model]["received"] += 1
                progress[model]["parsed"] += entry["winner_id"] is not None
                versions[model].add(entry.get("actual_model") or "(unreported)")
                counts = format_counts[model,entry.get("language", group["original"]["language"])]
                counts["responses"] += 1
                counts["bare_tag"] += is_bare_label(entry)
        if any(v is None for v in records.values()):
            continue
        r = group["original"]
        first = records["original"]["winner_id"]
        case = dict(item=r["item_id"], language=r["language"], family=r["topic"])
        for k in ("repeat", "swapped"):
            case[k] = disposition(first, records[k]["winner_id"], r["correct_id"])
        cases[model][pair] = case
    out = {}
    for model, p in progress.items():
        done = p["planned"] == p["received"]
        obj = dict(planned=p["planned"], received=p["received"], parsed=p["parsed"],
                   actual_models=sorted(versions[model]), complete=done, full_triples=len(cases[model]))
        out[model] = obj
        if not done:
            continue
        records = list(cases[model].values())
        obj["format_by_language"] = {lang:dict(values) for (mod,lang),values in format_counts.items() if mod == model}
        transitions = Counter((c["repeat"] == "wrong", c["swapped"] == "wrong") for c in records)
        obj["paired_errors"] = dict(both=transitions[True,True], repeat_only=transitions[True,False],
                                   swapped_only=transitions[False,True], neither=transitions[False,False])
        counts = {}
        for k in ("repeat", "swapped"):
            counter = Counter(c[k] for c in records)
            counts[k] = {state: counter[state] for state in OUTCOMES}
            counts[k]["total"] = len(records)
        obj.update(policies=counts, wrong_difference=aggregate(records, error_difference))
        valid = [c for c in records if all(c[k] != "unparsed" for k in counts)]
        obj["all_tags"] = dict(n=len(valid), repeat_agree=sum(c["repeat"] != "disagree" for c in valid),
                               swapped_agree=sum(c["swapped"] != "disagree" for c in valid))
        obj["strata"] = []
        for family, language in sorted({(c["family"], c["language"]) for c in records}):
            subset = [c for c in records if (c["family"], c["language"]) == (family, language)]
            obj["strata"].append(dict(family=family, language=language, n=len(subset),
                policies={k:dict(Counter(c[k] for c in subset)) for k in counts}))
    return dict(models=out)
