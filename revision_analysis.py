"""Recompute the article from paired, identity-checked verdicts; no network calls."""
import csv
import hashlib
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from main import is_bare_label, read_analysis_answers
from paired_analysis import exact_p
from protocol import BASE, DATA, load_json, save_json
from research import FOLDER, matches
from research_cases import make_plan
from research_metrics import CONDITIONS, aggregate

POLICIES = ("single", "repeat", "swap", "majority", "unanimous")


def outcomes(votes, gold):
    """Fixed-call policies. An invalid required tag triggers referral."""
    first, repeat, swapped = votes
    def classify(picks, needed):
        if None in picks:
            return "review"
        choice, n = Counter(picks).most_common(1)[0]
        if n < needed:
            return "review"
        return "correct" if choice == gold else "wrong"
    return dict(zip(POLICIES, (classify([first], 1), classify([first, repeat], 2),
                               classify([first, swapped], 2), classify(votes, 2), classify(votes, 3))))


def count_policies(cases):
    return {p: {k: sum(c[p] == k for c in cases) for k in ("correct", "wrong", "review")} for p in POLICIES}


def resample_price(cases, n=20000, seed=41052):
    """Percentile CI for a paired ratio; check denominator sign and inversion of net benefit."""
    deltas = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for c in cases:
        row = deltas[c["family"]][c["item"]]
        row[0] += int(c["repeat"] == "wrong") - int(c["swap"] == "wrong")
        row[1] += int(c["swap"] == "review") - int(c["repeat"] == "review")
    groups = [[deltas[f][i] for i in sorted(deltas[f])] for f in sorted(deltas)]
    rng = random.Random(seed)
    draws = Counter()
    for _ in range(n):
        errors = referrals = 0
        for group in groups:
            for a, b in rng.choices(group, k=len(group)):
                errors += a
                referrals += b
        draws[errors, referrals] += 1
    # Invert the two-sided percentile interval of error saving minus price * extra reviews.
    # Its sign can change only at a sampled ratio. Include boundary ties exactly.
    from fractions import Fraction
    roots = sorted({Fraction(0)} | {Fraction(a, b) for a, b in draws if b and a*b >= 0})
    def compatible(t):
        neg = pos = 0
        for (a, b), freq in draws.items():
            sign = a*t.denominator - b*t.numerator
            neg += (sign < 0)*freq
            pos += (sign > 0)*freq
        return max(neg, pos) <= n*0.975
    intervals = []
    for j,left in enumerate(roots):
        right = roots[j+1] if j+1 < len(roots) else None
        keep_point = compatible(left)
        keep_between = compatible((left+right)/2 if right is not None else left+1)
        if keep_point or keep_between:
            end = right if keep_between else left
            if intervals and intervals[-1][1] == left:
                intervals[-1][1] = end
            else:
                intervals.append([left, end])
    rat = sorted(a/b for (a,b), freq in draws.items() if b>0 for _ in range(freq))
    return dict(samples=n, seed=seed, strata="family", unit="item_id with both languages",
                nonpositive_den=sum(freq for (a,b),freq in draws.items() if b<=0),
                conditional_percentile95=[rat[math.ceil(q*len(rat))-1] for q in (.025,.975)] if rat else None,
                inverted95_positive_axis=[[float(x) if x is not None else None for x in v] for v in intervals])


def analyze():
    plan, _, cases, gold = make_plan()
    for name,value in (("plan",plan),("cases",cases),("gold",gold)):
        path = (FOLDER if name == "plan" else DATA) / (name + ".json")
        if load_json(path) != value:
            raise ValueError("Generator mismatch: " + name)
    records = read_analysis_answers(FOLDER, plan)
    if len(records) != len(plan) or not all(matches(r["model"], r.get("actual_model")) for r in records.values()):
        raise ValueError("Incomplete or unexpected model")
    versions = sorted({r["actual_model"] for r in records.values()})
    if len(versions) != 1:
        raise ValueError("Mixed recorded builds")
    grouped = defaultdict(dict)
    for r in records.values():
        grouped[r["pair_id"]][r["condition"]] = r
    rows = []
    for case in cases:
        triple = [grouped[case["id"]][c] for c in CONDITIONS]
        cert = gold[case["item_id"]]
        if case["answers"][case["correct_id"]] != cert["best"]:
            raise ValueError("Gold candidate mismatch")
        votes = [r["winner_id"] for r in triple]
        row = dict(item=case["item_id"], language=case["language"], family=case["topic"],
                   gap=abs(cert["best_objective"]-cert["competing_objective"]))
        row.update(outcomes(votes, case["correct_id"]))
        rows.append(row)
    report = dict(actual_models=versions, policies={}, formats={}, positions={}, gap={}, families={})
    for lang in ("ru", "en", "all"):
        sub = [c for c in rows if lang=="all" or c["language"]==lang]
        report["policies"][lang] = count_policies(sub)
        if lang == "all":
            continue
        singles = [r for r in records.values() if r["language"]==lang]
        style = {}
        for tag_only in (True,False):
            group = [r for r in singles if is_bare_label(r) == tag_only]
            style["bare" if tag_only else "other"] = [sum(r["winner_id"] == r["correct_id"] for r in group),len(group)]
        style["median_completion_tokens"] = median(r["usage"]["completion_tokens"] for r in singles)
        report["formats"][lang] = style
        def pos(group):
            return dict(n=len(group),choose_A=sum(r["winner_id"]==r["order"][0] for r in group),
                        wrong=sum(r["winner_id"]!=r["correct_id"] for r in group))
        report["positions"][lang] = {k:pos([r for r in singles if r["condition"]==k]) for k in CONDITIONS}
        for idx,lbl in enumerate(("gold_A","gold_B")):
            report["positions"][lang][lbl] = pos([r for r in singles if r["order"][idx]==r["correct_id"]])
        report["families"][lang] = {f:count_policies([c for c in sub if c["family"]==f]) for f in sorted({c["family"] for c in sub})}
        for key in ("1","2-3","4+"):
            g = [c for c in sub if ("1" if c["gap"]==1 else "2-3" if c["gap"]<=3 else "4+") == key]
            report["gap"].setdefault(lang,{})[key]=dict(n=len(g),policies=count_policies(g))
    report["paired"] = {lang:aggregate([c for c in rows if lang=="all" or c["language"]==lang],
                                       lambda c:int(c["repeat"]=="wrong")-int(c["swap"]=="wrong")) for lang in ("all","ru","en")}
    discord = Counter((c["repeat"]=="wrong",c["swap"]=="wrong") for c in rows)
    report["discordant"] = [discord[True,False],discord[False,True]]
    report["mcnemar"] = exact_p(*report["discordant"])
    report["price_bootstrap"] = resample_price(rows)
    files = [DATA/"cases.json", DATA/"gold.json", FOLDER/"plan.json",
             FOLDER/"verdicts.jsonl", FOLDER/"answers.jsonl"]
    report["hashes"] = {str(path.relative_to(BASE)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in files if path.is_file()}
    return report,rows


if __name__=="__main__":
    report,rows=analyze()
    out=BASE/"results"/"revision"
    save_json(out/"analysis.json",report)
    with (out/"by_item.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(out)
