"""Проверки эталонов непосредственно по показанным данным и сценариев сбора."""
import itertools
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from main import read_answers, trial
from protocol import load_json, save_json
from research import matches, run_study, summary
from research_cases import FAMILIES, make_cases, make_plan
from research_metrics import disposition, metrics


def solve_from_prompt(family, question):
    """Независимо от генератора: прочитать условие и заново оценить допустимые ответы."""
    head, body = question.split("\n", 1)
    if family in ("portfolio", "schedule"):
        entries = {name: tuple(map(int, re.findall(r"\d+", s)))
                   for name, s in re.findall(r"([A-H]) \(([^)]+)\)", body)}
        limit = int(re.search(r"\d+", head).group()) if family == "portfolio" else None
        values = {}
        for combo in itertools.combinations(sorted(entries), 3):
            xs = [entries[c] for c in combo]
            if family == "portfolio" and sum(v[0] for v in xs) > limit:
                continue
            if family == "schedule" and any(a[0] < b[1] and b[0] < a[1] for a,b in itertools.combinations(xs, 2)):
                continue
            values[", ".join(combo)] = sum(v[-1] for v in xs)
    elif family == "assignment":
        rows = [list(map(int, l.split())) for l in body.splitlines()]
        values = {}
        for jobs in itertools.product("ABCD", repeat=4):
            if len(set(jobs)) == 4:
                values[", ".join(jobs)] = -sum(row["ABCD".index(j)] for row,j in zip(rows,jobs))
    else:
        network = {}
        for a,b,w in re.findall(r"(\w)→(\w) (\d+)",body):
            network.setdefault(a, []).append((b,int(w)))
        values = {}
        stack = [("S", 0)]
        while stack:
            path, dist = stack.pop()
            if path[-1] == "T":
                values[" → ".join(path)] = -dist
            for b,w in network.get(path[-1], []):
                stack.append((path+b, dist+w))
    return values


class ResearchTest(unittest.TestCase):
    def test_gold(self):
        cases, proof = make_cases()
        self.assertEqual(len(proof), 96)
        self.assertEqual(len({c["question"] for c in cases}), 192)
        for c in cases:
            with self.subTest(case=c["id"]):
                scores = solve_from_prompt(c["topic"], c["question"])
                best, foil = (c["answers"][c["correct_id"]], next(v for k,v in c["answers"].items() if k != c["correct_id"]))
                values = sorted(scores.values(), reverse=True)
                self.assertEqual((scores[best], scores[foil]), tuple(values[:2]))
                self.assertGreater(values[0], values[1])
                self.assertEqual(len(scores), proof[c["item_id"]]["feasible"])
                self.assertEqual(abs(scores[best]), proof[c["item_id"]]["best_objective"])

    def test_design(self):
        rows, prompts, _, _ = make_plan()
        self.assertEqual(rows, make_plan()[0])
        self.assertEqual(len({trial(r) for r in rows}), 576)
        for model in {r["model"] for r in rows}:
            for family, lang in itertools.product(FAMILIES, ("ru","en")):
                subset = [r for r in rows if (r["model"],r["topic"],r["language"],r["condition"]) ==
                          (model,family,lang,"original")]
                self.assertEqual(Counter(r["correct_id"] for r in subset), {"R1":12,"R2":12})
        calls = {trial(r):r for r in rows}
        for (s,m,p,c), r in calls.items():
            if c != "original":
                continue
            same, reverse = [calls[s,m,p,name] for name in ("repeat","swapped")]
            self.assertEqual(r["prompt_sha256"],same["prompt_sha256"])
            self.assertNotEqual(r["prompt_sha256"],reverse["prompt_sha256"])
            self.assertEqual(r["order"][::-1],reverse["order"])
            self.assertNotIn("correct_id", str(prompts[r["prompt_sha256"]]))

    def test_outcomes(self):
        self.assertEqual([disposition("R1",v,"R1") for v in ("R1","R2",None)], ["correct","disagree","unparsed"])
        self.assertEqual(disposition("R2","R2","R1"), "wrong")
        self.assertEqual(disposition(None,None,"R1"), "unparsed")

    def test_paired_contrast(self):
        rows = [r for r in make_plan()[0] if r["pair_id"].startswith("portfolio-01")]
        answers = {}
        for r in rows:
            flip = r["condition"] == "swapped" and r["provider"] == "gigachat"
            answers[trial(r)] = dict(winner_id="R1" if flip else "R2",actual_model=r["model"])
        result = metrics(rows,answers)
        self.assertEqual(list(result["models"]), ["GigaChat-3-Ultra"])
        tab = result["models"]["GigaChat-3-Ultra"]
        self.assertEqual(tab["policies"]["repeat"]["wrong"], 2)
        self.assertEqual(tab["wrong_difference"]["tasks"], 1)
        self.assertEqual(tab["wrong_difference"]["estimate"], 1)
        self.assertEqual(tab["wrong_difference"]["signflip_p"], 1)

    def test_partial_resume(self):
        class Fake:
            def __init__(self, model, key):
                self.model = model
            def judge(self, row, messages):
                return dict(reply="[[A]]", actual_model=self.model)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for _ in range(2):
                run_study("test", 2,folder, Fake)
            plan = load_json(folder/"plan.json")
            records=read_answers(folder,plan)
            self.assertEqual(len(records),4)
            run_study("test", 1, folder, Fake)
            self.assertEqual(load_json(folder/"plan.json"), plan)
            migrated = read_answers(folder,plan)
            self.assertEqual(len(migrated), 5)
            self.assertTrue(all(migrated[key] == row for key, row in records.items()))
            self.assertNotIn("policies",metrics(plan,records)["models"]["GigaChat-3-Ultra"])

    def test_model_identity(self):
        self.assertFalse(matches("GigaChat 4 708B","ai-sage/GigaChat4-708B-A41B"))
        self.assertTrue(matches("GigaChat-3-Ultra","GigaChat-3-Ultra:3.5.01"))
        self.assertFalse(matches("GigaChat 4 708B","GigaChat4-37B-A4B"))
        self.assertFalse(matches("GigaChat-3-Ultra","GigaChat-2"))
        self.assertFalse(matches("GigaChat 4 708B",None))



if __name__ == "__main__":
    unittest.main()
