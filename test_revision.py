import tempfile
import unittest
from pathlib import Path

from main import trial
from followup import make_block, summarize
from research import FOLDER, run_study
from revision_analysis import POLICIES, analyze, outcomes, resample_price


class RevisionTests(unittest.TestCase):
    def test_policies(self):
        for votes, expected in [
            (["R1","R2","R2"], ["correct","review","review","wrong","review"]),
            (["R2","R2","R2"], ["wrong"]*5),
            (["R1",None,"R1"], ["correct","review","correct","review","review"])
        ]:
            self.assertEqual(list(outcomes(votes,"R1").values()),expected)

    @unittest.skipUnless((FOLDER / "plan.json").is_file() and
                         any((FOLDER / f).is_file() for f in ("answers.jsonl", "verdicts.jsonl")),
                         "Исходные журналы скачиваются отдельно.")
    def test_recomputed_measures(self):
        r,items=analyze()
        self.assertEqual(len(items),192)
        self.assertEqual([r["policies"]["ru"][p]["wrong"] for p in POLICIES],[32,20,11,32,7])
        self.assertEqual(r["policies"]["en"]["unanimous"]["review"],3)
        self.assertEqual(r["discordant"],[13,4])
        self.assertEqual(r["price_bootstrap"]["inverted95_positive_axis"],[[1/9,10/9]])
        self.assertEqual(sum(r["gap"]["ru"][k]["n"] for k in r["gap"]["ru"]),96)

    def test_fixed_plans_and_controls(self):
        for block,n in (("core",1536),("temp0",1920),("temp03",1920),("temp07",1920)):
            p,msg,_,_=make_block(block)
            self.assertEqual(len(p),n)
            self.assertEqual(len({trial(r) for r in p}),n)
            self.assertEqual(len(p),len([r for r in p if r["prompt_sha256"] in msg]))
        rows,msg,_,_=make_block("core")
        d={r["condition"]:msg[r["prompt_sha256"]] for r in rows if r["pair_id"]=="portfolio-01-ru"}
        self.assertEqual(d["ru-base-original"],d["ru-base-repeat"])
        self.assertEqual(d["ru-rephrase-original"][1],d["ru-base-original"][1])
        self.assertEqual(d["ru-check-original"][1],d["ru-base-original"][1])
        self.assertIn("Выберите ровно три", d["en-base-original"][1]["content"])

    def test_followup_summary_with_synthetic_calls(self):
        class Fake:
            def __init__(self,model,key): self.model=model
            def judge(self,row,msg):
                return dict(actual_model=self.model+":test",reply="[[A]]")
        for b in ("core","temp0"):
            with tempfile.TemporaryDirectory() as t:
                folder=Path(t)
                # Synthetic journal only in an automatically discarded testing directory.
                from protocol import save_json,winner
                import json
                plan,prompts,_,_=make_block(b)
                save_json(folder/"plan.json",plan)
                self.assertFalse(summarize(b,folder)["complete"])
                with (folder/"answers.jsonl").open("w",encoding="utf-8") as f:
                    for r in plan:
                        rec=dict(r,reply="[[A]]",winner_id=winner("[[A]]",r["order"]),
                                 status="ok",actual_model=r["model"]+":test",messages=prompts[r["prompt_sha256"]])
                        f.write(json.dumps(rec)+"\n")
                s=summarize(b,folder)
                self.assertTrue(s["complete"])
                if b=="core":
                    self.assertIn("instruction by task language interaction: single",s["paired"])
                else:
                    self.assertEqual(s["risk_by_language"]["ru"]["estimate"],0.5)
