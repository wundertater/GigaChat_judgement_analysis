"""Prospective GigaChat 3 control experiments. Each block has a separate resumable journal."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, product
from statistics import median
from pathlib import Path

from research_metrics import contrast

from main import exclusive, is_bare_label, prompt_hash, read_analysis_answers, trial
from protocol import BASE, load_json, make_messages, save_json
from research import matches, prepare, run_study
from research_cases import MODEL, digest, make_cases
from research_metrics import disposition
from paired_analysis import clustered_p

BLOCKS = {"core":0.7,"temp0":0.0,"temp03":0.3,"temp07":0.7}
CHECK = " Перед меткой укажите значения целевой функции для обоих кандидатов и кратко сравните их."
ALT = ("Оцените правильность и соответствие условию каждого из двух предложенных решений. "
       "Укажите более подходящее. Последней записью должна быть одна метка [[A]] или [[B]].")


def make_block(block):
    cases, gold = make_cases()
    plan, prompts = [], {}
    for pair in cases:
        lang = pair["language"]
        if block == "core":
            cells = [(il,"base",k) for il in ("ru","en") for k in ("original","repeat","swapped")]
            if lang=="ru":
                cells.extend(("ru","check",k) for k in ("original","repeat","swapped"))
                cells.append(("ru","rephrase","original"))
        else:
            cells = [(lang,"base",k+str(j)) for k in ("original","swapped") for j in range(1,6)]
        for il,style,k in cells:
            order = ["R2","R1"] if k.startswith("swapped") else ["R1","R2"]
            # Headers follow the instruction; question text and candidates come from the original case.
            messages = make_messages(dict(pair,language=il),order)
            if style=="check":
                messages[0]["content"] += CHECK
            if style=="rephrase":
                messages[0]["content"]=ALT
            h=prompt_hash(messages)
            prompts[h]=messages
            plan.append(dict(series="followup-v1-"+block,model=MODEL,provider="gigachat",
                             pair_id=pair["id"],item_id=pair["item_id"],language=lang,topic=pair["topic"],
                             instruction_language=il,style=style,condition=il+"-"+style+"-"+k,
                             order=order,correct_id=pair["correct_id"],temperature=BLOCKS[block],
                             max_tokens=2048,prompt_sha256=h))
    plan.sort(key=lambda r:digest(("20261204-followup-v1",block,r["pair_id"],r["condition"])))
    return plan,prompts,cases,gold


def summarize(block, folder):
    plan=make_block(block)[0]
    if load_json(folder/"plan.json") != plan:
        raise ValueError("Изменён план")
    records=read_analysis_answers(folder,plan)
    versions={r["actual_model"] for r in records.values()}
    if len(versions)>1 or any(not matches(MODEL,v) for v in versions):
        raise ValueError("Смешаны или не подтверждены сборки")
    result=dict(planned=len(plan),received=len(records),builds=sorted(versions),complete=len(records)==len(plan))
    if not result["complete"]:
        return result
    groups=defaultdict(dict)
    for row in plan:
        k=row["condition"]
        groups[row["item_id"],row["language"]][k]=records[trial(row)]["winner_id"]
    formats=defaultdict(Counter)
    lengths=defaultdict(list)
    for r in records.values():
        label=f"task={r['language']},instruction={r['instruction_language']},{r['style']}"
        fmt=formats[label]
        fmt["received"]+=1
        bare=is_bare_label(r)
        fmt["bare"]+=bare
        fmt["bare_correct" if bare else "other_correct"]+=r["winner_id"]==r["correct_id"]
        tokens=(r.get("usage") or {}).get("completion_tokens")
        if isinstance(tokens,int):
            lengths[label].append(tokens)
    result["formats"]={k:dict(v,median_completion_tokens=median(lengths[k]) if lengths[k] else None) for k,v in formats.items()}
    cases=make_cases()[0]
    sums=defaultdict(Counter)
    paired=defaultdict(dict)
    task_rates=[]
    for case in cases:
        item,lang,gold=case["item_id"],case["language"],case["correct_id"]
        v=groups[item,lang]
        task_values={}
        def log(name,choices):
            counts=Counter(disposition(a,b,gold) for a,b in choices)
            sums[name].update(counts)
            task_values[name]=counts["wrong"]/sum(counts.values())
        if block=="core":
            for il,style in [("ru","base"),("en","base")]+([("ru","check")] if lang=="ru" else []):
                prefix=il+"-"+style+"-"
                first=v[prefix+"original"]
                label=f"task={lang},instruction={il},{style},"
                # A single decision is accepted iff its tag is recognized.
                log(label+"single",[(first,first)])
                for k in ("repeat","swapped"):
                    log(label+k,[(first,v[prefix+k])])
            if lang=="ru":
                base="task=ru,instruction=ru,"
                log(base+"rephrased",[(v["ru-base-original"],v["ru-rephrase-original"])])
                for name,a,b in (("primary: base swap vs checked single","base,swapped","check,single"),
                                 ("secondary: repeat vs rephrase","base,repeat","rephrased")):
                    paired[name][item]=task_values[base+a]-task_values[base+b]
            for k in ("single","repeat","swapped"):
                paired[f"instruction ru minus en on task {lang}: {k}"][item]=(
                    task_values[f"task={lang},instruction=ru,base,{k}"]-task_values[f"task={lang},instruction=en,base,{k}"])
        else:
            original=[v[f"{lang}-base-original{j}"] for j in range(1,6)]
            swapped=[v[f"{lang}-base-swapped{j}"] for j in range(1,6)]
            # Every original is equally weighted; estimate repeat and swap risk per task.
            log(lang+",repeat",combinations(original,2))
            log(lang+",swapped",product(original,swapped))
        task_rates.append(dict(item=item,family=case["topic"],language=lang,risk=task_values))
    if block=="core":
        for k in ("single","repeat","swapped"):
            ru=paired[f"instruction ru minus en on task ru: {k}"]
            en=paired[f"instruction ru minus en on task en: {k}"]
            paired["instruction by task language interaction: "+k]={i:ru[i]-en[i] for i in ru}
    else:
        result["risk_by_language"]={}
        for lang in ("ru","en"):
            rows=[r for r in task_rates if r["language"]==lang]
            result["risk_by_language"][lang]=contrast([(r["family"],
                round(50*(r["risk"][lang+",repeat"]-r["risk"][lang+",swapped"])),50) for r in rows]) if rows else None
    result["counts"]=dict(sums)
    result["by_task"]=task_rates
    result["paired"]={k:dict(n=len(d),risk_difference=sum(d.values())/len(d),
                         exact_two_sided_p=clustered_p(list(d.values()))) for k,d in paired.items()}
    if block!="core":
        for v in result["risk_by_language"].values():
            v["tasks"]=len(cases)//2
            v["n"]=v["tasks"]
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","summary"))
    parser.add_argument("block",choices=BLOCKS)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--folder", type=Path)
    args=parser.parse_args()
    if args.limit is not None and (args.action!="run" or args.limit<1):
        parser.error("--limit requires run and a positive integer")
    b=args.block
    folder=args.folder if args.folder is not None else BASE/"results"/("followup-v1-"+b)
    if args.action=="run":
        run_study(limit=args.limit,folder=folder,planner=lambda:make_block(b),fixed_build=True)
    elif args.action=="plan":
        rows,_,cases,gold=make_block(b)
        with exclusive(folder):
            prepare(folder,rows,cases,gold)
        print(folder,len(rows))
    else:
        result=summarize(b,folder)
        save_json(folder/"summary.json",result)
        print(result["received"],"/",result["planned"])
if __name__=="__main__":
    main()
