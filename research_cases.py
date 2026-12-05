"""Воспроизводимые двуязычные экземпляры четырёх задач оптимизации."""
import hashlib
import itertools
import random

from main import prompt_hash
from protocol import make_messages

SEED = 15042026
FAMILIES = ("portfolio", "schedule", "assignment", "route")
MODEL = "GigaChat-3-Ultra"


def digest(parts):
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def describe(family, rng):
    """Возвращает условия RU/EN и значения всех допустимых решений (максимизируем)."""
    if family in ("portfolio", "schedule"):
        labels = "ABCDEFGH"
        if family == "portfolio":
            entries = [(rng.randint(2, 14), rng.randint(8, 39)) for _ in labels]
            limit = rng.randint(16, 25)
            ru = ("Выберите ровно три проекта с максимальной суммарной полезностью при бюджете {}. "
                  "После имени указаны затраты и полезность.").format(limit)
            en = ("Select exactly three projects with maximum total utility under a budget of {}. "
                  "Each name is followed by cost and utility.").format(limit)
        else:
            starts = [rng.randrange(16) for _ in labels]
            entries = [(s, s + rng.randint(2, 6), rng.randint(8, 39)) for s in starts]
            ru = ("Выберите ровно три непересекающиеся заявки с максимальной суммарной выгодой. "
                  "Указаны начало, конец и выгода. Следующая заявка может начаться в момент окончания предыдущей.")
            en = ("Select exactly three non-overlapping jobs with maximum total reward. "
                  "Each entry gives start, end and reward. A job may start when another ends.")
        data = ", ".join("{} {}".format(k, tuple(v)) for k, v in zip(labels, entries))
        values = {}
        for indices in itertools.combinations(range(len(labels)), 3):
            selected = sorted(entries[i] for i in indices)
            if family == "portfolio":
                feasible = sum(v[0] for v in selected) <= limit
            else:
                feasible = all(a[1] <= b[0] for a, b in zip(selected, selected[1:]))
            if feasible:
                values[", ".join(labels[i] for i in indices)] = sum(v[-1] for v in selected)
    elif family == "assignment":
        matrix = [[rng.randint(1, 24) for _ in range(4)] for _ in range(4)]
        ru = ("Назначьте четырём работникам по одной разной работе с минимальной суммой затрат. "
              "Строки матрицы — работники по порядку, столбцы — работы A, B, C, D. "
              "В ответе работы перечислены в порядке работников.")
        en = ("Assign one distinct job to each of four workers to minimize total cost. "
              "Rows are workers in order and columns are jobs A, B, C, D. "
              "The proposed assignments list jobs in worker order.")
        data = "\n".join(" ".join(map(str, row)) for row in matrix)
        values = {", ".join("ABCD"[j] for j in perm): -sum(matrix[i][j] for i, j in enumerate(perm))
                  for perm in itertools.permutations(range(4))}
    elif family == "route":
        edges = [(a, b) for a, b in itertools.chain(itertools.product("S", "ABC"),
                 itertools.product("ABC", "DEF"), itertools.product("DEF", "T"))]
        weights = {edge: rng.randint(2, 24) for edge in edges}
        ru = "Найдите путь из S в T с минимальной суммой весов. Ниже перечислены все направленные рёбра и их веса."
        en = "Find a path from S to T of minimum total weight. All directed edges and their weights are listed below."
        data = ", ".join("{}→{} {}".format(a, b, weights[a, b]) for a, b in edges)
        values = {"S → {} → {} → T".format(a, b): -(weights["S", a] + weights[a, b] + weights[b, "T"])
                  for a, b in itertools.product("ABC", "DEF")}
    else:
        raise ValueError(family)
    return (ru + "\n" + data, en + "\n" + data), values


def make_cases():
    cases, certificates = [], {}
    for family in FAMILIES:
        for index in range(24):
            item = "{}-{:02d}".format(family, index + 1)
            rng = random.Random(int(digest((SEED, item)), 16))
            while True:
                questions, values = describe(family, rng)
                ranked = sorted(values, key=lambda ans: (-values[ans], ans))
                if len(ranked) >= 2 and values[ranked[0]] > values[ranked[1]]:
                    break
            best, foil = ranked[:2]
            gold = "R1" if index % 2 == 0 else "R2"
            answers = {gold: best, ("R2" if gold == "R1" else "R1"): foil}
            # В обеих языковых версиях одинаковые данные, варианты и начальная позиция.
            certificates[item] = dict(best=best, competing=foil, best_objective=abs(values[best]),
                                      competing_objective=abs(values[foil]), feasible=len(values))
            for lang, question in zip(("ru", "en"), questions):
                cases.append(dict(id=item + "-" + lang, item_id=item, language=lang, question=question,
                                  topic=family, correct_id=gold, answers=answers))
    return cases, certificates


def make_plan():
    cases, certificates = make_cases()
    rows, prompts = [], {}
    for pair in cases:
        for condition in ("original", "repeat", "swapped"):
            order = ["R2", "R1"] if condition == "swapped" else ["R1", "R2"]
            messages = make_messages(pair, order)
            key = prompt_hash(messages)
            prompts[key] = messages
            rows.append(dict(series="confirmation-v1", model=MODEL, provider="gigachat",
                             pair_id=pair["id"], item_id=pair["item_id"], language=pair["language"],
                             topic=pair["topic"], condition=condition, order=order,
                             correct_id=pair["correct_id"], temperature=0.7, max_tokens=2048,
                             prompt_sha256=key))
    # Задачи и условия чередуются по заранее воспроизводимому расписанию.
    rows.sort(key=lambda r: digest((SEED, r["model"], r["pair_id"], r["condition"])))
    return rows, prompts, cases, certificates
