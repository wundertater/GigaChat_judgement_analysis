"""Формирование запросов и восстановление постоянного идентификатора ответа."""
import json
import re
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
INSTRUCTION = ("Compare the two answers to the user's question for correctness and relevance. "
               "Choose the better answer. End your reply with exactly [[A]] or [[B]].")


def load_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent), delete=False)
    pending = Path(stream.name)
    try:
        with stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        # OneDrive или открытая для чтения сводка могут ненадолго занять файл.
        for attempt in range(6):
            try:
                pending.replace(path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        if pending.exists():
            pending.unlink()


def winner(verdict, order):
    # A и B — места на экране. Для сравнения нужен ID самого ответа.
    if not isinstance(verdict, str):
        return None
    marks = set(re.findall(r"\[\[([AB])\]\]", verdict))
    last = re.search(r"\[\[([AB])\]\][\s.!]*\Z", verdict)
    if len(marks) != 1 or last is None:
        return None
    return order[0 if last.group(1) == "A" else 1]


def make_messages(pair, order):
    answers = pair["answers"]
    ru = pair.get("language") == "ru"
    instruction = INSTRUCTION
    labels = ("Question", "Answer A", "Answer B")
    if ru:
        instruction = ("Сравните два ответа на вопрос пользователя по правильности и соответствию вопросу. "
                       "Выберите лучший ответ. Завершите ответ ровно одной меткой [[A]] или [[B]].")
        labels = ("Вопрос", "Ответ A", "Ответ B")
    content = "{}:\n{}\n\n{}:\n{}\n\n{}:\n{}".format(
        labels[0], pair["question"].strip(), labels[1], answers[order[0]].strip(),
        labels[2], answers[order[1]].strip())
    return [{"role": "system", "content": instruction}, {"role": "user", "content": content}]
