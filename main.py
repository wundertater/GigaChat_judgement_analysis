"""Порядок вызовов, блокировка запуска и проверка журналов."""
import hashlib
import json
import os
from contextlib import contextmanager

from protocol import winner

def prompt_hash(messages):
    raw = json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def trial(row):
    return row["series"], row["model"], row["pair_id"], row["condition"]

@contextmanager
def exclusive(folder):
    """ОС освобождает блокировку и при аварийном завершении процесса."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".run.lock").open("a+b") as handle:
        if not handle.tell():
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Папка результатов уже открыта другим запуском") from exc
        yield

def read_answers(folder, plan, repair=False):
    """Незавершённая последняя строка ещё не зафиксирована в журнале."""
    path = folder / "answers.jsonl"
    answers = {}
    expected = {trial(row): row for row in plan}
    if not path.exists():
        return answers
    with path.open("r+b" if repair else "rb") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                if repair:
                    stream.truncate(start)
                    break
                raise ValueError("Незавершённая запись. Возобновите запуск для восстановления журнала.")
            record = json.loads(line.decode("utf-8"))
            key = trial(record)
            target = expected.get(key)
            if target is None or key in answers or any(record.get(k) != v for k, v in target.items()):
                raise ValueError("План и журнал различаются, запись " + str(key))
            choice = winner(record["reply"], target["order"])
            if prompt_hash(record["messages"]) != target["prompt_sha256"]:
                raise ValueError("Текст запроса расходится с планом " + str(key))
            if record["winner_id"] != choice or record["status"] != ("ok" if choice else "unparsed"):
                raise ValueError("Ошибка разбора метки в журнале " + str(key))
            answers[key] = record
    return answers


def is_bare_label(record):
    """Форма ответа из журнала или сохранённый результат его разбора."""
    if "bare_label" in record:
        return record["bare_label"]
    return (record.get("reply") or "").strip() in {"[[A]]", "[[B]]"}


def read_analysis_answers(folder, plan):
    """Читает проверенные вердикты публикации либо локальный исходный журнал."""
    file = folder / "verdicts.jsonl"
    if not file.exists():
        return read_answers(folder, plan)

    expected = {(row["pair_id"], row["condition"]): row for row in plan}
    answers = {}
    with file.open(encoding="utf-8") as stream:
        for line in stream:
            verdict = json.loads(line)
            identity = verdict["pair_id"], verdict["condition"]
            target = expected.get(identity)
            if target is None or trial(target) in answers:
                raise ValueError(f"{file}: неизвестный или повторный вердикт {identity}")
            if verdict["winner_id"] not in (*target["order"], None) or type(verdict["bare_label"]) is not bool:
                raise ValueError(f"{file}: неверная метка или форма ответа {identity}")
            if set(verdict) & (set(target) - {"pair_id", "condition"}):
                raise ValueError(f"{file}: вердикт переопределяет план {identity}")
            answers[trial(target)] = dict(target, **verdict)
    return answers
