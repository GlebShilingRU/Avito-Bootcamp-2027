import csv
import json
from dataclasses import dataclass
from pathlib import Path

GROUPS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"
DATA_DIR = Path("data") / "Данные_для_кандидатов"


@dataclass(frozen=True)
class Dialog:
    chat_id: str
    vertical: str
    messages: list
    target: str | None


def find_project(start: Path) -> Path:
    for directory in (start, *start.parents):
        if (directory / DATA_DIR / "train.csv").is_file():
            return directory
    raise FileNotFoundError(f"Не найден файл {DATA_DIR / 'train.csv'} в текущей папке или её родителях")


def read_dialogs(path: Path, *, labeled: bool, unique_ids: bool = True) -> list[Dialog]:
    csv.field_size_limit(32 * 1024 * 1024)
    dialogs, seen = [], set()
    required = {"chat_id", "vertical", "payload"}
    if labeled:
        required.add("target")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name}: нет обязательных столбцов")
        for row in reader:
            chat_id, vertical = row["chat_id"], row["vertical"]
            target = row["target"] if labeled else None
            if not chat_id or vertical not in GROUPS or (labeled and not target):
                raise ValueError(f"{path.name}: некорректная запись в строке {reader.line_num}")
            if unique_ids and chat_id in seen:
                raise ValueError(f"{path.name}: повтор chat_id {chat_id}")
            messages = json.loads(row["payload"])
            if not isinstance(messages, list) or not all(
                isinstance(message, dict)
                and isinstance(message.get("side"), bool)
                and isinstance(message.get("text"), str)
                for message in messages
            ):
                raise ValueError(f"{path.name}: некорректный payload в строке {reader.line_num}")
            dialogs.append(Dialog(chat_id, vertical, messages, target))
            seen.add(chat_id)
    if not dialogs:
        raise ValueError(f"{path.name}: нет диалогов")
    return dialogs
