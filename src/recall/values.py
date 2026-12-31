from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime
from pathlib import PurePath, PureWindowsPath
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

type JSONValue = (
    bool | int | float | str | list[JSONValue] | dict[str, JSONValue] | None
)


JSONObject = dict[str, JSONValue]


load_json: Callable[[str], JSONValue] = json.loads


def parse_json(text: str) -> JSONValue:
    try:
        value = load_json(text)
        if "\\ud" not in text and "\\uD" not in text:
            return value
        whole = json.dumps(value, ensure_ascii=False).encode("utf-8", "replace")
        return load_json(whole.decode("utf-8"))
    except RecursionError as error:
        raise ValueError("the JSON is nested too deeply") from error


type SqlValue = int | float | str | bytes | None


Row = tuple[SqlValue, ...]


def json_text(value: JSONValue) -> str:
    return value if isinstance(value, str) else ""


def first_text(*texts: str) -> str:
    return next((text for text in texts if text != ""), "")


def json_object(value: JSONValue) -> JSONObject:
    return value if isinstance(value, dict) else {}


def fetch_all(
    conn: sqlite3.Connection,
    sql: str,
    params: Sequence[SqlValue] | Mapping[str, SqlValue] = (),
) -> list[Row]:
    rows: list[Row] = conn.execute(sql, params).fetchall()
    return rows


def fetch_one(
    conn: sqlite3.Connection,
    sql: str,
    params: Sequence[SqlValue] | Mapping[str, SqlValue] = (),
) -> Row | None:
    rows: list[Row] = conn.execute(sql, params).fetchmany(1)
    return rows[0] if len(rows) > 0 else None


def sql_text(value: SqlValue) -> str:
    if isinstance(value, str):
        return value
    raise sqlite3.DataError(f"expected text, found {value!r}")


def sql_optional_text(value: SqlValue) -> str | None:
    return None if value is None else sql_text(value)


def sql_int(value: SqlValue) -> int:
    if value is None:
        return 0
    if isinstance(value, int):
        return value
    raise sqlite3.DataError(f"expected an integer, found {value!r}")


def sql_float(value: SqlValue) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    raise sqlite3.DataError(f"expected a number, found {value!r}")


def sql_optional_float(value: SqlValue) -> float | None:
    return None if value is None else sql_float(value)


def sql_count(conn: sqlite3.Connection, sql: str) -> int:
    row = fetch_one(conn, sql)
    return sql_int(row[0]) if row is not None else 0


LATEST_MS = 253_402_300_800_000


def in_calendar(ms: int) -> int | None:
    return ms if 0 < ms < LATEST_MS else None


def parse_iso_timestamp(ts_str: JSONValue) -> int | None:
    try:
        if isinstance(ts_str, (int, float)):
            return in_calendar(int(ts_str))
        if not isinstance(ts_str, str) or ts_str == "":
            return None
        dt = datetime.fromisoformat(ts_str)
        return in_calendar(int(dt.timestamp() * 1000))
    except ValueError, TypeError, OverflowError:
        return None


class Span(NamedTuple):
    first: int = 0
    last: int = 0


def widened(span: Span, *moments: int | None) -> Span:
    known = [moment for moment in (*span, *moments) if moment not in (None, 0)]
    return Span(min(known), max(known)) if known != [] else span


def compact_json(value: JSONValue) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def decoded(value: JSONValue) -> JSONValue:
    if not isinstance(value, str):
        return value
    try:
        return parse_json(value)
    except ValueError:
        return value


def session_path(path: str) -> PurePath:
    windows = PureWindowsPath(path)
    return windows if windows.drive != "" else PurePath(path)


def format_timestamp(ts_ms: float | None) -> str:
    if ts_ms is None or ts_ms == 0:
        return "unknown"
    try:
        ts = float(ts_ms) / 1000
        return time.strftime("%Y-%m-%d", time.localtime(ts))
    except OSError, ValueError, TypeError:
        return "unknown"


CONTROL_CODES = dict.fromkeys({*range(32), *range(127, 160)} - {ord("\n"), ord("\t")})


def printable(text: str) -> str:
    return text.translate(CONTROL_CODES)


def counted(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"
