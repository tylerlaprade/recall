from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime
from pathlib import PurePath, PureWindowsPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

type JSONValue = (
    bool | int | float | str | list[JSONValue] | dict[str, JSONValue] | None
)


JSONObject = dict[str, JSONValue]


parse_json: Callable[[str], JSONValue] = json.loads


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


def parse_iso_timestamp(ts_str: JSONValue) -> int | None:
    try:
        if isinstance(ts_str, (int, float)):
            return int(ts_str)
        if not isinstance(ts_str, str) or ts_str == "":
            return None
        dt = datetime.fromisoformat(ts_str)
        return int(dt.timestamp() * 1000)
    except ValueError, TypeError, OverflowError:
        return None


def earliest(current: int | None, candidate: int | None) -> int | None:
    if (
        candidate is not None
        and candidate != 0
        and (current is None or candidate < current)
    ):
        return candidate
    return current


def compact_json(value: JSONValue) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def decoded(value: JSONValue) -> JSONValue:
    if not isinstance(value, str):
        return value
    try:
        return parse_json(value)
    except json.JSONDecodeError:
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
