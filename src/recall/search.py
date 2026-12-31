from __future__ import annotations

import json
import math
import sqlite3
import time
from contextlib import closing
from enum import StrEnum
from typing import TYPE_CHECKING, NamedTuple

from recall.messages import TOOL_ROLE
from recall.query import fts_query, rejoined
from recall.values import (
    Row,
    SqlValue,
    fetch_all,
    fetch_one,
    sql_float,
    sql_int,
    sql_text,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

FTS_ERROR = "fts5: "


class QueryError(Exception):
    pass


SECONDS_PER_DAY = 86400


MS_PER_DAY = SECONDS_PER_DAY * 1000


class ToolRows(StrEnum):
    INCLUDE = "include"
    EXCLUDE = "exclude"
    ONLY = "only"


class Scope(NamedTuple):
    project: str | None = None
    days: int | None = None
    source: str | None = None
    limit: int = 10
    tools: ToolRows = ToolRows.INCLUDE
    without: tuple[str, ...] = ()


class Result(NamedTuple):
    session_id: str
    source: str
    file_path: str
    project: str
    slug: str
    timestamp: int
    excerpt: str
    rank: float


def scope_params(scope: Scope) -> dict[str, SqlValue]:
    cutoff = (
        int((time.time() - scope.days * SECONDS_PER_DAY) * 1000)
        if scope.days is not None and scope.days != 0
        else None
    )
    return {
        "project": scope.project if scope.project != "" else None,
        "without": json.dumps(scope.without) if scope.without != () else None,
        "cutoff": cutoff,
        "source": scope.source if scope.source != "" else None,
    }


def role_params(tools: ToolRows) -> dict[str, SqlValue]:
    match tools:
        case ToolRows.INCLUDE:
            return {"only_role": None, "skip_role": None}
        case ToolRows.EXCLUDE:
            return {"only_role": None, "skip_role": TOOL_ROLE}
        case ToolRows.ONLY:
            return {"only_role": TOOL_ROLE, "skip_role": None}


LIST_SQL = """
    SELECT session_id, source, file_path, project, slug, last_active
    FROM sessions
    WHERE (:project IS NULL OR inside(project, :project))
        AND (:cutoff IS NULL OR last_active >= :cutoff)
        AND (:source IS NULL OR source = :source)
        AND (:without IS NULL OR NOT EXISTS (
            SELECT 1 FROM json_each(:without) WHERE inside(file_path, value)
        ))
    ORDER BY last_active DESC
    LIMIT :limit
"""


RANKED_SQL = """
    SELECT session_id, MIN(rank) as best_rank
    FROM messages
    WHERE messages MATCH :query
        AND (:only_role IS NULL OR role = :only_role)
        AND (:skip_role IS NULL OR role != :skip_role)
    GROUP BY session_id
    ORDER BY best_rank
    LIMIT :limit
"""


FILTERED_RANKED_SQL = """
    SELECT session_id, MIN(rank) as best_rank
    FROM messages
    WHERE messages MATCH :query
        AND (:only_role IS NULL OR role = :only_role)
        AND (:skip_role IS NULL OR role != :skip_role)
        AND session_id IN (
            SELECT session_id FROM sessions
            WHERE (:project IS NULL OR inside(project, :project))
                AND (:cutoff IS NULL OR last_active >= :cutoff)
                AND (:source IS NULL OR source = :source)
                AND (:without IS NULL OR NOT EXISTS (
                    SELECT 1 FROM json_each(:without) WHERE inside(file_path, value)
                ))
        )
    GROUP BY session_id
    ORDER BY best_rank
    LIMIT :limit
"""


EXCERPT_SQL = """
    SELECT role, snippet(messages, -1, '**', '**', '...', 20) FROM messages
    WHERE messages MATCH :query AND session_id = :session_id
        AND (:only_role IS NULL OR role = :only_role)
        AND (:skip_role IS NULL OR role != :skip_role)
    LIMIT 1
"""


def inside(path: str | None, folder: str) -> bool:
    return path is not None and (
        path == folder or path.startswith((f"{folder}/", f"{folder}\\"))
    )


def fetch_scoped(
    conn: sqlite3.Connection, sql: str, params: Mapping[str, SqlValue]
) -> list[Row]:
    conn.create_function("inside", 2, inside, deterministic=True)
    return fetch_all(conn, sql, params)


def check_query(query: str) -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE VIRTUAL TABLE messages USING fts5(text)")
        try:
            _ = fetch_all(
                conn,
                "SELECT 1 FROM messages WHERE messages MATCH ?",
                (fts_query(query),),
            )
        except sqlite3.OperationalError as error:
            raise QueryError(str(error).removeprefix(FTS_ERROR)) from error


def list_sessions(conn: sqlite3.Connection, scope: Scope) -> list[Result]:
    params = {**scope_params(scope), "limit": scope.limit}
    return [
        Result(
            sql_text(session_id),
            sql_text(source),
            sql_text(file_path),
            sql_text(project),
            sql_text(slug),
            sql_int(timestamp),
            "",
            0.0,
        )
        for session_id, source, file_path, project, slug, timestamp in fetch_scoped(
            conn, LIST_SQL, params
        )
    ]


RECENCY_HALF_LIFE_DAYS = 30


RECENCY_WEIGHT = 0.2


def blended_rank(rank: float, timestamp: int, now_ms: float) -> float:
    if timestamp != 0:
        age_days = max((now_ms - timestamp) / MS_PER_DAY, 0)
        recency_boost = math.exp(-0.693 * age_days / RECENCY_HALF_LIFE_DAYS)
    else:
        recency_boost = 0.0
    return rank * (1 + RECENCY_WEIGHT * recency_boost)


def search(conn: sqlite3.Connection, query: str, scope: Scope) -> list[Result]:
    query = fts_query(query)
    filters = scope_params(scope)
    filtered = any(value is not None for value in filters.values())
    roles = role_params(scope.tools)
    params = {**filters, **roles, "query": query, "limit": scope.limit * 3}

    ranked = fetch_scoped(conn, FILTERED_RANKED_SQL if filtered else RANKED_SQL, params)

    results: list[Result] = []
    now_ms = time.time() * 1000
    for session_id_value, rank in ranked:
        session_id = sql_text(session_id_value)
        meta = fetch_one(
            conn,
            "SELECT source, file_path, project, slug, last_active FROM sessions WHERE session_id = ?",
            (session_id,),
        )
        if meta is None:
            continue
        source, file_path, project, slug, timestamp = meta
        results.append(
            Result(
                session_id,
                sql_text(source),
                sql_text(file_path),
                sql_text(project),
                sql_text(slug),
                sql_int(timestamp),
                "",
                blended_rank(sql_float(rank), sql_int(timestamp), now_ms),
            )
        )

    results.sort(key=lambda result: result.rank)

    return [
        result._replace(excerpt=excerpt_for(conn, query, result.session_id, roles))
        for result in results[: scope.limit]
    ]


def excerpt_for(
    conn: sqlite3.Connection, query: str, session_id: str, roles: Mapping[str, SqlValue]
) -> str:
    row = fetch_one(
        conn, EXCERPT_SQL, {**roles, "query": query, "session_id": session_id}
    )
    if row is None:
        return ""
    role, snippet = sql_text(row[0]), rejoined(sql_text(row[1]))
    return f"[{TOOL_ROLE}] {snippet}" if role == TOOL_ROLE else snippet
