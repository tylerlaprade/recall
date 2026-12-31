from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

OPERATORS = {"AND", "OR", "NOT"}
UNSPACED = "\u3005-\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff66-\uff9f\U00020000-\U0003ffff"
UNSPACED_CHARACTER = re.compile(f"([{UNSPACED}])")
APART = "\u200b"
PLAIN_WORD = re.compile(r"\w+\*?")


class QueryError(Exception):
    pass


def spaced(text: str) -> str:
    if text.isascii() or UNSPACED_CHARACTER.search(text) is None:
        return ""
    return UNSPACED_CHARACTER.sub(rf"{APART}\1{APART}", text)


def rejoined(text: str) -> str:
    return text.replace(APART, "")


def phrase(text: str) -> str:
    apart = " ".join(UNSPACED_CHARACTER.sub(r" \1 ", text).split())
    return f'"{apart}"'


def operand(term: str) -> str:
    if term in OPERATORS:
        return term
    if PLAIN_WORD.fullmatch(term) is not None and spaced(term) == "":
        return term
    word = term.removesuffix("*")
    return phrase(term) if word in {"", term} else f"{phrase(word)}*"


def pieces_of(query: str) -> Iterator[str]:
    opened_in_words = 0
    for position, segment in enumerate(query.split('"')):
        if position % 2 == 1:
            yield phrase(segment)
            continue
        for term in segment.split():
            inside = term.lstrip("(")
            word = inside.rstrip(")")
            closing = len(inside) - len(word)
            opened_in_words += max(0, word.count("(") - word.count(")"))
            own = min(closing, opened_in_words)
            opened_in_words -= own
            yield from "(" * (len(term) - len(inside))
            if word != "":
                yield operand(word + ")" * own)
            yield from ")" * (closing - own)


def side_by_side(terms: list[str]) -> str:
    if len(terms) > 1 and any(term.startswith("(") for term in terms):
        return f"({' AND '.join(terms)})"
    return " ".join(terms)


def one_level(terms: Iterable[str]) -> str:
    words: list[str] = []
    together: list[str] = []
    for term in terms:
        if term in OPERATORS:
            words += [side_by_side(together), term]
            together = []
        else:
            together.append(term)
    return " ".join([*words, side_by_side(together)]).strip()


def fts_query(query: str) -> str:
    levels: list[list[str]] = [[]]
    for piece in pieces_of(query):
        if piece == "(":
            levels.append([])
        elif piece != ")":
            levels[-1].append(piece)
        elif len(levels) == 1:
            raise QueryError("a closing parenthesis has no opening one")
        else:
            group = one_level(levels.pop())
            if group != "":
                levels[-1].append(f"({group})")
    if len(levels) > 1:
        raise QueryError("an opening parenthesis has no closing one")
    return one_level(levels[0])
