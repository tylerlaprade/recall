from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

OPERATORS = {"AND", "OR", "NOT"}
UNSPACED = "\u3005-\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff66-\uff9f\U00020000-\U0003ffff"
UNSPACED_CHARACTER = re.compile(f"([{UNSPACED}])")
APART = "\u200b"
ADVICE = "Put double quotes around a word to search for it as it is"
PLAIN_WORD = re.compile(r"\w+\*?")


class QueryError(Exception):
    pass


def spaced(text: str) -> str:
    if text.isascii() or UNSPACED_CHARACTER.search(text) is None:
        return ""
    return UNSPACED_CHARACTER.sub(rf"{APART}\1{APART}", text)


def rejoined(text: str) -> str:
    return text.replace(APART, "")


def has_word(text: str) -> bool:
    return any(character.isalnum() for character in text)


def phrase(text: str) -> str:
    apart = " ".join(UNSPACED_CHARACTER.sub(r" \1 ", text).split())
    return f'"{apart}"' if has_word(text) else ""


def operand(term: str) -> str:
    if term in OPERATORS or not has_word(term):
        return term if term in OPERATORS else ""
    if PLAIN_WORD.fullmatch(term) is not None and spaced(term) == "":
        return term
    word = term.removesuffix("*")
    return phrase(term) if word == term else f"{phrase(word)}*"


def pieces_of_term(term: str, opened_by_words: list[bool]) -> Iterator[str]:
    word = ""
    for character in term:
        if character == "(" and (word == "" or word in OPERATORS):
            opened_by_words.append(False)
            if word != "":
                yield word
            yield "("
            word = ""
        elif character == ")" and opened_by_words == []:
            raise QueryError(f"a closing parenthesis has no opening one. {ADVICE}")
        elif character == ")" and not opened_by_words.pop():
            if word != "":
                yield operand(word)
            yield ")"
            word = ""
        else:
            if character == "(":
                opened_by_words.append(True)
            word += character
    if word != "":
        yield operand(word)


def pieces_of(query: str) -> Iterator[str]:
    segments = query.split('"')
    if len(segments) % 2 == 0:
        raise QueryError("a double quote has no closing one")
    opened_by_words: list[bool] = []
    prefix = False
    for position, segment in enumerate(segments):
        if position % 2 == 1:
            quoted = phrase(segment)
            prefix = quoted != "" and segments[position + 1].startswith("*")
            yield f"{quoted}*" if prefix else quoted
        else:
            for term in segment.removeprefix("*" if prefix else "").split():
                yield from pieces_of_term(term, opened_by_words)
    if False in opened_by_words:
        raise QueryError(f"an opening parenthesis has no closing one. {ADVICE}")


def side_by_side(terms: list[str]) -> str:
    if len(terms) > 1 and any(term.startswith("(") for term in terms):
        return f"({' AND '.join(terms)})"
    return " ".join(terms)


def one_level(terms: list[str]) -> str:
    runs: list[list[str]] = [[]]
    operators = [""]
    for term in terms:
        if term in OPERATORS:
            operators.append(term)
            runs.append([])
        else:
            runs[-1].append(term)
    words: list[str] = []
    for operator, run in zip(operators, runs, strict=True):
        text = side_by_side([term for term in run if term != ""])
        if text == "" and run != []:
            continue
        if words != [] or operator == "NOT":
            words.append(operator)
        words.append(text)
    return " ".join(words)


def fts_query(query: str) -> str:
    levels: list[list[str]] = [[]]
    for piece in pieces_of(query):
        if piece == "(":
            levels.append([])
        elif piece == ")":
            group = one_level(levels.pop())
            levels[-1].append(f"({group})" if group != "" else "")
        else:
            levels[-1].append(piece)
    whole = one_level(levels[0])
    if whole == "" and query.strip() != "":
        raise QueryError("recall searches for letters and digits, and it has none")
    return whole
