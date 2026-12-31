from __future__ import annotations

import re

OPERATORS = {"AND", "OR", "NOT"}
UNSPACED = "\u3005-\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff66-\uff9f\U00020000-\U0003ffff"
UNSPACED_CHARACTER = re.compile(f"([{UNSPACED}])")
SPACE_BETWEEN = re.compile(f"(?<=[{UNSPACED}]) +(?=(?:\\*\\*)?[{UNSPACED}])")
PLAIN_WORD = re.compile(r"\w+\*?")


def spaced(text: str) -> str:
    if text.isascii() or UNSPACED_CHARACTER.search(text) is None:
        return ""
    return UNSPACED_CHARACTER.sub(r" \1 ", text)


def rejoined(text: str) -> str:
    return SPACE_BETWEEN.sub("", text)


def phrase(text: str) -> str:
    apart = spaced(text)
    return f'"{text if apart == "" else " ".join(apart.split())}"'


def operand(term: str) -> str:
    if term in OPERATORS:
        return term
    if PLAIN_WORD.fullmatch(term) is None:
        return phrase(term)
    if spaced(term) == "":
        return term
    return phrase(term.removesuffix("*")) + ("*" if term.endswith("*") else "")


def split_parentheses(term: str) -> list[str]:
    inside = term.lstrip("(")
    word = inside.rstrip(")")
    closing = len(inside) - len(word)
    own = min(closing, max(0, word.count("(") - word.count(")")))
    return [
        *"(" * (len(term) - len(inside)),
        *([] if word == "" else [operand(word + ")" * own)]),
        *")" * (closing - own),
    ]


def balanced(pieces: list[str]) -> bool:
    depth = 0
    for piece in pieces:
        depth += (piece == "(") - (piece == ")")
        if depth < 0:
            return False
    return depth == 0


def without_empty_groups(pieces: list[str]) -> list[str]:
    kept: list[str] = []
    for piece in pieces:
        if piece == ")" and kept[-1:] == ["("]:
            _ = kept.pop()
        else:
            kept.append(piece)
    return kept


def joined(pieces: list[str]) -> str:
    words: list[str] = []
    for piece in pieces:
        before = words[-1] if words != [] else "("
        ends = before != "(" and before not in OPERATORS
        starts = piece != ")" and piece not in OPERATORS
        if ends and starts and (before == ")" or piece == "("):
            words.append("AND")
        words.append(piece)
    return " ".join(words)


def fts_query(query: str) -> str:
    pieces: list[str] = []
    for position, segment in enumerate(query.split('"')):
        if position % 2 == 1:
            pieces.append(phrase(segment))
        else:
            for term in segment.split():
                pieces += split_parentheses(term)
    if not balanced(pieces):
        pieces = [piece for piece in pieces if piece not in {"(", ")"}]
    return joined(without_empty_groups(pieces))
