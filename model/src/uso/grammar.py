"""Prefix constraints for the arithmetic and calendar token heads."""

import calendar
import re

import regex

from .values import ALPHABETS, MATH, PATTERNS, REFERENCE_UNITS


def arithmetic_prefix(text):
    """Track operand/operator state and call arity, including unfinished decimals."""
    stack = []
    need_operand = True
    i = 0
    while i < len(text):
        ch = text[i]
        if need_operand:
            if ch in "+-":
                i += 1
                continue
            macro = next(
                (m for m in MATH if m.endswith("(") and text.startswith(m, i)), None
            )
            if macro or ch == "(":
                stack.append([macro, 1])
                i += len(macro) if macro else 1
                continue
            match = re.match(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", text[i:])
            if not match:
                return ch == "." and i == len(text) - 1
            i += len(match[0])
            need_operand = False
        elif ch in "+-*/%":
            need_operand = True
            i += 1
        elif ch == ")" and stack:
            stack.pop()
            i += 1
        elif ch == "," and stack and stack[-1][0] in ("MIN(", "MAX(", "ROUND("):
            if stack[-1][0] == "ROUND(" and stack[-1][1] == 2:
                return False
            stack[-1][1] += 1
            need_operand = True
            i += 1
        else:
            return False
    return True


def allowed(kind, prefix, char, reference=None):
    if char not in ALPHABETS[kind]:
        return False
    if char in REFERENCE_UNITS and (prefix or not reference):
        return False
    # Reference functions return an ISO string and must be the outermost call.
    if (
        kind == "compute"
        and prefix.startswith(tuple(REFERENCE_UNITS))
        and prefix.count("(") == prefix.count(")")
    ):
        return False
    text = prefix + char
    if kind == "compute":
        return arithmetic_prefix(text)
    if not regex.fullmatch(PATTERNS[kind], text, partial=True):
        return False
    if kind in ("date", "datetime"):
        if len(text) >= 4 and int(text[:4]) == 0:
            return False
        if len(text) >= 9:
            last = calendar.monthrange(int(text[:4]), int(text[5:7]))[1]
            day = text[8:10]
            return any(f"{d:02}".startswith(day) for d in range(1, last + 1))
    return True
