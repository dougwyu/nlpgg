"""Syntax-check Wolfram Language source with the Mathics parser (no evaluation)."""
from mathics.core.parser.parser import Parser
from mathics.core.parser.feed import MathicsMultiLineFeeder


def parse_all(code, name="cell"):
    f = MathicsMultiLineFeeder(code, name)
    p = Parser()
    out = []
    guard = 0
    while not f.empty() and guard < 100000:
        guard += 1
        e = p.parse(f)
        if e is not None:
            out.append(e)
    return out
