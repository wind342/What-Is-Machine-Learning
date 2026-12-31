"""Independent evaluator of the extracted Boolean polynomials. Standard library only."""
from pathlib import Path
import json
import sys


def evaluate(word, formula):
    """Bit j of word corresponds to input position j, counting from the left at zero."""
    z = word ^ 65535
    answer = 0
    for j in range(16):
        local = ((z >> j) | (z << (16-j))) & 65535
        bit = sum((local & mask) == mask for mask in formula["shared"]) & 1
        answer |= bit << j
    for j, mask in formula["extra"]:
        if z & mask == mask:
            answer ^= 1 << j
    return answer


if __name__ == "__main__":
    text = sys.argv[1] if len(sys.argv) > 1 else "0"*16
    if len(text) != 16 or not set(text) <= {"0", "1"}:
        raise ValueError("Expected 16 bits")
    formulas = json.loads(Path(__file__).with_name("compact.json").read_text())
    for case, formula in formulas.items():
        print(case, format(evaluate(int(text[::-1], 2), formula), "016b")[::-1])
