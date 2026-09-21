from radon.complexity import cc_visit
from radon.metrics import h_visit, mi_visit
from radon.raw import analyze


def analyze_python_code(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        code = file.read()

    raw = analyze(code)
    complexity = cc_visit(code)
    halstead = h_visit(code)
    maintainability = mi_visit(code, multi=True)

    max_complexity = 0
    total_complexity = 0

    if complexity:
        complexities = [
            item.complexity
            for item in complexity
        ]

        max_complexity = max(complexities)
        total_complexity = sum(complexities)

    h = halstead.total

    return {
        "loc": raw.loc,
        "sloc": raw.sloc,
        "lloc": raw.lloc,
        "comments": raw.comments,
        "blank_lines": raw.blank,
        "functions": len(complexity),
        "max_complexity": max_complexity,
        "total_complexity": total_complexity,
        "halstead_volume": h.volume,
        "halstead_difficulty": h.difficulty,
        "halstead_effort": h.effort,
        "halstead_bugs": h.bugs,
        "maintainability_index": maintainability
    }


if __name__ == "__main__":
    metrics = analyze_python_code(
        "src/code_analyzer.py"
    )

    print("\nCode Metrics")
    print("------------")

    for name, value in metrics.items():
        print(f"{name}: {value}")