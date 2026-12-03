"""Write tabulated results as CSV (machine-readable) and LaTeX (for the report)."""

import csv


def write_csv(path, header, rows):
    """Write ``rows`` (sequence of sequences) with a header line to ``path``."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {path}")


def _fmt(x):
    """Format a table entry: floats in short scientific notation."""
    if isinstance(x, float):
        return f"{x:.2e}"
    return str(x)


def write_latex(path, header, rows, caption="", label=""):
    """Write a booktabs LaTeX table, ready to ``\\input`` in the report.

    Parameters
    ----------
    path : pathlib.Path or str
    header : sequence of str
    rows : sequence of sequences
    caption, label : str
        Optional caption and label for the table environment.
    """
    cols = "l" * len(header)
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        rf"\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(_fmt(x) for x in row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    if caption:
        lines.append(rf"\caption{{{caption}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  wrote {path}")
