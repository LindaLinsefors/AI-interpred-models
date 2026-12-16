"""Writes table 1 of ../report.md as a colour-coded HTML table, neurons in the order of plots/weights_grouped.png
(comparators, pulse neurons, wave neurons).  Accuracy: red (low) to green (the untouched 0.953); negative share: white
(0) to purple (the largest).  Numbers from ../relu_identity.txt.   Run: python -B make_table.py
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "report.md"
ORDER = [1, 6, 7, 8, 4, 5, 9, 0, 2, 3, 10, 11, 12, 13, 14, 15]
GROUP = {**{n: "comparator" for n in (1, 6, 7, 8)}, **{n: "pulse" for n in (4, 5, 9)}}
acc, neg = {}, {}
for line in (HERE.parent / "relu_identity.txt").read_text(encoding="utf-8").splitlines():
    m = re.match(r"\s*(\d+)\s+\w+\s+([\d.]+)\s+[\d.]+\s+([\d.]+)", line)
    if m:
        acc[int(m[1])], neg[int(m[1])] = float(m[2]), float(m[3])
A = "a<sub>M</sub>"
ERR = {
    0: f"(20% of sequences) names the maximum (71%) or the third largest (20%). Error rate about 0.5 when {A} = 2–4, about 0.1 otherwise. Its pre-activation is negative at the last step in 99% of sequences with {A} = 2, and almost never at other ages.",
    2: "none: 0.02% of answers change, and as many are fixed as broken. It is negative mostly at the first step, or while every input so far is negative.",
    3: "(1.5%) the third largest (61%) or the maximum (30%); half are near ties.",
    5: "(42%) spread over all kinds: the maximum (39%), the third largest (26%), older inputs outside the top three (30%). No clear pattern by age.",
    10: f"(1.3%) the maximum (53%) or the third largest (42%); half are near ties. Mostly when {A} ≥ 6: negative at the last step in 95% of sequences with {A} = 6.",
    11: f"(0.7%) the third largest (67%) or the maximum (24%); two thirds are near ties. Mostly when {A} = 5–8: negative at the last step in 97% of sequences with {A} = 5.",
    12: "(0.2%) mostly the third largest (59%); 57% are near ties.",
    13: "(0.05%) mostly the third largest (62%).",
    14: "(0.7%) the third largest (68%) or the maximum (14%); 47% are near ties.",
    15: "(8.2%) the third largest (50%) or the maximum (35%); 34% are near ties. More often when the runner-up or the maximum is 7–8 steps old (up to 14% of sequences).",
}


def acc_colour(a):                      # red (0.08) -> yellow -> green (0.953)
    f = max(0.0, min(1.0, (a - 0.08) / (0.953 - 0.08)))
    r, g = (250, int(120 + 110 * f / 0.5)) if f < 0.5 else (int(250 - 100 * (f - 0.5) / 0.5), 230)
    return f"rgb({r},{min(g, 230)},150)"


def neg_colour(v):                      # white (0) -> purple (0.77)
    f = v / 0.77
    return f"rgb({int(255 - 95 * f)},{int(255 - 135 * f)},{int(255 - 40 * f)})"


rows = ["<!-- markdownlint-disable MD033 -->", "<table>",
        "<tr><th>neuron</th><th>group</th><th>accuracy</th><th>negative</th><th>type of error</th></tr>"]
for n in ORDER:
    rows.append(f"<tr><td>{n}</td><td>{GROUP.get(n, 'wave')}</td>"
                f"<td style=\"background:{acc_colour(acc[n])};color:#111\">{acc[n]:.3f}</td>"
                f"<td style=\"background:{neg_colour(neg[n])};color:#111\">{neg[n]:.0%}</td>"
                f"<td>{ERR.get(n, 'not catalogued (accuracy below 50%)')}</td></tr>")
rows += ["</table>", "<!-- markdownlint-enable MD033 -->"]
s = REPORT.read_text(encoding="utf-8")
i0 = s.index("| neuron | group | accuracy |") if "| neuron | group | accuracy |" in s else s.index("<!-- markdownlint-disable MD033 -->")
i1 = s.index("*Table 1.")
s = s[:i0] + "\n".join(rows) + "\n\n" + s[i1:]
s = s.replace("*Table 1. One neuron linearised at a time. In the last column",
              "*Table 1. One neuron linearised at a time, in the order of `plots/weights_grouped.png`. Colours: accuracy from red (lowest) to green (the untouched network's 0.953); negative from white (0) to purple (the largest, 77%). In the last column")
REPORT.write_text(s, encoding="utf-8")
print("ok")
