"""Dump the three reviews of tape_v2.md (workflow "tape-v2-review") into notes/trev_<role>.md.
Usage: python -B hide/dump_tape_review.py <journal.jsonl> [--print major,moderate]"""
import json, sys, pathlib

J = pathlib.Path(sys.argv[1])
NOTES = pathlib.Path(__file__).resolve().parent / "notes"
show = sys.argv[3].split(",") if len(sys.argv) > 3 else []
labels = {}
for line in open(J, encoding="utf-8"):
    try:
        d = json.loads(line)
    except Exception:
        continue
    if d.get("type") == "started":
        labels[d["agentId"]] = d.get("label", "").split(":")[-1]
    if d.get("type") != "result" or not isinstance(d.get("result"), dict):
        continue
    r, role = d["result"], labels.get(d["agentId"], "unknown")
    order = {"major": 0, "moderate": 1, "minor": 2}
    issues = sorted(r.get("issues", []), key=lambda i: order.get(i.get("severity"), 3))
    out = [f"# Review of tape_v2.md: {role}\n", "## Summary\n", r.get("summary", ""), f"\n## Issues ({len(issues)})\n"]
    for i in issues:
        out += [f"### [{i.get('severity')}] {str(i.get('quote'))[:160]}\n", "- quote: " + str(i.get("quote")), "- problem: " + str(i.get("problem")),
                "- fix: " + str(i.get("fix")), "- source: " + str(i.get("source")), ""]
    out += ["## Survived\n"] + ["- " + str(s) for s in r.get("survived", [])] + ["", "## Files\n"] + ["- " + str(s) for s in r.get("files", [])]
    (NOTES / f"trev_{role}.md").write_text("\n".join(out), encoding="utf-8")
    print(f"\n################ {role}: {len(issues)} issues", {k: sum(i.get('severity') == k for i in issues) for k in order})
    for i in issues:
        if i.get("severity") in show:
            print(f"\n[{i.get('severity')}] QUOTE: {str(i.get('quote'))[:200]}\n  PROBLEM: {i.get('problem')}\n  FIX: {i.get('fix')}")
