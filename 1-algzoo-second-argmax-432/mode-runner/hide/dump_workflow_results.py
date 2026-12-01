"""Dump the results of a workflow's agents from its journal into notes/<label>.md (one file per agent).

Usage:  python -B dump_workflow_results.py <path to journal.jsonl>
Readers return {statements: [...], summary}; the other agents return text.
"""
import json
import sys
from pathlib import Path

NOTES = Path(__file__).resolve().parent / "notes"
NOTES.mkdir(exist_ok=True)
label, done = {}, []
for line in open(sys.argv[1], encoding="utf-8"):
    e = json.loads(line)
    if e.get("type") == "started":
        label[e["agentId"]] = e["label"]
    elif e.get("type") == "result" and e.get("result"):
        name, r = label[e["agentId"]].replace(":", "_"), e["result"]
        r = r.get("text", r) if isinstance(r, dict) and "statements" not in r else r
        if isinstance(r, dict):
            out = [f"# {name}\n", "## Summary\n", r["summary"], "\n## Statements\n"]
            for i, s in enumerate(r["statements"], 1):
                out += [f"### {i}. {s['source']} ({s['where']})\n", s["claim"] + "\n"]
                out += [f"- **{key}:** {s[key]}" for key in ("numbers", "basis", "status") if s.get(key)]
                out.append("")
            r = "\n".join(out)
        (NOTES / f"{name}.md").write_text(str(r), encoding="utf-8")
        done.append(name)
print("written to", NOTES, ":", done)
