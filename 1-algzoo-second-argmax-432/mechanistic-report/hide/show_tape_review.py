"""Print the issues of one review of tape_v2.md compactly.
Usage: python -B show_tape_review.py <journal.jsonl> <role> <severities, comma separated> [max chars per field]"""
import json, sys
J, role, sev = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
n = int(sys.argv[4]) if len(sys.argv) > 4 else 600
labels = {}
for line in open(J, encoding="utf-8"):
    try:
        d = json.loads(line)
    except Exception:
        continue
    if d.get("type") == "started":
        labels[d["agentId"]] = d.get("label", "").split(":")[-1]
    if d.get("type") == "result" and labels.get(d.get("agentId")) == role:
        for k, i in enumerate(d["result"].get("issues", [])):
            if i.get("severity") in sev:
                print(f"\n({k}) [{i['severity']}] Q: {str(i.get('quote'))[:150]}\n   P: {str(i.get('problem'))[:n]}\n   F: {str(i.get('fix'))[:n]}")
