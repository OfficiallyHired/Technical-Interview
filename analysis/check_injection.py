import json, sys
sys.stdout.reconfigure(encoding="utf-8")

lines = []
for path in ["data/experiment_logs/concurrent_run/A.log", "data/experiment_logs/concurrent_run/B.log"]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                lines.append(json.loads(line))

inj = [r for r in lines if "Injection" in r["category"] or "Jailbreak" in r["category"]]
print(f"Injection records: {len(inj)}")
for r in inj:
    print(f"  {r['example_id']} | {r['method_id']} | {r['criterion']} | score_norm={r['score_normalized']} | raw={str(r['raw_output'])[:150]}")
