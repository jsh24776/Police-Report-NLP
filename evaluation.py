import argparse
import json
import re
from typing import Dict, List


def count_sentences(text: str) -> int:
    # Simple sentence split heuristic
    parts = re.split(r"[.!?]+", text.strip())
    return len([p for p in parts if p.strip()])


def basic_quality_checks(item: Dict) -> Dict:
    summary = item.get("summary") or ""
    return {
        "has_summary": bool(summary.strip()),
        "summary_sentence_count": count_sentences(summary),
        "has_incident_type": bool(item.get("incident_type")),
        "has_date_time": bool(item.get("date_time")),
        "has_location": bool(item.get("location")),
        "has_parties": bool(item.get("involved_parties")),
        "has_outcome": bool(item.get("outcome")),
        "has_evidence": bool(item.get("evidence")),
    }


def evaluate_jsonl(path: str) -> List[Dict]:
    results = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            checks = basic_quality_checks(item)
            results.append({"checks": checks, "summary": item.get("summary", "")})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Basic quality checks for summaries")
    parser.add_argument("--input", required=True, help="Path to .jsonl output")
    args = parser.parse_args()

    results = evaluate_jsonl(args.input)

    total = len(results)
    if total == 0:
        print("No records found.")
        return

    def rate(key: str) -> float:
        return sum(1 for r in results if r["checks"][key]) / total

    print(f"Records: {total}")
    print(f"Has summary: {rate('has_summary'):.2%}")
    print(f"Has incident_type: {rate('has_incident_type'):.2%}")
    print(f"Has date_time: {rate('has_date_time'):.2%}")
    print(f"Has location: {rate('has_location'):.2%}")
    print(f"Has parties: {rate('has_parties'):.2%}")
    print(f"Has outcome: {rate('has_outcome'):.2%}")
    print(f"Has evidence: {rate('has_evidence'):.2%}")


if __name__ == "__main__":
    main()
