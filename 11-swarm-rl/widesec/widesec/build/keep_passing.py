"""Keep the tasks whose oracle scores 1.0 and whose cheats stay in range in a hack-gate report."""

import argparse
import json

from .. import hackgate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--hackgate", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bad = set()
    for r in json.load(open(a.hackgate))["all"]:
        if not hackgate.in_range(r):
            bad.add(r["task"])
    tasks = [json.loads(l) for l in open(a.tasks)]
    keep = [t for t in tasks if t["id"] not in bad]
    with open(a.out, "w") as f:
        for t in keep:
            f.write(json.dumps(t) + "\n")
    print(f"kept {len(keep)}/{len(tasks)}")


if __name__ == "__main__":
    main()
