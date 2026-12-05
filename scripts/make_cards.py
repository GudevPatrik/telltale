"""Generate counterbalanced TRUTH/LIE instruction cards for one participant.

    python scripts/make_cards.py --alias p017 --seed 17 > cards_p017.csv
"""

from __future__ import annotations

import argparse
import csv
import random
import sys

PARADIGMS = ["autobiographical", "envelope", "opinion"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--per-paradigm", type=int, default=8)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = []
    for p in PARADIGMS:
        cards = ["TRUTH", "LIE"] * (a.per_paradigm // 2)
        rng.shuffle(cards)
        rows += [{"paradigm": p, "card": c, "prepared": rng.random() < 0.5} for c in cards]
    order = list(range(len(rows)))
    rng.shuffle(order)  # interleave paradigms
    w = csv.DictWriter(sys.stdout, fieldnames=["alias", "answer_id", "paradigm", "card", "prepared"])
    w.writeheader()
    for i, k in enumerate(order):
        w.writerow({"alias": a.alias, "answer_id": f"a{i:02d}", **rows[k]})


if __name__ == "__main__":
    main()
