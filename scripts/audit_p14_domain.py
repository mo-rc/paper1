"""Reproduce the *proposed* P14 domain by independent integer arithmetic.

No loading, resistance, physical feasibility or standard compliance is inferred.
"""

from collections import Counter
import json


def inventory():
    counts = Counter()
    for h in range(300, 901, 10):
        for b in range(150, 451, 10):
            if h < b or h * 10 >= b * 31:
                continue
            for tw in range(6, 21):
                for tf in range(8, 41):
                    counts['geometry'] += 1
                    fy = 355 if max(tw, tf) <= 16 else 345
                    hw = h - 2 * tf
                    if (b - tw) ** 2 * fy > (28 * tf) ** 2 * 235 or hw**2 * fy > (124 * tw) ** 2 * 235:
                        counts['class4'] += 1
                        continue
                    counts['class1_to_3'] += 1
                    # eta=1 is a candidate assumption only. All terms are positive.
                    if hw**2 * fy > (72 * tw) ** 2 * 235:
                        counts['outside_candidate_domain'] += 1
                    else:
                        counts['inside_candidate_domain'] += 1
    return dict(counts)


if __name__ == '__main__':
    print(json.dumps(dict(counts=inventory(), eta_assumed=1, engineering_approved=False), indent=2))
