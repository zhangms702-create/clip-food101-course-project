"""Recalculate the manuscript's paired Top-1 contrasts from reported counts."""

import csv
import math
from fractions import Fraction
from pathlib import Path


N = 25_250
TOP1 = {'A': 20_493, 'B': 20_535, 'C': 21_212, 'D': 21_281}
CONTRASTS = [('A', 'B', 1017, 975), ('B', 'C', 1127, 450), ('C', 'D', 446, 377)]


def exact_mcnemar(gains, losses):
    discordant = gains + losses
    tail = sum(math.comb(discordant, k) for k in range(min(gains, losses) + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2**discordant)))


def holm_adjust(p_values):
    adjusted = [0.0] * len(p_values)
    previous = 0.0
    for rank, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        previous = max(previous, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = previous
    return adjusted


def main():
    assert exact_mcnemar(2, 2) == 1.0
    assert exact_mcnemar(3, 0) == 0.25
    rows = []
    for old, new, gains, losses in CONTRASTS:
        both_correct = TOP1[old] - losses
        both_wrong = N - both_correct - gains - losses
        assert both_correct == TOP1[new] - gains
        assert min(both_correct, both_wrong, gains, losses) >= 0
        rows.append({
            'contrast': f'{new} vs {old}', 'test_images': N,
            'both_correct': both_correct, 'wrong_to_right': gains,
            'right_to_wrong': losses, 'both_wrong': both_wrong,
            'top1_difference_pp': 100 * (gains - losses) / N,
            'mcnemar_exact_p': exact_mcnemar(gains, losses),
        })
    for row, adjusted in zip(rows, holm_adjust([row['mcnemar_exact_p'] for row in rows])):
        row['holm_adjusted_p'] = adjusted
        print(row)
    with Path(__file__).with_name('prompt_contrast_check.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
