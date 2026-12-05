"""Точные парные тесты, использованные в исследовании."""
from collections import Counter

def exact_p(first, second):
    """Двусторонний точный биномиальный тест при вероятности 1/2."""
    n = first + second
    coefficient = tail = 1
    for j in range(1, min(first, second) + 1):
        coefficient = coefficient * (n - j + 1) // j
        tail += coefficient
    return min(1.0, 2 * tail / (2 ** n))

def clustered_p(differences):
    """Меняем условия местами сразу для всех языковых версий одной задачи."""
    distribution = Counter({0: 1})
    for delta in differences:
        if delta:
            updated = Counter()
            for score, count in distribution.items():
                updated[score + delta] += count
                updated[score - delta] += count
            distribution = updated
    observed = abs(sum(differences))
    return sum(count for score, count in distribution.items() if abs(score) >= observed) / sum(distribution.values())
