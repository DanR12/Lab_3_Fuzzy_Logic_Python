from typing import Dict
import numpy as np
from src.fuzzy_mf import MembershipFunction


class FuzzySet:
    """Нечітка множина (лінгвістичний терм) із заданою функцією належності."""

    def __init__(self, name: str, mf: MembershipFunction) -> None:
        self.name = name
        self.mf = mf

    def get_membership(self, x: float) -> float:
        return self.mf.evaluate(x)

    def get_membership_array(self, xs: np.ndarray) -> np.ndarray:
        return self.mf.evaluate_array(xs)


class LinguisticVariable:
    """Лінгвістична змінна (N, T, X, G, M)."""

    def __init__(self, name: str, min_val: float, max_val: float) -> None:
        self.name = name
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.terms: Dict[str, FuzzySet] = {}

    def add_term(self, name: str, mf: MembershipFunction) -> None:
        self.terms[name] = FuzzySet(name, mf)

    def fuzzify(self, x: float) -> Dict[str, float]:
        """Виконує фазифікацію чіткого вхідного значення x по всіх термах."""
        clipped_x = max(self.min_val, min(self.max_val, float(x)))
        return {name: fset.get_membership(clipped_x) for name, fset in self.terms.items()}
