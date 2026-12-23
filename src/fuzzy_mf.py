from abc import ABC, abstractmethod
import numpy as np


class MembershipFunction(ABC):
    """Абстрактний базовий клас функції належності нечіткої множини."""

    @abstractmethod
    def evaluate(self, x: float) -> float:
        """Обчислює ступінь належності μ(x) ∈ [0, 1] для скалярного значення x."""

    def evaluate_array(self, xs: np.ndarray) -> np.ndarray:
        """Векторизоване обчислення ступеня належності для масиву значень."""
        return np.array([self.evaluate(float(val)) for val in xs], dtype=float)


class TriangularMF(MembershipFunction):
    """Трикутна функція належності (a, b, c)."""

    def __init__(self, a: float, b: float, c: float) -> None:
        if not (a <= b <= c):
            raise ValueError(f"Некоректні параметри TriangularMF: ({a}, {b}, {c})")
        self.a = float(a)
        self.b = float(b)
        self.c = float(c)

    def evaluate(self, x: float) -> float:
        if x <= self.a or x >= self.c:
            return 0.0
        if x == self.b:
            return 1.0
        if x < self.b:
            return (x - self.a) / (self.b - self.a) if self.b != self.a else 1.0
        return (self.c - x) / (self.c - self.b) if self.c != self.b else 1.0

    def evaluate_array(self, xs: np.ndarray) -> np.ndarray:
        res = np.zeros_like(xs, dtype=float)
        if self.b > self.a:
            left = (xs > self.a) & (xs < self.b)
            res[left] = (xs[left] - self.a) / (self.b - self.a)
        if self.c > self.b:
            right = (xs > self.b) & (xs < self.c)
            res[right] = (self.c - xs[right]) / (self.c - self.b)
        res[xs == self.b] = 1.0
        return res


class TrapezoidalMF(MembershipFunction):
    """Трапецієподібна функція належності (a, b, c, d)."""

    def __init__(self, a: float, b: float, c: float, d: float) -> None:
        if not (a <= b <= c <= d):
            raise ValueError(f"Некоректні параметри TrapezoidalMF: ({a}, {b}, {c}, {d})")
        self.a = float(a)
        self.b = float(b)
        self.c = float(c)
        self.d = float(d)

    def evaluate(self, x: float) -> float:
        if x <= self.a or x >= self.d:
            return 0.0
        if self.b <= x <= self.c:
            return 1.0
        if x < self.b:
            return (x - self.a) / (self.b - self.a) if self.b != self.a else 1.0
        return (self.d - x) / (self.d - self.c) if self.d != self.c else 1.0

    def evaluate_array(self, xs: np.ndarray) -> np.ndarray:
        res = np.zeros_like(xs, dtype=float)
        if self.b > self.a:
            left = (xs > self.a) & (xs < self.b)
            res[left] = (xs[left] - self.a) / (self.b - self.a)
        plateau = (xs >= self.b) & (xs <= self.c)
        res[plateau] = 1.0
        if self.d > self.c:
            right = (xs > self.c) & (xs < self.d)
            res[right] = (self.d - xs[right]) / (self.d - self.c)
        return res
