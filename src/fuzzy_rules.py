from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class FuzzyRule:
    """
    Правило нечіткого виводу типу IF-THEN:
    ЯКЩО Temp є temp_term І Battery є battery_term ТОДІ
      - Mamdani: FreqRatio є output_term
      - TSK:     y_i = a * Temp + b * Battery + c
    """
    rule_id: int
    temp_term: str
    battery_term: str
    output_term: str
    tsk_coeffs: Tuple[float, float, float]  # (a, b, c)

    def evaluate_tsk_consequent(
        self, temp_val: float, battery_val: float, out_min: float = 0.30, out_max: float = 1.00
    ) -> float:
        a, b, c = self.tsk_coeffs
        raw_y = a * temp_val + b * battery_val + c
        return max(out_min, min(out_max, raw_y))

    def __str__(self) -> str:
        a, b, c = self.tsk_coeffs
        return (
            f"R{self.rule_id:02d}: IF Temp={self.temp_term} AND Battery={self.battery_term} "
            f"THEN FreqRatio={self.output_term} | y={a:+.4f}*T {b:+.4f}*B {c:+.3f}"
        )


class RuleBase:
    """База нечітких правил контролера."""

    def __init__(self, rules: List[FuzzyRule]) -> None:
        self.rules = rules

    def __len__(self) -> int:
        return len(self.rules)

    def __iter__(self):
        return iter(self.rules)
