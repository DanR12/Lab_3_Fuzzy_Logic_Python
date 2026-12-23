from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from src.fuzzy_rules import RuleBase
from src.fuzzy_set import LinguisticVariable


@dataclass
class InferenceResult:
    """Результат виконання алгоритму нечіткого виводу."""
    algorithm: str
    crisp_output: float
    active_rules_count: int
    fired_rules: List[Tuple[int, str, float]]
    execution_time_ms: float = 0.0
    peak_memory_kb: float = 0.0


class MamdaniEngine:
    """
    Двигун нечіткого виводу Мамдані (Mamdani Inference):
      1. Фазифікація входів
      2. Агрегування умов (Min t-norm)
      3. Імплікація (Min clipping) та Акумуляція висновків (Max s-norm)
      4. Дефазифікація методом Центру Ваги (Centroid / CoG)
    """

    def __init__(
        self,
        temp_var: LinguisticVariable,
        battery_var: LinguisticVariable,
        output_var: LinguisticVariable,
        rule_base: RuleBase,
        resolution: int = 701,
    ) -> None:
        self.temp_var = temp_var
        self.battery_var = battery_var
        self.output_var = output_var
        self.rule_base = rule_base
        self.y_grid = np.linspace(output_var.min_val, output_var.max_val, resolution)
        # Попередньо обчислюємо профілі вихідних функцій належності на сітці y_grid
        self._term_profiles: Dict[str, np.ndarray] = {
            name: fset.get_membership_array(self.y_grid)
            for name, fset in output_var.terms.items()
        }

    def infer(self, temp_val: float, battery_val: float) -> InferenceResult:
        temp_mems = self.temp_var.fuzzify(temp_val)
        batt_mems = self.battery_var.fuzzify(battery_val)

        aggregated_mf = np.zeros_like(self.y_grid)
        fired_rules: List[Tuple[int, str, float]] = []

        for rule in self.rule_base:
            w_temp = temp_mems.get(rule.temp_term, 0.0)
            w_batt = batt_mems.get(rule.battery_term, 0.0)
            weight = min(w_temp, w_batt)  # Min t-norm

            if weight > 0.0:
                fired_rules.append((rule.rule_id, f"{rule.temp_term} & {rule.battery_term} -> {rule.output_term}", round(weight, 4)))
                clipped = np.minimum(weight, self._term_profiles[rule.output_term])
                aggregated_mf = np.maximum(aggregated_mf, clipped)  # Max s-norm

        area = float(np.trapezoid(aggregated_mf, self.y_grid)) if hasattr(np, "trapezoid") else float(np.trapz(aggregated_mf, self.y_grid))
        if area > 1e-12:
            numerator = float(np.trapezoid(self.y_grid * aggregated_mf, self.y_grid)) if hasattr(np, "trapezoid") else float(np.trapz(self.y_grid * aggregated_mf, self.y_grid))
            crisp_y = numerator / area
        else:
            crisp_y = 0.5 * (self.output_var.min_val + self.output_var.max_val)

        return InferenceResult(
            algorithm="Mamdani Inference",
            crisp_output=round(crisp_y, 4),
            active_rules_count=len(fired_rules),
            fired_rules=fired_rules,
        )


class SugenoEngine:
    """
    Двигун нечіткого виводу Такагі-Сугено-Канга першого порядку (TSK Inference):
      1. Фазифікація входів
      2. Агрегування ваг активації правил w_i = min(μ_A(T), μ_B(B))
      3. Обчислення лінійних функцій висновків y_i = a_i*T + b_i*B + c_i
      4. Зважене середнє y* = sum(w_i * y_i) / sum(w_i)
    """

    def __init__(
        self,
        temp_var: LinguisticVariable,
        battery_var: LinguisticVariable,
        output_var: LinguisticVariable,
        rule_base: RuleBase,
    ) -> None:
        self.temp_var = temp_var
        self.battery_var = battery_var
        self.output_var = output_var
        self.rule_base = rule_base

    def infer(self, temp_val: float, battery_val: float) -> InferenceResult:
        temp_mems = self.temp_var.fuzzify(temp_val)
        batt_mems = self.battery_var.fuzzify(battery_val)

        weighted_sum = 0.0
        weight_total = 0.0
        fired_rules: List[Tuple[int, str, float]] = []

        for rule in self.rule_base:
            w_temp = temp_mems.get(rule.temp_term, 0.0)
            w_batt = batt_mems.get(rule.battery_term, 0.0)
            weight = min(w_temp, w_batt)

            if weight > 0.0:
                y_i = rule.evaluate_tsk_consequent(
                    temp_val,
                    battery_val,
                    self.output_var.min_val,
                    self.output_var.max_val,
                )
                weighted_sum += weight * y_i
                weight_total += weight
                fired_rules.append(
                    (rule.rule_id, f"{rule.temp_term} & {rule.battery_term} -> y={y_i:.4f}", round(weight, 4))
                )

        if weight_total > 1e-12:
            crisp_y = weighted_sum / weight_total
        else:
            crisp_y = 0.5 * (self.output_var.min_val + self.output_var.max_val)

        return InferenceResult(
            algorithm="Takagi-Sugeno (TSK)",
            crisp_output=round(crisp_y, 4),
            active_rules_count=len(fired_rules),
            fired_rules=fired_rules,
        )
