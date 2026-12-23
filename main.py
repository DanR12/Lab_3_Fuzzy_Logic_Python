import ast
from pathlib import Path
import time
import tracemalloc
import pandas as pd
from src.fuzzy_engine import InferenceResult, MamdaniEngine, SugenoEngine
from src.fuzzy_mf import TrapezoidalMF, TriangularMF
from src.fuzzy_rules import FuzzyRule, RuleBase
from src.fuzzy_set import LinguisticVariable

try:
    import yaml
except ImportError:
    yaml = None


def _parse_scalar(val: str):
    val = val.strip()
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        return ast.literal_eval(val)
    if val.startswith("{") and val.endswith("}"):
        # Convert simple inline YAML mapping {type: "trapezoidal", params: [...]}
        inner = val[1:-1].strip()
        out = {}
        parts = []
        depth = 0
        buf = []
        for ch in inner:
            if ch in "[{(":
                depth += 1
            elif ch in "]})":
                depth -= 1
            if ch == "," and depth == 0:
                parts.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
        if buf:
            parts.append("".join(buf))
        for part in parts:
            k, _, v = part.partition(":")
            out[k.strip()] = _parse_scalar(v)
        return out
    try:
        if "." in val:
            return float(val)
        return int(val)
    except ValueError:
        return val


def _parse_rules_yaml(text: str) -> dict:
    """Резервний парсер конфігурації правил на випадок відсутності PyYAML."""
    root: dict = {}
    stack: list[tuple[int, object]] = [(-1, root)]
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if stripped.startswith("- "):
            item_val = _parse_scalar(stripped[2:])
            if isinstance(parent, list):
                parent.append(item_val)
        else:
            key, _, val = stripped.partition(":")
            key = key.strip()
            val = val.strip()
            if not val:
                container = [] if key == "rules" else {}
                if isinstance(parent, dict):
                    parent[key] = container
                stack.append((indent, container))
            else:
                if isinstance(parent, dict):
                    parent[key] = _parse_scalar(val)
    return root


def _build_mf(spec: dict):
    mf_type = spec["type"].lower()
    p = spec["params"]
    if mf_type == "triangular":
        return TriangularMF(p[0], p[1], p[2])
    if mf_type == "trapezoidal":
        return TrapezoidalMF(p[0], p[1], p[2], p[3])
    raise ValueError(f"Невідомий тип функції належності: {mf_type}")


def build_dvfs_controller(base_dir: Path):
    """Ініціалізує лінгвістичні змінні та базу правил із конфігурації."""
    cfg_path = base_dir / "config" / "rules_config.yaml"
    raw_text = cfg_path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(raw_text) if yaml is not None else _parse_rules_yaml(raw_text)

    vars_cfg = cfg["variables"]
    ling_vars = {}
    for var_name, vdata in vars_cfg.items():
        lv = LinguisticVariable(var_name, vdata["min"], vdata["max"])
        for term_name, mf_spec in vdata["terms"].items():
            lv.add_term(term_name, _build_mf(mf_spec))
        ling_vars[var_name] = lv

    rules = [
        FuzzyRule(
            rule_id=idx,
            temp_term=r[0],
            battery_term=r[1],
            output_term=r[2],
            tsk_coeffs=(float(r[3][0]), float(r[3][1]), float(r[3][2])),
        )
        for idx, r in enumerate(cfg["rules"], start=1)
    ]
    rule_base = RuleBase(rules)
    return cfg, ling_vars["Temp"], ling_vars["Battery"], ling_vars["FreqRatio"], rule_base


def measure_inference(engine, temp_val: float, battery_val: float) -> InferenceResult:
    """Вимірює точний час виводу (time.perf_counter) та пікову пам'ять (tracemalloc)."""
    tracemalloc.start()
    start_t = time.perf_counter()
    try:
        res = engine.infer(temp_val, battery_val)
        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        _, peak_mem = tracemalloc.get_traced_memory()
        res.execution_time_ms = round(elapsed_ms, 4)
        res.peak_memory_kb = round(peak_mem / 1024.0, 2)
        return res
    finally:
        tracemalloc.stop()


def main() -> None:
    print("=" * 94)
    print("  ЛАБОРАТОРНА РОБОТА №3 (ВАРІАНТ 3): НЕЧІТКИЙ КОНТРОЛЕР DVFS ДЛЯ SoC")
    print("=" * 94 + "\n")

    base_dir = Path(__file__).resolve().parent
    cfg, temp_var, batt_var, freq_var, rule_base = build_dvfs_controller(base_dir)

    mamdani = MamdaniEngine(temp_var, batt_var, freq_var, rule_base)
    sugeno = SugenoEngine(temp_var, batt_var, freq_var, rule_base)

    # 1. Основний тестовий кейс
    t_in = float(cfg["controller"]["primary_test_case"]["temp_c"])
    b_in = float(cfg["controller"]["primary_test_case"]["battery_pct"])

    res_mam = measure_inference(mamdani, t_in, b_in)
    res_sug = measure_inference(sugeno, t_in, b_in)

    print(f"Вхідні дані (основний тест-кейс): Temp = {t_in:.1f} °C, Battery = {b_in:.1f} %\n")
    print("Ступені належності входів:")
    print("  Temp   :", {k: round(v, 4) for k, v in temp_var.fuzzify(t_in).items() if v > 0})
    print("  Battery:", {k: round(v, 4) for k, v in batt_var.fuzzify(b_in).items() if v > 0})
    print()

    df_primary = pd.DataFrame(
        [
            {
                "Алгоритм виводу": res_mam.algorithm,
                "FreqRatio (0.3..1.0)": f"{res_mam.crisp_output:.4f}",
                "Частота SoC (%)": f"{res_mam.crisp_output * 100:.2f}%",
                "Активні правила": res_mam.active_rules_count,
                "Час виводу (мс)": f"{res_mam.execution_time_ms:.4f} мс",
                "Пам'ять (КБ)": f"{res_mam.peak_memory_kb:.2f} КБ",
            },
            {
                "Алгоритм виводу": res_sug.algorithm,
                "FreqRatio (0.3..1.0)": f"{res_sug.crisp_output:.4f}",
                "Частота SoC (%)": f"{res_sug.crisp_output * 100:.2f}%",
                "Активні правила": res_sug.active_rules_count,
                "Час виводу (мс)": f"{res_sug.execution_time_ms:.4f} мс",
                "Пам'ять (КБ)": f"{res_sug.peak_memory_kb:.2f} КБ",
            },
        ]
    )
    print(df_primary.to_string(index=False))

    print("\nАктивовані правила (Mamdani):")
    for r_id, desc, w in res_mam.fired_rules:
        print(f"  R{r_id:02d}: {desc} (w = {w:.4f})")

    # 2. Додаткова перевірка на 5 характерних режимах роботи SoC
    print("\n" + "-" * 94)
    print("  ПОРІВНЯННЯ РЕЖИМІВ РОБОТИ КОНТРОЛЕРА DVFS НА РІЗНИХ ВХІДНИХ СТАНАХ")
    print("-" * 94)
    scenarios = [
        ("Холодний старт, повний заряд", 45.0, 92.0),
        ("Оптимальне навантаження", 65.0, 62.0),
        ("Підвищена температура, низький заряд", 82.0, 28.0),
        ("Висока температура, критична батарея", 88.0, 10.0),
        ("Термічний перегрів кристала SoC", 95.0, 75.0),
    ]
    rows = []
    for label, tv, bv in scenarios:
        rm = mamdani.infer(tv, bv)
        rs = sugeno.infer(tv, bv)
        rows.append(
            {
                "Сценарій роботи": label,
                "Temp (°C)": tv,
                "Battery (%)": bv,
                "Mamdani FreqRatio": f"{rm.crisp_output:.4f}",
                "Sugeno FreqRatio": f"{rs.crisp_output:.4f}",
                "Різниця |Δ|": f"{abs(rm.crisp_output - rs.crisp_output):.4f}",
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n[УСПІШНО] Моделювання нечіткого контролера DVFS завершено.")


if __name__ == "__main__":
    main()
