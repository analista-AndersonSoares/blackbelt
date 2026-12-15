"""Testes unitários de validação matemática do motor Six Sigma (Quality 4.0)."""

import unittest

import numpy as np
import pandas as pd

from src.six_sigma_stats import (
    analyze_doe_2k,
    calculate_capability,
    calculate_gage_rr,
    calculate_imr_chart,
    compare_groups_hypothesis,
    generate_drying_process_dataset,
)


class TestSixSigmaStats(unittest.TestCase):
    def test_capability_improvement_between_phases(self) -> None:
        df = generate_drying_process_dataset(seed=42)
        base = df[df["fase_dmaic"].str.startswith("1.")]["umidade_pct"]
        post = df[df["fase_dmaic"].str.startswith("2.")]["umidade_pct"]

        cap_before = calculate_capability(base, lsl=2.50, usl=4.50)
        cap_after = calculate_capability(post, lsl=2.50, usl=4.50)

        self.assertLess(cap_before.cpk, 1.00)
        self.assertGreater(cap_after.cpk, 1.33)
        self.assertLess(cap_after.ppm_total, cap_before.ppm_total)

    def test_gage_rr_approved_system(self) -> None:
        rng = np.random.default_rng(7)
        rows = []
        for p_idx, true_v in enumerate(np.linspace(10.0, 20.0, 6), start=1):
            for op in ["Op1", "Op2", "Op3"]:
                for _ in range(2):
                    rows.append({"peca": f"P{p_idx}", "operador": op, "medida": true_v + float(rng.normal(0, 0.05))})
        res = calculate_gage_rr(pd.DataFrame(rows))
        self.assertLess(res["pct_grr"], 10.0)
        self.assertGreaterEqual(res["ndc"], 5)

    def test_hypothesis_detects_shift_difference(self) -> None:
        groups = {
            "Turno A": [3.45, 3.50, 3.42, 3.48, 3.51, 3.47],
            "Turno B": [3.52, 3.49, 3.55, 3.46, 3.50, 3.53],
            "Turno C": [4.45, 4.60, 4.38, 4.72, 4.55, 4.63],
        }
        res = compare_groups_hypothesis(groups, alpha=0.05)
        self.assertTrue(res["reject_h0"])
        self.assertLess(res["p_value"], 0.01)

    def test_doe_2k_effects_sign(self) -> None:
        y_runs = {
            (-1, -1): [4.20, 4.24],
            (1, -1): [3.10, 3.12],
            (-1, 1): [4.85, 4.91],
            (1, 1): [3.45, 3.49],
        }
        doe = analyze_doe_2k(y_runs)
        self.assertLess(doe["effect_a"], 0.0)
        self.assertGreater(doe["effect_b"], 0.0)

    def test_imr_detects_special_cause_outlier(self) -> None:
        series = [3.50, 3.52, 3.49, 3.51, 3.48, 3.50, 3.53, 4.95, 3.50, 3.49]
        imr = calculate_imr_chart(series)
        self.assertGreaterEqual(imr["out_of_control_count"], 1)


if __name__ == "__main__":
    unittest.main()
