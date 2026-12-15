"""Testes automatizados (unitários + UI end-to-end com Streamlit AppTest) do Portfólio Black Belt."""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.six_sigma_stats import (
    analyze_doe_2k,
    calculate_capability,
    calculate_copq_savings,
    calculate_gage_rr,
    calculate_imr_chart,
    calculate_staged_imr_chart,
    calculate_xbar_r_chart,
    compare_groups_hypothesis,
    evaluate_nelson_rules,
    fit_multiple_regression,
    generate_drying_process_dataset,
    predict_doe_response,
    suggest_spec_limits,
)

APP_FILE = str(Path(__file__).resolve().parent.parent / "app_blackbelt.py")


class TestSixSigmaStats(unittest.TestCase):
    def test_capability_and_copq_savings(self) -> None:
        df = generate_drying_process_dataset(seed=42)
        base = df[df["fase_dmaic"].str.startswith("1.")]["umidade_pct"]
        post = df[df["fase_dmaic"].str.startswith("2.")]["umidade_pct"]

        cap_before = calculate_capability(base, lsl=2.50, usl=4.50)
        cap_after = calculate_capability(post, lsl=2.50, usl=4.50)

        self.assertLess(cap_before.cpk, 1.00)
        self.assertGreater(cap_after.cpk, 1.33)

        fin = calculate_copq_savings(
            ppm_before=cap_before.ppm_total,
            ppm_after=cap_after.ppm_total,
            monthly_units=300,
            cost_per_defect=1000.0,
            implementation_cost=5000.0,
        )
        self.assertGreater(fin["annual_savings"], 10000.0)
        self.assertGreater(fin["roi_pct"], 0.0)
        self.assertGreater(fin["payback_months"], 0.0)

    def test_suggest_spec_limits_scales_automatically(self) -> None:
        high_scale = [148.0, 150.2, 151.5, 149.3, 150.8, 149.9]
        lsl, usl = suggest_spec_limits(high_scale)
        self.assertLess(lsl, 148.0)
        self.assertGreater(usl, 151.5)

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

    def test_hypothesis_and_multiple_regression(self) -> None:
        df = generate_drying_process_dataset(seed=42)
        base = df[df["fase_dmaic"].str.startswith("1.")]
        groups = {t: g["umidade_pct"].to_numpy() for t, g in base.groupby("turno")}
        res_h = compare_groups_hypothesis(groups, alpha=0.05)
        self.assertTrue(res_h["reject_h0"])

        reg = fit_multiple_regression(base, target_col="umidade_pct", feature_cols=["temperatura_c", "vazao_lh"])
        self.assertGreater(reg["r2"], 0.45)
        self.assertLess(reg["f_pvalue"], 0.001)
        self.assertEqual(len(reg["coef_table"]), 3)

    def test_doe_2k_and_realtime_prediction(self) -> None:
        y_runs = {
            (-1, -1): [4.20, 4.24, 4.16],
            (1, -1): [3.10, 3.12, 3.08],
            (-1, 1): [4.85, 4.91, 4.82],
            (1, 1): [3.45, 3.49, 3.41],
        }
        doe = analyze_doe_2k(y_runs)
        self.assertLess(doe["effect_a"], 0.0)
        self.assertGreater(doe["effect_b"], 0.0)
        pred_opt = predict_doe_response(doe, a_val=186.0, b_val=268.0)
        self.assertTrue(3.30 <= pred_opt <= 3.70)

    def test_staged_imr_xbar_r_and_nelson_rules(self) -> None:
        df = generate_drying_process_dataset(seed=42)
        staged = calculate_staged_imr_chart(df, value_col="umidade_pct", stage_col="fase_dmaic")
        tbl = staged["stages_table"]
        self.assertEqual(len(tbl), 2)
        self.assertLess(float(tbl.iloc[1]["Largura_Banda_6Sigma"]), float(tbl.iloc[0]["Largura_Banda_6Sigma"]))

        xr = calculate_xbar_r_chart(df["umidade_pct"].to_numpy(), subgroup_size=4)
        self.assertEqual(xr["num_subgroups"], 20)

        # Testa detecção de tendência (Regra 3 de Nelson: 6 pontos crescentes)
        trend = [10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.0, 9.9]
        statuses, flags = evaluate_nelson_rules(trend, mean=10.1, sigma=0.5)
        self.assertTrue(any("R3" in s for s in statuses))
        self.assertTrue(any(flags))

        imr = calculate_imr_chart(df["umidade_pct"].to_numpy())
        self.assertGreaterEqual(imr["out_of_control_count"], 1)


class TestStreamlitAppEndToEnd(unittest.TestCase):
    def test_all_pages_and_controls_render_without_exception(self) -> None:
        at = AppTest.from_file(APP_FILE, default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"Erro na página inicial: {at.exception}")

        pages = [
            "🏠 Visão Geral & Ganho Financeiro",
            "📐 D & M | SIPOC, MSA & Capabilidade",
            "🔬 A | Pareto, ANOVA & Regressão",
            "🧪 I | DoE 2² & Simulador Set-Point",
            "📈 C | CEP por Fases & Carta X̄-R",
            "📬 Contato & Links",
        ]
        for pg in pages:
            at.sidebar.radio[0].set_value(pg).run()
            self.assertFalse(at.exception, f"Exceção ao abrir '{pg}': {at.exception}")

        # Testa troca das 3 opções de cartas de controle na página Control
        at.sidebar.radio[0].set_value("📈 C | CEP por Fases & Carta X̄-R").run()
        for idx in range(3):
            opts = at.main.radio[0].options
            at.main.radio[0].set_value(opts[idx]).run()
            self.assertFalse(at.exception, f"Exceção na opção CEP #{idx}: {at.exception}")


if __name__ == "__main__":
    unittest.main()
