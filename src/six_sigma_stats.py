"""Motor estatístico Lean Six Sigma Black Belt (Quality 4.0).

Implementa cálculos reprodutíveis em Python para as 5 etapas do roteiro DMAIC:
- Measure: Capabilidade (Cp, Cpk, Pp, Ppk, PPM/DPMO, Nível Sigma) e MSA (Gage R&R AIAG)
- Analyze: Testes de Normalidade (Shapiro-Wilk), Homocedasticidade (Levene) e ANOVA / Kruskal-Wallis
- Improve: Planejamento de Experimentos (DoE Fatorial 2² com réplicas e superfície de resposta)
- Control: Cartas de Controle de Shewhart (I-MR e Xbarra-R) com regras de detecção de causas especiais
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

# Constantes clássicas de Shewhart por tamanho de subgrupo (n = 2..10)
SHEWHART_CONSTANTS: Dict[int, Dict[str, float]] = {
    2: {"A2": 1.880, "D3": 0.000, "D4": 3.267, "d2": 1.128},
    3: {"A2": 1.023, "D3": 0.000, "D4": 2.575, "d2": 1.693},
    4: {"A2": 0.729, "D3": 0.000, "D4": 2.282, "d2": 2.059},
    5: {"A2": 0.577, "D3": 0.000, "D4": 2.115, "d2": 2.326},
    6: {"A2": 0.483, "D3": 0.000, "D4": 2.004, "d2": 2.534},
    7: {"A2": 0.419, "D3": 0.076, "D4": 1.924, "d2": 2.704},
    8: {"A2": 0.373, "D3": 0.136, "D4": 1.864, "d2": 2.847},
    9: {"A2": 0.337, "D3": 0.184, "D4": 1.816, "d2": 2.970},
    10: {"A2": 0.308, "D3": 0.223, "D4": 1.777, "d2": 3.078},
}


@dataclass
class CapabilityResult:
    """Resultado consolidado de estudo de capabilidade do processo."""

    n: int
    mean: float
    std_within: float
    std_overall: float
    lsl: float
    usl: float
    cp: float
    cpk: float
    pp: float
    ppk: float
    ppm_total: float
    sigma_level: float
    classification: str


def calculate_capability(
    values: Sequence[float],
    lsl: float,
    usl: float,
    subgroup_size: int = 1,
) -> CapabilityResult:
    """Calcula índices de capabilidade de curto prazo (Cp/Cpk) e longo prazo (Pp/Ppk)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size < 4:
        raise ValueError("São necessárias pelo menos 4 observações válidas para calcular capabilidade.")
    if usl <= lsl:
        raise ValueError("O Limite Superior de Especificação (LSE) deve ser maior que o Inferior (LIE).")

    mean = float(np.mean(arr))
    std_overall = float(np.std(arr, ddof=1))

    if subgroup_size <= 1:
        mr = np.abs(np.diff(arr))
        mr_bar = float(np.mean(mr))
        std_within = mr_bar / SHEWHART_CONSTANTS[2]["d2"]
    else:
        n_sub = min(max(int(subgroup_size), 2), 10)
        k = arr.size // n_sub
        if k < 2:
            mr_bar = float(np.mean(np.abs(np.diff(arr))))
            std_within = mr_bar / SHEWHART_CONSTANTS[2]["d2"]
        else:
            reshaped = arr[: k * n_sub].reshape(k, n_sub)
            ranges = np.ptp(reshaped, axis=1)
            r_bar = float(np.mean(ranges))
            std_within = r_bar / SHEWHART_CONSTANTS[n_sub]["d2"]

    std_within = max(std_within, 1e-9)
    std_overall = max(std_overall, 1e-9)

    cp = (usl - lsl) / (6.0 * std_within)
    cpu = (usl - mean) / (3.0 * std_within)
    cpl = (mean - lsl) / (3.0 * std_within)
    cpk = min(cpu, cpl)

    pp = (usl - lsl) / (6.0 * std_overall)
    ppu = (usl - mean) / (3.0 * std_overall)
    ppl = (mean - lsl) / (3.0 * std_overall)
    ppk = min(ppu, ppl)

    p_below = stats.norm.cdf(lsl, loc=mean, scale=std_overall)
    p_above = 1.0 - stats.norm.cdf(usl, loc=mean, scale=std_overall)
    defect_prob = float(np.clip(p_below + p_above, 1e-12, 1.0 - 1e-12))
    ppm_total = defect_prob * 1_000_000.0

    z_bench = float(stats.norm.ppf(1.0 - defect_prob))
    sigma_level = max(0.0, z_bench + 1.5)

    if cpk < 1.00:
        classification = "Incapaz (Cpk < 1,00) — Exige redução imediata de variabilidade ou ajuste de centragem"
    elif cpk < 1.33:
        classification = "Marginalmente Capaz (1,00 <= Cpk < 1,33) — Requer controle rigoroso (CEP)"
    elif cpk < 1.67:
        classification = "Capaz (1,33 <= Cpk < 1,67) — Padrão industrial satisfatório"
    else:
        classification = "Classe Mundial / Seis Sigma (Cpk >= 1,67) — Altíssima confiabilidade operacional"

    return CapabilityResult(
        n=int(arr.size),
        mean=mean,
        std_within=std_within,
        std_overall=std_overall,
        lsl=float(lsl),
        usl=float(usl),
        cp=float(cp),
        cpk=float(cpk),
        pp=float(pp),
        ppk=float(ppk),
        ppm_total=float(ppm_total),
        sigma_level=float(sigma_level),
        classification=classification,
    )


def calculate_gage_rr(df: pd.DataFrame) -> Dict[str, object]:
    """Executa Análise do Sistema de Medição (MSA — Gage R&R Cruzado via ANOVA de 2 fatores).

    Espera colunas: ['peca', 'operador', 'medida'].
    """
    required = {"peca", "operador", "medida"}
    if not required.issubset(df.columns):
        raise ValueError("O DataFrame de MSA precisa conter as colunas: 'peca', 'operador' e 'medida'.")

    clean = df[["peca", "operador", "medida"]].dropna().copy()
    clean["medida"] = clean["medida"].astype(float)

    parts = clean["peca"].unique()
    operators = clean["operador"].unique()
    a = len(parts)
    b = len(operators)
    n_rep = int(len(clean) / max(a * b, 1))
    if a < 2 or b < 2 or n_rep < 2:
        raise ValueError("Gage R&R requer ao menos 2 peças, 2 operadores e 2 réplicas por combinação.")

    grand_mean = clean["medida"].mean()
    part_means = clean.groupby("peca")["medida"].mean()
    op_means = clean.groupby("operador")["medida"].mean()
    cell_means = clean.groupby(["peca", "operador"])["medida"].mean()

    ss_part = b * n_rep * float(((part_means - grand_mean) ** 2).sum())
    ss_op = a * n_rep * float(((op_means - grand_mean) ** 2).sum())

    ss_total = float(((clean["medida"] - grand_mean) ** 2).sum())
    merged = clean.merge(cell_means.rename("cell_mean"), on=["peca", "operador"])
    ss_equip = float(((merged["medida"] - merged["cell_mean"]) ** 2).sum())
    ss_inter = max(0.0, ss_total - ss_part - ss_op - ss_equip)

    df_part = a - 1
    df_op = b - 1
    df_inter = (a - 1) * (b - 1)
    df_equip = a * b * (n_rep - 1)

    ms_part = ss_part / df_part
    ms_op = ss_op / df_op
    ms_inter = ss_inter / max(df_inter, 1)
    ms_equip = ss_equip / max(df_equip, 1)

    var_repeat = max(0.0, ms_equip)
    var_inter = max(0.0, (ms_inter - ms_equip) / n_rep)
    var_op = max(0.0, (ms_op - ms_inter) / (a * n_rep))
    var_reprod = var_op + var_inter
    var_grr = var_repeat + var_reprod
    var_part = max(0.0, (ms_part - ms_inter) / (b * n_rep))
    var_total = max(var_grr + var_part, 1e-12)

    sd_repeat = float(np.sqrt(var_repeat))
    sd_reprod = float(np.sqrt(var_reprod))
    sd_grr = float(np.sqrt(var_grr))
    sd_part = float(np.sqrt(var_part))
    sd_total = float(np.sqrt(var_total))

    pct_sv_grr = 100.0 * (sd_grr / sd_total)
    pct_var_grr = 100.0 * (var_grr / var_total)
    ndc = max(1, int(np.floor(1.41 * (sd_part / max(sd_grr, 1e-9)))))

    if pct_sv_grr < 10.0:
        verdict = "Aprovado (%GRR < 10%) — Sistema de medição excelente (padrão AIAG)"
    elif pct_sv_grr <= 30.0:
        verdict = "Aceitável sob condição (10% <= %GRR <= 30%) — Avaliar criticidade e custo de recalibração"
    else:
        verdict = "Reprovado (%GRR > 30%) — Erro de medição excessivo; calibrar instrumento/treinar método antes do Analyze"

    breakdown = pd.DataFrame(
        [
            {"Fonte": "Gage R&R Total (Medição)", "Desvio_Padrao": sd_grr, "%_Variacao_Estudo": pct_sv_grr, "%_Contribuicao_Variancia": pct_var_grr},
            {"Fonte": "  • Repetibilidade (Equipamento)", "Desvio_Padrao": sd_repeat, "%_Variacao_Estudo": 100.0 * sd_repeat / sd_total, "%_Contribuicao_Variancia": 100.0 * var_repeat / var_total},
            {"Fonte": "  • Reprodutibilidade (Operador)", "Desvio_Padrao": sd_reprod, "%_Variacao_Estudo": 100.0 * sd_reprod / sd_total, "%_Contribuicao_Variancia": 100.0 * var_reprod / var_total},
            {"Fonte": "Variação Peça-a-Peça (Processo)", "Desvio_Padrao": sd_part, "%_Variacao_Estudo": 100.0 * sd_part / sd_total, "%_Contribuicao_Variancia": 100.0 * var_part / var_total},
            {"Fonte": "Variação Total (TV)", "Desvio_Padrao": sd_total, "%_Variacao_Estudo": 100.0, "%_Contribuicao_Variancia": 100.0},
        ]
    )

    return {
        "pct_grr": pct_sv_grr,
        "pct_var_grr": pct_var_grr,
        "pct_repeat": 100.0 * sd_repeat / sd_total,
        "pct_reprod": 100.0 * sd_reprod / sd_total,
        "pct_part": 100.0 * sd_part / sd_total,
        "ndc": ndc,
        "verdict": verdict,
        "table": breakdown,
    }


def compare_groups_hypothesis(
    groups: Dict[str, Sequence[float]],
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Executa pipeline inferencial completo: Shapiro-Wilk + Levene + ANOVA One-Way ou Kruskal-Wallis."""
    cleaned: Dict[str, np.ndarray] = {}
    normality_rows: List[Dict[str, object]] = []
    all_normal = True

    for name, vals in groups.items():
        arr = np.asarray(vals, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size < 3:
            raise ValueError(f"O grupo '{name}' possui menos de 3 observações.")
        cleaned[name] = arr
        sw_stat, sw_p = stats.shapiro(arr)
        is_norm = bool(sw_p >= alpha)
        all_normal = all_normal and is_norm
        normality_rows.append(
            {
                "Grupo": name,
                "N": int(arr.size),
                "Media": float(np.mean(arr)),
                "Mediana": float(np.median(arr)),
                "Desvio_Padrao": float(np.std(arr, ddof=1)),
                "Shapiro_W": float(sw_stat),
                "P_Valor_Normalidade": float(sw_p),
                "Normal": "Sim" if is_norm else "Não",
            }
        )

    arrays = list(cleaned.values())
    lev_stat, lev_p = stats.levene(*arrays)
    equal_var = bool(lev_p >= alpha)

    if all_normal and equal_var:
        test_used = "ANOVA One-Way (Paramétrico)"
        stat_val, p_val = stats.f_oneway(*arrays)
    else:
        test_used = "Kruskal-Wallis (Não-Paramétrico)"
        stat_val, p_val = stats.kruskal(*arrays)

    all_concat = np.concatenate(arrays)
    grand_mean = float(np.mean(all_concat))
    ss_between = sum(len(a) * float((np.mean(a) - grand_mean) ** 2) for a in arrays)
    ss_total = max(float(np.sum((all_concat - grand_mean) ** 2)), 1e-12)
    eta_sq = ss_between / ss_total

    reject_h0 = bool(p_val < alpha)
    conclusion = (
        f"Rejeita-se H0 (p = {p_val:.4e} < {alpha:.2f}): há diferença estatisticamente significativa entre os grupos "
        f"(tamanho de efeito η² = {eta_sq * 100:.1f}% da variância explicada pelo fator)."
        if reject_h0
        else f"Não se rejeita H0 (p = {p_val:.4f} >= {alpha:.2f}): as diferenças observadas são compatíveis com variação aleatória (causa comum)."
    )

    return {
        "test_used": test_used,
        "statistic": float(stat_val),
        "p_value": float(p_val),
        "levene_stat": float(lev_stat),
        "levene_p": float(lev_p),
        "all_normal": all_normal,
        "equal_var": equal_var,
        "eta_squared": float(eta_sq),
        "reject_h0": reject_h0,
        "conclusion": conclusion,
        "summary_table": pd.DataFrame(normality_rows),
    }


def analyze_doe_2k(
    y_runs: Dict[Tuple[int, int], Sequence[float]],
    factor_a_name: str = "Temperatura (°C)",
    factor_b_name: str = "Vazão de Alimentação (L/h)",
    a_levels: Tuple[float, float] = (165.0, 195.0),
    b_levels: Tuple[float, float] = (240.0, 320.0),
) -> Dict[str, object]:
    """Analisa um experimento fatorial completo 2² com réplicas."""
    corners = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
    for c in corners:
        if c not in y_runs or len(y_runs[c]) < 2:
            raise ValueError("O DoE 2² exige ao menos 2 réplicas em cada um dos 4 vértices (-1/-1, +1/-1, -1/+1, +1/+1).")

    n_rep = min(len(y_runs[c]) for c in corners)
    means = {c: float(np.mean(y_runs[c][:n_rep])) for c in corners}
    s2_cells = [float(np.var(y_runs[c][:n_rep], ddof=1)) for c in corners]
    mse = max(float(np.mean(s2_cells)), 1e-10)
    df_error = 4 * (n_rep - 1)

    eff_a = 0.5 * ((means[(1, -1)] - means[(-1, -1)]) + (means[(1, 1)] - means[(-1, 1)]))
    eff_b = 0.5 * ((means[(-1, 1)] - means[(-1, -1)]) + (means[(1, 1)] - means[(1, -1)]))
    eff_ab = 0.5 * ((means[(1, 1)] - means[(-1, 1)]) - (means[(1, -1)] - means[(-1, -1)]))
    b0 = 0.25 * sum(means.values())

    se_effect = float(np.sqrt(mse / n_rep))
    t_crit = float(stats.t.ppf(0.975, df=df_error))

    effects_rows = []
    for label, eff in [
        (f"A: {factor_a_name}", eff_a),
        (f"B: {factor_b_name}", eff_b),
        ("AB: Interação A × B", eff_ab),
    ]:
        t_val = abs(eff) / se_effect
        p_val = float(2.0 * (1.0 - stats.t.cdf(t_val, df=df_error)))
        effects_rows.append(
            {
                "Termo": label,
                "Efeito": float(eff),
                "Coeficiente_Codificado": float(eff / 2.0),
                "T_Padronizado": float(t_val),
                "P_Valor": p_val,
                "Significativo_5pct": "Sim" if p_val < 0.05 else "Não",
            }
        )

    x1_grid = np.linspace(-1.0, 1.0, 35)
    x2_grid = np.linspace(-1.0, 1.0, 35)
    xx1, xx2 = np.meshgrid(x1_grid, x2_grid)
    yy = b0 + (eff_a / 2.0) * xx1 + (eff_b / 2.0) * xx2 + (eff_ab / 2.0) * xx1 * xx2

    a_real = a_levels[0] + (x1_grid + 1.0) * 0.5 * (a_levels[1] - a_levels[0])
    b_real = b_levels[0] + (x2_grid + 1.0) * 0.5 * (b_levels[1] - b_levels[0])

    return {
        "intercept": float(b0),
        "effect_a": float(eff_a),
        "effect_b": float(eff_b),
        "effect_ab": float(eff_ab),
        "t_critical": t_crit,
        "df_error": df_error,
        "corner_means": means,
        "effects_table": pd.DataFrame(effects_rows),
        "grid_a": a_real,
        "grid_b": b_real,
        "grid_y": yy,
    }


def calculate_imr_chart(values: Sequence[float]) -> Dict[str, object]:
    """Calcula limites da Carta de Valores Individuais e Amplitude Móvel (I-MR) + regras de causas especiais."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size < 5:
        raise ValueError("Carta I-MR requer pelo menos 5 observações sequenciais.")

    mr = np.abs(np.diff(arr))
    x_bar = float(np.mean(arr))
    mr_bar = float(np.mean(mr))
    sigma_est = mr_bar / SHEWHART_CONSTANTS[2]["d2"]

    ucl_i = x_bar + 3.0 * sigma_est
    lcl_i = x_bar - 3.0 * sigma_est
    ucl_mr = SHEWHART_CONSTANTS[2]["D4"] * mr_bar
    lcl_mr = 0.0

    n = arr.size
    rule1 = [bool(v > ucl_i or v < lcl_i) for v in arr]

    # Regra 2: 7 ou mais pontos consecutivos do mesmo lado da linha média
    rule2 = [False] * n
    run_len = 0
    last_side = 0
    for idx, v in enumerate(arr):
        side = 1 if v > x_bar else (-1 if v < x_bar else 0)
        if side != 0 and side == last_side:
            run_len += 1
        else:
            run_len = 1 if side != 0 else 0
            last_side = side
        if run_len >= 7:
            rule2[idx] = True

    alarms = []
    for idx in range(n):
        reasons = []
        if rule1[idx]:
            reasons.append("Além de 3σ (Causa Especial)")
        if rule2[idx]:
            reasons.append("Sequência >= 7 pontos do mesmo lado da média")
        alarms.append("; ".join(reasons) if reasons else "Sob controle")

    df_chart = pd.DataFrame(
        {
            "Amostra": np.arange(1, n + 1),
            "Valor_Individual": arr,
            "Amplitude_Movel": np.concatenate([[np.nan], mr]),
            "Status": alarms,
            "Fora_Controle": [r1 or r2 for r1, r2 in zip(rule1, rule2)],
        }
    )

    return {
        "mean": x_bar,
        "ucl_i": float(ucl_i),
        "lcl_i": float(lcl_i),
        "mr_bar": mr_bar,
        "ucl_mr": float(ucl_mr),
        "lcl_mr": lcl_mr,
        "sigma_within": float(sigma_est),
        "out_of_control_count": int(df_chart["Fora_Controle"].sum()),
        "data": df_chart,
    }


def generate_drying_process_dataset(seed: int = 42) -> pd.DataFrame:
    """Gera dataset industrial sintético de secagem térmica (Baseline vs. Pós-Melhoria DMAIC).

    Parâmetro crítico (CTQ): Umidade Residual do Pó (%) — Especificação: 2,50% a 4,50% (Alvo: 3,50%).
    """
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, object]] = []

    # Fase 1: Baseline (40 lotes com maior dispersão e desajuste no Turno C)
    shifts = ["Turno A", "Turno B", "Turno C"]
    for lot in range(1, 41):
        sh = shifts[(lot - 1) % 3]
        shift_bias = 0.48 if sh == "Turno C" else (-0.12 if sh == "Turno A" else 0.05)
        temp = float(rng.normal(176.0 - (6.0 if sh == "Turno C" else 0.0), 4.2))
        flow = float(rng.normal(292.0 + (18.0 if sh == "Turno C" else 0.0), 11.0))
        moisture = 3.55 + shift_bias - 0.028 * (temp - 178.0) + 0.011 * (flow - 290.0) + float(rng.normal(0.0, 0.34))
        rows.append(
            {
                "lote_id": f"LOT-{lot:03d}",
                "ordem": lot,
                "fase_dmaic": "1. Baseline (Antes)",
                "turno": sh,
                "temperatura_c": round(temp, 1),
                "vazao_lh": round(flow, 1),
                "umidade_pct": round(moisture, 3),
                "causa_perda": rng.choice(
                    [
                        "Oscilação de vazão na alimentação",
                        "Set-point térmico sem padrão entre turnos",
                        "Tempo de purga / limpeza não padronizado",
                        "Variação de umidade da emulsão de entrada",
                        "Atraso de ajuste pós-análise laboratorial",
                    ],
                    p=[0.42, 0.31, 0.13, 0.08, 0.06],
                ),
            }
        )

    # Fase 2: Pós-Melhoria e Padronização (40 lotes com janela ótima DoE + POP + CEP)
    for lot in range(41, 81):
        sh = shifts[(lot - 1) % 3]
        temp = float(rng.normal(186.0, 1.6))
        flow = float(rng.normal(268.0, 4.5))
        moisture = 3.50 - 0.022 * (temp - 186.0) + 0.008 * (flow - 268.0) + float(rng.normal(0.0, 0.13))
        rows.append(
            {
                "lote_id": f"LOT-{lot:03d}",
                "ordem": lot,
                "fase_dmaic": "2. Pós-DMAIC (Controlado)",
                "turno": sh,
                "temperatura_c": round(temp, 1),
                "vazao_lh": round(flow, 1),
                "umidade_pct": round(moisture, 3),
                "causa_perda": "Operação estabilizada",
            }
        )

    return pd.DataFrame(rows)
