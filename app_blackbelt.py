"""Portfólio Interativo Lean Six Sigma Black Belt & Quality 4.0 — Anderson Soares.

Suíte Streamlit completa cobrindo o ciclo DMAIC com:
- Calculadora Financeira de COPQ / Hard Savings (ROI e Payback)
- MSA (Gage R&R ANOVA) e Capabilidade (Cp/Cpk/Ppk) com auto-escala inteligente para CSV
- Estratificação Pareto 80/20, ANOVA / Kruskal-Wallis e Regressão Linear Múltipla OLS (R², VIF, Resíduos)
- Planejamento de Experimentos (DoE Fatorial 2²) com matriz editável e simulador de set-point em tempo real
- Controle Estatístico de Processos: Carta I-MR por Fases (Staged, padrão Minitab), Carta Xbarra-R e 4 Regras de Nelson
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import scipy.stats as stats
import streamlit as st

from src.six_sigma_stats import (
    analyze_doe_2k,
    calculate_capability,
    calculate_copq_savings,
    calculate_gage_rr,
    calculate_imr_chart,
    calculate_staged_imr_chart,
    calculate_xbar_r_chart,
    compare_groups_hypothesis,
    fit_multiple_regression,
    generate_drying_process_dataset,
    predict_doe_response,
    suggest_spec_limits,
)

st.set_page_config(
    page_title="Portfólio Black Belt & Quality 4.0 | Anderson Soares",
    page_icon="🥋",
    layout="wide",
)

DATA_PATH = Path(__file__).parent / "data" / "exemplo_processo_secagem.csv"


def inject_corporate_css() -> None:
    """Aplica acabamento visual corporativo consistente com os gráficos Plotly."""
    st.markdown(
        """
        <style>
        div[data-testid="stMetric"] {
            background-color: rgba(19, 42, 70, 0.72);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 12px;
            padding: 12px 14px;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.45rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_default_dataset() -> pd.DataFrame:
    """Carrega o dataset versionado de exemplo ou gera fallback determinístico."""
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return generate_drying_process_dataset(seed=42)


@st.cache_data
def build_sample_msa_dataset() -> pd.DataFrame:
    """Gera estudo cruzado de Gage R&R (10 peças × 3 operadores × 3 réplicas)."""
    rng = np.random.default_rng(101)
    true_parts = np.linspace(3.05, 4.15, 10)
    op_bias = {"Operador 1": 0.00, "Operador 2": 0.02, "Operador 3": -0.015}
    rows = []
    for idx, p_val in enumerate(true_parts, start=1):
        for op_name, bias in op_bias.items():
            for rep in range(1, 4):
                measured = p_val + bias + float(rng.normal(0.0, 0.028))
                rows.append(
                    {
                        "peca": f"P{idx:02d}",
                        "operador": op_name,
                        "replica": rep,
                        "medida": round(measured, 4),
                    }
                )
    return pd.DataFrame(rows)


def format_brl(value: float) -> str:
    """Formata valores monetários no padrão brasileiro (R$ 12.345,67)."""
    formatted = f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {formatted}"


def main() -> None:
    inject_corporate_css()

    st.sidebar.markdown("## 🥋 Lean Six Sigma Black Belt")
    st.sidebar.caption("Quality 4.0 • Estatística Aplicada & Controle de Processos")

    page = st.sidebar.radio(
        "Módulos do Portfólio:",
        [
            "🏠 Visão Geral & Ganho Financeiro",
            "📐 D & M | SIPOC, MSA & Capabilidade",
            "🔬 A | Pareto, ANOVA & Regressão",
            "🧪 I | DoE 2² & Simulador Set-Point",
            "📈 C | CEP por Fases & Carta X̄-R",
            "📬 Contato & Links",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Autor:** Anderson P. M. Soares  \n"
        "**Formação:** Gestão Empresarial (FATEC) & Técnico em Química (CRQ-IV Ativo)  \n"
        "**Certificação:** Green Belt • Cursando Black Belt (FM2S)"
    )

    df = load_default_dataset()

    if page == "🏠 Visão Geral & Ganho Financeiro":
        render_overview(df)
    elif page == "📐 D & M | SIPOC, MSA & Capabilidade":
        render_define_measure(df)
    elif page == "🔬 A | Pareto, ANOVA & Regressão":
        render_analyze(df)
    elif page == "🧪 I | DoE 2² & Simulador Set-Point":
        render_improve()
    elif page == "📈 C | CEP por Fases & Carta X̄-R":
        render_control(df)
    elif page == "📬 Contato & Links":
        render_contact()


def render_overview(df: pd.DataFrame) -> None:
    st.title("🥋 Portfólio Lean Six Sigma Black Belt & Quality 4.0")
    st.caption(
        "Suíte interativa em Python para diagnóstico de variabilidade, inferência estatística, "
        "modelagem experimental (DoE), Controle Estatístico de Processos (CEP) e retorno financeiro (COPQ)."
    )

    base = df[df["fase_dmaic"].str.startswith("1.")]["umidade_pct"]
    post = df[df["fase_dmaic"].str.startswith("2.")]["umidade_pct"]
    cap_before = calculate_capability(base, lsl=2.50, usl=4.50)
    cap_after = calculate_capability(post, lsl=2.50, usl=4.50)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Cpk Baseline (Simulação)", f"{cap_before.cpk:.2f}", "Incapaz (< 1,00)", delta_color="inverse")
    k2.metric("Cpk Pós-DMAIC", f"{cap_after.cpk:.2f}", f"+{cap_after.cpk - cap_before.cpk:.2f} capabilidade")
    k3.metric("Redução de Desvio-Padrão", f"{cap_after.std_overall:.3f}%", f"-{(1 - cap_after.std_overall / cap_before.std_overall) * 100:.0f}% dispersão", delta_color="inverse")
    k4.metric("Nível Sigma Estimado", f"{cap_after.sigma_level:.2f} σ", f"{cap_after.ppm_total:.1f} PPM")

    st.markdown("---")
    col1, col2 = st.columns([1.05, 1.15])

    with col1:
        st.subheader("Sobre o Autor — Anderson Pereira Miranda Soares")
        st.write(
            "Profissional de **Processos, Qualidade e Melhoria Contínua** com mais de **10 anos de vivência prática "
            "na indústria química e operações críticas** (operação contínua e batelada, controle de qualidade laboratorial, "
            "tratamento de água/efluentes e rastreabilidade via SAP), aliado à atuação atual na interface entre **negócios, "
            "sistemas ERP, SQL e automação com Python**."
        )
        st.markdown(
            "- **Formação:** Graduando em Tecnologia em Gestão Empresarial (**FATEC Pindamonhangaba**) e Técnico em Química (**CRQ-IV ativo**).\n"
            "- **Excelência Operacional:** Lean Six Sigma **Green Belt** concluído | **Black Belt** em andamento (**FM2S**).\n"
            "- **Stack Analítica:** `Python` (`Pandas`, `NumPy`, `SciPy`, `Plotly`, `Streamlit`), `SQL` (`PostgreSQL` / `DBeaver`), `Power BI`, `Excel Avançado` e `SAP`."
        )

    with col2:
        st.subheader("Arquitetura Técnica do Portfólio (Ciclo DMAIC)")
        st.info(
            "- **D (Define & COPQ):** Escopo, Matriz SIPOC e tradução de defeitos (PPM) em impacto financeiro (**Hard Savings / ROI**).\n"
            "- **M (Measure):** Validação do sistema de medição via **Gage R&R (ANOVA)** e **Capabilidade ($C_p, C_{pk}, P_p, P_{pk}$)** com upload inteligente de CSV.\n"
            "- **A (Analyze):** **Pareto (80/20)**, testes **Shapiro-Wilk / Levene / ANOVA / Kruskal-Wallis** e **Regressão Linear Múltipla ($R^2$, VIF e Resíduos)**.\n"
            "- **I (Improve):** **DoE Fatorial $2^2$** com matriz editável e **Simulador de Set-Point em tempo real** sobre superfície de contorno.\n"
            "- **C (Control):** **Carta $I\\text{-}MR$ por Fases (*Staged*)** e **Carta $\\bar{X}\\text{-}R$** com as **4 Regras de Nelson**."
        )

    st.markdown("---")
    st.subheader("💰 Simulador Executivo de Impacto Financeiro (COPQ / Hard Savings)")
    st.caption(
        "Conecta a redução estatística de falhas (PPM antes × pós-DMAIC) ao resultado econômico da operação "
        "(Custo da Não Qualidade — Cost of Poor Quality)."
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        monthly_lots = st.number_input("Volume Mensal Produzido (lotes/mês)", min_value=10, max_value=50000, value=320, step=20)
    with f2:
        defect_cost = st.number_input("Custo Médio por Falha / Reprocesso (R$)", min_value=50.0, max_value=100000.0, value=950.0, step=50.0)
    with f3:
        impl_cost = st.number_input("Investimento de Adequação / Padronização (R$)", min_value=0.0, max_value=500000.0, value=6500.0, step=500.0)

    fin = calculate_copq_savings(
        ppm_before=cap_before.ppm_total,
        ppm_after=cap_after.ppm_total,
        monthly_units=monthly_lots,
        cost_per_defect=defect_cost,
        implementation_cost=impl_cost,
    )

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Falhas Evitadas / Ano", f"{fin['defects_avoided_yr']:.1f} lotes")
    r2.metric("Hard Savings Anual Bruto", format_brl(fin["annual_savings"]), f"{format_brl(fin['monthly_savings'])} / mês")
    r3.metric("Payback Estimado", f"{fin['payback_months']:.1f} meses" if impl_cost > 0 else "Imediato")
    r4.metric("ROI no 1º Ano", f"{fin['roi_pct']:.0f}%" if impl_cost > 0 else "Sem Capex")

    fig_copq = go.Figure(
        go.Bar(
            x=[fin["copq_before_yr"], fin["copq_after_yr"]],
            y=["Baseline (Antes do DMAIC)", "Pós-DMAIC (Processo Capaz)"],
            orientation="h",
            marker_color=["#FB923C", "#34D399"],
            text=[format_brl(fin["copq_before_yr"]), format_brl(fin["copq_after_yr"])],
            textposition="auto",
        )
    )
    fig_copq.update_layout(
        title="Comparativo Anual do Custo da Não Qualidade (COPQ Estimado em R$/ano)",
        xaxis_title="Custo Anual com Retrabalho / Perdas (R$)",
        template="plotly_dark",
        height=260,
        margin=dict(t=45, b=30),
    )
    st.plotly_chart(fig_copq, width="stretch")
    st.caption(
        "Nota de transparência: os parâmetros e dados deste repositório são 100% sintéticos, modelados exclusivamente "
        "para fins didáticos e demonstração técnica."
    )


def render_define_measure(df: pd.DataFrame) -> None:
    st.title("📐 Define & Measure — SIPOC, Sistema de Medição (MSA) e Capabilidade")

    tab_sipoc, tab_msa, tab_cap = st.tabs(
        ["1️⃣ Matriz SIPOC & CTQ", "2️⃣ MSA — Gage R&R (AIAG)", "3️⃣ Capabilidade (Cp / Cpk / Ppk)"]
    )

    with tab_sipoc:
        st.subheader("Caso de Estudo Sintético: Estabilização de Umidade Residual em Secagem Térmica")
        st.write(
            "**Problema Operacional (Didático):** Alta dispersão na umidade final do pó entre turnos operacionais, "
            "gerando reprocesso acima de `4,50%` e consumo térmico excessivo abaixo de `2,50%` (Alvo nominal: `3,50%`)."
        )
        sipoc_df = pd.DataFrame(
            [
                {
                    "Suppliers (Fornecedores)": "Preparo de Emulsão",
                    "Inputs (Entradas)": "Emulsão homogeneizada (sólidos e viscosidade)",
                    "Process (Etapa Macro)": "1. Alimentação e Bombeamento",
                    "Outputs (Saídas)": "Vazão contínua para câmara térmica (L/h)",
                    "Customers (Clientes)": "Operação de Secagem",
                },
                {
                    "Suppliers (Fornecedores)": "Utilidades / Queimador",
                    "Inputs (Entradas)": "Ar quente filtrado (Temperatura de entrada °C)",
                    "Process (Etapa Macro)": "2. Atomização e Troca Térmica",
                    "Outputs (Saídas)": "Pó seco dentro da faixa de umidade",
                    "Customers (Clientes)": "Controle de Qualidade / Envase",
                },
                {
                    "Suppliers (Fornecedores)": "Laboratório CQ",
                    "Inputs (Entradas)": "Amostra por lote em balança halógena",
                    "Process (Etapa Macro)": "3. Medição e Liberação no ERP",
                    "Outputs (Saídas)": "Laudo de umidade (%) e rastreabilidade do lote",
                    "Customers (Clientes)": "Expedição & Cliente Final",
                },
            ]
        )
        st.dataframe(sipoc_df, width="stretch", hide_index=True)

    with tab_msa:
        st.subheader("Validação do Sistema de Medição — Gage R&R Cruzado (ANOVA)")
        msa_df = build_sample_msa_dataset()
        res_msa = calculate_gage_rr(msa_df)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("%GRR (Variação do Estudo)", f"{res_msa['pct_grr']:.2f}%")
        m2.metric("Repetibilidade (Equipamento)", f"{res_msa['pct_repeat']:.2f}%")
        m3.metric("Reprodutibilidade (Operador)", f"{res_msa['pct_reprod']:.2f}%")
        m4.metric("Categorias Distintas (ndc)", f"{res_msa['ndc']}", "Meta AIAG >= 5")

        st.success(f"**Diagnóstico AIAG:** {res_msa['verdict']}")

        fig_msa = go.Figure(
            go.Bar(
                x=["Gage R&R Total", "Repetibilidade (Equip.)", "Reprodutibilidade (Oper.)", "Peça-a-Peça (Processo)"],
                y=[res_msa["pct_grr"], res_msa["pct_repeat"], res_msa["pct_reprod"], res_msa["pct_part"]],
                marker_color=["#38BDF8", "#0EA5E9", "#818CF8", "#34D399"],
                text=[f"{v:.1f}%" for v in [res_msa["pct_grr"], res_msa["pct_repeat"], res_msa["pct_reprod"], res_msa["pct_part"]]],
                textposition="outside",
            )
        )
        fig_msa.add_hline(y=10.0, line_dash="dash", line_color="#34D399", annotation_text="Excelente AIAG (<10%)", annotation_position="top right")
        fig_msa.add_hline(y=30.0, line_dash="dash", line_color="#F87171", annotation_text="Limite Máximo AIAG (30%)", annotation_position="top right")
        fig_msa.update_layout(
            title="Componentes de Variação do Sistema de Medição (%SV)",
            yaxis_title="% da Variação Total",
            yaxis_range=[0, 115],
            template="plotly_dark",
            height=340,
        )
        st.plotly_chart(fig_msa, width="stretch")

        st.dataframe(
            res_msa["table"].style.format(
                {
                    "Desvio_Padrao": "{:.4f}",
                    "%_Variacao_Estudo": "{:.2f}%",
                    "%_Contribuicao_Variancia": "{:.2f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with tab_cap:
        st.subheader("Análise de Capabilidade do Processo ($C_p, C_{pk}, P_p, P_{pk}$)")

        dataset_choice = st.selectbox(
            "Selecione a fase do dataset ou envie um CSV próprio:",
            ["1. Baseline (Antes)", "2. Pós-DMAIC (Controlado)", "Upload de CSV próprio"],
        )

        series = df[df["fase_dmaic"] == "1. Baseline (Antes)"]["umidade_pct"].to_numpy()
        default_lsl, default_usl = 2.50, 4.50
        limit_key_suffix = dataset_choice

        if dataset_choice == "2. Pós-DMAIC (Controlado)":
            series = df[df["fase_dmaic"] == "2. Pós-DMAIC (Controlado)"]["umidade_pct"].to_numpy()
        elif dataset_choice == "Upload de CSV próprio":
            uploaded = st.file_uploader("Envie um CSV contendo ao menos uma coluna numérica:", type=["csv"])
            if uploaded is not None:
                up_df = pd.read_csv(uploaded)
                num_cols = up_df.select_dtypes(include=[np.number]).columns.tolist()
                if num_cols:
                    chosen_col = st.selectbox("Coluna numérica para análise:", num_cols)
                    cand = up_df[chosen_col].dropna().to_numpy(dtype=float)
                    if cand.size >= 4:
                        series = cand
                        default_lsl, default_usl = suggest_spec_limits(series)
                        limit_key_suffix = f"{uploaded.name}_{chosen_col}"
                    else:
                        st.warning("A coluna selecionada possui menos de 4 valores numéricos. Exibindo Baseline.")
                else:
                    st.warning("Nenhuma coluna numérica encontrada no CSV enviado. Exibindo Baseline.")
            else:
                st.info("Envie um arquivo `.csv` acima para auto-ajustar os limites `LIE`/`LSE` à escala dos seus dados.")

        c_lsl, c_usl = st.columns(2)
        step_val = round(max((default_usl - default_lsl) / 20.0, 0.01), 2)
        with c_lsl:
            lsl = st.number_input("Limite Inferior — LIE", value=float(default_lsl), step=step_val, key=f"lsl_{limit_key_suffix}")
        with c_usl:
            usl = st.number_input("Limite Superior — LSE", value=float(default_usl), step=step_val, key=f"usl_{limit_key_suffix}")

        if usl <= lsl:
            st.error("O Limite Superior (LSE) precisa ser estritamente maior que o Limite Inferior (LIE).")
            return

        cap = calculate_capability(series, lsl=lsl, usl=usl)

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Média (μ)", f"{cap.mean:.3f}")
        p2.metric("Cp / Cpk (Curto Prazo)", f"{cap.cp:.2f} / {cap.cpk:.2f}")
        p3.metric("Ppk (Longo Prazo)", f"{cap.ppk:.2f}")
        p4.metric("Defeitos Estimados", f"{cap.ppm_total:,.0f} PPM".replace(",", "."))

        if cap.cpk >= 1.33:
            st.success(f"**Veredito:** {cap.classification}")
        elif cap.cpk >= 1.00:
            st.warning(f"**Veredito:** {cap.classification}")
        else:
            st.error(f"**Veredito:** {cap.classification}")

        pad = max((usl - lsl) * 0.22, cap.std_overall * 1.5)
        x_grid = np.linspace(min(lsl - pad, float(np.min(series)) - pad * 0.5), max(usl + pad, float(np.max(series)) + pad * 0.5), 260)
        pdf_overall = stats.norm.pdf(x_grid, loc=cap.mean, scale=cap.std_overall)
        pdf_within = stats.norm.pdf(x_grid, loc=cap.mean, scale=cap.std_within)

        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=series,
                histnorm="probability density",
                name="Observações",
                marker_color="rgba(56, 189, 248, 0.45)",
                nbinsx=14,
            )
        )
        fig.add_trace(go.Scatter(x=x_grid, y=pdf_within, mode="lines", name="Curva Curto Prazo (Within)", line=dict(color="#38BDF8", width=3)))
        fig.add_trace(go.Scatter(x=x_grid, y=pdf_overall, mode="lines", name="Curva Global (Overall)", line=dict(color="#FB923C", width=2, dash="dash")))
        fig.add_vline(x=lsl, line_dash="dash", line_color="#F87171", annotation_text=f"LIE ({lsl:.2f})")
        fig.add_vline(x=(lsl + usl) / 2.0, line_dash="dot", line_color="#34D399", annotation_text="Alvo")
        fig.add_vline(x=usl, line_dash="dash", line_color="#F87171", annotation_text=f"LSE ({usl:.2f})")
        fig.update_layout(
            title="Distribuição de Capabilidade vs. Limites de Especificação",
            xaxis_title="Característica Crítica da Qualidade (CTQ)",
            yaxis_title="Densidade",
            template="plotly_dark",
            height=430,
        )
        st.plotly_chart(fig, width="stretch")


def render_analyze(df: pd.DataFrame) -> None:
    st.title("🔬 Analyze — Pareto, Testes de Hipóteses e Regressão Múltipla")

    base_df = df[df["fase_dmaic"] == "1. Baseline (Antes)"]
    tab_hyp, tab_reg = st.tabs(
        ["1️⃣ Pareto 80/20 & ANOVA entre Turnos", "2️⃣ Regressão Linear Múltipla OLS (R², VIF & Resíduos)"]
    )

    with tab_hyp:
        col_p, col_h = st.columns([1.05, 1.15])

        with col_p:
            st.subheader("Gráfico de Pareto das Fontes de Desvio")
            counts = base_df["causa_perda"].value_counts().reset_index()
            counts.columns = ["Causa", "Ocorrencias"]
            counts["Pct"] = 100.0 * counts["Ocorrencias"] / counts["Ocorrencias"].sum()
            counts["Acumulado"] = counts["Pct"].cumsum()

            fig_p = make_subplots(specs=[[{"secondary_y": True}]])
            fig_p.add_trace(
                go.Bar(x=counts["Causa"], y=counts["Ocorrencias"], name="Ocorrências", marker_color="#38BDF8"),
                secondary_y=False,
            )
            fig_p.add_trace(
                go.Scatter(x=counts["Causa"], y=counts["Acumulado"], name="% Acumulado", mode="lines+markers", line=dict(color="#FB923C", width=3)),
                secondary_y=True,
            )
            fig_p.add_hline(y=80.0, line_dash="dash", line_color="#F87171", secondary_y=True, annotation_text="Corte 80%", annotation_position="bottom right")
            fig_p.update_yaxes(title_text="Frequência", secondary_y=False)
            fig_p.update_yaxes(title_text="% Acumulado", range=[0, 105], secondary_y=True)
            fig_p.update_layout(template="plotly_dark", height=410, margin=dict(t=30, b=40))
            st.plotly_chart(fig_p, width="stretch")

        with col_h:
            st.subheader("Comparação Estatística Entre Turnos (Baseline)")
            groups = {
                turno: grp["umidade_pct"].to_numpy()
                for turno, grp in sorted(base_df.groupby("turno"), key=lambda x: x[0])
            }
            hyp = compare_groups_hypothesis(groups, alpha=0.05)

            fig_b = go.Figure()
            palette = {"Turno A": "#38BDF8", "Turno B": "#34D399", "Turno C": "#FB923C"}
            for t_name, vals in groups.items():
                fig_b.add_trace(
                    go.Box(
                        y=vals,
                        name=t_name,
                        boxpoints="all",
                        jitter=0.35,
                        pointpos=-1.5,
                        marker_color=palette.get(t_name, "#38BDF8"),
                    )
                )
            fig_b.add_hline(y=4.50, line_dash="dash", line_color="#F87171", annotation_text="LSE (4,50%)", annotation_position="top left")
            fig_b.add_hline(y=2.50, line_dash="dash", line_color="#F87171", annotation_text="LIE (2,50%)", annotation_position="bottom left")
            fig_b.update_layout(template="plotly_dark", yaxis_title="Umidade Residual (%)", height=410, margin=dict(t=30, b=40))
            st.plotly_chart(fig_b, width="stretch")

        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Teste Selecionado", str(hyp["test_used"]).split(" ")[0])
        h2.metric("Estatística do Teste", f"{hyp['statistic']:.3f}")
        h3.metric("P-valor", f"{hyp['p_value']:.2e}")
        h4.metric("Variância Explicada (η²)", f"{hyp['eta_squared'] * 100:.1f}%")

        if hyp["reject_h0"]:
            st.warning(f"**Conclusão Estatística:** {hyp['conclusion']}")
        else:
            st.info(f"**Conclusão Estatística:** {hyp['conclusion']}")

        st.dataframe(
            hyp["summary_table"].style.format(
                {
                    "Media": "{:.3f}",
                    "Mediana": "{:.3f}",
                    "Desvio_Padrao": "{:.3f}",
                    "Shapiro_W": "{:.4f}",
                    "P_Valor_Normalidade": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with tab_reg:
        st.subheader("Modelagem de Equação de Transferência — Regressão Linear Múltipla ($Y = f(X_1, X_2)$)")
        st.write(
            "Quantifica o impacto simultâneo da **Temperatura de Entrada (°C)** e da **Vazão de Alimentação (L/h)** "
            "sobre a **Umidade Residual (%)**, validando multicolinearidade (**VIF < 5**) e normalidade dos resíduos."
        )
        reg = fit_multiple_regression(
            base_df,
            target_col="umidade_pct",
            feature_cols=["temperatura_c", "vazao_lh"],
        )

        g1, g2, g3, g4 = st.columns(4)
        g1.metric("R² (Explicação)", f"{reg['r2'] * 100:.1f}%")
        g2.metric("R² Ajustado", f"{reg['adj_r2'] * 100:.1f}%")
        g3.metric("P-valor Global (Teste F)", f"{reg['f_pvalue']:.2e}")
        g4.metric("Shapiro-Wilk Resíduos", f"p = {reg['resid_shapiro_p']:.3f}", "Resíduos Normais" if reg["resid_shapiro_p"] >= 0.05 else "Atenção")

        st.dataframe(
            reg["coef_table"].style.format(
                {
                    "Coeficiente": "{:+.4f}",
                    "Erro_Padrao": "{:.4f}",
                    "Estatistica_t": "{:+.2f}",
                    "P_Valor": "{:.4e}",
                    "VIF": "{:.2f}",
                },
                na_rep="—",
            ),
            width="stretch",
            hide_index=True,
        )

        rc1, rc2 = st.columns(2)
        with rc1:
            min_y = float(min(np.min(reg["y_true"]), np.min(reg["y_pred"])))
            max_y = float(max(np.max(reg["y_true"]), np.max(reg["y_pred"])))
            fig_fit = go.Figure()
            fig_fit.add_trace(
                go.Scatter(x=reg["y_true"], y=reg["y_pred"], mode="markers", name="Lotes", marker=dict(color="#38BDF8", size=9))
            )
            fig_fit.add_trace(
                go.Scatter(x=[min_y, max_y], y=[min_y, max_y], mode="lines", name="Ajuste Ideal (45°)", line=dict(color="#34D399", dash="dash"))
            )
            fig_fit.update_layout(
                title="Umidade Real vs. Predita pelo Modelo OLS",
                xaxis_title="Umidade Observada (%)",
                yaxis_title="Umidade Predita (%)",
                template="plotly_dark",
                height=360,
            )
            st.plotly_chart(fig_fit, width="stretch")

        with rc2:
            fig_res = go.Figure()
            fig_res.add_trace(
                go.Scatter(x=reg["y_pred"], y=reg["residuals"], mode="markers", name="Resíduos", marker=dict(color="#FB923C", size=9))
            )
            fig_res.add_hline(y=0.0, line_dash="dash", line_color="#94A3B8")
            fig_res.update_layout(
                title="Diagnóstico de Homocedasticidade (Resíduos vs. Ajustados)",
                xaxis_title="Valor Ajustado (%)",
                yaxis_title="Resíduo (e = Y - Ŷ)",
                template="plotly_dark",
                height=360,
            )
            st.plotly_chart(fig_res, width="stretch")


def render_improve() -> None:
    st.title("🧪 Improve — DoE Fatorial $2^2$ Editável & Simulador de Set-Point")
    st.write(
        "Edite livremente as réplicas experimentais na matriz abaixo ou utilize os *sliders* do **Simulador de Set-Point** "
        "para testar combinações operacionais na equação de transferência $\\hat{Y} = f(X_1, X_2)$."
    )

    default_doe_df = pd.DataFrame(
        [
            {"Ensaio": "1 (-1, -1)", "Temp_Cod": -1, "Vazao_Cod": -1, "Temperatura_C": 165, "Vazao_Lh": 240, "Rep_1": 4.18, "Rep_2": 4.26, "Rep_3": 4.12},
            {"Ensaio": "2 (+1, -1)", "Temp_Cod": 1,  "Vazao_Cod": -1, "Temperatura_C": 195, "Vazao_Lh": 240, "Rep_1": 3.08, "Rep_2": 3.14, "Rep_3": 3.02},
            {"Ensaio": "3 (-1, +1)", "Temp_Cod": -1, "Vazao_Cod": 1,  "Temperatura_C": 165, "Vazao_Lh": 320, "Rep_1": 4.86, "Rep_2": 4.95, "Rep_3": 4.79},
            {"Ensaio": "4 (+1, +1)", "Temp_Cod": 1,  "Vazao_Cod": 1,  "Temperatura_C": 195, "Vazao_Lh": 320, "Rep_1": 3.44, "Rep_2": 3.51, "Rep_3": 3.39},
        ]
    )

    with st.expander("📋 Matriz Experimental Fatorial 2² (Clique nas células Rep_1, Rep_2 ou Rep_3 para editar)", expanded=False):
        edited_df = st.data_editor(
            default_doe_df,
            disabled=["Ensaio", "Temp_Cod", "Vazao_Cod", "Temperatura_C", "Vazao_Lh"],
            width="stretch",
            hide_index=True,
        )

    y_runs = {
        (int(row["Temp_Cod"]), int(row["Vazao_Cod"])): [float(row["Rep_1"]), float(row["Rep_2"]), float(row["Rep_3"])]
        for _, row in edited_df.iterrows()
    }
    doe = analyze_doe_2k(y_runs)
    eff_df = doe["effects_table"]

    st.subheader("🎛️ Simulador Interativo de Set-Point Operacional")
    s1, s2, s3 = st.columns([1.1, 1.1, 1.0])
    with s1:
        sim_temp = st.slider("Temperatura de Entrada Simulada (°C)", min_value=165.0, max_value=195.0, value=186.0, step=0.5)
    with s2:
        sim_flow = st.slider("Vazão de Alimentação Simulada (L/h)", min_value=240.0, max_value=320.0, value=268.0, step=1.0)

    pred_y = predict_doe_response(doe, a_val=sim_temp, b_val=sim_flow)
    err_target = pred_y - 3.50
    with s3:
        st.metric(
            "Umidade Prevista (Ŷ)",
            f"{pred_y:.3f}%",
            f"Desvio do alvo (3,50%): {err_target:+.3f}%",
            delta_color="off" if abs(err_target) <= 0.12 else "inverse",
        )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Pareto dos Efeitos Padronizados (|t|)")
        sorted_eff = eff_df.sort_values("T_Padronizado", ascending=True)
        fig_eff = go.Figure(
            go.Bar(
                x=sorted_eff["T_Padronizado"],
                y=sorted_eff["Termo"],
                orientation="h",
                marker_color="#38BDF8",
                text=[f"|t| = {v:.2f}" for v in sorted_eff["T_Padronizado"]],
                textposition="auto",
            )
        )
        fig_eff.add_vline(
            x=doe["t_critical"],
            line_dash="dash",
            line_color="#F87171",
            annotation_text=f"t crítico (α=5%) = {doe['t_critical']:.2f}",
        )
        fig_eff.update_layout(template="plotly_dark", xaxis_title="|t| Padronizado", height=390)
        st.plotly_chart(fig_eff, width="stretch")

    with c2:
        st.subheader("Superfície de Contorno — Janela Operacional")
        fig_surf = go.Figure(
            data=go.Contour(
                x=doe["grid_a"],
                y=doe["grid_b"],
                z=doe["grid_y"],
                colorscale="Cividis",
                contours=dict(showlabels=True),
                colorbar=dict(title="Umidade %"),
            )
        )
        fig_surf.add_trace(
            go.Scatter(
                x=[sim_temp],
                y=[sim_flow],
                mode="markers+text",
                text=[f"  ★ {pred_y:.2f}%"],
                textposition="middle right",
                textfont=dict(color="#FFFFFF", size=13),
                marker=dict(color="#38BDF8" if 2.50 <= pred_y <= 4.50 else "#F87171", size=16, symbol="star", line=dict(color="#FFFFFF", width=1.5)),
                name="Set-Point Simulado",
            )
        )
        fig_surf.update_layout(
            template="plotly_dark",
            xaxis_title="Fator A: Temperatura de Entrada (°C)",
            yaxis_title="Fator B: Vazão de Alimentação (L/h)",
            height=390,
        )
        st.plotly_chart(fig_surf, width="stretch")

    b0 = doe["intercept"]
    b1 = doe["effect_a"] / 2.0
    b2 = doe["effect_b"] / 2.0
    b12 = doe["effect_ab"] / 2.0
    st.latex(
        rf"\hat{{Y}} = {b0:.3f} {b1:+.3f}\,X_A {b2:+.3f}\,X_B {b12:+.3f}\,X_A X_B \quad "
        rf"(X_A=\text{{Temp cod.}},\; X_B=\text{{Vazão cod.}})"
    )
    st.dataframe(
        eff_df.style.format(
            {
                "Efeito": "{:+.4f}",
                "Coeficiente_Codificado": "{:+.4f}",
                "T_Padronizado": "{:.2f}",
                "P_Valor": "{:.4e}",
            }
        ),
        width="stretch",
        hide_index=True,
    )


def render_control(df: pd.DataFrame) -> None:
    st.title("📈 Control — CEP por Fases (*Staged I-MR*), Carta $\\bar{X}\\text{-}R$ & Regras de Nelson")

    chart_type = st.radio(
        "Selecione o tipo de Carta de Controle de Shewhart:",
        [
            "1️⃣ Carta I-MR por Fases (Staged: Antes × Pós-DMAIC — Padrão Minitab)",
            "2️⃣ Carta X̄-R por Subgrupos Racionais (n = 2 a 8)",
            "3️⃣ Carta I-MR Apenas Fase Controlada (Lotes 41 a 80)",
        ],
    )

    if chart_type.startswith("1️⃣"):
        staged = calculate_staged_imr_chart(df, value_col="umidade_pct", stage_col="fase_dmaic")
        chart_df = staged["data"]
        stages_tbl = staged["stages_table"]

        band_before = float(stages_tbl.iloc[0]["Largura_Banda_6Sigma"])
        band_after = float(stages_tbl.iloc[1]["Largura_Banda_6Sigma"])
        band_reduction = (1.0 - band_after / band_before) * 100.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Banda ±3σ Baseline", f"±{band_before / 2:.3f}%")
        c2.metric("Banda ±3σ Pós-DMAIC", f"±{band_after / 2:.3f}%", f"-{band_reduction:.0f}% estreitamento", delta_color="inverse")
        c3.metric("Média Estabilizada", f"{stages_tbl.iloc[1]['Media']:.3f}%", "Alvo: 3,500%")
        c4.metric("Alertas (Regras de Nelson)", f"{staged['total_out_of_control']}")

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.10,
            subplot_titles=(
                "Carta de Valores Individuais (I) com Limites ±3σ Calculados por Fase",
                "Carta de Amplitude Móvel (|MR|) por Fase",
            ),
        )

        fig.add_trace(
            go.Scatter(x=chart_df["Amostra"], y=chart_df["Valor_Individual"], mode="lines+markers", name="Umidade (%)", line=dict(color="#38BDF8", width=2)),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=chart_df["Amostra"], y=chart_df["LSC_I"], mode="lines", name="LSC (+3σ por fase)", line=dict(color="#F87171", dash="dash", shape="hv")),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=chart_df["Amostra"], y=chart_df["Linha_Media"], mode="lines", name="Média por fase", line=dict(color="#94A3B8", shape="hv")),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=chart_df["Amostra"], y=chart_df["LIC_I"], mode="lines", name="LIC (-3σ por fase)", line=dict(color="#F87171", dash="dash", shape="hv")),
            row=1,
            col=1,
        )

        alarms = chart_df[chart_df["Fora_Controle"]]
        if not alarms.empty:
            fig.add_trace(
                go.Scatter(
                    x=alarms["Amostra"],
                    y=alarms["Valor_Individual"],
                    mode="markers",
                    name="Violação Regras de Nelson",
                    marker=dict(size=12, color="#F87171", symbol="diamond"),
                    text=alarms["Status"],
                    hovertemplate="Lote %{x}<br>Umidade: %{y:.3f}%<br>%{text}<extra></extra>",
                ),
                row=1,
                col=1,
            )

        fig.add_vline(x=40.5, line_dash="dashdot", line_color="#34D399", annotation_text="Implantação POP + DoE", annotation_position="bottom right")

        fig.add_trace(
            go.Scatter(x=chart_df["Amostra"], y=chart_df["Amplitude_Movel"], mode="lines+markers", name="Amplitude Móvel |MR|", line=dict(color="#34D399", width=2)),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=chart_df["Amostra"], y=chart_df["LSC_MR"], mode="lines", name="LSC (MR por fase)", line=dict(color="#F87171", dash="dash", shape="hv")),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=chart_df["Amostra"], y=chart_df["MR_Medio"], mode="lines", name="MR Médio por fase", line=dict(color="#94A3B8", shape="hv")),
            row=2,
            col=1,
        )

        fig.update_layout(template="plotly_dark", height=580)
        st.plotly_chart(fig, width="stretch")

        st.dataframe(
            stages_tbl.style.format(
                {
                    "Media": "{:.3f}%",
                    "Sigma_Curto_Prazo": "{:.4f}%",
                    "LIC_I": "{:.3f}%",
                    "LSC_I": "{:.3f}%",
                    "Largura_Banda_6Sigma": "{:.3f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        export_df = chart_df

    elif chart_type.startswith("2️⃣"):
        c_sub1, c_sub2 = st.columns([1.3, 1.0])
        with c_sub1:
            scope = st.selectbox(
                "Série analisada na Carta X̄-R:",
                ["Apenas Fase Controlada (Lotes 41 a 80)", "Série Completa (Lotes 1 a 80)"],
            )
        with c_sub2:
            n_sub = st.slider("Tamanho do Subgrupo Racional (n):", min_value=2, max_value=8, value=4)

        src_vals = (
            df[df["fase_dmaic"].str.startswith("2.")]["umidade_pct"].to_numpy()
            if scope.startswith("Apenas")
            else df["umidade_pct"].to_numpy()
        )
        xr = calculate_xbar_r_chart(src_vals, subgroup_size=n_sub)
        sub_df = xr["data"]

        x1, x2, x3, x4 = st.columns(4)
        x1.metric("Média Global (X̿)", f"{xr['x_double_bar']:.3f}%")
        x2.metric("Limites X̄ (LIC / LSC)", f"{xr['lcl_x']:.3f}% a {xr['ucl_x']:.3f}%")
        x3.metric("Amplitude Média (R̄)", f"{xr['r_bar']:.3f}%")
        x4.metric("Subgrupos em Alerta", f"{xr['out_of_control_x'] + xr['out_of_control_r']}")

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.10,
            subplot_titles=(f"Carta X̄ — Médias de Subgrupos (n = {n_sub})", f"Carta R — Amplitudes de Subgrupos (n = {n_sub})"),
        )
        fig.add_trace(
            go.Scatter(x=sub_df["Subgrupo"], y=sub_df["Media_Subgrupo"], mode="lines+markers", name="Média X̄", line=dict(color="#38BDF8", width=2)),
            row=1,
            col=1,
        )
        alarms_x = sub_df[sub_df["Fora_Controle_X"]]
        if not alarms_x.empty:
            fig.add_trace(
                go.Scatter(
                    x=alarms_x["Subgrupo"],
                    y=alarms_x["Media_Subgrupo"],
                    mode="markers",
                    name="Alerta Nelson (X̄)",
                    marker=dict(size=12, color="#F87171", symbol="diamond"),
                    text=alarms_x["Status_Media"],
                ),
                row=1,
                col=1,
            )
        fig.add_hline(y=xr["ucl_x"], line_dash="dash", line_color="#F87171", row=1, col=1, annotation_text="LSC (X̄)")
        fig.add_hline(y=xr["x_double_bar"], line_dash="solid", line_color="#94A3B8", row=1, col=1, annotation_text="X̿")
        fig.add_hline(y=xr["lcl_x"], line_dash="dash", line_color="#F87171", row=1, col=1, annotation_text="LIC (X̄)")

        fig.add_trace(
            go.Scatter(x=sub_df["Subgrupo"], y=sub_df["Amplitude_R"], mode="lines+markers", name="Amplitude R", line=dict(color="#34D399", width=2)),
            row=2,
            col=1,
        )
        fig.add_hline(y=xr["ucl_r"], line_dash="dash", line_color="#F87171", row=2, col=1, annotation_text="LSC (R)")
        fig.add_hline(y=xr["r_bar"], line_dash="solid", line_color="#94A3B8", row=2, col=1, annotation_text="R̄")
        if xr["lcl_r"] > 0:
            fig.add_hline(y=xr["lcl_r"], line_dash="dash", line_color="#F87171", row=2, col=1, annotation_text="LIC (R)")

        fig.update_layout(template="plotly_dark", height=560)
        st.plotly_chart(fig, width="stretch")
        export_df = sub_df

    else:
        view_df = df[df["fase_dmaic"].str.startswith("2.")].reset_index(drop=True)
        imr = calculate_imr_chart(view_df["umidade_pct"].to_numpy())
        chart_df = imr["data"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Linha Central (X̄)", f"{imr['mean']:.3f}%")
        c2.metric("LSC (+3σ)", f"{imr['ucl_i']:.3f}%")
        c3.metric("LIC (-3σ)", f"{imr['lcl_i']:.3f}%")
        c4.metric("Violações (4 Regras de Nelson)", f"{imr['out_of_control_count']}")

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.10,
            subplot_titles=("Carta de Valores Individuais (I) — Fase Controlada", "Carta de Amplitude Móvel (MR)"),
        )
        fig.add_trace(
            go.Scatter(x=chart_df["Amostra"], y=chart_df["Valor_Individual"], mode="lines+markers", name="Umidade (%)", line=dict(color="#38BDF8", width=2)),
            row=1,
            col=1,
        )
        alarm_pts = chart_df[chart_df["Fora_Controle"]]
        if not alarm_pts.empty:
            fig.add_trace(
                go.Scatter(
                    x=alarm_pts["Amostra"],
                    y=alarm_pts["Valor_Individual"],
                    mode="markers",
                    name="Alerta Nelson",
                    marker=dict(size=12, color="#F87171", symbol="diamond"),
                    text=alarm_pts["Status"],
                ),
                row=1,
                col=1,
            )
        fig.add_hline(y=imr["ucl_i"], line_dash="dash", line_color="#F87171", row=1, col=1, annotation_text="LSC")
        fig.add_hline(y=imr["mean"], line_dash="solid", line_color="#94A3B8", row=1, col=1, annotation_text="Média")
        fig.add_hline(y=imr["lcl_i"], line_dash="dash", line_color="#F87171", row=1, col=1, annotation_text="LIC")

        fig.add_trace(
            go.Scatter(x=chart_df["Amostra"], y=chart_df["Amplitude_Movel"], mode="lines+markers", name="Amplitude Móvel |MR|", line=dict(color="#34D399", width=2)),
            row=2,
            col=1,
        )
        fig.add_hline(y=imr["ucl_mr"], line_dash="dash", line_color="#F87171", row=2, col=1, annotation_text="LSC (MR)")
        fig.add_hline(y=imr["mr_bar"], line_dash="solid", line_color="#94A3B8", row=2, col=1, annotation_text="MR Médio")

        fig.update_layout(template="plotly_dark", height=560)
        st.plotly_chart(fig, width="stretch")
        export_df = chart_df

    st.caption(
        "Regras de Nelson ativas: R1 (além de ±3σ), R2 (≥7 pontos consecutivos do mesmo lado da média), "
        "R3 (≥6 pontos consecutivos em ascensão/queda contínua) e R4 (2 de 3 pontos além de ±2σ)."
    )
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Baixar Relatório de Monitoramento CEP (.csv)",
        data=csv_bytes,
        file_name="relatorio_cep_shewhart.csv",
        mime="text/csv",
    )


def render_contact() -> None:
    st.title("📬 Contato & Conexões Profissionais")
    st.write(
        "Aberto a conexões técnicas, projetos de **Melhoria Contínua, Engenharia/Análise de Processos, "
        "Qualidade Industrial e Inteligência Operacional** no Vale do Paraíba — SP e região."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            "### Anderson Pereira Miranda Soares\n"
            "- 📍 **Localização:** Pindamonhangaba — SP (Vale do Paraíba)\n"
            "- 💼 **LinkedIn:** [linkedin.com/in/anderson-soares-3819572b8](https://www.linkedin.com/in/anderson-soares-3819572b8/)\n"
            "- 💻 **GitHub:** [github.com/analista-AndersonSoares](https://github.com/analista-AndersonSoares)\n"
            "- ✉️ **E-mail:** `andersonpmsoares@outlook.com`"
        )
    with c2:
        st.markdown(
            "### Diferenciais Técnicos\n"
            "- **Chão de fábrica + Dados:** +10 anos de operação industrial química somados a SQL, Python e Power BI.\n"
            "- **Rigor Metodológico:** Lean Six Sigma Green Belt (cursando Black Belt — FM2S), BPM/SIPOC, CEP, OEE e RNC/CAPA.\n"
            "- **Sistemas & Governança:** Interface entre áreas de negócio e TI, ERP/SAP, automação de rotinas e documentação viva (POPs)."
        )


if __name__ == "__main__":
    main()
