"""Portfólio Interativo Lean Six Sigma Black Belt & Quality 4.0 — Anderson Soares.

Aplicação Streamlit completa cobrindo o ciclo DMAIC com estatística inferencial,
MSA (Gage R&R), Capabilidade (Cp/Cpk/Pp/Ppk), Planejamento de Experimentos (DoE 2²)
e Controle Estatístico de Processos (Cartas de Shewhart I-MR).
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
    calculate_gage_rr,
    calculate_imr_chart,
    compare_groups_hypothesis,
    generate_drying_process_dataset,
)

st.set_page_config(
    page_title="Portfólio Black Belt & Quality 4.0 | Anderson Soares",
    page_icon="🥋",
    layout="wide",
)

DATA_PATH = Path(__file__).parent / "data" / "exemplo_processo_secagem.csv"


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


def main() -> None:
    st.sidebar.markdown("## 🥋 Lean Six Sigma Black Belt")
    st.sidebar.caption("Quality 4.0 • Estatística Aplicada & Controle de Processos")

    page = st.sidebar.radio(
        "Módulos do Portfólio:",
        [
            "🏠 Visão Geral & Perfil",
            "📐 D & M | SIPOC, MSA & Capabilidade",
            "🔬 A | Inferência, ANOVA & Pareto",
            "🧪 I | Experimentos (DoE 2²)",
            "📈 C | Controle Estatístico (CEP I-MR)",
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

    if page == "🏠 Visão Geral & Perfil":
        render_overview(df)
    elif page == "📐 D & M | SIPOC, MSA & Capabilidade":
        render_define_measure(df)
    elif page == "🔬 A | Inferência, ANOVA & Pareto":
        render_analyze(df)
    elif page == "🧪 I | Experimentos (DoE 2²)":
        render_improve()
    elif page == "📈 C | Controle Estatístico (CEP I-MR)":
        render_control(df)
    elif page == "📬 Contato & Links":
        render_contact()


def render_overview(df: pd.DataFrame) -> None:
    st.title("🥋 Portfólio Lean Six Sigma Black Belt & Quality 4.0")
    st.caption(
        "Aplicação interativa em Python para diagnóstico de variabilidade, inferência estatística, "
        "modelagem experimental (DoE) e Controle Estatístico de Processos (CEP)."
    )

    base = df[df["fase_dmaic"].str.startswith("1.")]["umidade_pct"]
    post = df[df["fase_dmaic"].str.startswith("2.")]["umidade_pct"]
    cap_before = calculate_capability(base, lsl=2.50, usl=4.50)
    cap_after = calculate_capability(post, lsl=2.50, usl=4.50)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Cpk Baseline (Simulação)", f"{cap_before.cpk:.2f}", "Incapaz (< 1,00)", delta_color="inverse")
    k2.metric("Cpk Pós-DMAIC", f"{cap_after.cpk:.2f}", f"+{cap_after.cpk - cap_before.cpk:.2f} ganho de capabilidade")
    k3.metric("Redução de Desvio-Padrão", f"{cap_after.std_overall:.3f}%", f"-{(1 - cap_after.std_overall / cap_before.std_overall) * 100:.0f}% dispersão")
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
            "- **D (Define):** Estruturação de escopo, Árvore CTQ e Matriz SIPOC de ponta a ponta.\n"
            "- **M (Measure):** Validação do sistema de medição via **Gage R&R (ANOVA)** e estudo de **Capabilidade ($C_p, C_{pk}, P_p, P_{pk}$)**.\n"
            "- **A (Analyze):** Estratificação por **Pareto (80/20)** e testes de hipóteses (**Shapiro-Wilk, Levene, ANOVA / Kruskal-Wallis**).\n"
            "- **I (Improve):** **Planejamento de Experimentos (DoE Fatorial $2^2$)** com superfície de resposta para definir janela ótima.\n"
            "- **C (Control):** **Cartas de Shewhart ($I\\text{-}MR$)** automatizadas com regras de detecção de causas especiais."
        )
        st.caption(
            "Nota de transparência: os conjuntos de dados incluídos neste repositório são 100% sintéticos e foram modelados "
            "exclusivamente para fins didáticos e demonstração técnica de engenharia de processos."
        )


def render_define_measure(df: pd.DataFrame) -> None:
    st.title("📐 Define & Measure — SIPOC, Sistema de Medição (MSA) e Capabilidade")

    tab_sipoc, tab_msa, tab_cap = st.tabs(
        ["1️⃣ Matriz SIPOC & CTQ", "2️⃣ MSA — Gage R&R (AIAG)", "3️⃣ Capabilidade (Cp / Cpk / Ppk)"]
    )

    with tab_sipoc:
        st.subheader("Caso de Estudo Sintético: Estabilização de Umidade Residual em Secagem Térmica")
        st.write(
            "**Problema de Negócio (Didático):** Alta variabilidade na umidade final do pó entre turnos operacionais, "
            "gerando reprocesso por umidade acima de `4,50%` e gasto energético excessivo abaixo de `2,50%`."
        )
        sipoc_df = pd.DataFrame(
            [
                {
                    "Suppliers (Fornecedores)": "Preparo de Emulsão",
                    "Inputs (Entradas)": "Emulsão homogeneizada (sólidos e viscosidade)",
                    "Process (Etapa Macro)": "1. Alimentação e Bombeamento",
                    "Outputs (Saídas)": "Vazão contínua para câmara térmica",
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
                    "Outputs (Saídas)": "Laudo de umidade (%) e apontamento de lote",
                    "Customers (Clientes)": "Expedição & Cliente Final",
                },
            ]
        )
        st.dataframe(sipoc_df, use_container_width=True, hide_index=True)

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
        st.dataframe(
            res_msa["table"].style.format(
                {
                    "Desvio_Padrao": "{:.4f}",
                    "%_Variacao_Estudo": "{:.2f}%",
                    "%_Contribuicao_Variancia": "{:.2f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tab_cap:
        st.subheader("Análise de Capabilidade do Processo ($C_p, C_{pk}, P_p, P_{pk}$)")
        c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([1.4, 1, 1])

        with c_ctrl1:
            dataset_choice = st.selectbox(
                "Selecione a fase do dataset ou envie um CSV próprio:",
                ["1. Baseline (Antes)", "2. Pós-DMAIC (Controlado)", "Upload de CSV próprio"],
            )
        with c_ctrl2:
            lsl = st.number_input("Limite Inferior — LIE (%)", value=2.50, step=0.10)
        with c_ctrl3:
            usl = st.number_input("Limite Superior — LSE (%)", value=4.50, step=0.10)

        series = df[df["fase_dmaic"] == "1. Baseline (Antes)"]["umidade_pct"].to_numpy()
        if dataset_choice == "2. Pós-DMAIC (Controlado)":
            series = df[df["fase_dmaic"] == "2. Pós-DMAIC (Controlado)"]["umidade_pct"].to_numpy()
        elif dataset_choice == "Upload de CSV próprio":
            uploaded = st.file_uploader("Envie um CSV contendo uma coluna numérica:", type=["csv"])
            if uploaded is not None:
                up_df = pd.read_csv(uploaded)
                num_cols = up_df.select_dtypes(include=[np.number]).columns.tolist()
                if num_cols:
                    chosen_col = st.selectbox("Coluna numérica para análise:", num_cols)
                    series = up_df[chosen_col].dropna().to_numpy()
                else:
                    st.warning("Nenhuma coluna numérica encontrada no CSV enviado. Exibindo Baseline.")

        cap = calculate_capability(series, lsl=lsl, usl=usl)

        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Média (μ)", f"{cap.mean:.3f}")
        p2.metric("Cp (Potencial)", f"{cap.cp:.2f}")
        p3.metric("Cpk (Curto Prazo)", f"{cap.cpk:.2f}")
        p4.metric("Ppk (Longo Prazo)", f"{cap.ppk:.2f}")
        p5.metric("Defeitos Estimados", f"{cap.ppm_total:.0f} PPM")

        if cap.cpk >= 1.33:
            st.success(f"**Veredito:** {cap.classification}")
        elif cap.cpk >= 1.00:
            st.warning(f"**Veredito:** {cap.classification}")
        else:
            st.error(f"**Veredito:** {cap.classification}")

        x_grid = np.linspace(min(lsl - 0.4, float(np.min(series)) - 0.2), max(usl + 0.4, float(np.max(series)) + 0.2), 250)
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
        st.plotly_chart(fig, use_container_width=True)


def render_analyze(df: pd.DataFrame) -> None:
    st.title("🔬 Analyze — Estratificação (Pareto 80/20) e Testes de Hipóteses")

    base_df = df[df["fase_dmaic"] == "1. Baseline (Antes)"]

    col_p, col_h = st.columns([1.05, 1.15])

    with col_p:
        st.subheader("1. Gráfico de Pareto das Fontes de Desvio")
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
        fig_p.add_hline(y=80.0, line_dash="dash", line_color="#F87171", secondary_y=True, annotation_text="Corte 80%")
        fig_p.update_yaxes(title_text="Frequência", secondary_y=False)
        fig_p.update_yaxes(title_text="% Acumulado", range=[0, 105], secondary_y=True)
        fig_p.update_layout(template="plotly_dark", height=420, margin=dict(t=30, b=40))
        st.plotly_chart(fig_p, use_container_width=True)

    with col_h:
        st.subheader("2. Comparação Estatística Entre Turnos (Baseline)")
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
        fig_b.add_hline(y=4.50, line_dash="dash", line_color="#F87171", annotation_text="LSE (4,50%)")
        fig_b.add_hline(y=2.50, line_dash="dash", line_color="#F87171", annotation_text="LIE (2,50%)")
        fig_b.update_layout(template="plotly_dark", yaxis_title="Umidade Residual (%)", height=420, margin=dict(t=30, b=40))
        st.plotly_chart(fig_b, use_container_width=True)

    st.markdown("### Laudo Inferencial Automatizado (`SciPy`)")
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
        use_container_width=True,
        hide_index=True,
    )


def render_improve() -> None:
    st.title("🧪 Improve — Planejamento de Experimentos (DoE Fatorial $2^2$)")
    st.write(
        "Modelagem experimental de 2 fatores em 2 níveis com 3 réplicas por vértice ($N = 12$ ensaios) para encontrar "
        "a **janela operacional ótima** que crava a umidade residual no alvo de **3,50%**."
    )

    y_runs = {
        (-1, -1): [4.18, 4.26, 4.12],  # 165°C, 240 L/h
        (1, -1): [3.08, 3.14, 3.02],   # 195°C, 240 L/h
        (-1, 1): [4.86, 4.95, 4.79],   # 165°C, 320 L/h
        (1, 1): [3.44, 3.51, 3.39],    # 195°C, 320 L/h
    }
    doe = analyze_doe_2k(y_runs)
    eff_df = doe["effects_table"]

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
                text=[f"t = {v:.2f}" for v in sorted_eff["T_Padronizado"]],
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
        st.plotly_chart(fig_eff, use_container_width=True)

    with c2:
        st.subheader("Superfície de Contorno — Umidade Estimada (%)")
        fig_surf = go.Figure(
            data=go.Contour(
                x=doe["grid_a"],
                y=doe["grid_b"],
                z=doe["grid_y"],
                colorscale="Blues",
                contours=dict(showlabels=True),
                colorbar=dict(title="Umidade %"),
            )
        )
        fig_surf.add_trace(
            go.Scatter(
                x=[186.0],
                y=[268.0],
                mode="markers+text",
                text=["Set-point Ótimo (186°C | 268 L/h → ~3,50%)"],
                textposition="top center",
                marker=dict(color="#34D399", size=14, symbol="star"),
                name="Ponto Ótimo",
            )
        )
        fig_surf.update_layout(
            template="plotly_dark",
            xaxis_title="Fator A: Temperatura de Entrada (°C)",
            yaxis_title="Fator B: Vazão de Alimentação (L/h)",
            height=390,
        )
        st.plotly_chart(fig_surf, use_container_width=True)

    b0 = doe["intercept"]
    b1 = doe["effect_a"] / 2.0
    b2 = doe["effect_b"] / 2.0
    b12 = doe["effect_ab"] / 2.0
    st.latex(
        rf"\hat{{Y}}_{{\text{{Umidade}}}} = {b0:.3f} {b1:+.3f}\,X_{{\text{{Temp}}}} "
        rf"{b2:+.3f}\,X_{{\text{{Vazão}}}} {b12:+.3f}\,X_{{\text{{Temp}}}}X_{{\text{{Vazão}}}}"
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
        use_container_width=True,
        hide_index=True,
    )


def render_control(df: pd.DataFrame) -> None:
    st.title("📈 Control — Cartas de Controle de Shewhart ($I\\text{-}MR$)")

    phase_mode = st.radio(
        "Visualização da Série Temporal:",
        ["Comparativo Completo (Lotes 1 a 80: Antes × Pós-DMAIC)", "Apenas Fase Controlada (Lotes 41 a 80)"],
        horizontal=True,
    )

    view_df = df if phase_mode.startswith("Comparativo") else df[df["fase_dmaic"].str.startswith("2.")].reset_index(drop=True)
    imr = calculate_imr_chart(view_df["umidade_pct"].to_numpy())
    chart_df = imr["data"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Linha Central (X̄)", f"{imr['mean']:.3f}%")
    c2.metric("LSC (UCL +3σ)", f"{imr['ucl_i']:.3f}%")
    c3.metric("LIC (LCL -3σ)", f"{imr['lcl_i']:.3f}%")
    c4.metric("Pontos com Causa Especial", f"{imr['out_of_control_count']}")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=("Carta de Valores Individuais (I)", "Carta de Amplitude Móvel (MR)"),
    )

    normal_pts = chart_df[~chart_df["Fora_Controle"]]
    alarm_pts = chart_df[chart_df["Fora_Controle"]]

    fig.add_trace(
        go.Scatter(
            x=chart_df["Amostra"],
            y=chart_df["Valor_Individual"],
            mode="lines+markers",
            name="Umidade (%)",
            line=dict(color="#38BDF8", width=2),
            marker=dict(size=7, color="#38BDF8"),
        ),
        row=1,
        col=1,
    )
    if not alarm_pts.empty:
        fig.add_trace(
            go.Scatter(
                x=alarm_pts["Amostra"],
                y=alarm_pts["Valor_Individual"],
                mode="markers",
                name="Causa Especial Detectada",
                marker=dict(size=12, color="#F87171", symbol="diamond"),
                text=alarm_pts["Status"],
            ),
            row=1,
            col=1,
        )

    fig.add_hline(y=imr["ucl_i"], line_dash="dash", line_color="#F87171", row=1, col=1, annotation_text="LSC")
    fig.add_hline(y=imr["mean"], line_dash="solid", line_color="#94A3B8", row=1, col=1, annotation_text="Média")
    fig.add_hline(y=imr["lcl_i"], line_dash="dash", line_color="#F87171", row=1, col=1, annotation_text="LIC")

    if phase_mode.startswith("Comparativo"):
        fig.add_vline(x=40.5, line_dash="dashdot", line_color="#34D399", annotation_text="Implantação POP + Set-point DoE")

    fig.add_trace(
        go.Scatter(
            x=chart_df["Amostra"],
            y=chart_df["Amplitude_Movel"],
            mode="lines+markers",
            name="Amplitude Móvel |MR|",
            line=dict(color="#34D399", width=2),
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=imr["ucl_mr"], line_dash="dash", line_color="#F87171", row=2, col=1, annotation_text="LSC (MR)")
    fig.add_hline(y=imr["mr_bar"], line_dash="solid", line_color="#94A3B8", row=2, col=1, annotation_text="MR Médio")

    fig.update_layout(template="plotly_dark", height=580, showlegend=True)
    st.plotly_chart(fig, use_container_width=True)

    csv_bytes = chart_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Baixar Relatório de Monitoramento CEP (.csv)",
        data=csv_bytes,
        file_name="relatorio_cep_imr.csv",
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
