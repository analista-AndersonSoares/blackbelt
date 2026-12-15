<p align="center">
  <img src="assets/banner_blackbelt_quality40.png" alt="Suíte Interativa Lean Six Sigma Black Belt & Quality 4.0 — Anderson Soares" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Lean_Six_Sigma-Black_Belt_Suite-0F2335?style=for-the-badge&logoColor=38BDF8" alt="Lean Six Sigma Black Belt"/>
  <img src="https://img.shields.io/badge/Python-3.10%2B-1E3A5F?style=for-the-badge&logo=python&logoColor=38BDF8" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/Streamlit-Interactive_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/SciPy_%26_Plotly-Statistical_Engine-0EA5E9?style=for-the-badge" alt="SciPy & Plotly"/>
  <a href="https://www.linkedin.com/in/anderson-soares-3819572b8/">
    <img src="https://img.shields.io/badge/LinkedIn-Anderson_Soares-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"/>
  </a>
</p>

# 🥋 Portfólio Lean Six Sigma Black Belt & Quality 4.0 (Python + Streamlit)

Suíte analítica interativa desenvolvida em **Python (`Streamlit`, `SciPy`, `NumPy`, `Pandas` e `Plotly`)** para aplicar o roteiro **DMAIC** de ponta a ponta na engenharia e no controle de processos — substituindo análises manuais dispersas por **estatística inferencial reprodutível, Planejamento de Experimentos (DoE) e Controle Estatístico de Processos (CEP)**.

> **Diferencial prático deste projeto:** construído a partir da convergência entre **+10 anos de operação na indústria química, laboratório de qualidade e tratamento de água/efluentes** com **automação em Python, SQL e sistemas ERP**. Cada módulo traduz ferramentas clássicas de Black Belt para problemas reais de variabilidade operacional.

---

## 📊 Prévia Visual da Aplicação (Caso Sintético de 80 Lotes)

<p align="center">
  <img src="assets/dashboard_preview_dmaic.png" alt="Painel DMAIC — Capabilidade, ANOVA, DoE 2² e Carta Shewhart I-MR" width="100%"/>
</p>

*Nota de conformidade e transparência: todos os dados de processo incluídos em [`data/exemplo_processo_secagem.csv`](data/exemplo_processo_secagem.csv) são **100% sintéticos**, modelados matematicamente para fins didáticos e de demonstração técnica.*

---

## 🧭 Arquitetura Técnica no Roteiro DMAIC

```mermaid
flowchart LR
    D["1. DEFINE\nSIPOC, VOC & Árvore CTQ"] --> M["2. MEASURE\nMSA (Gage R&R ANOVA)\n& Capabilidade (Cp/Cpk/Ppk)"]
    M --> A["3. ANALYZE\nPareto 80/20 + Shapiro-Wilk\nLevene + ANOVA / Kruskal-Wallis"]
    A --> I["4. IMPROVE\nDoE Fatorial 2² com Réplicas\n& Superfície de Contorno"]
    I --> C["5. CONTROL\nCartas de Shewhart (I-MR)\n& Detecção de Causas Especiais"]
```

### O Que Cada Módulo Entrega na Prática

| Etapa DMAIC | Módulo no App & Motor Python | Métodos Estatísticos Implementados | Decisão Operacional Gerada |
|---|---|---|---|
| **Define & COPQ** | Matriz SIPOC + `calculate_copq_savings()` | Desdobramento CTQ (`LIE` / `LSE`) e tradução de redução de PPM em **Hard Savings (R\$/ano), COPQ, ROI e Payback**. | Conecta metas estatísticas diretamente ao retorno financeiro do negócio. |
| **Measure** | `calculate_gage_rr()` & `calculate_capability()` | **Gage R&R Cruzado via ANOVA** (`%GRR`, repetibilidade, reprodutibilidade, `ndc` padrão AIAG) + **$C_p, C_{pk}, P_p, P_{pk}$**, **PPM** e **Nível Sigma** (+ upload de CSV próprio com **auto-escala inteligente**). | Comprova se o sistema de medição é confiável antes de diagnosticar o processo. |
| **Analyze** | `compare_groups_hypothesis()` & `fit_multiple_regression()` | **Pareto 80/20**, **Shapiro-Wilk**, **Levene**, **ANOVA / Kruskal-Wallis** ($\alpha = 5\%$, $\eta^2$) e **Regressão Linear Múltipla OLS** ($R^2$, $R^2_{\text{aj.}}$, **VIF** de multicolinearidade e diagnóstico de resíduos). | Separa ruído aleatório de diferenças reais e quantifica a equação $Y = f(X)$. |
| **Improve** | `analyze_doe_2k()` & `predict_doe_response()` | **Experimento Fatorial $2^2$** com matriz editável na tela, teste $t$ dos efeitos padronizados ($A$, $B$ e $A \times B$), **Simulador de Set-Point em tempo real** e **Superfície de Contorno 2D**. | Permite simular e cravar o *set-point* ótimo antes de alterar o processo real. |
| **Control** | `calculate_staged_imr_chart()` & `calculate_xbar_r_chart()` | **Carta $I\text{-}MR$ por Fases (*Staged*, padrão Minitab)**, **Carta $\bar{X}\text{-}R$ por subgrupos ($n = 2..8$)**, **4 Regras de Nelson / Western Electric** e exportação de relatório `.csv`. | Evidencia o estreitamento das bandas $\pm 3\sigma$ e detecta causas especiais precocemente. |

---

## 🗂️ Estrutura do Repositório

```text
blackbelt/
├── .streamlit/
│   └── config.toml                   # Tema visual corporativo unificado (Dark Navy & Cyan)
├── app_blackbelt.py                  # Aplicação web interativa completa em Streamlit (6 módulos)
├── requirements.txt                  # Dependências do ambiente Python
├── LICENSE                           # Licença MIT
├── assets/
│   ├── banner_blackbelt_quality40.png
│   └── dashboard_preview_dmaic.png
├── data/
│   └── exemplo_processo_secagem.csv  # Dataset sintético (80 lotes: Baseline vs. Pós-DMAIC)
├── docs/
│   └── segundo_cerebro_quality40.md  # Base de estudo Master Black Belt & Quality 4.0 (Gemini Notebook)
├── src/
│   ├── __init__.py
│   └── six_sigma_stats.py            # Motor estatístico (COPQ, MSA, Capabilidade, ANOVA, OLS, DoE, CEP)
└── tests/
    └── test_six_sigma_stats.py       # Testes unitários + testes E2E de interface (Streamlit AppTest)
```

---

## 🚀 Como Executar Localmente

```bash
# 1. Clone o repositório
git clone https://github.com/analista-AndersonSoares/blackbelt.git
cd blackbelt

# 2. Crie um ambiente virtual (opcional) e instale as dependências
pip install -r requirements.txt

# 3. Execute os testes unitários do motor estatístico
python -m unittest discover -s tests -v

# 4. Inicie a aplicação interativa no navegador
streamlit run app_blackbelt.py
```

---

## 🧠 Documentação Complementar — Segundo Cérebro (Quality 4.0)

Além do código-fonte, a pasta [`docs/segundo_cerebro_quality40.md`](docs/segundo_cerebro_quality40.md) documenta a curadoria técnica realizada com **Google Gemini Notebook** integrando literatura de Seis Sigma, Python científico e SQL analítico — origem direta dos módulos de **Gage R&R** e **CEP automatizado** construídos neste repositório.

---

## 👨‍💻 Autor & Contato

**Anderson Pereira Miranda Soares**
*Analista de Processos & Melhoria Contínua | Lean Six Sigma Green Belt (cursando Black Belt — FM2S) | Técnico em Química (CRQ-IV Ativo) | Graduando em Gestão Empresarial (FATEC)*

- 💼 **LinkedIn:** [linkedin.com/in/anderson-soares-3819572b8](https://www.linkedin.com/in/anderson-soares-3819572b8/)
- 💻 **GitHub:** [github.com/analista-AndersonSoares](https://github.com/analista-AndersonSoares)
- ✉️ **E-mail:** [andersonpmsoares@outlook.com](mailto:andersonpmsoares@outlook.com)
