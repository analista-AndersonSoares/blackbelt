# 🧠 Segundo Cérebro — Lean Six Sigma Black Belt & Quality 4.0

Documentação da base de conhecimento estruturada no **Google NotebookLM / Gemini Notebook** para integrar a metodologia clássica do **Lean Six Sigma (DMAIC)** à engenharia moderna de dados com **Python e SQL**.

- 🔗 **Caderno Interativo (Gemini Notebook):** [Estudar Análise e Ciência de Dados aplicada ao Six Sigma](https://notebook.google.com/notebook/7fecdc24-2b2a-4c70-b93c-71afd51fea43)

---

## 1. Objetivo Técnico

Construir uma arquitetura de consulta confiável (*Grounded Knowledge Base*) que conecte a tomada de decisão estatística de um **Black Belt** (MSA, Capabilidade, Testes de Hipóteses, ANOVA, DoE e CEP) com pipelines reprodutíveis em **Python (`Pandas`, `NumPy`, `SciPy`, `Plotly`, `Streamlit`)** e **SQL (`PostgreSQL` / `SQLite`)**, superando limitações de planilhas manuais ou softwares proprietários fechados.

---

## 2. Fontes Curadas da Base de Conhecimento

1. **Documentação Oficial do Python 3 & Ecossistema Científico (`NumPy`, `SciPy`, `Pandas`):** referência primária para manipulação vetorial, testes paramétricos/não-paramétricos e reprodutibilidade estatística.
2. **Documentação Oficial de Bancos Relacionais (`PostgreSQL` & `SQLite`):** referência para extração confiável na origem, construção de *Common Table Expressions* (CTEs), janelas analíticas e estratificação na fase *Measure*.
3. **Literatura Técnica de Lean Six Sigma & Controle Estatístico de Processos (Shewhart / AIAG / Montgomery):** fundamentos matemáticos de variabilidade, MSA (*Gage R&R*), índices de capabilidade ($C_p, C_{pk}, P_p, P_{pk}$), inferência e Planejamento de Experimentos (*DoE*).

---

## 3. Diretriz de Sistema (*System Prompt* do Mentor Técnico)

> *"Você é um Especialista Master Black Belt em Lean Six Sigma e Cientista de Dados Sênior focado em Quality 4.0. Sua função é atuar como mentor técnico e assistente especialista em melhoria contínua e análise avançada de processos:*
> *1. Responda utilizando estritamente o conteúdo das fontes fornecidas no caderno, citando a origem técnica.*
> *2. Conecte cada etapa do roteiro DMAIC com técnicas práticas de estatística inferencial e programação em Python/SQL.*
> *3. Explique conceitos críticos (P-valor, poder do teste, capabilidade, interação em DoE e cartas de controle) com rigor matemático.*
> *4. Quando houver lacunas de código pronto nas fontes teóricas, aponte explicitamente que módulo prático deve ser construído."*

---

## 4. Síntese: Python Aplicado ao Roteiro DMAIC (Quality 4.0)

| Fase | Objetivo do Black Belt | Implementação em Python & SQL |
|---|---|---|
| **D — Define** | Delimitar problema, Voz do Cliente (VOC), Árvore CTQ, SIPOC e meta financeira/operacional. | Extração histórica via **SQL (CTEs)** e estruturação de indicadores críticos de negócio. |
| **M — Measure** | Garantir confiabilidade da medição (**MSA / Gage R&R**) e medir estabilidade/capabilidade atual ($C_p, C_{pk}$). | Decomposição de variância via **ANOVA** (`peca × operador`) e estimação de $\hat{\sigma}_{\text{within}} = \overline{MR}/d_2$ com `NumPy` e `SciPy`. |
| **A — Analyze** | Comprovar estatisticamente causas-raiz ($Y = f(X)$) separando ruído aleatório de efeito real. | Estratificação **Pareto 80/20**, **Shapiro-Wilk**, **Levene**, **ANOVA One-Way** e **Kruskal-Wallis** (`scipy.stats`). |
| **I — Improve** | Modelar interações entre parâmetros operacionais e definir a janela ótima de trabalho. | **Planejamento de Experimentos (DoE Fatorial $2^k$)**, Pareto de efeitos padronizados e **Superfície de Contorno** (`Plotly`). |
| **C — Control** | Sustentar o novo padrão operacional e detectar desvios antes de gerar defeito. | **Cartas de Shewhart ($I\text{-}MR$ e $\bar{X}\text{-}R$)** automatizadas com regras de detecção de causas especiais e exportação de alertas. |

---

## 5. Fundamentos Estatísticos Essenciais

### A. Testes de Hipóteses e P-valor
- **Hipótese Nula ($H_0$):** premissa de ausência de diferença ou efeito estatisticamente significativo entre grupos ou regimes operacionais.
- **Hipótese Alternativa ($H_1$):** existência de diferença real provocada por um fator $X$.
- **Regra de Decisão:** quando $\text{P-valor} < \alpha$ (tipicamente $\alpha = 0,05$), rejeita-se $H_0$, comprovando com $95\%$ de confiança que a diferença observada não decorre do mero acaso.

### B. Controle Estatístico de Processos (CEP — Walter Shewhart)
- **Causas Comuns:** variação natural e inerente ao sistema estável (intervir a cada oscilação gera *superajuste* e aumenta a dispersão).
- **Causas Especiais:** anomalias externas (descalibração, mudança brusca de matéria-prima, quebra de padrão entre turnos) sinalizadas por pontos além de $\mu \pm 3\sigma$ ou sequências não aleatórias.

---

## 6. Da Lacuna Teórica ao Código Real neste Repositório

Durante a curadoria no Gemini Notebook, identificou-se que grande parte da bibliografia clássica demonstra **Gage R&R** e **Cartas $I\text{-}MR$** apenas em softwares fechados (como Minitab), sem fornecer módulos Python abertos e prontos para produção.

Para transformar esse estudo em entrega prática de engenharia, **todos esses módulos foram implementados diretamente neste repositório**:
- Motor estatístico aberto e testado: [`src/six_sigma_stats.py`](../src/six_sigma_stats.py)
- Aplicação web interativa completa: [`app_blackbelt.py`](../app_blackbelt.py)
- Testes automatizados de validação: [`tests/test_six_sigma_stats.py`](../tests/test_six_sigma_stats.py)

---
*Base originalmente iniciada no desafio "Montando um Segundo Cérebro" (DIO) e evoluída para a suíte prática de Quality 4.0 deste portfólio.*
