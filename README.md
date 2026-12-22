# FluxoSP

Previsão espaço-temporal de congestionamentos nos 60 corredores mais críticos de São Paulo (`2019–2023`), combinando **CET**, **Infosiga-SP**, **INMET**, **CGE-SP** e **GeoSampa**.

> **Nota de escopo:** o alvo primário é a extensão geral de congestionamento (metros) registrada pela CET a cada 30 min — não velocidade exclusiva de ônibus.

## Grupo

| Nome | GitHub |
| :--- | :--- |
| **Miguel Absy** | [@YzbaH](https://github.com/YzbaH) |
| **Marcos Akira Ogasawara** | [@maogasa](https://github.com/maogasa) |
| **Thiago Baisch** | [@thiagobaisch](https://github.com/thiagobaisch) |

## Arquitetura e Dados

![Arquitetura do Pipeline FluxoSP](reports/figures/paper/fig_01_arquitetura.png)

| Papel | Fonte | Janela | Uso |
| :--- | :--- | :--- | :--- |
| Alvo | **CET Lentidão por Trechos** | `2019–2023`, 30 min | Congestionamento em metros (`t+30` a `t+120`) |
| Choques | **Infosiga-SP** | `2019–2023` | Sinistros fatais, não fatais e notificações |
| Clima | **INMET (A701, A771)** | `2019–2023`, 1 h | Chuva, temperatura, umidade e vento |
| Alagamentos | **CGE-SP** | `2019–2023` | Pontos transitáveis e intransitáveis |
| Malha | **GeoSampa** | Referência | Classificação viária e faixas exclusivas ativas |

O painel final (`fluxosp_training_panel.parquet`) tem **5,26M linhas × 69 colunas** (60 corredores × 87.648 slots) e grafo direcionado com **498 arestas 1-hop / 1.628 arestas 2-hop**. A divisão é estritamente cronológica: treino `2019–03/2022` · validação `04–06/2022` · calibração CQR `07–12/2022` (e anual `2022`) · teste `2023`.

## Resultados (Teste 2023)

| Hipótese / Frente | Resultado |
| :--- | :--- |
| **Efeito "escada" (CET)** | Quando `t0 > 0`, o valor exato se repete em **85,2%** (`t+30`), **73,0%** (`t+60`), **62,8%** (`t+90`) e **54,3%** (`t+120`). |
| **H1 — Nível de lentidão** | **Confirmada a partir de `t+60`.** `LGBM Residual L1` (peso exponencial 1 ano) empata com persistência em `t+30` (`0,202`) e vence em `t+60` (**−4,7%**), `t+90` (**−8,1%**) e `t+120` (**−13,2%**, `Recall@10` `0,704` vs `0,672`). Sem peso temporal: `−3,0%`, `−7,3%` e `−11,4%`. |
| **H2 — Vizinhos (grafo)** | **Parcial em eventos.** Em `t+120`, o grafo sobe o PR-AUC de `0,368 → 0,377` (**+2,5%**) em *onset* (com média da cidade) e de `0,343 → 0,358` (**+4,3%**) em escalada (+1 km, sem média da cidade). Em `t+30`, *onset* sem cidade piora levemente (`0,175 → 0,170`). O modelo linear `Graph-VAR` não superou o `AR-Linear`. |
| **H3 — Incerteza (90%)** | **Parcial em `t+30`.** Condicionando a `t0 > 0`, quantis brutos já acertam **89,7%–90,8%** em seco e chuva forte (janelas semestral e anual), pois alargam a banda na chuva. Em `t+60`, sobra sobrecobertura (`94,7%–95,1%`). |
| **Estudo de choques** | Nos 38 corredores pareados, alagamentos somam até **+1.006 m** (*transitável*, meia-vida `156 min`) e **+627 m** (*intransitável*, meia-vida `122 min`, razão `viz/corredor` saltando de `0,04 → 0,57`). Sinistros com vítima somam **+51 a +64 m** (`0` a `+120 min`). Ponderando por `n`, chuva forte eleva a densidade (m/km) em **+29,2%** sem faixa exclusiva e **+23,6%** com faixa ativa. |

![Erro de previsão por horizonte (H1)](reports/figures/paper/fig_03_h1_regressao_horizontes.png)

![Excesso de lentidão após choques](reports/figures/paper/fig_06_estudo_choques.png)

O relatório técnico compilado está em [`paper/main.pdf`](paper/main.pdf) (fonte em [`paper/main.tex`](paper/main.tex)), e as **9 figuras finais** (PDF vetorial + PNG 300 DPI) estão em [`reports/figures/paper/`](reports/figures/paper/).

## Notebooks e Estrutura

- [`01_limpeza_infosiga.ipynb`](notebooks/01_limpeza_infosiga.ipynb) — limpeza e flag `hora_ausente`
- [`02_limpeza_inmet.ipynb`](notebooks/02_limpeza_inmet.ipynb) — consolidação de horário de verão
- [`03_modelagem_e_avaliacao.ipynb`](notebooks/03_modelagem_e_avaliacao.ipynb) — baselines, LightGBM inicial e CQR bruto
- [`04_analise_aprofundada.ipynb`](notebooks/04_analise_aprofundada.ipynb) — efeito "escada", L1/residual/2 etapas, Graph-VAR, eventos, CQR condicional/anual, choques e vieses

```text
FluxoSP/
├── config/config.yaml        # Janela 2019–2023 e parâmetros
├── notebooks/                # Notebooks 01–04 executados
├── paper/                    # Relatório técnico em LaTeX (main.tex, main.pdf, references.bib)
├── reports/
│   ├── figures/paper/        # 9 figuras finais (PDF + PNG) e script gerador
│   ├── figures/notebooks/    # Figuras auxiliares dos notebooks
│   └── step3/ · step4/       # Tabelas CSV de resultados
├── src/
│   ├── ingestion/            # CET, CGE-SP, GeoSampa, INMET, SPTrans (opcional)
│   ├── features/             # Grafo de corredores e painel de treino
│   ├── models/               # Sazonalidade, splits, LightGBM, Graph-VAR, geradores
│   └── utils/metrics.py      # WAPE, MAE, RMSE, Pinball, Recall@K
└── tests/                    # 18 testes (métricas, causalidade, artefatos)
```

## Como Rodar

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Ingestão e construção do painel
python3 src/ingestion/geosampa.py
python3 src/ingestion/inmet.py
python3 src/ingestion/cet.py
python3 src/ingestion/cgesp.py
python3 src/features/corridor_graph.py
python3 src/features/build_dataset.py

# 2. Modelagem, figuras finais e testes
python3 -m src.models.run_step3
python3 -m src.models.run_step4
python3 -m src.models.run_step4_refine
python3 -m src.models.run_step5_piloto
python3 reports/figures/paper/gen_all_paper_figures.py
pytest tests/ -v
```

## Limitações Principais

- **Tráfego geral ≠ ônibus:** a CET mede lentidão viária geral, não velocidade em faixa exclusiva.
- **Série CET:** encerrou em dez/2023 (Monitrans), registra `0` como ausência de lentidão e repete valores em degraus.
- **Quebra COVID (`2020–2021`):** média anual (todos os dias) cai de `371 m` (2019) para `150 m` (2020) e `130 m` (2021), subindo para `183 m` (2022) e `195 m` (2023).
- **Choques são associativos:** alagamento vem junto com chuva forte, sinistros têm causalidade reversa e corredores com/sem faixa têm perfis viários distintos.

## Divisão de Tarefas

| Integrante | Responsabilidades |
| :--- | :--- |
| **Miguel Absy** | _(a preencher)_ |
| **Marcos Akira Ogasawara** | _(a preencher)_ |
| **Thiago Baisch** | _(a preencher)_ |
