# FluxoSP 🚦

> **Tema 1: Trânsito na Cidade de São Paulo** — *Previsão Espaço-Temporal de Congestionamentos nos Corredores Viários de São Paulo (2019–2023)*

---

## 👥 Integrantes do Grupo

| Nome | GitHub |
| :--- | :--- |
| **Miguel Absy** | [@YzbaH](https://github.com/YzbaH) |
| **Marcos Akira Ogasawara** | [@maogasa](https://github.com/maogasa) |
| **Thiago Baisch** | [@thiagobaisch](https://github.com/thiagobaisch) |

---

## 🎯 Problema e Escopo Honesto

São Paulo enfrenta congestionamentos severos cuja dinâmica muda rapidamente em horários de pico, sinistros e chuvas fortes. Alertas reativos só sinalizam lentidão depois que os corredores já estão travados.

**Pergunta de Pesquisa:**

> _"Com 30 e 60 minutos de antecedência, em que medida modelos espaço-temporais conseguem prever a extensão de congestionamento nos corredores viários monitorados de São Paulo — combinando histórico recente, sinistros, chuva, alagamentos e topologia da malha — superando médias históricas em dias secos e sob chuva forte?"_

**Nota de escopo (o que o alvo mede de fato):** o alvo primário do projeto é a série histórica **CET Lentidão por Trechos (`2019–2023`, intervalos de 30 minutos)**, que mede a **extensão de congestionamento de tráfego geral (em metros)** nos corredores viários monitorados pela CET. Muitos desses trechos abrigam corredores ou faixas exclusivas de ônibus da SPTrans (cruzados via GeoSampa), mas o sinal da CET **não é** velocidade exclusiva de ônibus.

---

## 💡 Motivação

- **Antecipação operacional:** Prever congestionamento em **`t+30 min` e `t+60 min`** abre uma janela prática para priorizar corredores críticos, apoiar o despacho preventivo de equipes da CET e subsidiar alertas de operação viária.
- **Choques urbanos reais:** Sinistros, chuva intensa e alagamentos causam saltos bruscos de lentidão que médias históricas por dia da semana e horário não capturam bem.
- **Incerteza confiável em dias de chuva:** Em temporais, não basta prever um valor médio — é preciso informar um intervalo de previsão confiável que não subestime os picos de lentidão.

---

## 🗄️ Arquitetura de Dados (2019–2023)

O núcleo histórico do projeto funde quatro fontes principais no recorte **`2019–2023`** (com cruzamento espacial pela malha viária e grade hexagonal H3):

| Papel | Fonte | Janela / Resolução | Acesso / Coleta | Descrição |
| :--- | :--- | :--- | :--- | :--- |
| **Alvo Primário** | **CET Lentidão por Trechos** | `2019–2023`, **30 min** | Série histórica pública (`data/raw/cet/`) | Extensão de congestionamento em **metros** nos corredores monitorados de SP para previsão em **`t+30 min` e `t+60 min`**. |
| **Choques Viários** | **Infosiga-SP (Detran-SP)** | `2019–2023` (base bruta 2015–2026) | CSVs abertos (`data/raw/dados_infosiga/`), limpos em `notebooks/01_limpeza_infosiga.ipynb` | Sinistros e ocorrências georreferenciadas, preservando a distinção entre `SINISTRO FATAL`, `SINISTRO NAO FATAL` e `NOTIFICACAO`. |
| **Clima / Chuva** | **INMET (BDMEP)** | `2019–2023`, **horária** (base bruta 2015–2026) | Download automatizado (`src/ingestion/inmet.py`), limpo em `notebooks/02_limpeza_inmet.ipynb` | Dados horários das **2 estações automáticas da capital**: **`A701` (Mirante de Santana)** e **`A771` (Interlagos)**, convertidos para `America/Sao_Paulo`. |
| **Alagamentos Históricos** | **CGE-SP** | `2019–2023` | Registros históricos (`data/raw/cgesp/`) | Ocorrências históricas de alagamento na capital, usadas no lugar da camada de 2026 do GeoSampa. |
| **Malha & Topologia** | **GeoSampa & OpenStreetMap** | Referência espacial | WFS paginado 2.0.0 (`src/ingestion/geosampa.py`) em `EPSG:4326` + grafo via `osmnx` | Classificação viária funcional da CET (`classificacao_viaria_cet`), corredores de ônibus SPTrans ativos (`"Em Operação"`) para cruzamento e grafo direcionado dos corredores. |

### Módulos Opcionais (Não Bloqueantes)

- **BRBus (`12–20 jun 2023`):** Conjunto curto opcional para **validação cruzada / *cross-check*** de velocidade de ônibus em janela coincidente com a série da CET.
- **SPTrans Olho Vivo v2.1 (`src/ingestion/sptrans.py`):** Cliente simples apenas para consulta/teste pontual da API em tempo real (sem histórico e sem coletor 24/7).

---

## ⚠️ Ressalvas e Limitações Conhecidas dos Dados

- **CET Monitrans encerrada em dez/2023:** A série pública da CET termina em **dezembro de 2023**, o que define a janela oficial **`2019–2023`** do projeto.
- **Quebra estrutural da COVID-19 (`2020–2021`):** A pandemia alterou fortemente o volume de tráfego e a forma dos picos. Os cortes de validação temporal precisam levar `2020–2021` em conta para não misturar regimes anômalos com operação regular.
- **Infosiga-SP:**
  - Até **2018**, a base registra apenas sinistros **fatais**; `SINISTRO NAO FATAL` e `NOTIFICACAO` aparecem somente a partir de **2019**. Por isso, preservamos a separação entre `NOTIFICACAO` e `SINISTRO FATAL`/`SINISTRO NAO FATAL`.
  - Há falta acentuada de coordenadas GPS em **2025 (~44%)** e **2026 (~26%)** (fora do recorte principal `2019–2023`).
  - Registros sem `hora_sinistro` recebem uma flag explícita (`hora_ausente`) em vez de serem imputados para `00:00`.
- **GeoSampa:**
  - `pontos_alagamento.geojson` contém **apenas ocorrências de 2026** e **não pode** ser cruzado estaticamente com o treino de `2019–2023` (risco direto de vazamento temporal). Para o treino histórico usamos **CGE-SP (`2019–2023`)**.
  - A camada `corredores_onibus` inclui trechos não ativos (`Futuro`, `Em Implantação`) e deve ser filtrada para **`"Em Operação"`**.
- **INMET:**
  - A capital conta com apenas **2 estações automáticas** (`A701` Mirante de Santana e `A771` Interlagos). A estação `A771` começou a operar em **`2018-03-13`**, portanto ambas cobrem integralmente **`2019–2023`**.
  - As **12 linhas duplicadas** de transição do horário de verão (`2015–2019`) são consolidadas (agregadas de 12 linhas para 6 registros horários) durante a limpeza.

---

## 🧠 Abordagem de Machine Learning

Os dados de congestionamento da CET, choques do Infosiga, chuva do INMET e alagamentos do CGE-SP são alinhados em janelas de **30 minutos** sobre os corredores viários monitorados (com apoio da grade hexagonal **Uber H3** `res=8`, raio ~461 m, e `res=9`, raio ~174 m, para integração espacial).

A modelagem segue uma escada enxuta de complexidade, do mais simples ao mais expressivo:

1. **Sazonalidade Histórica Móvel (*Rolling Historical Seasonality*):** baseline estatístico que prevê o congestionamento pela média móvel recente do mesmo corredor, dia da semana e faixa horária de 30 min.
2. **LightGBM local (por corredor, sem vizinhos):** usa apenas o histórico recente (*lags*) do próprio corredor junto com os choques exógenos (sinistros do Infosiga, chuva do INMET e alagamentos do CGE-SP).
3. **LightGBM com *lags* de corredores vizinhos + 1 ST-GNN leve:** incorpora a topologia direcionada da malha viária (~50–80 pares direcionados de corredores) para capturar efeito cascata entre trechos vizinhos antes que a lentidão se espalhe.
4. **CQR (*Conformalized Quantile Regression*) por regime climático:** calibra intervalos de previsão de forma separada para **tempo seco** e **chuva forte**, evitando subestimar picos de lentidão durante temporais.

---

## 📐 Avaliação: Baselines, Métricas e Validação

- **Validação estritamente temporal:** cortes *out-of-time* (*Rolling-Origin / TimeSeriesSplit*) respeitando a ordem cronológica e tratando explicitamente o período `2020–2021` (COVID-19).
- **Baselines de comparação:** Sazonalidade Histórica Móvel e LightGBM local (sem vizinhos).
- **Métricas principais:**
  - **WAPE (*Weighted Absolute Percentage Error*)** por regime (seco, chuva forte, pico manhã, pico tarde e entre-pico) — preferido ao MAPE, que explode quando a extensão de lentidão está perto de zero.
  - **MAE** e **RMSE** em metros de congestionamento.
  - **Recall@Top-K corredores críticos** (ex.: Top-10) nos horizontes de `t+30 min` e `t+60 min`.
  - **Pinball Loss** para avaliar a qualidade das previsões quantílicas.
  - **Cobertura empírica** dos intervalos gerados pela CQR, verificada separadamente em tempo seco e em chuva forte.

---

## 🔬 Hipóteses e Critérios Objetivos de Sucesso

Cada hipótese abaixo define o que será testado, contra qual baseline será comparada e o critério objetivo de aprovação:

- **H1 — Histórico recente + choques superam a sazonalidade:**
  - *O que testamos:* Se os *lags* curtos de congestionamento da CET somados aos choques exógenos (sinistros do Infosiga, chuva do INMET e alagamentos do CGE-SP) preveem melhor a lentidão em `t+30 min` e `t+60 min`.
  - *Comparação:* Contra a **Sazonalidade Histórica Móvel**.
  - *Critério de sucesso:* Redução consistente de **WAPE** em ambos os horizontes e melhora no **Recall@Top-10 corredores críticos** (meta: **≥ 10%** de ganho sobre a sazonalidade).
- **H2 — Topologia direcionada dos corredores ajuda a antecipar a fila:**
  - *O que testamos:* Se adicionar a relação direcionada entre corredores vizinhos (via *lags* de vizinhos no LightGBM e/ou uma **ST-GNN leve** sobre ~50–80 pares direcionados) reduz o erro de previsão e detecta gargalos mais cedo.
  - *Comparação:* Contra o **LightGBM local** (que enxerga apenas o histórico do próprio corredor).
  - *Critério de sucesso:* Menor **WAPE / MAE** e melhor detecção precoce (Recall@Top-10) nos trechos com vizinhança conectada em `t+30 min` e `t+60 min`.
- **H3 — CQR calibrada por regime mantém cobertura confiável na chuva:**
  - *O que testamos:* Se a **CQR calibrada separadamente para tempo seco e chuva forte** gera intervalos de previsão mais honestos durante tempestades do que intervalos sem calibração ou calibrados de forma global.
  - *Comparação:* Contra intervalos quantílicos **não calibrados / globais** (nível nominal de 90%).
  - *Critério de sucesso:* Cobertura empírica próxima de **90%** (faixa **`[88%, 92%]`**) tanto em **tempo seco** quanto em **chuva forte**, sem deixar de cobrir os picos severos de lentidão.

---

## 🧩 Divisão de Tarefas

| Integrante | Responsabilidades |
| :--- | :--- |
| **Miguel Absy** | |
| **Marcos Akira Ogasawara** | |
| **Thiago Baisch** | |

---

## 📁 Estrutura do Repositório

```text
FluxoSP/
├── config/             # Configurações do projeto, janela 2019–2023 e grade H3
├── data/               # Diretório de dados (ignorado pelo git, mantido por .gitkeep)
│   ├── raw/            # Dados brutos (CET, Infosiga, INMET, CGE-SP, SPTrans opcional)
│   ├── processed/      # Tabelas Parquet limpas e alinhadas para modelagem
│   └── external/       # Camadas GeoJSON do GeoSampa e dados auxiliares
├── notebooks/          # Notebooks de limpeza (Infosiga, INMET) e análise exploratória
├── src/                # Código-fonte modular
│   ├── ingestion/      # Scripts de ingestão (GeoSampa, INMET, SPTrans opcional)
│   ├── features/       # Indexação espacial H3 e engenharia de features
│   ├── models/         # Sazonalidade, LightGBM, ST-GNN leve e CQR
│   └── utils/          # Métricas de avaliação (WAPE, Pinball Loss, Recall@K)
├── .env.example        # Modelo de variáveis de ambiente (opcional, para SPTrans)
├── requirements.txt    # Dependências Python do projeto
└── README.md           # Documentação geral do projeto
```

---

## 🚀 Como Começar

### 1. Criar e ativar o ambiente virtual

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Coletar dados públicos para a pipeline principal

```bash
python3 src/ingestion/geosampa.py  # Baixa camadas WFS do GeoSampa (paginação 2.0.0)
python3 src/ingestion/inmet.py     # Baixa séries históricas do INMET (2015–2026)
```

### 3. (Opcional) Testar a API da SPTrans Olho Vivo

Necessário **apenas** se quiser consultar manualmente a API em tempo real (não é usado no treino histórico `2019–2023`):

1. Cadastre-se na área de desenvolvedores da SPTrans: [SPTrans DevPlace](https://www.sptrans.com.br/desenvolvedores).
2. Copie o arquivo de exemplo e insira seu token:

```bash
cp .env.example .env
# Edite o .env e insira: SPTRANS_API_TOKEN=seu_token_aqui
python3 src/ingestion/sptrans.py   # Testa autenticação na API Olho Vivo (opcional)
```
