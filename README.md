# FluxoSP 🚦

> **Tema 1: Trânsito na Cidade de São Paulo** — *Previsão Espaço-Temporal de Congestionamentos e Gargalos Viários com Machine Learning*

---

## 👥 Integrantes do Grupo

| Nome | GitHub |
| :--- | :--- |
| **Miguel Absy** | [@YzbaH](https://github.com/YzbaH) |
| **Marcos Akira Ogasawara** | [@maogasa](https://github.com/maogasa) |
| **Thiago Baisch** | [@thiagobaisch](https://github.com/thiagobaisch) |

---

## 🎯 Problema

São Paulo enfrenta congestionamentos severos cuja dinâmica muda bruscamente em horários de pico, ocorrências viárias e tempestades. Em geral, alertas formais de lentidão reagem ao problema depois que os corredores já estão saturados.

**Pergunta de Pesquisa Norteadora:**

> _"Com 30 a 60 minutos de antecedência, em que medida modelos de aprendizado espaço-temporal conseguem prever quedas críticas de velocidade e gargalos severos nos corredores viários de São Paulo sob regimes anômalos de chuva e picos operacionais, superando regras históricas para permitir o despacho preventivo de agentes da CET e desvios de linhas da SPTrans?"_

---

## 💡 Motivação

- **Impacto urbano e econômico:** A lentidão crônica na capital gera perdas expressivas de tempo produtivo, aumento de emissões e degradação direta da confiabilidade do transporte público (que transporta milhões de passageiros por dia).
- **Antecipação operacional:** Prever gargalos com **30 a 60 minutos de antecedência** abre uma janela real de intervenção para desvio de linhas da SPTrans, ajuste semafórico e despacho preventivo de equipes da CET.
- **Sensibilidade climática:** Temporais de verão e pontos de alagamento provocam quedas não-lineares na capacidade viária que médias históricas simples falham em capturar — exigindo modelos capazes de quantificar incerteza na cauda de atraso.

---

## 🗄️ Dados: Fontes, Acesso e Coleta

| Camada | Fonte | Acesso / Coleta | Descrição e Status |
| :--- | :--- | :--- | :--- |
| **Sinal Temporal (GPS)** | **SPTrans Olho Vivo v2.1** | API REST (`/Posicao`, token gratuito) coletada 24/7 via servidor Armbian (`deploy/box/`) em `.jsonl.gz` horários e compartilhada entre os integrantes via Google Drive (`rclone`) | Pings GPS em tempo real da frota operante de ônibus (~5–15 mil veículos) a cada 3 minutos (`180s`) |
| **Malha & Topologia** | **GeoSampa, GTFS SPTrans & OpenStreetMap** | Download automatizado via WFS (`src/ingestion/geosampa.py`) em GeoJSON (`EPSG:4326`); grafo viário via `osmnx` e itinerários via GTFS | Corredores exclusivos, faixas de ônibus, terminais, classificação viária CET, pontos históricos de alagamento, subprefeituras e adjacência viária |
| **Sinistros & Choques** | **Infosiga-SP (Detran-SP)** | CSVs abertos (`data/raw/dados_infosiga/`), consolidados e indexados em H3 via `notebooks/01_limpeza_infosiga.ipynb` | Microdados de ocorrências georreferenciadas (2015–2026), modais envolvidos e gravidade |
| **Perturbações Exógenas** | **INMET (BDMEP) & CGE-SP** | Pacotes anuais do INMET (`src/ingestion/inmet.py`, 2015–2026) limpos em `notebooks/02_limpeza_inmet.ipynb` (estações da capital **A701 - Mirante de Santana** e **A771 - Interlagos**, convertidos para `America/Sao_Paulo`) | Pluviometria horária (mm), temperatura, umidade, vento e alertas de alagamento |

> **Nota técnica sobre o Infosiga-SP:** Até **2018**, a base registra apenas sinistros **fatais** (~700–1.000/ano na capital); **não fatais e notificações** passam a constar somente a partir de **2019** (~44 mil/ano). Além disso, em **2025** (~44%) e **2026** (~26%) há proporção elevada de registros sem coordenadas GPS no CSV bruto. Para séries longas (2015–2026), filtramos `tipo_registro == "SINISTRO FATAL"`; para análises gerais com não fatais, utilizamos **2019 em diante**.

---

## 🧠 Abordagem de Machine Learning

Os dados brutos de GPS, sinistros e malha são unificados em uma grade hexagonal **Uber H3** (`res=8`, raio ~461 m para corredores/bairros; `res=9`, raio ~174 m para interseções) e agregados em janelas temporais para estimar velocidade média e densidade por corredor/célula.

A modelagem segue uma progressão estruturada de complexidade:

1. **Baselines:**
   - **Sazonalidade Histórica Móvel:** velocidade/lentidão média esperada para o mesmo corredor, dia da semana e faixa horária.
   - **LightGBM com Lags Espaço-Temporais:** *Gradient Boosted Decision Trees* combinando *lags* de velocidade da frota, histórico de sinistros (Infosiga), atributos da via (GeoSampa) e precipitação acumulada (INMET). Escolhido pela alta performance em dados tabulares heterogêneos, velocidade de treino e facilidade de interpretação.
2. **Modelos Avançados (Dependência Espacial e Sequencial):**
   - **Graph WaveNet (ST-GNN)** ou **Temporal Fusion Transformer (TFT):** modelam a malha viária como um **grafo direcionado** (construído via OpenStreetMap) para capturar o efeito cascata e o transbordamento entre vias alimentadoras e corredores arteriais antes que o nó receptor sature.
3. **Quantificação de Incerteza:**
   - **Conformalized Quantile Regression (CQR):** aplicada sobre as previsões quantílicas para gerar intervalos de previsão calibrados, evitando subestimar quedas extremas de velocidade durante temporais.

---

## 📐 Avaliação: Baselines, Métricas e Validação

- **Validação estritamente temporal:** *Rolling-Origin / TimeSeriesSplit* com corte *out-of-time* para evitar vazamento de dados (*data leakage*).
- **Baselines de comparação:** Sazonalidade Histórica Móvel (mesmo dia da semana e faixa horária) e LightGBM sem estrutura de grafo.
- **Métricas principais:**
  - **WAPE (Weighted Absolute Percentage Error)** estratificado por regime (pico manhã, pico tarde, entre-pico e chuva) — adotado no lugar do MAPE puro, pois no trânsito de SP velocidades próximas a $0\text{ km/h}$ fazem o MAPE explodir.
  - **Pinball Loss** para avaliar a qualidade das previsões quantílicas.
  - **Recall@Top-10 corredores críticos** na janela de intervenção (30–60 min).
  - **MAE** e **RMSE** como métricas complementares de erro absoluto/quadrático.
  - **Cobertura empírica** dos intervalos preditivos gerados pela CQR.

---

## 🔬 Resultados Esperados e Critérios de Sucesso

O sucesso do projeto será avaliado pelo teste objetivo de três hipóteses:

- **H1 (Antecedência via Telemetria do Transporte Público):** Quedas bruscas na velocidade média derivada dos pings GPS dos ônibus (SPTrans Olho Vivo) antecedem em **15 a 45 minutos** a consolidação de lentidão nos corredores, melhorando o **Recall@Top-10 corredores críticos em $\ge 15\%$** frente ao baseline de sazonalidade histórica móvel.
- **H2 (Efeito Cascata e Dependência Espacial em Grafos):** Incorporar a topologia viária direcionada (ST-GNN / lags de adjacência via OpenStreetMap) reduz falsos positivos na detecção precoce de congestionamentos e reduz o WAPE frente ao modelo tabular sem grafo.
- **H3 (Não-linearidade Climática e Calibração de Incerteza):** A fusão de precipitação acumulada/alagamentos com **CQR** atinge **cobertura empírica calibrada entre $[88\%, 92\%]$** para um intervalo nominal de $90\%$, mantendo desempenho consistente sob tempestades atípicas.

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
├── config/             # Configurações do projeto e resoluções espaciais H3
├── data/               # Diretório de dados (ignorado pelo git, mantido por .gitkeep)
│   ├── raw/            # Dados brutos (Infosiga CSVs, INMET CSVs, SPTrans .jsonl.gz)
│   ├── processed/      # Tabelas Parquet limpas e indexadas em H3
│   └── external/       # Camadas GeoJSON do GeoSampa e GTFS
├── deploy/
│   └── box/            # Coletor 24/7 ultraleve para Armbian + units systemd
├── notebooks/          # Notebooks de limpeza (Infosiga, INMET) e EDA
├── src/                # Código-fonte modular
│   ├── ingestion/      # Scripts de ingestão (GeoSampa, INMET, teste SPTrans)
│   ├── features/       # Indexação espacial Uber H3 e engenharia de features
│   ├── models/         # Baselines, LightGBM, ST-GNN/TFT e CQR
│   └── utils/          # Métricas de avaliação (WAPE, Pinball Loss, Recall@K)
├── .env.example        # Modelo de variáveis de ambiente (tokens de API)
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

### 2. Configurar credenciais

1. Cadastre-se na área de desenvolvedores da SPTrans: [SPTrans DevPlace](https://www.sptrans.com.br/desenvolvedores).
2. Copie o arquivo de exemplo e insira seu token:

```bash
cp .env.example .env
# Edite o .env e insira: SPTRANS_API_TOKEN=seu_token_aqui
```

### 3. Testar conexão e coletar dados estáticos

```bash
python3 src/ingestion/sptrans.py   # Testa autenticação na API Olho Vivo
python3 src/ingestion/geosampa.py  # Baixa camadas WFS do GeoSampa
python3 src/ingestion/inmet.py     # Baixa séries históricas do INMET (2015–2026)
```
