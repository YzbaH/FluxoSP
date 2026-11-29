# FluxoSP 🚦

> **Previsão Espaço-Temporal de Congestionamentos e Gargalos Viários em São Paulo com IA**

---

## 🎯 Pergunta de Pesquisa Norteadora

> _"Com 30 a 60 minutos de antecedência, em que medida modelos de aprendizado espaço-temporal conseguem prever quedas críticas de velocidade e gargalos severos nos corredores viários de São Paulo sob regimes anômalos de chuva e picos operacionais, superando regras históricas para permitir o despacho preventivo de equipes da CET e desvios de linhas da SPTrans?"_

---

## 🔬 Hipóteses Testáveis do Projeto

- **H1 (Antecedência via Telemetria da Frota de Ônibus):** Quedas bruscas na velocidade média derivada da telemetria GPS de ônibus (API SPTrans Olho Vivo) em vias expressas e corredores arteriais antecedem em 15 a 45 minutos o registro formal de lentidão da CET, melhorando a métrica de **Recall@Top-10 corredores críticos** em $\ge 15\%$ frente ao baseline de persistência histórica sazonal.
- **H2 (Efeito Cascata e Dependência Espacial em Grafos):** Modelar a malha viária como um grafo direcionado (com dependência de adjacência viária via OpenStreetMap) reduz falsos positivos na detecção precoce de congestionamentos, capturando o transbordamento entre vias alimentadoras antes que o nó receptor sature.
- **H3 (Não-linearidade Climática e Calibração de Incerteza):** A fusão de dados de precipitação acumulada e alertas de alagamento (CGE-SP / CEMADEN) combinada com _Conformalized Quantile Regression (CQR)_ garante cobertura empírica calibrada ($[88\%, 92\%]$ para intervalo nominal de $90\%$), evitando que o modelo subestime a cauda de atraso durante tempestades atípicas.

---

## 🗄️ Fontes de Dados e Integrações

| Camada                    | Fonte                        | Acesso                    | Descrição                                                                        |
| :------------------------ | :--------------------------- | :------------------------ | :------------------------------------------------------------------------------- |
| **Sinal Temporal**        | **SPTrans Olho Vivo v2.1**   | API REST (Token Gratuito) | Pings GPS em tempo real de ~15 mil ônibus a cada 2–3 minutos                     |
| **Malha & Topologia**     | **GeoSampa & OpenStreetMap** | WFS / Shapefile / OSMnx   | Corredores exclusivos, limites de velocidade, faixas e vias estruturantes        |
| **Sinistros & Choques**   | **Infosiga-SP (Detran-SP)**  | CSV / Dados Abertos SP    | Microdados de ocorrências, modais envolvidos (motos/pedestres) e severidade      |
| **Perturbações Exógenas** | **CGE-SP & INMET**           | CSV / BDMEP               | Pluviometria horária, pontos de alagamento ativos e calendário de rodízio da CET |

> **Nota sobre o Infosiga-SP:** Até **2018**, a base registra apenas sinistros **fatais** (~700–1.000/ano na capital); **não fatais e notificações** passam a constar somente a partir de **2019** (~44 mil/ano). Além disso, em **2025** (~44%) e **2026** (~26%) há proporção elevada de registros sem coordenadas GPS no CSV bruto. Para séries longas (2015–2026), filtre `tipo_registro == "SINISTRO FATAL"`; para análises gerais com não fatais, utilize **2019 em diante**.

---

## 📁 Estrutura do Repositório

```text
FluxoSP/
├── config/             # Configurações do projeto e resoluções espaciais H3
├── data/               # Diretório de dados (ignorado pelo git, mantido por .gitkeep)
│   ├── raw/            # Dados brutos imutáveis (CSVs baixados, JSONs da API)
│   ├── processed/      # Tabelas Parquet indexadas por hexágono e janela horária
│   └── external/       # Shapefiles do GeoSampa e arquivos GTFS
├── notebooks/          # Notebooks de EDA (Exploração) e validação de hipóteses
├── src/                # Código-fonte modular
│   ├── ingestion/      # Clientes de API (SPTrans) e parsers (Infosiga)
│   ├── features/       # Indexação espacial Uber H3 e criação de lags temporais
│   ├── models/         # Baselines estatísticos, GBDT e redes em grafos
│   └── utils/          # Métricas de avaliação (WAPE, DCA) e helpers
├── .env.example        # Modelo de variáveis de ambiente (tokens de API)
├── requirements.txt    # Dependências do projeto Python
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
2. Crie uma aplicação para gerar seu token de 64 caracteres.
3. Copie o arquivo de exemplo de ambiente e insira seu token:

```bash
cp .env.example .env
# Edite o .env e insira: SPTRANS_API_TOKEN=seu_token_aqui
```

### 3. Testar a conexão com a API da SPTrans

```bash
python3 src/ingestion/sptrans.py
```

---

## 📐 Métricas de Avaliação Recomendadas

- **Evitar MAPE ingênuo:** No trânsito de SP, velocidades próximas a $0\text{ km/h}$ fazem o MAPE explodir.
- **Métricas Principais:** **WAPE** (Weighted Absolute Percentage Error), **MAE** e **RMSE** estratificados por regime (pico manhã, pico tarde e chuva).
- **Validação:** Validação estritamente temporal (_Rolling-Origin / TimeSeriesSplit_) com corte out-of-time para prevenir vazamento de dados (_data leakage_).
