"""Gera notebooks/04_analise_aprofundada.ipynb a partir dos resultados reais em reports/step4/.

Uso: .venv/bin/python src/models/build_notebook04.py
"""
from __future__ import annotations

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# 04 — Análise aprofundada: o efeito "escada", novos alvos e impacto de choques

No notebook 03, o resultado inicial foi decepcionante: o LightGBM perdeu da simples persistência (`repetir o valor atual`), os vizinhos não ajudaram e o intervalo CQR ficou preso em 98,5% de cobertura.

Aqui abrimos o diagnóstico e atacamos **4 frentes** para entender o dado de verdade:
1. **Efeito "escada" da CET:** por que repetir o valor atual é quase imbatível em `t+30`.
2. **Regressão corrigida (L1, residual e 2 etapas) + horizontes longos (`t+30` a `t+120`)**, em dias úteis das 6h às 20h.
3. **Início (*onset*) e escalada (+1 km) + ablação do grafo (H2):** onde a persistência falha 100%.
4. **CQR condicional (`t0 > 0`) (H3)** e **estudo de choques** (alagamentos CGE-SP, sinistros Infosiga, chuva × corredores de ônibus).

Todos os modelos respeitam a divisão cronológica: treino `2019–03/2022` · validação `04–06/2022` · calibração CQR `07–12/2022` · teste `2023`, sem dias de falha da CET e sem a coluna `year`.""")

code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi'] = 110

R = Path('../reports/step4')
FIG = Path('../reports/figures/notebooks')
FIG.mkdir(parents=True, exist_ok=True)

def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG / f'{name}.png', dpi=130, bbox_inches='tight')
    plt.show()

esc = pd.read_csv(R / 'diagnostico_escada.csv')
reg = pd.read_csv(R / 'regressao_horizontes.csv')
evt = pd.read_csv(R / 'eventos_h2.csv')
imp = pd.read_csv(R / 'eventos_importancia_grupos.csv')
cqr = pd.read_csv(R / 'cqr_condicional.csv')
ex_chuva = pd.read_csv(R / 'cqr_exemplo_chuva.csv', parse_dates=['slot_30min'])
ch_alg = pd.read_csv(R / 'choques_alagamento.csv')
ch_alg_par = pd.read_csv(R / 'choques_alagamento_pareado.csv')
ch_inf = pd.read_csv(R / 'choques_infosiga.csv')
ch_co = pd.read_csv(R / 'choques_chuva_onibus.csv')
cqr_anual = pd.read_csv(R / 'cqr_anual.csv')
gvar = pd.read_csv(R / 'grafo_difusao_cpu.csv')
print('Arquivos do Passo 4 (incluindo refinamentos) carregados com sucesso.')""")

# ==========================================================
# Secao 1: Efeito escada
# ==========================================================
md("## 1. Diagnóstico: por que a série da CET se comporta como uma \"escada\"")
code("""display(esc.round(4))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for rec, label in [('painel_completo', 'Painel completo'), ('ativo_uteis_6_20h', 'Dias úteis, 6h–20h')]:
    s = esc[esc.recorte == rec]
    ax[0].plot(s.horizonte, s.frac_eq_dado_t0_pos * 100, 'o-', label=label)
    ax[1].plot(s.horizonte, s.WAPE_pers_geral, 'o-', label=f'{label} (geral)')
ax[0].set_title('Quando já há lentidão (t0 > 0),\\n% de vezes que y == t0 exato')
ax[0].set_xlabel('Horizonte (min)'); ax[0].set_ylabel('% de repetição exata')
ax[0].set_xticks([30, 60, 90, 120]); ax[0].set_ylim(45, 95); ax[0].legend()

ax[1].set_title('Erro (WAPE) da persistência\\ncresce rápido com o horizonte')
ax[1].set_xlabel('Horizonte (min)'); ax[1].set_ylabel('WAPE (menor é melhor)')
ax[1].set_xticks([30, 60, 90, 120]); ax[1].legend()
save('04_01_efeito_escada')""")
md("""**Leitura.** Em 2023, quando um corredor já registra trânsito (`t0 > 0`), o valor exato ao metro se repete em **85,2%** dos casos 30 minutos depois (e ainda **54,3%** duas horas depois). A base da CET funciona como trechos ligados/desligados em degraus, não como uma velocidade contínua. Por isso, repetir o valor atual vence quase qualquer regressão em `t+30` — mas vai perdendo força em `t+60`, `t+90` e `t+120`.""")

# ==========================================================
# Secao 2: Regressao corrigida e horizontes longos
# ==========================================================
md("## 2. H1 revisada: perda L1, residual (`y - t0`), 2 etapas e horizontes até `t+120`")
code("""pivot_wape = reg.pivot(index='modelo', columns='horizonte', values='WAPE')
pivot_r10 = reg.pivot(index='modelo', columns='horizonte', values='Recall@10')
ordem = ['Sazonal historica', 'LGBM L2 (bruto)', 'LGBM L1 (MAE)', 'LGBM L1 (sem COVID)',
         'LGBM 2-Etapas', 'Persistencia', 'LGBM Residual L1']
ordem = [m for m in ordem if m in pivot_wape.index]
print('WAPE (dias úteis 6h–20h, teste 2023 — menor é melhor):')
display(pivot_wape.loc[ordem].round(4))
print('Recall@10 (maior é melhor):')
display(pivot_r10.loc[ordem].round(4))

plot_models = ['Sazonal historica', 'LGBM L2 (bruto)', 'LGBM L1 (MAE)', 'LGBM 2-Etapas',
               'Persistencia', 'LGBM Residual L1']
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for m in plot_models:
    s = reg[reg.modelo == m].sort_values('horizonte')
    ls = '--' if m in ('Persistencia', 'Sazonal historica') else '-'
    lw = 2.4 if m == 'LGBM Residual L1' else 1.5
    ax[0].plot(s.horizonte, s.WAPE, marker='o', ls=ls, lw=lw, label=m)
    ax[1].plot(s.horizonte, s['Recall@10'], marker='o', ls=ls, lw=lw, label=m)
ax[0].set_title('WAPE por horizonte (menor é melhor)')
ax[0].set_xlabel('Horizonte (min)'); ax[0].set_ylabel('WAPE'); ax[0].set_xticks([30, 60, 90, 120])
ax[1].set_title('Recall@Top-10 por horizonte (maior é melhor)')
ax[1].set_xlabel('Horizonte (min)'); ax[1].set_ylabel('Recall@10'); ax[1].set_xticks([30, 60, 90, 120])
ax[1].legend(fontsize=8, loc='lower left')
save('04_02_regressao_horizontes')""")
md("""**Veredito H1 revisada: confirmada a partir de `t+60`.**
- Só trocar a perda de quadrática (L2) para absoluta (L1) derruba o WAPE em cerca de **35–40%** (ex.: `t+60` cai de `0,664` para `0,402`; `t+120` cai de `1,018` para `0,652`).
- O **LGBM Residual L1** (que prevê a *variação* `y - t0`) é o melhor modelo em todos os horizontes:
  - Em `t+30`, empata com a persistência (`0,2021` vs `0,2019`; `Recall@10`: `0,8855` vs `0,8849`).
  - Em `t+60`, **supera a persistência** (`0,3747` vs `0,3862`, −3,0%).
  - Em `t+90`, a vantagem sobe para −7,3% (`0,5132` vs `0,5533`).
  - Em `t+120`, chega a **−11,4%** (`0,6275` vs `0,7080`, e `Recall@10` de `0,706` vs `0,672`).
- Retirar os anos de COVID (2020–2021) do treino não trouxe ganho consistente: piorou em `t+60` (`0,412` vs `0,402`) e melhorou muito pouco em `t+120` (`0,648` vs `0,652`).
- O modelo em 2 etapas empatou com o L1 em WAPE, mas perdeu bastante em `Recall@10` nos horizontes longos porque zera corredores abaixo do limiar.""")

code("""# Modelo estrutural de grafo leve na CPU: Graph-VAR (difusao 1-hop + 2-hop) vs AR-Linear
comp_gv = pd.concat([
    gvar[['horizonte', 'modelo', 'WAPE', 'MAE', 'Recall@10']],
    reg[reg.modelo.isin(['Persistencia', 'LGBM Residual L1'])][['horizonte', 'modelo', 'WAPE', 'MAE', 'Recall@10']],
], ignore_index=True)
print('Comparação Graph-VAR (difusão linear 1-hop e 2-hop sobre matriz de adjacência) vs referências:')
display(comp_gv.pivot(index='modelo', columns='horizonte', values='WAPE').round(4))""")
md("""**Leitura do Graph-VAR (modelo estrutural linear na CPU):** com 60 nós, 498 arestas 1-hop e 1.628 arestas 2-hop, o Ridge escolheu a regularização máxima (`alpha=1e8`) e ficou praticamente empatado com `AR-Linear` sem grafo (`0,2172` vs `0,2170` em `t+30`; `0,4047` vs `0,4042` em `t+60`), atrás da persistência e bem atrás do `LGBM Residual L1`. Isso confirma que o ganho espacial **não é linear no nível** — ele aparece melhor na previsão não linear de eventos abaixo.""")

# ==========================================================
# Secao 3: Onset, Escalada e H2 (Grafo)
# ==========================================================
md("## 3. Onde a persistência é cega: início (*onset*), escalada (+1 km) e ablação do grafo (H2)")
code("""piv_pr = evt.pivot_table(index=['tarefa', 'horizonte'], columns='features', values='PR_AUC')
piv_pr = piv_pr[['local_sem_cidade', 'grafo_sem_cidade', 'local', 'grafo']]
piv_pr['ganho_grafo_sem_cid'] = piv_pr['grafo_sem_cidade'] - piv_pr['local_sem_cidade']
piv_pr['ganho_grafo_com_cid'] = piv_pr['grafo'] - piv_pr['local']
piv_pr['taxa_base'] = evt.groupby(['tarefa', 'horizonte'])['base_rate'].first()
display(piv_pr.round(4))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
cores = {'local_sem_cidade': '#9ecae1', 'grafo_sem_cidade': '#2171b5',
         'local': '#a1d99b', 'grafo': '#238b45'}
for a, tarefa, titulo in [(ax[0], 'onset', 'Início de lentidão (t0 = 0 → y > 0)'),
                          (ax[1], 'escalada_1km', 'Escalada (+1 km ou mais)')]:
    sub = evt[evt.tarefa == tarefa]
    sns.barplot(sub, x='horizonte', y='PR_AUC', hue='features',
                hue_order=['local_sem_cidade', 'grafo_sem_cidade', 'local', 'grafo'],
                palette=cores, ax=a)
    a.set_title(titulo); a.set_xlabel('Horizonte (min)'); a.set_ylabel('PR-AUC (maior é melhor)')
    a.legend(title='Features', fontsize=8)
save('04_03_eventos_h2_prauc')""")

code("""# Importancia relativa por grupo de features em t+60 e t+120
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0), sharey=True)
nomes_grp = {'calendar': 'Calendário', 'static': 'Estáticas (corredor)', 'autoregressive': 'Histórico próprio',
             'graph': 'Vizinhos (grafo)', 'inmet': 'Chuva/tempo (INMET)', 'cgesp': 'Alagamento (CGE-SP)',
             'infosiga': 'Sinistros (Infosiga)'}
for a, tarefa, titulo in [(ax[0], 'onset', 'Início de lentidão — t+60'),
                          (ax[1], 'escalada_1km', 'Escalada (+1 km) — t+60')]:
    s = imp[(imp.tarefa == tarefa) & (imp.horizonte == 60)].sort_values('ganho_pct')
    a.barh([nomes_grp.get(g, g) for g in s.grupo], s.ganho_pct, color='#4a7c59')
    for i, v in enumerate(s.ganho_pct):
        a.text(v + 0.5, i, f'{v:.1f}%', va='center', fontsize=8)
    a.set_title(titulo); a.set_xlabel('% do ganho total (LightGBM)')
    a.set_xlim(0, 62)
save('04_04_importancia_grupos')""")
md("""**Veredito H2 revisada: ganho pequeno, mas consistente, em eventos futuros.**
- Quando o objetivo é prever **início do zero** ou **piora de +1 km**, os modelos são bem informativos: `onset t+120` atinge **ROC-AUC 0,872** e **PR-AUC 0,377** (6,1× a taxa base de 6,1%); `escalada t+120` atinge **ROC-AUC 0,914** e **PR-AUC 0,358** (8,9× a taxa base de 4,0%), capturando **~48% dos eventos** no top 5% dos alertas.
- Nessa tarefa, **os vizinhos ajudam**: em `escalada t+120` sem a média da cidade, o grafo sobe o PR-AUC de `0,3429` para `0,3577` (+4,3% relativo); em `onset t+120` com a média da cidade, sobe de `0,3677` para `0,3768` (+2,5% relativo).
- A ablação explica por que H2 parecia morta antes: parte do sinal espacial já está misturada na média da cidade (`city_congestion_t0`).
- Nos pesos do modelo em `t+60`, **calendário, corredor e histórico próprio** respondem por ~92–95% do ganho; o **grafo** pesa **3–7%**, o **INMET** pesa **1–2%**, e **CGE-SP / Infosiga** pesam **< 0,3%** — porque são eventos raros na grade inteira (veja a seção 5 para o efeito condicional quando eles acontecem).""")

# ==========================================================
# Secao 4: CQR Condicional (H3)
# ==========================================================
md("## 4. H3 revisada: intervalo CQR condicionado a trânsito ativo (`t0 > 0`)")
code("""display(cqr[cqr.regime.isin(['geral', 'seco', 'chuva forte', 'pico manhã (7–9h)', 'pico tarde (17–19h)'])].round(3))

sub_cqr = cqr[cqr.regime.isin(['seco', 'chuva forte'])]
fig, ax = plt.subplots(2, 2, figsize=(11.5, 6.5), sharex=True)
for r_idx, h in enumerate([30, 60]):
    s = sub_cqr[sub_cqr.horizonte == h]
    sns.barplot(s, x='regime', y='cobertura', hue='metodo', ax=ax[r_idx, 0], errorbar=None)
    ax[r_idx, 0].axhspan(0.88, 0.92, color='green', alpha=0.15, label='Meta 88–92%')
    ax[r_idx, 0].axhline(0.90, color='k', ls='--', lw=1)
    ax[r_idx, 0].set_ylim(0.80, 1.00)
    ax[r_idx, 0].set_title(f't+{h}: cobertura empírica (t0 > 0)')
    if r_idx == 0: ax[r_idx, 0].legend(fontsize=7, loc='lower right')
    else: ax[r_idx, 0].get_legend().remove()

    sns.barplot(s, x='regime', y='largura_m', hue='metodo', ax=ax[r_idx, 1], errorbar=None)
    ax[r_idx, 1].set_title(f't+{h}: largura média do intervalo (m)')
    ax[r_idx, 1].set_ylabel('metros')
    ax[r_idx, 1].get_legend().remove()
save('04_05_cqr_condicional')""")

code("""cid_ex = ex_chuva['corridor_id'].iloc[0]
dia_ex = ex_chuva['slot_30min'].dt.date.iloc[0]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for a, v, tit in [(ax[0], 'global', 'CQR Global'), (ax[1], 'mondrian', 'CQR Mondrian (seco/chuva)')]:
    a.fill_between(ex_chuva.slot_30min, ex_chuva[f'lo_{v}'], ex_chuva[f'hi_{v}'], alpha=0.3, label='Intervalo 90%')
    a.plot(ex_chuva.slot_30min, ex_chuva.y, 'k-o', ms=3, lw=1.3, label='Real (t+60)')
    a.plot(ex_chuva.slot_30min, ex_chuva.pred_l1, '--', lw=1.2, label='Previsão L1')
    a.set_title(f'{tit} — {dia_ex}')
    a.tick_params(axis='x', rotation=30)
ax[0].set_ylabel('metros de lentidão'); ax[0].legend(fontsize=8)
plt.suptitle(f'{cid_ex} (t0 > 0, t+60)', y=1.02, fontsize=10)
save('04_06_cqr_dia_chuva')""")
code("""# Checagem sazonal: CQR com calibracao anual completa (2022 inteiro, incluindo verao)
print('CQR Semestral (jul–dez/2022) vs CQR Anual (jan–dez/2022, n_chuva=2.905):')
comp_cqr = pd.concat([
    cqr[cqr.regime.isin(['seco', 'chuva forte'])].assign(janela_calib='Semestral (jul–dez/22)'),
    cqr_anual[cqr_anual.regime.isin(['seco', 'chuva forte'])].assign(janela_calib='Anual (jan–dez/22)'),
], ignore_index=True)
display(comp_cqr[['janela_calib', 'horizonte', 'regime', 'metodo', 'cobertura', 'largura_m', 'qhat_medio']].round(3))""")
md("""**Veredito H3 revisada: parcialmente confirmada (sem necessidade real de calibração separada).**
- Quando tiramos os 90% de zeros e condicionamos a `t0 > 0`, a ilusão de 98,5% desaparece:
  - Em **`t+30`**, os quantis sem calibrar já ficam **exatamente dentro da faixa 88–92%** nos dois regimes (**90,6%** seco / **90,8%** chuva forte na janela semestral; **89,7%** seco / **90,0%** chuva forte na janela anual), porque o próprio modelo alarga a banda na chuva forte (`2.485–2.536 m` vs `2.242–2.276 m`).
  - O ajuste CQR (`qhat`) continua minúsculo mesmo calibrando em 2022 inteiro (`4,9 m` seco, `5,0 m` chuva forte em `t+30`), elevando um pouco a cobertura para `92,8%` (seco) e `92,0%` (chuva forte).
  - Em **`t+60`**, os quantis continuam sobrecobertos nas duas janelas (`94,7–95,1%`), então `qhat = 0`. A conclusão de H3 **não era** viés da calibração semestral.""")

# ==========================================================
# Secao 5: Estudo de choques e eventos
# ==========================================================
md("""## 5. Estudo de choques (2019–2023): quanto o trânsito sobe de verdade?

Para não confundir chuva ou acidente com o horário de pico normal, medimos o **excesso de lentidão**: o valor observado **menos** a média daquele mesmo corredor, dia da semana, hora e período (pré/COVID/pós).""")

code("""fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))

# Esquerda: Alagamento CGE-SP (corredor e vizinhos)
for tipo, cor, label_base in [('transitavel', '#1f77b4', 'Transitável'),
                              ('intransitavel', '#d62728', 'Intransitável')]:
    s = ch_alg[ch_alg.tipo == tipo].sort_values('offset_min')
    n_ep = int(s.n_episodios.iloc[0])
    ax[0].errorbar(s.offset_min, s.excesso_corredor_mean, yerr=s.excesso_corredor_se,
                   color=cor, marker='o', lw=2, capsize=3, label=f'{label_base} — corredor (n={n_ep})')
    ax[0].plot(s.offset_min, s.excesso_vizinhos_mean, color=cor, ls='--', marker='s', ms=4, lw=1.3,
               label=f'{label_base} — vizinhos')
ax[0].axvline(0, color='k', ls=':', lw=1)
ax[0].axhline(0, color='grey', lw=0.8)
ax[0].set_title('Alagamento (CGE-SP): antes e depois do início')
ax[0].set_xlabel('Minutos em relação ao início do alagamento')
ax[0].set_ylabel('Excesso de lentidão (m acima do normal)')
ax[0].set_xticks([-60, -30, 0, 30, 60, 90, 120]); ax[0].legend(fontsize=7.5)

# Direita: Infosiga
mapa_info = [('sem_acidente', '#7f7f7f', 'Sem acidente'),
             ('notificacao_sem_vitima', '#ff7f0e', 'Notificação sem vítima'),
             ('com_vitima', '#9467bd', 'Com vítima')]
for grp, cor, lab in mapa_info:
    s = ch_inf[ch_inf.grupo == grp].sort_values('offset_min')
    ax[1].errorbar(s.offset_min, s.excesso_mean, yerr=s.excesso_se,
                   color=cor, marker='o', lw=2, capsize=3, label=f'{lab} (n={int(s.n.iloc[0]):,})')
ax[1].axhline(0, color='grey', lw=0.8)
ax[1].set_title('Sinistros (Infosiga): excesso após o registro')
ax[1].set_xlabel('Minutos após o slot do sinistro')
ax[1].set_ylabel('Excesso de lentidão (m acima do normal)')
ax[1].set_xticks([0, 30, 60, 90, 120]); ax[1].legend(fontsize=8)
save('04_07_estudo_choques')""")

code("""# Chuva forte x corredores com faixa de onibus ativa (densidade m/km, media ponderada por n)
def _wavg(g):
    w = g['n'].to_numpy()
    return pd.Series({
        'lentidao_media_m': np.average(g['lentidao_media_m'], weights=w),
        'densidade_media_m_km': np.average(g['densidade_media_m_km'], weights=w),
        'taxa_lentidao': np.average(g['taxa_lentidao'], weights=w),
        'n_total': int(w.sum()),
    })

resumo_co = ch_co.groupby(['is_heavy_rain', 'has_active_bus_corridor']).apply(_wavg, include_groups=False)
print('Média ponderada por n (dias úteis 6h–20h):')
display(resumo_co.round(2))

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for a, bus_flag, titulo in [(ax[0], 0, 'Sem faixa de ônibus ativa (36 corredores)'),
                            (ax[1], 1, 'Com faixa de ônibus ativa (24 corredores)')]:
    for rain_flag, cor, lab in [(0, '#7f7f7f', 'Seco / chuva leve'), (1, '#1f77b4', 'Chuva forte')]:
        s = ch_co[(ch_co.has_active_bus_corridor == bus_flag) & (ch_co.is_heavy_rain == rain_flag)].sort_values('hour')
        a.plot(s.hour, s.densidade_media_m_km, marker='o', color=cor, lw=2, label=lab)
    a.set_title(titulo); a.set_xlabel('Hora do dia'); a.set_xticks(range(6, 21, 2))
ax[0].set_ylabel('Lentidão por km de corredor (m/km)'); ax[0].legend(fontsize=8)
save('04_08_chuva_corredores_onibus')""")
code("""# Alagamentos pareados apenas nos 38 corredores com ambos os tipos (controla composicao de vias)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.0), sharey=True)
for a, col_m, col_se, titulo in [
    (ax[0], 'excesso_corredor_mean', 'excesso_corredor_se', 'Corredor afetado (38 corredores pareados)'),
    (ax[1], 'excesso_vizinhos_mean', 'excesso_vizinhos_se', 'Corredores vizinhos (38 corredores pareados)'),
]:
    for tipo, cor, label_base in [('transitavel', '#1f77b4', 'Transitável'),
                                  ('intransitavel', '#d62728', 'Intransitável')]:
        s = ch_alg_par[ch_alg_par.tipo == tipo].sort_values('offset_min')
        n_ep = int(s.n_episodios.iloc[0])
        a.errorbar(s.offset_min, s[col_m], yerr=s[col_se], color=cor, marker='o', lw=2, capsize=3,
                   label=f'{label_base} (n={n_ep})')
    a.axvline(0, color='k', ls=':', lw=1); a.axhline(0, color='grey', lw=0.8)
    a.set_title(titulo); a.set_xlabel('Minutos em relação ao início do alagamento')
    a.set_xticks([-60, -30, 0, 30, 60, 90, 120]); a.legend(fontsize=8)
ax[0].set_ylabel('Excesso de lentidão (m acima do normal)')
save('04_09_alagamento_pareado')""")

md("""**Leitura dos choques.**
- **Alagamentos (CGE-SP):** são os choques mais fortes da cidade. Nos episódios *transitáveis* (`n=744`), o excesso vai de **`+452 m` (`−60 min`) a `+963 m` (`+60 min`)**, arrastando os **vizinhos** junto (`+179 m → +394 m` em `+120 min`). Nos *intransitáveis* (`n=368`), vai de `+183 m` a **`+622 m`** (`+90 min`).
- **Mesmo após parear os 38 corredores com ambos os tipos**, o padrão se mantém: *transitável* (`n=708`) vai de `+475 m` a **`+1.006 m`** (`+60 min`), e *intransitável* (`n=363`) vai de `+186 m` a **`+627 m`** (`+90 min`). Ou seja, a diferença **não é apenas seleção de corredores diferentes** — os episódios transitáveis já começam muito mais carregados antes da marcação (`−60 min`), possivelmente por horário, intensidade ou desvio de fluxo em trechos intransitáveis.
- **Sinistros (Infosiga):** efeito médio pequeno, mas muito nítido entre `0` e `+120 min`: **`+51 a +64 m`** acima do normal em acidentes *com vítima* (pico em `+30 min`), **`+23 a +36 m`** em *notificações sem vítima*, e **`−11 a −15 m`** quando não há sinistro. Como o peso no modelo global ficou `< 0,3%`, o impacto aparece claramente na média condicional mesmo sendo sutil para prever cada intervalo isolado.
- **Chuva forte × corredores de ônibus:** ponderando cada hora pelo número real de observações (`n`), a densidade de lentidão (m/km) sobe **+29,2%** nos corredores sem faixa exclusiva (`31,3 → 40,4 m/km`) e **+23,6%** nos corredores com faixa ativa (`22,3 → 27,5 m/km`). Uma média simples entre horas inverteria essa relação (`+35%` vs `+51%`) por dar o mesmo peso a horas da manhã com poucos registros de chuva forte. Os corredores com faixa têm menos lentidão absoluta por km, mas isso é correlação — eles também têm perfil viário diferente das grandes marginais.""")

md("""## 6. Limitações e vieses conhecidos

- **Tráfego geral ≠ ônibus:** a CET mede lentidão geral da via, não velocidade exclusiva de ônibus em faixa dedicada.
- **Censura e efeito "escada":** `0` na base CET significa *ausência de registro*, não necessariamente trânsito livre; o formato de registro também mudou entre 2019 (`76,5%` de repetição exata, média `371 m`) e 2023 (`85,0%`, média `195 m`), ano em que o Monitrans foi encerrado.
- **Viés de seleção (Top-60) e cobertura parcial:** os 60 corredores representam ~91% da lentidão monitorada; apenas ~34% dos alagamentos do CGE-SP (`1.449 / 4.310`) mapearam diretamente para esses 60 corredores; e sinistros sem hora no Infosiga ficam fora da janela horária (com flag `hora_ausente`).
- **Confusão nos choques (associação ≠ causalidade):** alagamentos vêm acompanhados de tempestade (o excesso já começa alto em `−60 min`), sinistros sofrem causalidade reversa (mais carros = maior risco de acidente), e a comparação com/sem faixa de ônibus contrasta perfis viários muito distintos (avenidas vs. grandes marginais).
- **Descritivo vs. preditivo:** a Seção 5 usa média de referência calculada sobre `2019–2023` (análise exploratória *in-sample*), enquanto as Seções 2–4 são estritamente causais no tempo.""")

# ==========================================================
# Conclusao geral
# ==========================================================
md("""## Síntese final (o que funcionou e o que não funcionou)

1. **Por que o Passo 3 decepcionou:** a série da CET é uma "escada" (85% de repetição exata em `t+30` quando `t0 > 0`) e tem ~90% de zeros. Usar perda L2 e avaliar sobre a madrugada toda inflou artificialmente a persistência e mascarou a calibração do CQR.
2. **H1 confirmada em horizontes úteis (`t+60` a `t+120`):** `LGBM Residual L1` bate a persistência em **−3,0%** (`t+60`), **−7,3%** (`t+90`) e **−11,4%** (`t+120`), com ganhos consistentes em `Recall@10`. Em `t+30`, empata.
3. **H2 parcialmente confirmada em eventos:** ao prever *início de lentidão* e *escalada (+1 km)*, os vizinhos dão ganho consistente de **+2,5% a +4,3%** no PR-AUC em `t+120`. O modelo linear de grafo (`Graph-VAR` 1-hop + 2-hop) não superou o `AR-Linear` nem a persistência, indicando que o efeito espacial é não linear.
4. **H3 parcialmente confirmada em `t+30`:** condicionando a `t0 > 0`, os quantis sem calibrar já entregam **89,7–90,8%** nos dois regimes (tanto na calibração semestral quanto na anual com verão), porque o próprio modelo alarga a banda em chuva forte; em `t+60`, ainda sobra sobrecobertura (`94,7–95,1%`).
5. **Choques reais existem e são mensuráveis:** alagamentos adicionam até **~627–1.006 m** acima do normal mesmo nos 38 corredores pareados (e transbordam para vizinhos), sinistros com vítima somam **+51 a +64 m** entre `0` e `+120 min` (bem acima das notificações sem vítima, `+23 a +36 m`) e chuva forte eleva a densidade ponderada de lentidão em **+29,2%** sem faixa exclusiva e **+23,6%** com faixa ativa.""")

nb.cells = C
nb.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/04_analise_aprofundada.ipynb")
print("Notebook 04 gerado em notebooks/04_analise_aprofundada.ipynb")
