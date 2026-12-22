"""Gera notebooks/03_modelagem_e_avaliacao.ipynb (execute depois com nbconvert)."""
import json
import sys
import nbformat as nbf

VERD = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else {}
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# 03 — Modelagem e avaliação (H1, H2, H3)

Alvo: congestionamento (metros de lentidão, CET) de cada corredor, daqui a 30 e 60 minutos.
Divisão no tempo: **treino** 2019–03/2022 · **validação** 04–06/2022 · **calibração do intervalo** 07–12/2022 · **teste** 2023 (nunca usado para ajustar nada).
Dias sem dados da CET (`meta_is_cet_outage_day`: 40 dias úteis, incluindo 17 feriados) ficam fora do treino e do teste principal.""")
code("""import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, polars as pl
from pathlib import Path
from src.utils.metrics import wape, recall_at_top_k
sns.set_theme(style='whitegrid'); plt.rcParams['figure.dpi'] = 110
R = Path('../reports/step3'); FIG = Path('../reports/figures/notebooks'); FIG.mkdir(parents=True, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(FIG/f'{n}.png', dpi=130); plt.show()
P = {h: pd.read_parquet(R/f'preds_t{h}.parquet') for h in (30, 60)}
T = {h: d[(d.conjunto=='teste') & ~d.meta_is_cet_outage_day.astype(bool)].copy() for h, d in P.items()}
print({h: len(d) for h, d in T.items()}, 'linhas de teste (sem dias de falha da CET)')""")

md("## 1. O dado: congestionamento da cidade ao longo do tempo")
code("""pan = pl.read_parquet('../data/processed/fluxosp_training_panel.parquet',
    columns=['slot_30min','congestion_t0','is_heavy_rain','meta_is_cet_outage_day','corridor_id']).to_pandas()
city = pan.groupby(pan.slot_30min.dt.floor('D')).agg(cong=('congestion_t0','mean'), chuva=('is_heavy_rain','max'),
                                                     falha=('meta_is_cet_outage_day','max'))
fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(city.index, city.cong.rolling(7, min_periods=1).mean(), lw=1.2, label='média semanal (60 corredores)')
ax.axvspan(pd.Timestamp('2020-03-24'), pd.Timestamp('2021-12-31'), color='orange', alpha=.15, label='período COVID (flag)')
d = city[city.chuva > 0].index; ax.scatter(d, [city.cong.max()*1.02]*len(d), s=6, c='tab:blue', label='dia com chuva forte')
d = city[city.falha.astype(bool)].index; ax.scatter(d, [city.cong.max()*1.06]*len(d), s=10, c='red', marker='x', label='falha da CET')
ax.set_ylabel('metros de lentidão (média por corredor)'); ax.legend(ncol=4, fontsize=8); ax.set_title('Congestionamento diário')
save('01_serie_temporal')
prof = pan.assign(h=pan.slot_30min.dt.hour, we=pan.slot_30min.dt.dayofweek >= 5).groupby(['h','we']).congestion_t0.mean().unstack()
prof.columns = ['dia útil', 'fim de semana']; prof.plot(figsize=(7,3.5), title='Perfil médio por hora do dia'); plt.ylabel('metros'); save('02_perfil_horario')""")
md("**Leitura.** O congestionamento despenca no início da pandemia (2020), volta a subir em 2022–2023, e tem dois picos claros por dia útil (manhã e fim de tarde). Os 'x' vermelhos são buracos nos dados da CET, não trânsito livre.")

code("""z = pan.assign(ano=pan.slot_30min.dt.year, zero=pan.congestion_t0 == 0)
print('Fração de slots com congestionamento = 0 (CET não registrou lentidão):')
display(z.groupby('ano').zero.mean().round(3).to_frame('fração de zeros').T)""")
md("**Atenção.** A grande maioria dos slots tem lentidão zero (a CET só registra trecho quando está lento). Isso torna o alvo muito 'esparso': poucos picos grandes no meio de muitos zeros, o que pesa nas métricas abaixo.")

md("## 2. H1 — usar o recente + choques vence a média histórica?")
code("""def avalia(d, col):
    yt, yp = d.y.to_numpy(), d[col].to_numpy()
    r = recall_at_top_k(d.slot_30min.to_numpy(), yt, yp, k=10, corridor_ids=d.corridor_id.to_numpy())
    return dict(WAPE=wape(yt, yp), MAE=np.abs(yt-yp).mean(), **{'Recall@10': r['recall_at_k']})
nomes = {'pred_sazonal':'Sazonal histórica (baseline)','congestion_t0':'Persistência (valor atual)','pred_local':'LightGBM local','pred_grafo':'LightGBM + vizinhos'}
tab = pd.concat({f't+{h}': pd.DataFrame({n: avalia(T[h], c) for c, n in nomes.items()}).T for h in (30, 60)})
tab['ganho WAPE vs sazonal'] = tab.groupby(level=0)['WAPE'].transform(lambda s: 1 - s/s.iloc[0])
display(tab.round(3)); tab.to_csv(R/'tabela_h1_h2.csv')
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for i, m in enumerate(['WAPE','Recall@10']):
    tab[m].unstack(0).loc[list(nomes.values())].plot.bar(ax=ax[i], rot=15, title=m+(' (menor é melhor)' if m=='WAPE' else ' (maior é melhor)'))
save('03_h1_h2_metricas')
reg = {'manhã (7–9h)': lambda d: d.hour.between(7,9), 'tarde (17–19h)': lambda d: d.hour.between(17,19),
       'chuva forte': lambda d: d.is_heavy_rain.astype(bool), 'seco': lambda d: ~d.is_heavy_rain.astype(bool)}
rows = []
for h in (30, 60):
    for rn, f in reg.items():
        d = T[h][f(T[h])]
        rows.append(dict(horizonte=f't+{h}', regime=rn, sazonal=wape(d.y, d.pred_sazonal), local=wape(d.y, d.pred_local), grafo=wape(d.y, d.pred_grafo)))
reg_tab = pd.DataFrame(rows); display(reg_tab.round(3))""")
md(VERD.get('h1', '**H1:** (preencher)'))

md("## 3. H2 — olhar os corredores vizinhos ajuda?")
code("""imp = pd.read_csv(R/'importancias.csv')
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
dl = []
for h in (30, 60):
    d = T[h].copy(); d['e_loc'] = (d.y-d.pred_local).abs(); d['e_gra'] = (d.y-d.pred_grafo).abs()
    g = d.groupby('corridor_id').agg(loc=('e_loc','sum'), gra=('e_gra','sum'), tot=('y','sum'))
    g['delta'] = (g['loc']-g['gra'])/g.tot; g['h'] = h; dl.append(g)
dl = pd.concat(dl)
g60 = dl[dl.h==60].sort_values('delta')
ax[0].barh(range(len(g60)), g60.delta, color=np.where(g60.delta>0,'tab:green','tab:red')); ax[0].set_yticks([])
ax[0].set_title('t+60: ganho de WAPE por corredor\\n(verde = vizinhos ajudaram)'); ax[0].set_xlabel('WAPE local − WAPE com vizinhos')
top = imp[(imp.horizonte==60)&(imp.modelo=='grafo')].nlargest(15,'ganho').iloc[::-1]
ax[1].barh(top.feature, top.ganho/top.ganho.sum()); ax[1].set_title('Importância (ganho) — modelo com vizinhos, t+60')
save('04_h2_por_corredor_importancia')
print({f't+{h}': f"{(dl[dl.h==h].delta>0).mean():.0%} dos corredores melhoram" for h in (30,60)})""")
md(VERD.get('h2', '**H2:** (preencher)'))

md("## 4. H3 — o intervalo de 90% cobre 90% nos dois regimes (seco e chuva forte)?")
code("""var = {'bruto':'Quantis sem calibrar','global':'CQR global','mondrian':'CQR por regime (seco/chuva)'}
rows = []
for h in (30, 60):
    for reg_n, m in (('seco', ~T[h].is_heavy_rain.astype(bool)), ('chuva forte', T[h].is_heavy_rain.astype(bool)), ('pico (7–9h, 17–19h)', T[h].hour.between(7,9)|T[h].hour.between(17,19))):
        d = T[h][m]
        for v, vn in var.items():
            rows.append(dict(horizonte=f't+{h}', regime=reg_n, método=vn, cobertura=((d.y>=d[f'lo_{v}'])&(d.y<=d[f'hi_{v}'])).mean(),
                             largura_m=(d[f'hi_{v}']-d[f'lo_{v}']).mean(), n=len(d)))
cov = pd.DataFrame(rows); display(cov.round(3)); cov.to_csv(R/'tabela_h3.csv', index=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
sns.barplot(cov, x='regime', y='cobertura', hue='método', ax=ax[0], errorbar=None)
ax[0].axhspan(.88,.92,color='green',alpha=.15); ax[0].axhline(.9,color='k',ls='--'); ax[0].set_title('Cobertura (faixa verde = 88–92%)'); ax[0].set_ylim(.5,1)
sns.barplot(cov, x='regime', y='largura_m', hue='método', ax=ax[1], errorbar=None); ax[1].set_title('Largura média do intervalo (m)')
save('05_h3_cobertura_largura')""")
code("""# um dia de chuva forte: intervalos sobre o corredor mais congestionado
d = T[60]; dia = d[d.is_heavy_rain.astype(bool)].groupby(d.slot_30min.dt.date).size().idxmax()
cid = d[d.slot_30min.dt.date==dia].groupby('corridor_id').y.sum().idxmax()
s = d[(d.slot_30min.dt.date==dia)&(d.corridor_id==cid)].sort_values('slot_30min')
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for a, v in zip(ax, ['global','mondrian']):
    a.fill_between(s.slot_30min, s[f'lo_{v}'], s[f'hi_{v}'], alpha=.3, label='intervalo 90%'); a.plot(s.slot_30min, s.y, 'k', label='real')
    a.plot(s.slot_30min, s.pred_grafo, '--', label='previsto'); a.set_title(f'{var[v]} — {dia}'); a.tick_params(axis='x', rotation=30)
ax[0].legend(); ax[0].set_ylabel('metros'); print(cid); save('06_h3_dia_chuva')""")
md(VERD.get('h3', '**H3:** (preencher)'))

md("## 5. Estudo de caso: um corredor, uma semana")
code("""d = T[30]; cid = d.groupby('corridor_id').y.sum().idxmax()
s = d[(d.corridor_id==cid)&(d.slot_30min>='2023-05-15')&(d.slot_30min<'2023-05-22')].sort_values('slot_30min')
fig, ax = plt.subplots(figsize=(13, 3.8)); ax.plot(s.slot_30min, s.y, 'k', label='real')
ax.plot(s.slot_30min, s.pred_sazonal, label='sazonal'); ax.plot(s.slot_30min, s.pred_grafo, label='LightGBM + vizinhos')
ax.set_title(f'{cid} — t+30, semana de 15/05/2023'); ax.legend(); ax.set_ylabel('metros'); save('07_caso_corredor')""")
md(VERD.get('final', '## Conclusão\n(preencher)'))
nb.cells = C
nb.metadata.kernelspec = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'notebooks/03_modelagem_e_avaliacao.ipynb')
