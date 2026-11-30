# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 10:06:50 2026
Base de dados original (421 MB): https://drive.google.com/file/d/1nIRC-N_KJWA524a-nZ39-pjwrifb7y5W/view?usp=drive_link
@author: leomar Desafio 0.2


# Análise Exploratória de Dados Atmosféricos (2014)

**Base de dados original (421 MB):** https://drive.google.com/file/d/1nIRC-N_KJWA524a-nZ39-pjwrlfb7y5W/view?usp=drive_link

---

## Integrantes
Leomar Natividade Mendes Junior, João Vitor Costa Santos, Lucas Reis Viana

---

##  Perguntas da Análise
1. **Qual é o comportamento vertical e sazonal da componente meridional do vento ($v$) ao longo dos 12 meses de 2014 nos diferentes níveis de pressão?**
Com base no gráfico de perfil vertical sazonal de 2014, observa-se uma forte oposição entre as estações extremas na alta atmosfera (entre 10 hPa e 1 hPa): enquanto o Verão atinge os maiores valores positivos de velocidade meridional, em 1 hPa, o Inverno sofre uma intensa inversão para valores negativos, alcançando cerca de -1,5 m/s próximo a 2 hPa. Nesse mesmo intervalo superior, o Outono mantém um comportamento estável próximo da neutralidade  e a Primavera realiza uma transição de valores negativos para positivos . Na média atmosfera, próximo a 100 hPa, ocorre um cruzamento sazonal nítido em que o Inverno registra um pico positivo d e o Verão apresenta um pico negativo. Já nas camadas mais baixas, próximas a 1000 hPa, o Inverno e a Primavera voltam a predominar com componentes positivas , ao passo que o Verão e o Outono permanecem com valores negativos.
   
3. **Existem diferenças estatisticamente significativas nos padrões de circulação meridional entre os diferentes regimes/períodos analisados?**
Os resultados do teste de hipótese pareado demonstram que não há diferença estatisticamente significativa entre os dois níveis analisados. Ao comparar os 12 meses de 2014, a média registrada em 850 hPa foi de -0,178 m/s e em 500 hPa foi de -0,208, resultando em uma diferença média de apenas 0,030 m/s. Como os dados atenderam ao pressuposto de normalidade no teste de Shapiro-Wilk (p = 0,6033), aplicou-se o teste t pareado (t = 0,3397$; $p = 0,7405), cujo resultado foi corroborado pelo teste não paramétrico de Wilcoxon (p = 0,6221). Dado que ambos os valores de p superam amplamente o nível de significância de 0,05, confirma-se que a variação média anual entre 850 hPa e 500 hPa não é estatisticamente relevante.
   
5. **Como a distribuição espacial do vento meridional se comporta geograficamente nas projeções analisadas?**

A análise da distribuição sazonal em 850 hPa evidencia comportamentos bem definidos para cada estação do ano. O Inverno destaca-se como a única estação totalmente positiva nesse nível, apresentando mediana em torno de +0,09 m/s e amplitude entre +0,02 m/s e +0,23 m/s. Em contraste, o Verão concentra os valores mais negativos e afastados da linha neutra, com mediana próxima de -0,48 m/s e variação entre -0,60 m/s e -0,33 m/s. O Outono também permanece inteiramente no campo negativo, porém de forma mais concentrada e próxima de zero, com mediana de aproximadamente -0,21 m/s. Por fim, a Primavera exibe a maior dispersão entre todas as estações, cruzando a linha de 0,0 m/s (variando de -0,31 m/s a +0,08 m/s) com mediana negativa em torno de -0,13 m/s.

##  Principais Conclusões
* **Qualidade dos Dados:** A base analisada cobriu os 12 meses de 2014 em 37 níveis de pressão, apresentando alta integridade após o tratamento e ponderação espacial pelo cosseno da latitude.
* 
* **Comportamento Sazonal e Vertical:** O perfil vertical evidencia forte oposição sazonal na alta atmosfera (10 hPa a 1 hPa), onde o Verão atinge os maiores valores positivos de velocidade meridional (acima de +1,7 m/s) e o Inverno registra as maiores intensidades negativas (próximas de -1,5 m/s). Na baixa troposfera (850 hPa), o Inverno predomina com valores positivos (mediana em torno de +0,09 m/s), enquanto o Verão apresenta os valores mais negativos (mediana próxima de -0,48 m/s).
* 
* **Resultados Estatísticos:** *
* Na comparação pareada entre os níveis de 850 hPa (média de -0,178 m/s) e 500 hPa (média de -0,208 m/s) ao longo dos 12 meses, os dados atenderam à normalidade (Shapiro-Wilk p = 0,6033), e tanto o teste t pareado (t = 0,3397; p = 0,7405) quanto o teste de Wilcoxon (p = 0,6221) confirmaram que não há diferença estatisticamente significativa entre as médias anuais desses dois níveis.
---

## 🛠️ Ferramentas Utilizadas
* **Python** (`xarray`, `NumPy`, `Pandas`, `SciPy`, `Matplotlib`, `Seaborn` e `Cartopy`)
* **Google Colab** & **GitHub**
"""

import os
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import seaborn as sns
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.stats import ttest_rel, shapiro, wilcoxon
warnings.filterwarnings("ignore")
ARQUIVO = r"D:\era5_pibic\pressure_levels_2014.nc"
SAIDA = r"D:\era5_pibic\resultados_2014"
os.makedirs(SAIDA, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
# CARREGAMENTO DOS DADOS
print("\n========== CARREGAMENTO ==========")
ds = xr.open_dataset(ARQUIVO)
# Selecionar somente a componente meridional
V = ds["v"].sortby("valid_time")
V = V.sel(valid_time=slice("2014-01-01", "2014-12-31"))
print(ds)
print("\nFormato:", V.shape)
print("Dimensoes:", V.dims)
print("Unidade:", V.attrs.get("units", "Nao informada"))
print("\nPeriodo:")
print(V.valid_time.min().values, "ate", V.valid_time.max().values)
# PREPARACAO E QUALIDADE DOS DADOS
print("\n========== QUALIDADE DOS DADOS ==========")
total = V.size
ausentes = V.isnull().sum().compute().item()
print("Total de observacoes:", total)
print("Valores ausentes:", ausentes)
print("Percentual ausente:", round(ausentes / total * 100, 4), "%")
print("\nNiveis de pressao:")
print(V.pressure_level.values)
print("\nQuantidade de meses:", V.sizes["valid_time"])
V = V.dropna(dim="valid_time", how="all")
print("\n========== MEDIA ESPACIAL ==========")

pesos = np.cos(np.deg2rad(V.latitude))
# Media ponderada espacial
# Resultado: 12 meses x 37 niveis
V_media = V.weighted(pesos).mean(
    dim=("latitude", "longitude")
).compute()
print("Media espacial calculada.")
# ============================================================
# ESTATISTICA DESCRITIVA POR NIVEL DE PRESSAO
# ============================================================
print("\n========== ESTATISTICA DESCRITIVA ==========")

estatisticas = xr.Dataset({
    "media": V_media.mean(dim="valid_time"),
    "mediana": V_media.median(dim="valid_time"),
    "desvio_padrao": V_media.std(dim="valid_time"),
    "minimo": V.min(
        dim=("valid_time", "latitude", "longitude")
    ).compute(),
    "maximo": V.max(
        dim=("valid_time", "latitude", "longitude")
    ).compute()
})

tabela_estatistica = estatisticas.to_dataframe()

tabela_estatistica.to_csv(
    os.path.join(SAIDA, "01_estatistica_por_pressao.csv")
)

print(tabela_estatistica)

# ============================================================
# FIGURA 1 - PERFIL VERTICAL MEDIO
# ============================================================
media = V_media.mean(dim="valid_time")
fig, ax = plt.subplots(figsize=(8, 7))
ax.plot( media.values,media.pressure_level.values,color="darkblue",marker="o",linewidth=1)
ax.axvline(0, color="black", linestyle="--")
ax.set_yscale("log")
ax.set_ylim(1000, 1)
ax.set_xlabel("Componente meridional V (m/s)")
ax.set_ylabel("Pressao (hPa)")
ax.set_title("Perfil vertical medio da componente meridional - 2014")

ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(SAIDA, "02_perfil_vertical.png"), dpi=300)
plt.show()

# ============================================================
# FIGURA 2 - VARIABILIDADE VERTICAL
# ============================================================
desvio = V_media.std(dim="valid_time")
fig, ax = plt.subplots(figsize=(8, 7))
ax.plot( desvio.values,desvio.pressure_level.values,color="b",marker="o",linewidth=2)
ax.set_yscale("log")
ax.set_ylim(1000, 1)
ax.set_xlabel("Desvio padrao de V (m/s)")
ax.set_ylabel("Pressao (hPa)")
ax.set_title("Variabilidade vertical da componente meridional - 2014")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(SAIDA, "03_variabilidade_vertical.png"), dpi=300)
plt.show()
# ANALISE SAZONAL
print("\n========== ANALISE SAZONAL ==========")
V_sazonal = V_media.assign_coords(estacao=("valid_time", V_media.valid_time.dt.season.values))
ordem = ["DJF", "MAM", "JJA", "SON"]
nomes = {
    "DJF": "Verao",
    "MAM": "Outono",
    "JJA": "Inverno",
    "SON": "Primavera"
}
sazonal = V_sazonal.groupby("estacao").mean(
    dim="valid_time"
).sel(estacao=ordem)

# Salvar tabela
sazonal.to_dataframe(name="V_media").to_csv(os.path.join(SAIDA, "04_estatistica_sazonal.csv"))
print(sazonal)
# ============================================================
#FIGURA 3 - PERFIL VERTICAL SAZONAL
# ============================================================

fig, ax = plt.subplots(figsize=(9, 7))

cores = {
    "DJF": "red",
    "MAM": "black",
    "JJA": "blue",
    "SON": "yellow"
}

for estacao in ordem:

    ax.plot(
        sazonal.sel(estacao=estacao).values,
        sazonal.pressure_level.values,
        marker="o",
        label=nomes[estacao],
        color=cores[estacao]
    )

ax.axvline(0, color="black", linestyle="--")

ax.set_yscale("log")
ax.set_ylim(1000, 1)

ax.set_xlabel("Componente meridional V (m/s)")
ax.set_ylabel("Pressao (hPa)")

ax.set_title("Perfil vertical sazonal de V - 2014")

ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(SAIDA, "05_perfil_sazonal.png"), dpi=300)
plt.show()

# ============================================================
# FIGURA - BOXPLOT SAZONAL EM 850 hPa
# ============================================================

if 850 not in V.pressure_level.values:
    raise ValueError("Nivel de 850 hPa nao encontrado.")

v850 = V_media.sel(pressure_level=850).to_dataframe(
    name="V"
).reset_index()

def classificar_estacao(mes):

    if mes in [12, 1, 2]:
        return "Verao"
    elif mes in [3, 4, 5]:
        return "Outono"
    elif mes in [6, 7, 8]:
        return "Inverno"
    else:
        return "Primavera"

v850["Estacao"] = v850["valid_time"].dt.month.map(
    classificar_estacao
)

fig, ax = plt.subplots(figsize=(9, 6))

sns.boxplot(
    data=v850,
    x="Estacao",
    y="V",
    order=["Verao", "Outono", "Inverno", "Primavera"],
    palette="Set2",
    ax=ax
)

ax.axhline(0, color="black", linestyle="--")

ax.set_title("Distribuicao sazonal de V em 850 hPa - 2014")
ax.set_xlabel("Estacao")
ax.set_ylabel("Componente meridional V (m/s)")

plt.tight_layout()
plt.savefig(os.path.join(SAIDA, "06_boxplot_sazonal_850.png"), dpi=300)
plt.show()

# MAPAS SAZONAIS EM 850 hPa
print("\n========== MAPAS SAZONAIS ==========")
V850 = V.sel(pressure_level=850)

mapas = V850.groupby("valid_time.season").mean(
    dim="valid_time"
).compute().sel(season=ordem)

# Criar figura com projeção geográfica
fig, axes = plt.subplots(2, 2,figsize=(13, 9),subplot_kw={"projection": ccrs.PlateCarree()},constrained_layout=True)
for ax, estacao in zip(axes.flat, ordem):
    imagem = ax.pcolormesh(V.longitude, V.latitude,mapas.sel(season=estacao).values,cmap="seismic",shading="auto",vmin=-10,vmax=10,transform=ccrs.PlateCarree())
    ax.add_feature(cfeature.BORDERS,edgecolor="black",linewidth=0.8,linestyle="-")
    ax.add_feature(cfeature.COASTLINE,edgecolor="black",linewidth=0.7)
    ax.set_extent(
        [
            float(V.longitude.min()),
            float(V.longitude.max()),
            float(V.latitude.min()),
            float(V.latitude.max())
        ],
        crs=ccrs.PlateCarree()
    )

    gl = ax.gridlines(draw_labels=True,linewidth=0.4,color="gray",alpha=0.5,linestyle="--")
    gl.top_labels = False
    gl.right_labels = False
    ax.set_title(nomes[estacao] + " - 850 hPa")
    ax.set_xlabel("Longitude (º)")
    ax.set_ylabel("Latitude (º)")

fig.colorbar(imagem,ax=axes,label="V (m/s)",shrink=0.85)

fig.suptitle("Distribuição espacial sazonal da componente V - 2014")
plt.savefig(os.path.join(SAIDA, "07_mapas_sazonais_850.png"),dpi=300,bbox_inches="tight")
plt.show()
# ============================================================
# TESTE DE HIPOTESE: 850 hPa x 500 hPa
# ============================================================
print("\n========== TESTE DE HIPOTESE ==========")
v850_teste = V_media.sel(pressure_level=850)
v500_teste = V_media.sel(pressure_level=500)

v850_teste, v500_teste = xr.align(v850_teste,v500_teste,join="inner")
a = v850_teste.values
b = v500_teste.values
validos = np.isfinite(a) & np.isfinite(b)
a = a[validos]
b = b[validos]
diferencas = a - b

if len(diferencas) < 3:
    raise ValueError("Observacoes insuficientes para o teste.")

resultado = ttest_rel(a, b)

print("Comparacao: 850 hPa x 500 hPa")
print("Numero de pares:", len(a))
print("Media 850 hPa:", np.mean(a))
print("Media 500 hPa:", np.mean(b))
print("Diferenca media:", np.mean(diferencas))
print("Estatistica t:", resultado.statistic)
print("Valor-p:", resultado.pvalue)

if len(diferencas) <= 5000:
    normalidade = shapiro(diferencas)
    print("Shapiro-Wilk p:", normalidade.pvalue)

# Teste nao parametrico complementar
wilcoxon_resultado = wilcoxon(a, b)

print("Wilcoxon p:", wilcoxon_resultado.pvalue)

if resultado.pvalue < 0.05:
    print("Resultado t: diferenca estatisticamente significativa.")
else:
    print("Resultado t: nao ha evidencia suficiente de diferenca.")
# ============================================================
# FIGURA  - COMPARACAO ESTATISTICA
# ============================================================
fig, ax = plt.subplots(figsize=(8, 6))
ax.boxplot([a, b],tick_labels=["850 hPa", "500 hPa"])
ax.axhline(0, color="black", linestyle="--")
ax.set_ylabel("Componente meridional V (m/s)")
ax.set_title("Comparacao entre 850 e 500 hPa - 2014")
plt.tight_layout()
plt.savefig(os.path.join(SAIDA, "08_comparacao_pressao.png"), dpi=300)
plt.show()
# ============================================================
# FIGURA  - EVOLUCAO TEMPORAL EM 850 hPa
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot( V_media.valid_time.values,V_media.sel(pressure_level=850).values, color="red",marker="o",linewidth=2)
ax.axhline(0, color="black", linestyle="--")
ax.set_title("Evolucao mensal da componente meridional em 850 hPa")
ax.set_xlabel("Mes")
ax.set_ylabel("V (m/s)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(SAIDA, "09_evolucao_temporal_850.png"), dpi=300)
plt.show()
