import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency

df = pd.read_csv("Data REG.tsv", sep="\t", na_values=["NA", "#NÚM!", ""])
df["GRAM_limpo"] = (
    df["GRAM"].str.strip().str.lower()
    .map({"negativo": "Negativo", "positivo": "Positivo",
          "positiva": "Positivo", "levedura": "Levedura"})
)

atividades = [f"Atividade {i:02d}" for i in range(1, 24)]
A = df[atividades].replace({"Positivo": 1, "Negativo": 0}).apply(pd.to_numeric, errors="coerce")

ausentes = pd.DataFrame({
    "ausentes": df.isna().sum(),
    "%": (df.isna().mean() * 100).round(1),
})
ausentes[ausentes["ausentes"] > 0].sort_values("ausentes", ascending=False)

corr = A.corr(method="spearman")
sns.clustermap(corr, cmap="vlag", center=0, vmin=-1, vmax=1,
               annot=True, fmt=".1f", annot_kws={"size": 7}, figsize=(13, 13))
plt.show()

triangulo = np.triu(np.ones(corr.shape), k=1).astype(bool)
pares = corr.where(triangulo).stack()
pares.reindex(pares.abs().sort_values(ascending=False).index).head(10)

def cramer_v(x, y):
    tabela = pd.crosstab(x, y)
    chi2 = chi2_contingency(tabela)[0]
    n = tabela.values.sum()
    return np.sqrt(chi2 / (n * (min(tabela.shape) - 1)))

morfologia = ["Cor", "Cores", "Borda", "Textura", "Forma", "Brilho", "Muco", "Relevo"]
v = pd.Series({c: cramer_v(df[c], df["GRAM_limpo"]) for c in morfologia}).sort_values()

v.plot(kind="barh")
plt.xlabel("V de Cramér com o GRAM")
plt.xlim(0, 1)
plt.show()

for c in v.sort_values(ascending=False).index[:3]:
    print(c)
    print(pd.crosstab(df[c], df["GRAM_limpo"], normalize="columns").round(2))

print(pd.crosstab(A["Atividade 01"], df["GRAM_limpo"]))

    # 1. Ausentes
print(ausentes[ausentes["ausentes"] > 0].sort_values("ausentes", ascending=False))

# 3. Pares mais correlacionados
print(pares.reindex(pares.abs().sort_values(ascending=False).index).head(10))

# 4. V de Cramér
print(v.round(2))

# 6. Atividade 01 x GRAM
print(pd.crosstab(A["Atividade 01"], df["GRAM_limpo"]))