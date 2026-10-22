from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency

# Caminhos a partir da raiz do repositório, funciona rodando de qualquer pasta
RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "data" / "Data_REG.tsv"
FIGURAS = RAIZ / "figuras"
FIGURAS.mkdir(exist_ok=True)

# 0. Leitura e preparação mínima
df = pd.read_csv(DADOS, sep="\t", na_values=["NA", "#NÚM!", ""])

df["GRAM_limpo"] = (
    df["GRAM"].str.strip().str.lower()
    .map({"negativo": "Negativo", "positivo": "Positivo",
          "positiva": "Positivo", "levedura": "Levedura"})
)

atividades = [f"Atividade {i:02d}" for i in range(1, 24)]
A = (
    df[atividades]
    .replace({"Positivo": "1", "Negativo": "0"})
    .apply(pd.to_numeric, errors="coerce")
)

# 1. Valores ausentes por coluna
ausentes = pd.DataFrame({
    "ausentes": df.isna().sum(),
    "%": (df.isna().mean() * 100).round(1),
}).drop(index="GRAM_limpo")

print("\n=== 1. Valores ausentes ===")
print(ausentes[ausentes["ausentes"] > 0].sort_values("ausentes", ascending=False))

# 2. Correlação entre atividades (Spearman)
corr = A.corr(method="spearman")

g = sns.clustermap(corr, cmap="vlag", center=0, vmin=-1, vmax=1,
                   annot=True, fmt=".1f", annot_kws={"size": 7}, figsize=(13, 13))
g.savefig(FIGURAS / "correlacao_atividades.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close("all")

# 3. Pares mais correlacionados
triangulo = np.triu(np.ones(corr.shape), k=1).astype(bool)
pares = corr.where(triangulo).stack()
top_pares = pares.reindex(pares.abs().sort_values(ascending=False).index).head(10)

print("\n=== 3. Pares de atividades mais correlacionados ===")
print(top_pares.round(2))

# 4. V de Cramér: morfologia x GRAM
def cramer_v(x, y):
    tabela = pd.crosstab(x, y)
    chi2 = chi2_contingency(tabela)[0]
    n = tabela.values.sum()
    return np.sqrt(chi2 / (n * (min(tabela.shape) - 1)))

morfologia = ["Cor", "Cores", "Borda", "Textura", "Forma", "Brilho", "Muco", "Relevo"]
v = pd.Series({c: cramer_v(df[c], df["GRAM_limpo"]) for c in morfologia}).sort_values()

v.plot(kind="barh")
plt.xlabel("V de Cramér com o GRAM")
plt.title("Associação entre morfologia e GRAM")
plt.xlim(0, 1)
plt.savefig(FIGURAS / "cramer_morfologia_gram.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

print("\n=== 4. V de Cramér (morfologia x GRAM) ===")
print(v.round(2))

# 5. Contingência das 3 variáveis mais associadas
print("\n=== 5. Contingência normalizada por classe do GRAM ===")
for c in v.sort_values(ascending=False).index[:3]:
    print(f"\n{c} x GRAM")
    print(pd.crosstab(df[c], df["GRAM_limpo"], normalize="columns").round(2))

# 6. Atividade 01 x GRAM
print("\n=== 6. Atividade 01 x GRAM ===")
print(pd.crosstab(A["Atividade 01"], df["GRAM_limpo"]))

print(f"\nFiguras salvas em: {FIGURAS}")