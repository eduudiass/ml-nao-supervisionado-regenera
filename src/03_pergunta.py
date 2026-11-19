from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, spearmanr, kruskal

RAIZ = Path(__file__).resolve().parent.parent
FIGURAS = RAIZ / "figuras"
FIGURAS.mkdir(exist_ok=True)

df = pd.read_csv(RAIZ / "data" / "Data_REG.tsv", sep="\t", na_values=["NA", "#NÚM!", ""])
df["GRAM_limpo"] = (
    df["GRAM"].str.strip().str.lower()
    .map({"negativo": "Negativo", "positivo": "Positivo",
          "positiva": "Positivo", "levedura": "Levedura"})
)
atividades = [f"Atividade {i:02d}" for i in range(1, 24)]
A = df[atividades].replace({"Positivo": "1", "Negativo": "0"}).apply(pd.to_numeric, errors="coerce")
ID = pd.to_numeric(df["n°"], errors="coerce")

# efeito de lote: as atividades mudam conforme o ID?
lote = []
for c in atividades:
    ok = A[c].notna() & ID.notna()
    rho, p = spearmanr(ID[ok], A[c][ok])
    lote.append((c, rho, p))
lote = pd.DataFrame(lote, columns=["atividade", "rho_com_ID", "p"]).set_index("atividade")
lote["significativo"] = lote["p"] < 0.05 / len(atividades)  # correção de Bonferroni

print("\n=== 1. Correlação de cada atividade com o ID ===")
print(lote.sort_values("rho_com_ID", key=abs, ascending=False).round(3))

faixa = pd.qcut(ID, 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
print("\nFaixas de ID:")
print(ID.groupby(faixa).agg(["min", "max", "count"]))
print("\nComposição do GRAM por faixa de ID:")
print(pd.crosstab(faixa, df["GRAM_limpo"], normalize="index").round(2))

Z = (A - A.mean()) / A.std()
plt.figure(figsize=(7, 9))
sns.heatmap(Z.groupby(faixa).mean().T, cmap="vlag", center=0,
            annot=True, fmt=".1f", annot_kws={"size": 7})
plt.title("Média padronizada de cada atividade por faixa de ID")
plt.savefig(FIGURAS / "lote_atividades_por_id.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

# atividades por GRAM
medias = A.groupby(df["GRAM_limpo"]).mean().T
medias["p_kruskal"] = [
    kruskal(*[A[c][(df["GRAM_limpo"] == g) & A[c].notna()]
              for g in ["Negativo", "Positivo", "Levedura"]]).pvalue
    for c in atividades
]
print("\n=== 2. Média de cada atividade por GRAM ===")
print(medias.round(3))

plt.figure(figsize=(6, 9))
sns.heatmap(Z.groupby(df["GRAM_limpo"]).mean().T, cmap="vlag", center=0,
            annot=True, fmt=".1f", annot_kws={"size": 7})
plt.title("Média padronizada de cada atividade por GRAM")
plt.savefig(FIGURAS / "atividades_por_gram.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

# V de Cramér original e corrigido (Bergsma)
def cramer_v(x, y):
    t = pd.crosstab(x, y)
    chi2 = chi2_contingency(t)[0]
    return np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1)))

def cramer_v_corrigido(x, y):
    t = pd.crosstab(x, y)
    chi2 = chi2_contingency(t)[0]
    n = t.values.sum()
    r, k = t.shape
    phi2 = max(0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    r_c = r - (r - 1) ** 2 / (n - 1)
    k_c = k - (k - 1) ** 2 / (n - 1)
    return np.sqrt(phi2 / min(k_c - 1, r_c - 1))

morfologia = ["Cor", "Cores", "Borda", "Textura", "Forma", "Brilho", "Muco", "Relevo"]
cv = pd.DataFrame({
    "categorias": [df[c].nunique() for c in morfologia],
    "V_original": [cramer_v(df[c], df["GRAM_limpo"]) for c in morfologia],
    "V_corrigido": [cramer_v_corrigido(df[c], df["GRAM_limpo"]) for c in morfologia],
}, index=morfologia).sort_values("V_corrigido")

print("\n=== 3. V de Cramér original x corrigido ===")
print(cv.round(2))

cv[["V_original", "V_corrigido"]].plot(kind="barh", figsize=(7, 5))
plt.xlabel("V de Cramér com o GRAM")
plt.xlim(0, 1)
plt.title("Associação entre morfologia e GRAM")
plt.savefig(FIGURAS / "cramer_original_vs_corrigido.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()