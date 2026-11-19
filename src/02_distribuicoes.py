from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MOSTRAR = True  # false para só salvar as figuras sem abrir janelas

RAIZ = Path(__file__).resolve().parent.parent
FIGURAS = RAIZ / "figuras"
FIGURAS.mkdir(exist_ok=True)

# Leitura do arquivo original, antes da limpeza (as contagens mostram os problemas)
df = pd.read_csv(RAIZ / "data" / "Data_REG.tsv", sep="\t", na_values=["NA", "", "#NÚM!"])

atividades = [f"Atividade {i:02d}" for i in range(1, 24)]
A = df[atividades].replace({"Positivo": "1", "Negativo": "0"}).apply(pd.to_numeric, errors="coerce")

continuas = [f"Atividade {i:02d}" for i in [2, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 23]]
ordinais = [f"Atividade {i:02d}" for i in [13, 17, 18, 19, 20, 21, 22]]
binarias = [f"Atividade {i:02d}" for i in [1, 3, 4, 16]]
morfologia = ["Cor", "Cores", "Borda", "Textura", "Forma", "Brilho", "Muco", "Relevo"]


def salvar(nome):
    plt.tight_layout()
    plt.savefig(FIGURAS / nome, dpi=150)
    if MOSTRAR:
        plt.show()
    plt.close()


# atividades contínuas: resumo e histogramas
resumo = A[continuas].describe().T[["mean", "50%", "min", "max"]]
resumo["assimetria"] = A[continuas].skew()
resumo["zeros_%"] = (A[continuas] == 0).mean() * 100
print("\n=== 1. Atividades contínuas ===")
print(resumo.round(2))

fig, eixos = plt.subplots(3, 4, figsize=(16, 10))
for eixo, col in zip(eixos.flat, continuas):
    eixo.hist(A[col].dropna(), bins=30, color="steelblue", edgecolor="white")
    eixo.set_title(f"{col} (assimetria {A[col].skew():.1f})", fontsize=9)
salvar("distribuicao_continuas.png")

# atividades ordinais e binárias: contagem por nível
fig, eixos = plt.subplots(3, 4, figsize=(16, 10))
for eixo, col in zip(eixos.flat, ordinais + binarias):
    contagem = A[col].value_counts(dropna=False).sort_index()
    eixo.bar([str(v) for v in contagem.index], contagem.values, color="darkseagreen")
    eixo.set_title(col, fontsize=9)
eixos.flat[-1].axis("off")
salvar("distribuicao_ordinais_binarias.png")

print("\n=== 2. Binárias: % de valores 1 ===")
print((A[binarias].mean() * 100).round(1))

# morfologia e GRAM: contagens sem limpeza
print("\n=== 3. Contagens da morfologia e do GRAM (antes da limpeza) ===")
for col in ["GRAM"] + morfologia:
    print(f"\n{col}")
    print(df[col].value_counts(dropna=False))

fig, eixos = plt.subplots(3, 3, figsize=(16, 11))
for eixo, col in zip(eixos.flat, ["GRAM"] + morfologia):
    contagem = df[col].astype(str).value_counts()
    eixo.barh([str(v) for v in contagem.index], contagem.values, color="peru")
    eixo.invert_yaxis()
    eixo.set_title(col, fontsize=10)
    eixo.tick_params(axis="y", labelsize=7)
salvar("distribuicao_morfologia_gram.png")

# quantas atividades cada isolado responde
respondidas = (A.fillna(0) > 0).sum(axis=1)
print("\n=== 4. Número de atividades com resposta por isolado ===")
print(respondidas.describe().round(1))
print("Isolados com no máximo 3 atividades:", (respondidas <= 3).sum())
print("\n10 isolados que respondem a mais atividades:")
print(pd.DataFrame({"n°": df["n°"], "atividades": respondidas, "GRAM": df["GRAM"]})
      .sort_values("atividades", ascending=False).head(10).to_string(index=False))

plt.figure(figsize=(8, 4))
plt.hist(respondidas, bins=range(0, 25), color="slategray", edgecolor="white")
plt.xlabel("Número de atividades com resposta")
plt.ylabel("Isolados")
plt.title("Quantas atividades cada isolado responde")
salvar("distribuicao_atividades_por_isolado.png")
