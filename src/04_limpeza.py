from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.max_columns", None)

# caminhos a partir da raiz do repositório
RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "data" / "Data_REG.tsv"
SAIDA = RAIZ / "data" / "Data_REG_limpo.csv"

# leitura do arquivo original
df = pd.read_csv(DADOS, sep="\t", na_values=["NA", ""])

# problema 1, grafias diferentes no GRAM
# unifica as grafias; "Variável" e "Levedura? não" viram ausentes
df["GRAM_limpo"] = (
    df["GRAM"].str.strip().str.lower()
    .map({"negativo": "Negativo", "positivo": "Positivo",
          "positiva": "Positivo", "levedura": "Levedura"}))

# Problema 2, resíduo de fórmula na Atividade 23 (isolado 1718)
df["Atividade 23"] = df["Atividade 23"].replace({"#NÚM!": np.nan})

# problema 3, ID 1551 repetido
# mantém as duas linhas com IDs distintos e marca para checar depois do agrupamento
df["n°"] = df["n°"].astype(str)
df.loc[111, "n°"] = "1551a"
df.loc[112, "n°"] = "1551b"
df["id_duplicado"] = df["n°"].isin(["1551a", "1551b"])

# problema 4, morfologia com valores incompatíveis
# 1720: só Cor (7) e Cores (OBS) estão fora do domínio
# 1831, 1836, 1838, 1846: suspeita de deslocamento, morfologia inteira vira ausente
df.loc[277, ["Cor", "Cores"]] = np.nan
df.loc[df["n°"].isin(["1831", "1836", "1838", "1846"]),
       ["Cor", "Cores", "Borda", "Textura", "Forma", "Brilho", "Muco", "Relevo"]] = np.nan

# problemas 5 e 6, separador errado e valores fora do domínio
# cores e Brilho são texto; Muco foi lido como número
correcoes = {
    "Cores": {"6;2": "6 & 2", "20": np.nan},   # separador errado; código inexistente
    "Brilho": {"0": np.nan, "4": np.nan},      # domínio observado: 1 e 2
    "Muco": {2.0: np.nan},                     # domínio observado: 0 e 1
}
df = df.replace(correcoes)

# Problema 7, atividades para número (Positivo = 1, Negativo = 0)
atividades = [f"Atividade {i:02d}" for i in range(1, 24)]
df[atividades] = df[atividades].replace({"Positivo": "1", "Negativo": "0"})
df[atividades] = df[atividades].apply(pd.to_numeric)

# conferência rápida e arquivo limpo
print("Linhas:", len(df))
for col in ["GRAM_limpo", "Cores", "Brilho", "Muco"]:
    print(f"\n{col}")
    print(df[col].value_counts(dropna=False))
print("\nAtividades fora do formato numérico:",
      [c for c in atividades if df[c].dtype == object])

df.to_csv(SAIDA, index=False)
print(f"\nArquivo limpo salvo em {SAIDA}")
