from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.max_columns", None)

# Caminhos a partir da raiz do repositório
RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "data" / "Data_REG.tsv"

# Leitura do arquivo original
df = pd.read_csv(DADOS, sep="\t", na_values=["NA", ""])

# Problema 1, grafias diferentes no GRAM
# Unifica as grafias; "Variável" e "Levedura? não" viram ausentes
df["GRAM_limpo"] = (
    df["GRAM"].str.strip().str.lower()
    .map({"negativo": "Negativo", "positivo": "Positivo",
          "positiva": "Positivo", "levedura": "Levedura"}))

# Problema 2, resíduo de fórmula na Atividade 23 (isolado 1718)
df["Atividade 23"] = df["Atividade 23"].replace({"#NÚM!": np.nan})

# Problema 3, ID 1551 repetido
# Mantém as duas linhas com IDs distintos e marca para checar depois do agrupamento
df["n°"] = df["n°"].astype(str)
df.loc[111, "n°"] = "1551a"
df.loc[112, "n°"] = "1551b"
df["id_duplicado"] = df["n°"].isin(["1551a", "1551b"])

df.loc[277, ["Cor", "Cores"]] = np.nan
df.loc[df["n°"].isin(["1831", "1836", "1838", "1846"]),
       ["Cor", "Cores", "Borda", "Textura", "Forma", "Brilho", "Muco", "Relevo"]] = np.nan
