from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering

# Caminhos iguais aos arquivos anteriores do projeto
RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "data" / "Data_REG.tsv"

# Leitura dos dados e aplicação da limpeza do arquivo 04
df = pd.read_csv(DADOS, sep="\t", na_values=["NA", ""])

df["GRAM_limpo"] = (
    df["GRAM"].str.strip().str.lower()
    .map({"negativo": "Negativo", "positivo": "Positivo",
          "positiva": "Positivo", "levedura": "Levedura"})
)

df["Atividade 23"] = df["Atividade 23"].replace({"#NÚM!": np.nan})

df["n°"] = df["n°"].astype(str)
df.loc[111, "n°"] = "1551a"
df.loc[112, "n°"] = "1551b"
df["id_duplicado"] = df["n°"].isin(["1551a", "1551b"])

df.loc[277, ["Cor", "Cores"]] = np.nan
df.loc[df["n°"].isin(["1831", "1836", "1838", "1846"]),
       ["Cor", "Cores", "Borda", "Textura", "Forma", "Brilho", "Muco", "Relevo"]] = np.nan

# Limpeza extra das respostas da professora
df["Cores"] = df["Cores"].replace({"OBS": np.nan, "20": np.nan, "6;2": "6 & 2"})
df["Cor"] = pd.to_numeric(df["Cor"], errors="coerce")

# Separando a coluna Cor (1 vira 0.0, 2 vira 1.0)
df_cor = pd.DataFrame()
df_cor["Cor"] = df["Cor"] - 1.0

# Codificando no braço as colunas que possuem "&" (peso 0.7 para o primeiro e 0.3 para o segundo)
colunas_com_e = ["Cores", "Textura", "Forma", "Brilho"]
lista_tabelas_morf = []
lista_tabelas_morf.append(df_cor)

for col in colunas_com_e:
    # Achar os códigos únicos da coluna
    codigos_unicos = []
    for i in range(len(df)):
        valor = df.loc[i, col]
        if pd.notna(valor):
            partes = str(valor).split("&")
            for p in partes:
                limpo = p.strip()
                if limpo not in codigos_unicos:
                    codigos_unicos.append(limpo)
    codigos_unicos.sort()

    # Criar nomes das colunas novas
    nomes_colunas = []
    for c in codigos_unicos:
        nomes_colunas.append(col + "_" + c)

    # Criar tabela zerada e preencher linha por linha
    tabela_temp = pd.DataFrame(0.0, index=df.index, columns=nomes_colunas)
    for i in range(len(df)):
        valor = df.loc[i, col]
        if pd.isna(valor):
            for c in codigos_unicos:
                tabela_temp.loc[i, col + "_" + c] = np.nan
        else:
            partes = str(valor).split("&")
            if len(partes) == 1:
                c1 = partes[0].strip()
                tabela_temp.loc[i, col + "_" + c1] = 1.0
            if len(partes) >= 2:
                c1 = partes[0].strip()
                c2 = partes[1].strip()
                tabela_temp.loc[i, col + "_" + c1] = 0.7
                tabela_temp.loc[i, col + "_" + c2] = 0.3

    lista_tabelas_morf.append(tabela_temp)

# Codificando Borda, Muco e Relevo linha por linha também
colunas_simples = ["Borda", "Muco", "Relevo"]
for col in colunas_simples:
    valores_unicos = []
    for i in range(len(df)):
        val = df.loc[i, col]
        if pd.notna(val):
            v_str = str(int(float(val)))
            if v_str not in valores_unicos:
                valores_unicos.append(v_str)
    valores_unicos.sort()

    nomes_colunas = []
    for v in valores_unicos:
        nomes_colunas.append(col + "_" + v)

    tabela_simples = pd.DataFrame(0.0, index=df.index, columns=nomes_colunas)
    for i in range(len(df)):
        val = df.loc[i, col]
        if pd.isna(val):
            for v in valores_unicos:
                tabela_simples.loc[i, col + "_" + v] = np.nan
        else:
            v_str = str(int(float(val)))
            tabela_simples.loc[i, col + "_" + v_str] = 1.0

    lista_tabelas_morf.append(tabela_simples)

# Juntando todas as tabelas de morfologia
X_morf = pd.concat(lista_tabelas_morf, axis=1)

# Lista manual das 23 atividades
atividades = [
    "Atividade 01", "Atividade 02", "Atividade 03", "Atividade 04", "Atividade 05",
    "Atividade 06", "Atividade 07", "Atividade 08", "Atividade 09", "Atividade 10",
    "Atividade 11", "Atividade 12", "Atividade 13", "Atividade 14", "Atividade 15",
    "Atividade 16", "Atividade 17", "Atividade 18", "Atividade 19", "Atividade 20",
    "Atividade 21", "Atividade 22", "Atividade 23"
]

A_bruto = df[atividades].replace({"Positivo": "1", "Negativo": "0", "#NÚM!": np.nan})
for col in atividades:
    A_bruto[col] = pd.to_numeric(A_bruto[col], errors="coerce")

# Aplicando log1p nas 3 colunas assimétricas uma por uma
A_trans = A_bruto.copy()
A_trans["Atividade 14"] = np.log1p(A_trans["Atividade 14"])
A_trans["Atividade 15"] = np.log1p(A_trans["Atividade 15"])
A_trans["Atividade 23"] = np.log1p(A_trans["Atividade 23"])

# Padronizando as atividades com StandardScaler
scaler = StandardScaler()
A_padronizado_array = scaler.fit_transform(A_trans)
A_padronizado = pd.DataFrame(A_padronizado_array, columns=atividades)

# Preenchendo valores vazios com KNNImputer
imputador = KNNImputer(n_neighbors=5)
X_ativ_imp = pd.DataFrame(imputador.fit_transform(A_padronizado), columns=atividades)
X_morf_imp = pd.DataFrame(imputador.fit_transform(X_morf), columns=X_morf.columns)

# Juntando atividades com morfologia (multiplicada por 1.5)
X_morf_pesado = X_morf_imp * 1.5
X_proc = pd.concat([X_ativ_imp, X_morf_pesado], axis=1)

# Rodando K-Means e Ward para salvar os clusters
kmeans = KMeans(n_clusters=4, random_state=42, n_init=20)
kmeans.fit(X_proc)

ward = AgglomerativeClustering(n_clusters=4, linkage="ward")
ward.fit(X_proc)

df_meta = pd.DataFrame()
df_meta["n°"] = df["n°"]
df_meta["GRAM_limpo"] = df["GRAM_limpo"]
df_meta["id_duplicado"] = df["id_duplicado"]
df_meta["cluster_kmeans"] = kmeans.labels_
df_meta["cluster_ward"] = ward.labels_

print("=== Verificação pós-agrupamento dos isolados 1551a e 1551b ===")
print(df_meta[df_meta["id_duplicado"] == True])

# Salvando os arquivos CSV na pasta data
X_proc.to_csv(RAIZ / "data" / "X_preprocessado.csv", index=False)
df_meta.to_csv(RAIZ / "data" / "metadados_e_clusters.csv", index=False)
print("\nMatriz pré-processada salva com shape:", X_proc.shape)