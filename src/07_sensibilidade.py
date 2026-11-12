from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "data" / "Data_REG.tsv"

# Carregando a base processada principal já pronta do script 05
X_proc_padrao = pd.read_csv(RAIZ / "data" / "X_preprocessado.csv")
meta = pd.read_csv(RAIZ / "data" / "metadados_e_clusters.csv")

# Lendo o arquivo bruto novamente para montar os cenários diferentes de teste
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
df.loc[277, ["Cor", "Cores"]] = np.nan
df.loc[df["n°"].isin(["1831", "1836", "1838", "1846"]),
       ["Cor", "Cores", "Borda", "Textura", "Forma", "Brilho", "Muco", "Relevo"]] = np.nan
df["Cores"] = df["Cores"].replace({"OBS": np.nan, "20": np.nan, "6;2": "6 & 2"})
df["Cor"] = pd.to_numeric(df["Cor"], errors="coerce")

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

# Pegando a parte de morfologia e atividades que já estão salvas no X_proc_padrao
colunas_morf = []
for c in X_proc_padrao.columns:
    if c not in atividades:
        colunas_morf.append(c)

X_ativ_padrao = X_proc_padrao[atividades].copy()
X_morf_padrao = X_proc_padrao[colunas_morf].copy()

# -------------------------------------------------------------------------
# CENÁRIO 2: Sem usar o log1p nas atividades 14, 15 e 23
# -------------------------------------------------------------------------
scaler = StandardScaler()
imputador = KNNImputer(n_neighbors=5)

A_sem_log_scaled = scaler.fit_transform(A_bruto)
A_sem_log_imp = pd.DataFrame(imputador.fit_transform(A_sem_log_scaled), columns=atividades)
X_sem_log = pd.concat([A_sem_log_imp, X_morf_padrao], axis=1)

# -------------------------------------------------------------------------
# CENÁRIO 3: Sem importar a ordem no "&" (usando peso 0.5 e 0.5 em vez de 0.7 e 0.3)
# -------------------------------------------------------------------------
X_morf_sem_ordem = X_morf_padrao.copy()
# Onde tinha peso 0.7*1.5 (1.05) ou 0.3*1.5 (0.45), passamos ambos para 0.5*1.5 (0.75)
for col in X_morf_sem_ordem.columns:
    for i in range(len(X_morf_sem_ordem)):
        valor = round(X_morf_sem_ordem.loc[i, col], 2)
        if valor == 1.05 or valor == 0.45:
            X_morf_sem_ordem.loc[i, col] = 0.75

X_sem_ordem = pd.concat([X_ativ_padrao, X_morf_sem_ordem], axis=1)

# -------------------------------------------------------------------------
# CENÁRIO 4: Passando StandardScaler em tudo de uma vez (inflando dummies raras)
# -------------------------------------------------------------------------
X_scaler_total = pd.DataFrame(
    StandardScaler().fit_transform(X_proc_padrao),
    columns=X_proc_padrao.columns
)

# -------------------------------------------------------------------------
# Avaliando os 4 cenários um por um
# -------------------------------------------------------------------------
km_base = KMeans(n_clusters=4, random_state=42, n_init=20).fit_predict(X_proc_padrao)
mask_gram = df["GRAM_limpo"].notna()

nomes_cenarios = [
    "1. Pipeline Principal (Com Log + Ordem 0.7/0.3 + Balanceado)",
    "2. Sem Log1p nas Atividades Assimétricas (14, 15, 23)",
    "3. Sem Ordem em 'num & num' (Pesos Iguais 0.5/0.5)",
    "4. StandardScaler Global (Dummies Raras Infladas)"
]
matrizes_cenarios = [X_proc_padrao, X_sem_log, X_sem_ordem, X_scaler_total]

lista_resultados = []

for i in range(4):
    nome = nomes_cenarios[i]
    X_teste = matrizes_cenarios[i]

    pca_modelo = PCA(n_components=2, random_state=42)
    Z_pca = pca_modelo.fit_transform(X_teste)
    var_2d = pca_modelo.explained_variance_ratio_.sum() * 100
    tw_pca = trustworthiness(X_teste, Z_pca, n_neighbors=15)

    tsne_modelo = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto")
    Z_tsne = tsne_modelo.fit_transform(X_teste)
    tw_tsne = trustworthiness(X_teste, Z_tsne, n_neighbors=15)

    km_teste = KMeans(n_clusters=4, random_state=42, n_init=20).fit_predict(X_teste)
    sil = silhouette_score(X_teste, km_teste)
    db = davies_bouldin_score(X_teste, km_teste)
    ari_gram = adjusted_rand_score(df.loc[mask_gram, "GRAM_limpo"], km_teste[mask_gram])
    ari_base = adjusted_rand_score(km_base, km_teste)

    dicionario_linha = {
        "Cenário": nome,
        "PCA_2D_Var_%": round(var_2d, 2),
        "Trust_PCA_2D": round(tw_pca, 4),
        "Trust_tSNE_2D": round(tw_tsne, 4),
        "Silhouette_k4": round(sil, 3),
        "Davies_Bouldin": round(db, 2),
        "ARI_com_GRAM": round(ari_gram, 3),
        "ARI_vs_Principal": round(ari_base, 3)
    }
    lista_resultados.append(dicionario_linha)

df_sensibilidade = pd.DataFrame(lista_resultados)
print("\n=== ETAPA 3: Análise de Sensibilidade às Decisões de Pré-Processamento ===")
print(df_sensibilidade.to_string(index=False))