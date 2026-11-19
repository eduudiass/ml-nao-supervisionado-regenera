from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score,
                             adjusted_rand_score, adjusted_mutual_info_score,
                             homogeneity_completeness_v_measure)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

SEMENTE = 42
K_KMEANS = 4   # escolhido pela maior silhueta entre k = 2 e 10
K_WARD = 4     # mesmo k do K-Means, para a comparação entre as partições ser direta

RAIZ = Path(__file__).resolve().parent.parent
FIGURAS = RAIZ / "figuras"
RESULTADOS = RAIZ / "resultados"
FIGURAS.mkdir(exist_ok=True)
RESULTADOS.mkdir(exist_ok=True)

# entradas, matriz pré-processada e metadados gerados pelo script 05
X = pd.read_csv(RAIZ / "data" / "X_preprocessado.csv")
meta = pd.read_csv(RAIZ / "data" / "metadados_e_clusters.csv")
gram = meta["GRAM_limpo"]
tem_gram = gram.notna()

# dados originais usados só para descrever os grupos em unidades reais
bruto = pd.read_csv(RAIZ / "data" / "Data_REG.tsv", sep="\t", na_values=["NA", "", "#NÚM!"])
atividades = [f"Atividade {i:02d}" for i in range(1, 24)]
morfologia = ["Cor", "Cores", "Borda", "Textura", "Forma", "Brilho", "Muco", "Relevo"]
A = bruto[atividades].replace({"Positivo": "1", "Negativo": "0"}).apply(pd.to_numeric, errors="coerce")


# escolha do k: cotovelo e silhueta k de 2 a 10
linhas = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=SEMENTE, n_init=20).fit(X)
    rot_ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    linhas.append({"k": k,
                   "inercia_kmeans": km.inertia_,
                   "silhueta_kmeans": silhouette_score(X, km.labels_),
                   "silhueta_ward": silhouette_score(X, rot_ward)})
escolha_k = pd.DataFrame(linhas)
print("\n=== 1. Escolha do k ===")
print(escolha_k.round(3).to_string(index=False))
escolha_k.to_csv(RESULTADOS / "escolha_k.csv", index=False)

fig, eixos = plt.subplots(1, 2, figsize=(12, 4.5))
eixos[0].plot(escolha_k["k"], escolha_k["inercia_kmeans"], marker="o")
eixos[0].set(title="Método do cotovelo (K-Means)", xlabel="k", ylabel="Inércia")
eixos[1].plot(escolha_k["k"], escolha_k["silhueta_kmeans"], marker="o", label="K-Means")
eixos[1].plot(escolha_k["k"], escolha_k["silhueta_ward"], marker="s", label="Ward")
eixos[1].set(title="Silhueta média", xlabel="k", ylabel="Silhueta")
eixos[1].legend()
plt.tight_layout()
plt.savefig(FIGURAS / "tarefa_a_escolha_k.png", dpi=150)
plt.close()

# dendrograma do Ward 
Z = linkage(X, method="ward")
plt.figure(figsize=(12, 5))
dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90)
corte = (Z[-K_WARD, 2] + Z[-K_WARD + 1, 2]) / 2
plt.axhline(corte, color="red", linestyle="--", label=f"Corte em {K_WARD} grupos")
plt.title("Dendrograma (Ward)")
plt.ylabel("Distância de fusão")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURAS / "tarefa_a_dendrograma.png", dpi=150)
plt.close()


# agrupamento principal, sem o GRAM
km_sem = KMeans(n_clusters=K_KMEANS, random_state=SEMENTE, n_init=20).fit_predict(X)
ward_sem = AgglomerativeClustering(n_clusters=K_WARD, linkage="ward").fit_predict(X)


# 3. Versão com o GRAM entre os atributos
# One-hot com o mesmo peso da morfologia (1.5); isolados sem GRAM ficam com zero nas três colunas
gram_dummies = pd.get_dummies(gram, prefix="GRAM").astype(float) * 1.5
X_com = pd.concat([X, gram_dummies], axis=1)
km_com = KMeans(n_clusters=K_KMEANS, random_state=SEMENTE, n_init=20).fit_predict(X_com)
ward_com = AgglomerativeClustering(n_clusters=K_WARD, linkage="ward").fit_predict(X_com)


# métricas internas
def internas(Xm, rot):
    return {"silhueta": silhouette_score(Xm, rot),
            "davies_bouldin": davies_bouldin_score(Xm, rot),
            "calinski_harabasz": calinski_harabasz_score(Xm, rot)}

# métricas externas contra o GRAM (só isolados com GRAM conhecido)
def externas(rot):
    h, c, v = homogeneity_completeness_v_measure(gram[tem_gram], rot[tem_gram])
    return {"ARI_GRAM": adjusted_rand_score(gram[tem_gram], rot[tem_gram]),
            "AMI_GRAM": adjusted_mutual_info_score(gram[tem_gram], rot[tem_gram]),
            "homogeneidade": h, "completude": c, "v_measure": v}

resumo = pd.DataFrame([
    {"versao": "K-Means sem GRAM", **internas(X, km_sem), **externas(km_sem)},
    {"versao": "Ward sem GRAM", **internas(X, ward_sem), **externas(ward_sem)},
    {"versao": "K-Means com GRAM", **internas(X_com, km_com), **externas(km_com)},
    {"versao": "Ward com GRAM", **internas(X_com, ward_com), **externas(ward_com)},
])
print("\n=== 2. Métricas internas e externas ===")
print(resumo.round(3).to_string(index=False))
resumo.to_csv(RESULTADOS / "metricas_agrupamento.csv", index=False)

print("\n=== 3. Validação externa: grupos (sem GRAM) x GRAM ===")
for nome, rot in [("K-Means", km_sem), ("Ward", ward_sem)]:
    tab = pd.crosstab(pd.Series(rot, name=f"grupo_{nome}"), gram, margins=True)
    print(f"\n{nome}")
    print(tab)
    tab.to_csv(RESULTADOS / f"contingencia_{nome.lower().replace('-', '')}_gram.csv")


# comparação entre partições
print("\n=== 4. Comparação entre partições ===")
print("ARI K-Means x Ward (sem GRAM):", round(adjusted_rand_score(km_sem, ward_sem), 3))
print("ARI K-Means sem x com GRAM:  ", round(adjusted_rand_score(km_sem, km_com), 3))
print("ARI Ward sem x com GRAM:     ", round(adjusted_rand_score(ward_sem, ward_com), 3))
print("\nK-Means (linhas) x Ward (colunas):")
print(pd.crosstab(pd.Series(km_sem, name="kmeans"), pd.Series(ward_sem, name="ward")))


# estabilidade
rng = np.random.default_rng(SEMENTE)
ari_sementes = [adjusted_rand_score(km_sem, KMeans(n_clusters=K_KMEANS, random_state=s, n_init=1).fit_predict(X))
                for s in range(10)]
ari_sub_km, ari_sub_ward = [], []
for _ in range(20):
    idx = rng.choice(len(X), size=int(0.8 * len(X)), replace=False)
    Xs = X.iloc[idx]
    ari_sub_km.append(adjusted_rand_score(km_sem[idx], KMeans(n_clusters=K_KMEANS, random_state=SEMENTE, n_init=20).fit_predict(Xs)))
    ari_sub_ward.append(adjusted_rand_score(ward_sem[idx], AgglomerativeClustering(n_clusters=K_WARD, linkage="ward").fit_predict(Xs)))
estab = pd.DataFrame({
    "teste": ["K-Means, 10 sementes", "K-Means, 20 subamostras de 80%", "Ward, 20 subamostras de 80%"],
    "ARI_medio": [np.mean(ari_sementes), np.mean(ari_sub_km), np.mean(ari_sub_ward)],
    "ARI_min": [np.min(ari_sementes), np.min(ari_sub_km), np.min(ari_sub_ward)],
})
print("\n=== 5. Estabilidade (ARI com a partição completa) ===")
print(estab.round(3).to_string(index=False))
estab.to_csv(RESULTADOS / "estabilidade.csv", index=False)


# classificador: os grupos podem ser reaprendidos a partir dos atributos?
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
rf = RandomForestClassifier(n_estimators=200, random_state=SEMENTE)
print("\n=== 6. Classificador (Random Forest, validação cruzada de 5 partes) ===")
for nome, rot in [("K-Means", km_sem), ("Ward", ward_sem)]:
    acc = cross_val_score(rf, X, rot, cv=cv, scoring="accuracy")
    print(f"{nome}: acurácia {acc.mean():.3f} (desvio {acc.std():.3f})")


# caracterização dos grupos (versão principal: K-Means sem GRAM)
grupo = pd.Series(km_sem, name="grupo")
tamanho = grupo.value_counts().sort_index()
perfil = A.groupby(grupo).mean()
z = (perfil - A.mean()) / A.std()
moda_morf = bruto[morfologia].groupby(grupo).agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
gram_grupo = pd.crosstab(grupo, gram, normalize="index").round(2)
id_num = pd.to_numeric(meta["n°"].str.rstrip("ab"), errors="coerce")

print("\n=== 7. Caracterização (K-Means sem GRAM) ===")
for g in tamanho.index:
    destaque = z.loc[g].sort_values(ascending=False)
    print(f"\nGrupo {g}: {tamanho[g]} isolados | ID médio {id_num[grupo == g].mean():.0f}")
    print("  Acima da média:", ", ".join(f"{a} ({v:+.1f})" for a, v in destaque.head(3).items()))
    print("  Abaixo da média:", ", ".join(f"{a} ({v:+.1f})" for a, v in destaque.tail(3).items()))
    print("  Morfologia (moda):", moda_morf.loc[g].to_dict())
    print("  GRAM:", gram_grupo.loc[g].to_dict())

perfil.round(2).to_csv(RESULTADOS / "perfil_medio_atividades.csv")
moda_morf.to_csv(RESULTADOS / "moda_morfologia.csv")

plt.figure(figsize=(7, 9))
sns.heatmap(z.T, cmap="vlag", center=0, annot=True, fmt=".1f", annot_kws={"size": 7})
plt.title("Perfil dos grupos (K-Means): desvios em relação à média")
plt.xlabel("Grupo")
plt.tight_layout()
plt.savefig(FIGURAS / "tarefa_a_perfil_grupos.png", dpi=150)
plt.close()


# isolados de interesse
print("\n=== 8. Isolados de interesse ===")
for iso in ["1551a", "1551b", "1485"]:
    i = meta.index[meta["n°"] == iso][0]
    print(f"{iso}: K-Means {km_sem[i]} | Ward {ward_sem[i]}")


# salva os rótulos finais para o script 06 (Tarefa B) usar
meta["cluster_kmeans"] = km_sem
meta["cluster_ward"] = ward_sem
meta["cluster_kmeans_com_gram"] = km_com
meta["cluster_ward_com_gram"] = ward_com
meta.to_csv(RAIZ / "data" / "metadados_e_clusters.csv", index=False)
print("\nRótulos salvos em data/metadados_e_clusters.csv")
