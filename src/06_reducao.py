from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier

RAIZ = Path(__file__).resolve().parent.parent
FIGURAS = RAIZ / "figuras"
FIGURAS.mkdir(exist_ok=True)

# Lendo os arquivos gerados pelo script 05
X_proc = pd.read_csv(RAIZ / "data" / "X_preprocessado.csv")
meta = pd.read_csv(RAIZ / "data" / "metadados_e_clusters.csv")

# 1. Rodando o PCA com todos os componentes para ver a variância
pca_completo = PCA(random_state=42)
pca_completo.fit(X_proc)

var_explicada = pca_completo.explained_variance_ratio_
var_acumulada = np.cumsum(var_explicada)

# Calculando o erro de reconstrução (MSE) para cada quantidade de dimensões de 1 a 30
lista_d = []
lista_mse = []
tabela_pca = []

for d in range(1, 31):
    lista_d.append(d)
    pca_temp = PCA(n_components=d, random_state=42)
    Z_temp = pca_temp.fit_transform(X_proc)
    X_reconstruido = pca_temp.inverse_transform(Z_temp)
    erro = mean_squared_error(X_proc, X_reconstruido)
    lista_mse.append(erro)

    if d == 2 or d == 3 or d == 5 or d == 10 or d == 15 or d == 20:
        tw = trustworthiness(X_proc, Z_temp, n_neighbors=15)
        linha = {
            "Dimensoes_d": d,
            "Var_Acumulada_%": round(var_acumulada[d - 1] * 100, 4),
            "MSE_Reconstrucao": round(erro, 4),
            "Trustworthiness_k15": round(tw, 4)
        }
        tabela_pca.append(linha)

df_metricas_pca = pd.DataFrame(tabela_pca)
print("\n=== 1. Métricas do PCA por Dimensão ===")
print(df_metricas_pca)

# Fazendo o gráfico de Variância Explicada e Erro de Reconstrução
plt.figure(figsize=(13, 5))

plt.subplot(1, 2, 1)
eixo_x_20 = list(range(1, 21))
plt.bar(eixo_x_20, var_explicada[:20] * 100, alpha=0.7, label="Individual (%)")
plt.plot(eixo_x_20, var_acumulada[:20] * 100, color="red", marker="o", label="Acumulada (%)")
plt.axhline(70, color="gray", linestyle="--", label="70%")
plt.axhline(80, color="black", linestyle=":", label="80%")
plt.xlabel("Componente Principal")
plt.ylabel("Variância Explicada (%)")
plt.title("PCA: Variância Explicada")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(lista_d, lista_mse, color="blue", marker="s")
plt.xlabel("Número de Dimensões (d)")
plt.ylabel("Erro de Reconstrução - MSE(d)")
plt.title("PCA: Curva de Erro de Reconstrução")
plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig(FIGURAS / "tarefa_b_pca_variancia_reconstrucao.png", dpi=150)
plt.close()

# 2. Olhando os pesos (loadings) de PC1 e PC2
pesos_pc1 = pd.Series(pca_completo.components_[0], index=X_proc.columns)
pesos_pc2 = pd.Series(pca_completo.components_[1], index=X_proc.columns)

print("\n=== 2. Top 8 Atributos com Maior Peso em PC1 e PC2 ===")
print("PC1 (maiores valores absolutos):")
indices_pc1 = pesos_pc1.abs().sort_values(ascending=False).head(8).index
print(pesos_pc1[indices_pc1].round(3))

print("\nPC2 (maiores valores absolutos):")
indices_pc2 = pesos_pc2.abs().sort_values(ascending=False).head(8).index
print(pesos_pc2[indices_pc2].round(3))

# 3. Projeção 2D: PCA vs t-SNE
pca_2d = PCA(n_components=2, random_state=42)
Z_pca_2d = pca_2d.fit_transform(X_proc)
tw_pca_2d = trustworthiness(X_proc, Z_pca_2d, n_neighbors=15)

tsne_2d = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto")
Z_tsne_2d = tsne_2d.fit_transform(X_proc)
tw_tsne_2d = trustworthiness(X_proc, Z_tsne_2d, n_neighbors=15)

print("\n=== 3. Trustworthiness em 2D (k=15) ===")
print("PCA 2D:", round(tw_pca_2d, 4), "| t-SNE (perplexity=30):", round(tw_tsne_2d, 4))

# Plotando os 6 gráficos de comparação (PCA na linha de cima, t-SNE na linha de baixo)
plt.figure(figsize=(16, 10))

# Gráfico 1: PCA com K-Means
plt.subplot(2, 3, 1)
sns.scatterplot(x=Z_pca_2d[:, 0], y=Z_pca_2d[:, 1], hue=meta["cluster_kmeans"], palette="tab10", s=35)
plt.title("PCA 2D - K-Means (k=4)")
plt.xlabel("PC1")
plt.ylabel("PC2")

# Gráfico 2: PCA com Ward
plt.subplot(2, 3, 2)
sns.scatterplot(x=Z_pca_2d[:, 0], y=Z_pca_2d[:, 1], hue=meta["cluster_ward"], palette="Set2", s=35)
plt.title("PCA 2D - Ward (k=4)")
plt.xlabel("PC1")
plt.ylabel("PC2")

# Gráfico 3: PCA com GRAM
plt.subplot(2, 3, 3)
sns.scatterplot(x=Z_pca_2d[:, 0], y=Z_pca_2d[:, 1], hue=meta["GRAM_limpo"], palette="Dark2", s=35)
plt.title("PCA 2D - GRAM")
plt.xlabel("PC1")
plt.ylabel("PC2")

# Gráfico 4: t-SNE com K-Means
plt.subplot(2, 3, 4)
sns.scatterplot(x=Z_tsne_2d[:, 0], y=Z_tsne_2d[:, 1], hue=meta["cluster_kmeans"], palette="tab10", s=35)
plt.title("t-SNE 2D - K-Means (k=4)")
plt.xlabel("Dimensão 1")
plt.ylabel("Dimensão 2")

# Gráfico 5: t-SNE com Ward
plt.subplot(2, 3, 5)
sns.scatterplot(x=Z_tsne_2d[:, 0], y=Z_tsne_2d[:, 1], hue=meta["cluster_ward"], palette="Set2", s=35)
plt.title("t-SNE 2D - Ward (k=4)")
plt.xlabel("Dimensão 1")
plt.ylabel("Dimensão 2")

# Gráfico 6: t-SNE com GRAM
plt.subplot(2, 3, 6)
sns.scatterplot(x=Z_tsne_2d[:, 0], y=Z_tsne_2d[:, 1], hue=meta["GRAM_limpo"], palette="Dark2", s=35)
plt.title("t-SNE 2D - GRAM")
plt.xlabel("Dimensão 1")
plt.ylabel("Dimensão 2")

plt.tight_layout()
plt.savefig(FIGURAS / "tarefa_b_projecoes_2d_comparacao.png", dpi=150)
plt.close()

# 4. Teste de estabilidade do t-SNE mudando perplexity e mudando seed
plt.figure(figsize=(15, 9))

# Perplexity 10, 30 e 50
tsne_p10 = TSNE(n_components=2, perplexity=10, random_state=42, init="pca", learning_rate="auto").fit_transform(X_proc)
plt.subplot(2, 3, 1)
sns.scatterplot(x=tsne_p10[:, 0], y=tsne_p10[:, 1], hue=meta["cluster_kmeans"], palette="tab10", s=30)
plt.title("t-SNE (perplexity=10, seed=42)")

tsne_p30 = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(X_proc)
plt.subplot(2, 3, 2)
sns.scatterplot(x=tsne_p30[:, 0], y=tsne_p30[:, 1], hue=meta["cluster_kmeans"], palette="tab10", s=30)
plt.title("t-SNE (perplexity=30, seed=42)")

tsne_p50 = TSNE(n_components=2, perplexity=50, random_state=42, init="pca", learning_rate="auto").fit_transform(X_proc)
plt.subplot(2, 3, 3)
sns.scatterplot(x=tsne_p50[:, 0], y=tsne_p50[:, 1], hue=meta["cluster_kmeans"], palette="tab10", s=30)
plt.title("t-SNE (perplexity=50, seed=42)")

# Seeds 42, 7 e 99
tsne_s42 = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(X_proc)
plt.subplot(2, 3, 4)
sns.scatterplot(x=tsne_s42[:, 0], y=tsne_s42[:, 1], hue=meta["cluster_kmeans"], palette="tab10", s=30)
plt.title("t-SNE (perplexity=30, seed=42)")

tsne_s7 = TSNE(n_components=2, perplexity=30, random_state=7, init="pca", learning_rate="auto").fit_transform(X_proc)
plt.subplot(2, 3, 5)
sns.scatterplot(x=tsne_s7[:, 0], y=tsne_s7[:, 1], hue=meta["cluster_kmeans"], palette="tab10", s=30)
plt.title("t-SNE (perplexity=30, seed=7)")

tsne_s99 = TSNE(n_components=2, perplexity=30, random_state=99, init="pca", learning_rate="auto").fit_transform(X_proc)
plt.subplot(2, 3, 6)
sns.scatterplot(x=tsne_s99[:, 0], y=tsne_s99[:, 1], hue=meta["cluster_kmeans"], palette="tab10", s=30)
plt.title("t-SNE (perplexity=30, seed=99)")

plt.tight_layout()
plt.savefig(FIGURAS / "tarefa_b_estabilidade_projecao.png", dpi=150)
plt.close()

# 5. Utilidade da redução com RandomForest e validação cruzada
linhas_validas = meta["GRAM_limpo"].notna()
y_gram = meta.loc[linhas_validas, "GRAM_limpo"]

Z_pca_15d = PCA(n_components=15, random_state=42).fit_transform(X_proc)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
modelo_rf = RandomForestClassifier(n_estimators=100, random_state=42)

acc_original = cross_val_score(modelo_rf, X_proc.loc[linhas_validas], y_gram, cv=cv, scoring="accuracy")
acc_pca15 = cross_val_score(modelo_rf, Z_pca_15d[linhas_validas], y_gram, cv=cv, scoring="accuracy")
acc_pca2 = cross_val_score(modelo_rf, Z_pca_2d[linhas_validas], y_gram, cv=cv, scoring="accuracy")
acc_tsne2 = cross_val_score(modelo_rf, Z_tsne_2d[linhas_validas], y_gram, cv=cv, scoring="accuracy")

print("\n=== 4. Utilidade da Redução (Acurácia 5-Fold CV para GRAM_limpo) ===")
print("Espaço Original :", round(acc_original.mean() * 100, 2), "% (+/-", round(acc_original.std() * 100, 2), "%)")
print("PCA 15D         :", round(acc_pca15.mean() * 100, 2), "% (+/-", round(acc_pca15.std() * 100, 2), "%)")
print("PCA 2D          :", round(acc_pca2.mean() * 100, 2), "% (+/-", round(acc_pca2.std() * 100, 2), "%)")
print("t-SNE 2D        :", round(acc_tsne2.mean() * 100, 2), "% (+/-", round(acc_tsne2.std() * 100, 2), "%)")