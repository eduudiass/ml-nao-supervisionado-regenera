# Aprendizado Não Supervisionado: Isolados do Banco Regenera

## Sobre

Trabalho II da disciplina de Aprendizado de Máquina da PUCRS, com a profª Daniela Oliveira Ferreira do Amaral.

O projeto analisa 506 isolados microbianos marinhos do Banco Regenera, descritos pela morfologia da colônia e por 23 ensaios funcionais. O objetivo é descobrir estrutura nos dados sem usar rótulo: quantos perfis distintos a coleção possui, como eles se caracterizam e quais ensaios carregam informação parecida.

O trabalho tem três etapas: pré-processamento dos dados, análise com duas tarefas (agrupamento e redução de dimensionalidade) e análise crítica dos resultados.

## Integrantes

| Nome | Matrícula |
|---|---|
| Eduardo Dias | |
| Arthur Caldasso | |

## Algoritmos escolhidos

Tarefa A, agrupamento:
- K-Means
- Agrupamento hierárquico aglomerativo com ligação de Ward

Tarefa B, redução de dimensionalidade:
- PCA (linear)
- t-SNE (não linear)

## Tecnologias

- Python 3.10 ou superior
- pandas e NumPy
- scikit-learn
- SciPy
- Matplotlib e Seaborn

## Estrutura do projeto

    ml-nao-supervisionado-regenera/
        data/
            Data_REG.tsv                 dados originais
            Data_REG_limpo.csv           dados após a limpeza
            X_preprocessado.csv          matriz usada nos algoritmos
            metadados_e_clusters.csv     ID, GRAM e grupo de cada isolado
        src/
            01_exploracao.py             ausentes e relações entre variáveis
            02_distribuicoes.py          distribuição de cada coluna
            03_pergunta.py               efeito de lote, atividades por GRAM e V de Cramér corrigido
            04_limpeza.py                tratamento dos problemas de qualidade
            05_preprocessamento_integracao.py   codificação, transformações e imputação
            06_reducao.py                Tarefa B: PCA e t-SNE
            07_sensibilidade.py          sensibilidade às decisões de pré-processamento
            08_agrupamento.py            Tarefa A: K-Means e Ward
        figuras/                         gráficos gerados pelos scripts
        resultados/                      tabelas de métricas e caracterização dos grupos
        rodar_tudo.py                    executa o pipeline completo
        README.md

## Como executar

1. Clone o repositório e entre na pasta:

        git clone https://github.com/eduudiass/ml-nao-supervisionado-regenera.git
        cd ml-nao-supervisionado-regenera

2. Instale as dependências:

        pip install pandas numpy scikit-learn scipy matplotlib seaborn

3. Rode o pipeline completo a partir da raiz do repositório:

        python rodar_tudo.py

   O script executa as etapas nesta ordem: 02, 04, 05, 08, 06 e 07. As figuras são salvas em `figuras/` e as tabelas em `resultados/`.

4. As análises exploratórias complementares rodam separadamente:

        python src/01_exploracao.py
        python src/03_pergunta.py

## Reprodutibilidade

Todas as etapas com componente aleatório usam semente fixa, para que os resultados sejam os mesmos a cada execução:

- K-Means, PCA, t-SNE, Random Forest e divisão da validação cruzada: semente 42
- Teste de estabilidade do K-Means: sementes de 0 a 9
- Teste de estabilidade do t-SNE: sementes 42, 7 e 99
- Sorteio das subamostras de 80%: gerador com semente 42

## Conceitos praticados

- Limpeza de dados reais de laboratório
- Codificação de variáveis categóricas com mais de um valor por célula
- Transformação logarítmica, padronização e imputação por vizinhos mais próximos
- Agrupamento particional e hierárquico
- Métricas internas e externas de agrupamento e teste de estabilidade
- Redução de dimensionalidade linear e não linear
- Análise de sensibilidade