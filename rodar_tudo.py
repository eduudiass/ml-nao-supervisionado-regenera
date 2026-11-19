"""Roda todo o pipeline do trabalho, na ordem certa.

Uso, na raiz do repositório:
    python rodar_tudo.py
"""
import os
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent

ETAPAS = [
    ("Distribuições das colunas", "02_distribuicoes.py"),
    ("Limpeza", "04_limpeza.py"),
    ("Pré-processamento", "05_preprocessamento_integracao.py"),
    ("Tarefa A: agrupamento", "08_agrupamento.py"),
    ("Tarefa B: redução de dimensionalidade", "06_reducao.py"),
    ("Análise de sensibilidade", "07_sensibilidade.py"),
]

# Gráficos só são salvos em arquivo, sem abrir janelas que travariam a execução
ambiente = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}

inicio_total = time.time()
for nome, script in ETAPAS:
    print(f"\n{'=' * 70}\n>>> {nome} ({script})\n{'=' * 70}")
    inicio = time.time()
    resultado = subprocess.run([sys.executable, str(RAIZ / "src" / script)], env=ambiente)
    if resultado.returncode != 0:
        print(f"\nErro em {script}. Execução interrompida.")
        sys.exit(1)
    print(f"\n[{script} concluído em {time.time() - inicio:.0f} s]")

print(f"\nPipeline completo em {time.time() - inicio_total:.0f} s.")
print("Figuras em figuras/, tabelas em resultados/, dados em data/.")
