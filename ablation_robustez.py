"""
Ablação na robustez: cor, LBP e cor+LBP, com e sem Reinhard.

Treina cada conjunto no treino e avalia no manifesto de robustez, no geral e
por perturbação. Grava outputs/ablacao_robustez.csv.

    python ablation_robustez.py
"""
import csv
import os

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dados import caminho_da_imagem, ler_manifesto
from models.features import caracteristicas
from models.perturbacoes import aplicar
from models.preprocess import carregar

SEED = 42
CONJUNTOS = {"cor": slice(0, 7), "lbp": slice(7, 263), "corlbp": slice(0, 263)}


def carregar_npz(prep, split):
    arquivo = np.load(f"outputs/features_{prep}_{split}.npz")
    return arquivo["X"], arquivo["y"]


def features_robustez(prep):
    """Calcula (ou reaproveita) as features do manifesto de robustez."""
    caminho = f"outputs/features_{prep}_robustez.npz"
    if os.path.exists(caminho):
        arquivo = np.load(caminho)
        return arquivo["X"], arquivo["y"], list(arquivo["perturbation"])

    preprocessar = carregar(prep)
    linhas = ler_manifesto("robustness")
    X = np.zeros((len(linhas), 263), dtype=np.float32)
    rotulos = []
    perturbacoes = []
    for i, linha in enumerate(linhas):
        imagem = cv2.imread(str(caminho_da_imagem(linha, "source_image_path")))
        if imagem is None:
            raise FileNotFoundError(linha["source_image_path"])
        perturbada = aplicar(imagem, linha["perturbation"],
                             linha["parameters"], linha["seed"])
        X[i] = caracteristicas(preprocessar(perturbada))
        rotulos.append(linha["label"])
        perturbacoes.append(linha["perturbation"])
        if (i + 1) % 500 == 0:
            print(f"  {prep}: {i + 1}/{len(linhas)}", flush=True)

    # string comum (nao object) para o .npz poder ser lido sem allow_pickle
    np.savez_compressed(caminho, X=X, y=np.array(rotulos),
                        perturbation=np.array(perturbacoes))
    return X, np.array(rotulos), perturbacoes


def main():
    resultados = []
    for prep in ("nenhum", "reinhard"):
        X_treino, y_treino = carregar_npz(prep, "train")
        X_rob, y_rob, perturbacoes = features_robustez(prep)
        print(f"\n=== {prep} ===")

        for nome, colunas in CONJUNTOS.items():
            modelo = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000, random_state=SEED),
            )
            modelo.fit(X_treino[:, colunas], y_treino)
            predito = modelo.predict(X_rob[:, colunas])

            f1 = f1_score(y_rob, predito, average="macro")
            resultados.append({"prep": prep, "conjunto": nome,
                               "perturbacao": "todas",
                               "f1_robustez": round(f1, 4)})
            print(f"{nome:7} todas                F1={f1:.4f}")

            for perturbacao in sorted(set(perturbacoes)):
                mascara = np.array([p == perturbacao for p in perturbacoes])
                f1_p = f1_score(y_rob[mascara], predito[mascara],
                                average="macro")
                resultados.append({"prep": prep, "conjunto": nome,
                                   "perturbacao": perturbacao,
                                   "f1_robustez": round(f1_p, 4)})
                print(f"{nome:7} {perturbacao:20} F1={f1_p:.4f}")

    with open("outputs/ablacao_robustez.csv", "w", newline="",
              encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(
            arquivo, fieldnames=["prep", "conjunto", "perturbacao",
                                 "f1_robustez"])
        escritor.writeheader()
        escritor.writerows(resultados)

    print("\nresultados em outputs/ablacao_robustez.csv")


if __name__ == "__main__":
    main()
