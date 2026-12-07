"""
Extrai as 263 características de cada imagem e guarda numa tabela.
"""
import json
import sys
import time

import cv2
import numpy as np

from dados import caminho_da_imagem, ler_manifesto
from models.features import caracteristicas
from models.preprocess import PREPROCESSADORES, carregar

prep = sys.argv[1] if len(sys.argv) > 1 else "nenhum"
if prep != "reinhard" and prep not in PREPROCESSADORES:
    sys.exit(f"Pré-processamento inválido: {prep}. "
             f"Use reinhard ou {list(PREPROCESSADORES)}")

preprocessar = carregar(prep)
tempos = {}

for split in ("train", "validation"):
    linhas = ler_manifesto(split)
    X = np.zeros((len(linhas), 263), dtype=np.float32)
    y = np.array([linha["label"] for linha in linhas])
    ids = np.array([linha["image_id"] for linha in linhas])

    inicio = time.time()
    for i, linha in enumerate(linhas):
        imagem = cv2.imread(str(caminho_da_imagem(linha)), cv2.IMREAD_COLOR)
        if imagem is None:
            raise FileNotFoundError(caminho_da_imagem(linha))
        X[i] = caracteristicas(preprocessar(imagem))
        if (i + 1) % 1000 == 0:
            print(f"[{prep}/{split}] {i + 1}/{len(linhas)} "
                  f"({time.time() - inicio:.0f}s)", flush=True)

    np.savez_compressed(f"outputs/features_{prep}_{split}.npz", X=X, y=y, ids=ids)
    tempos[split] = round(time.time() - inicio, 1)
    print(f"[{prep}/{split}] pronto: {X.shape} em {tempos[split]}s", flush=True)

with open(f"outputs/extracao_{prep}.json", "w", encoding="utf-8") as arquivo:
    json.dump({"preprocessamento": prep, "segundos": tempos}, arquivo, indent=2)
