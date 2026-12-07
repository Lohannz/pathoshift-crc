"""
Calcula a referência de cor usada pela normalização de Reinhard.

    python referencia.py

Usa SOMENTE imagens de treino: a média e o desvio de L, a, b de 500 tiles
sorteados. É isso que define a "cor padrão" para onde todas as imagens vão.
Salva outputs/referencia_lab.npz.
"""
import cv2
import numpy as np

from dados import caminho_da_imagem, ler_manifesto

N = 500
SEED = 42

linhas = ler_manifesto("train")
rng = np.random.default_rng(SEED)
escolhidas = rng.choice(len(linhas), size=N, replace=False)

medias = []
desvios = []
for i in escolhidas:
    imagem = cv2.imread(str(caminho_da_imagem(linhas[i])))
    lab = cv2.cvtColor(imagem, cv2.COLOR_BGR2LAB).astype(np.float32)
    medias.append(lab.reshape(-1, 3).mean(axis=0))
    desvios.append(lab.reshape(-1, 3).std(axis=0))

media = np.mean(medias, axis=0)
desvio = np.mean(desvios, axis=0)

np.savez("outputs/referencia_lab.npz", media=media, desvio=desvio)
print("referência LAB (média): ", np.round(media, 2))
print("referência LAB (desvio):", np.round(desvio, 2))
