from functools import partial

import cv2
import numpy as np


def nenhum(bgr):
    # Não mexe na imagem
    return bgr
 
 
def padronizar(bgr, media_alvo=170.0, desvio_alvo=40.0):

    x = bgr.astype(np.float32)
    media = x.mean(axis=(0, 1), keepdims=True)
    desvio = x.std(axis=(0, 1), keepdims=True) + 1e-6  
    y = (x - media) / desvio * desvio_alvo + media_alvo
    return np.clip(y, 0, 255).astype(np.uint8)
 
 
def reinhard(bgr, media_alvo, desvio_alvo):
    """ Normalização de cor de Reinhard, feita no espaço LAB.

    Toda imagem passa a ter a MESMA média e o MESMO desvio de cor de uma
    referência calculada só com imagens de treino. Em LAB, L é claro/escuro,
    a é verde-vermelho e b é azul-amarelo — é onde a coloração H&E se separa.

    Remove diferença de coloração, iluminação e câmera. O custo: se parte da
    diferença de cor entre as classes for biológica, ela também é atenuada.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    media = lab.reshape(-1, 3).mean(axis=0)
    desvio = lab.reshape(-1, 3).std(axis=0) + 1e-6
    lab = (lab - media) / desvio * desvio_alvo + media_alvo
    lab = np.clip(lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


PREPROCESSADORES = {"nenhum": nenhum, "padronizar": padronizar}


def carregar(nome):
    if nome == "reinhard":
        referencia = np.load("outputs/referencia_lab.npz")
        return partial(reinhard, media_alvo=referencia["media"],
                       desvio_alvo=referencia["desvio"])
    return PREPROCESSADORES[nome]