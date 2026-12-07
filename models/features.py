import cv2
import numpy as np
 
from .lbp import histograma_lbp
 
 
def caracteristicas(bgr):
    azul, verde, vermelho = bgr[..., 0], bgr[..., 1], bgr[..., 2]
 
    # parte 1: COR (7 números)
    saturacao = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1].mean()
    cor = [vermelho.mean(), verde.mean(), azul.mean(),
           vermelho.std(), verde.std(), azul.std(),
           saturacao]
 
    # parte 2: TEXTURA (256 números). Em cinza, para o LBP não depender da cor.
    cinza = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    textura = histograma_lbp(cinza)
 
    return np.concatenate([cor, textura])      # 7 + 256 = 263 números
 
 
# Quais posições cada experimento usa
COLUNAS = {
    "cor":    slice(0, 7),
    "lbp":    slice(7, 263),
    "corlbp": slice(0, 263),
}