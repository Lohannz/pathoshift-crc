import cv2
import numpy as np


#A seed é usada só no ruído; as outras três já são determinísticas.

def _parametros(texto):
    """'brightness=0.15;contrast=1.20' -> {'brightness': 0.15, 'contrast': 1.2}"""
    valores = {}
    for item in texto.split(";"):
        chave, valor = item.split("=")
        valores[chave.strip()] = float(valor)
    return valores


def aplicar(imagem, perturbacao, texto_parametros, seed):
    p = _parametros(texto_parametros)

    if perturbacao == "brightness_contrast":
        x = imagem.astype(np.float32) / 255.0
        x = (x - 0.5) * p["contrast"] + 0.5 + p["brightness"]
        return np.clip(x * 255.0, 0, 255).astype(np.uint8)

    if perturbacao == "jpeg":
        qualidade = int(p["quality"])
        ok, buffer = cv2.imencode(".jpg", imagem,
                                 [cv2.IMWRITE_JPEG_QUALITY, qualidade])
        if not ok:
            raise RuntimeError("falha ao codificar JPEG")
        return cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    if perturbacao == "gaussian_blur":
        return cv2.GaussianBlur(imagem, (0, 0),
                                sigmaX=p["sigma"], sigmaY=p["sigma"])

    if perturbacao == "gaussian_noise":
        rng = np.random.default_rng(int(seed))
        ruido = rng.normal(0.0, p["stddev"], imagem.shape)
        return np.clip(imagem.astype(np.float32) + ruido, 0, 255).astype(np.uint8)

    raise ValueError(f"perturbação desconhecida: {perturbacao}")
