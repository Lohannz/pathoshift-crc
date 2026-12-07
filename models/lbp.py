import numpy as np

# (deslocamento em linha, deslocamento em coluna) de cada vizinho, na ordem dos bits 0..7
VIZINHOS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def codigos_lbp(cinza):
    h, w = cinza.shape
    centro = cinza[1:h - 1, 1:w - 1]
    codigo = np.zeros(centro.shape, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(VIZINHOS):
        vizinho = cinza[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]   # janela deslocada
        codigo |= (vizinho >= centro).astype(np.uint8) << bit   # liga o bit se vizinho >= centro
    return codigo


def histograma_lbp(cinza):
    cod = codigos_lbp(cinza)
    h = np.bincount(cod.ravel(), minlength=256).astype(np.float64)
    return h / h.sum()


if __name__ == "__main__":
    # Teste rápido: confere as propriedades que o trabalho assume.
    plana = np.full((224, 224), 128, dtype=np.uint8)
    hist = histograma_lbp(plana)
    assert hist.shape == (256,)
    # região plana: todos os vizinhos empatam com o centro -> código 255
    assert abs(hist[255] - 1.0) < 1e-12

    rng = np.random.default_rng(42)
    ruidosa = rng.integers(0, 256, (224, 224), dtype=np.uint8)
    assert codigos_lbp(ruidosa).shape == (222, 222)
    assert abs(histograma_lbp(ruidosa).sum() - 1.0) < 1e-12

    print("LBP ok: 256 bins normalizados; 222x222 códigos numa imagem 224x224;")
    print("região plana cai toda no código 255.")
