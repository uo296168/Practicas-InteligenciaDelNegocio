import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import minkowski

rejilla = np.meshgrid(
    np.linspace(-1.1, 1.1, 512),
    np.linspace(-1.1, 1.1, 512),
    indexing="ij",
)
X, Y = rejilla

def en_bola(x, y, p):
    return minkowski([x, y], [0, 0], p) <= 1
def bola(p):
    return np.vectorize(en_bola)(X, Y, p)

plt.imshow(
    bola(3),
    extent=[-1.1, 1.1, -1.1, 1.1],
    origin="lower",
    cmap="Blues",
)
plt.gca().set_aspect("equal")
plt.axis("off")
plt.show()

from pathlib import Path
from scipy.spatial.distance import euclidean, chebyshev, cityblock


def bola_distancia(distancia):
    return np.vectorize(lambda x, y: distancia([x, y], [0, 0]) <= 1)(X, Y) #Definimos una funcion en el que le pasamos la distancia que queremos usar para medir la separacion entre los puntos (x, y) y el origen (0, 0)


bolas = [
    bola(1),
    bola(2),
    bola(4),
    bola_distancia(euclidean),
    bola_distancia(chebyshev),
    bola_distancia(cityblock),
]
titulos = [
    "Minkowski: p = 1",
    "Minkowski: p = 2",
    "Minkowski: p = 4",
    "Euclídea: p = 2",
    "Chebyshev: p → ∞",
    "Manhattan: p = 1",
]

fig, ejes = plt.subplots(2, 3, figsize=(11, 7.5), constrained_layout=True)
for eje, mascara, titulo in zip(ejes.flat, bolas, titulos): # Por caso a medir recorremos los ejes de la figura, las mascaras de las bolar y los titulos de cada subgrafica
    eje.imshow(mascara, extent=[-1.1, 1.1, -1.1, 1.1], origin="lower", cmap="Blues")
    eje.set_title(titulo)
    eje.set_aspect("equal")
    eje.set_xticks([-1, 0, 1])
    eje.set_yticks([-1, 0, 1])
    eje.set_xlabel("x")
    eje.set_ylabel("y")

fig.suptitle("Bolas de radio 1 centradas en el origen", fontsize=15)
carpeta_figuras = Path(__file__).resolve().parent / "figuras"
carpeta_figuras.mkdir(exist_ok=True)
fig.savefig(carpeta_figuras / "scipy-5-distancias.png", dpi=200)

print("Manhattan equivale a Minkowski con p = 1:", np.array_equal(bolas[5], bolas[0]))
print("Euclídea equivale a Minkowski con p = 2:", np.array_equal(bolas[3], bolas[1]))
print("Chebyshev equivale al límite de Minkowski cuando p tiende a infinito:", np.array_equal(bolas[4], bola(np.inf)))

plt.show()

