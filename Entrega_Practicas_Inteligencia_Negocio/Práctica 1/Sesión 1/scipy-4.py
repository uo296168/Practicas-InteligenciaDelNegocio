import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as ss

derecha = np.array([
    113, 105, 130, 101, 138, 118, 87, 116, 75, 96,
    122, 103, 116, 107, 118, 103, 111, 104, 111, 89,
    78, 100, 89, 85, 88,
])
izquierda = np.array([
    137, 105, 133, 108, 115, 170, 103, 145, 78, 107,
    84, 148, 147, 87, 166, 146, 123, 135, 112, 93,
    76, 116, 78, 101, 123,
])

diferencias = izquierda - derecha
media, desv = ss.norm.fit(diferencias)
x = np.linspace(diferencias.min(), diferencias.max(), 1000)
normal = ss.norm.pdf(x, media, desv)
kde = ss.gaussian_kde(diferencias)

plt.hist(
    diferencias,
    density=True,
    alpha=0.45,
    edgecolor="white",
    label="Datos",
)
plt.plot(x, normal, label="Normal")
plt.plot(x, kde(x), label="KDE")
plt.legend()
plt.tight_layout()
plt.show()

from pathlib import Path

loc_cauchy, scale_cauchy = ss.cauchy.fit(diferencias) # Ajustamos la distribucion de Cauchy a las diferencias emparejadas y obtenemos los parametros de loc y scale
cauchy = ss.cauchy.pdf(x, loc=loc_cauchy, scale=scale_cauchy) # Calculamos la densidad de probabilidad de Cauchy 
print(f"Normal: loc = {media:.8f}; scale = {desv:.8f}") 
print(f"Cauchy: loc = {loc_cauchy:.8f}; scale = {scale_cauchy:.8f}")
print("En Cauchy, loc y scale son localización y escala, no media y desviación típica.") #Imprimimos los parametros de la normal y de la cauchy,

plt.figure(figsize=(7, 4.5))
plt.hist(diferencias, density=True, alpha=0.45, edgecolor="white", label="Datos")
plt.plot(x, normal, label="Normal")
plt.plot(x, cauchy, label="Cauchy")
plt.plot(x, kde(x), label="KDE")
plt.xlabel("Diferencia: izquierda - derecha (s)")
plt.ylabel("Densidad")
plt.title("Ajustes de densidad de las diferencias emparejadas")
plt.legend()
plt.tight_layout()

#Mostramos las graficas de densidad de las diferencias emparejadas, incluyendo la normal, la cauchy y el estimador de densidad por kernel (KDE).
FIGURAS = Path(__file__).resolve().parent / "figuras"
FIGURAS.mkdir(parents=True, exist_ok=True)
plt.savefig(FIGURAS / "scipy-4-densidades.png", dpi=180)
plt.show()