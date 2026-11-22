import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pareto

x = np.linspace(1, 10, 1000)
fig, ejes = plt.subplots(1, 3)
muestras = pareto.rvs(5, size=1000, random_state=42)
ejes[0].plot(x, pareto.pdf(x, 5))
ejes[0].set_title("Densidad")
ejes[1].plot(x, pareto.cdf(x, 5))
ejes[1].set_title("Distribución")
ejes[2].plot(muestras)
ejes[2].set_title("1000 muestras")
plt.tight_layout()
plt.show()

from scipy.stats import uniform
from pathlib import Path

CARPETA = Path(__file__).resolve().parent
FIGURAS = CARPETA / "figuras"
FIGURAS.mkdir(parents=True, exist_ok=True)

x = np.linspace(1.5, 3.5, 1000) # establecemos un rango de valores para x que cubre el intervalo [2, 3] y un poco más allá para mostrar la densidad y la distribución acumulada de la distribución uniforme.
muestras = uniform.rvs(loc=2, scale=1, size=1000, random_state=42) # generamos 1000 muestras aleatorias de una distribucion uniforme en el intervalo [2,3]. Recordar que loc es el limite inferior y scale es la longitud del intervalo (3-2=1).

fig, ejes = plt.subplots(1, 3, figsize=(12, 4))
ejes[0].plot(x, uniform.pdf(x, loc=2, scale=1))
ejes[0].set_title("Densidad")
ejes[0].set_xlabel("x")
ejes[0].set_ylabel("f(x)")
ejes[0].set_xlim(-0.05, 1.1) # establecemos los limites del eje x como -0.05 y 1.1 para que la grafica de la densidad se vea centrada en el intervalo [2,3] y no se corte en los extremos.

ejes[1].plot(x, uniform.cdf(x, loc=2, scale=1))
ejes[1].set_title("Distribución acumulada")
ejes[1].set_xlabel("x")
ejes[1].set_ylabel("F(x)")
ejes[1].set_ylim(-0.05, 1.1)

ejes[2].plot(np.arange(1, muestras.size + 1), muestras, linewidth=0.5) # linewidth=0.5 para que las lineas sean mas delgadas y no se vean tan gruesas en la grafica de las muestras.
ejes[2].set_title("1.000 muestras")
ejes[2].set_xlabel("Número de muestra")
ejes[2].set_ylabel("Valor")
ejes[2].set_ylim(1.95, 3.05)

for eje in ejes:
    eje.grid(alpha=0.25)

fig.suptitle("Distribución uniforme en [2, 3]")
plt.tight_layout()
fig.savefig(FIGURAS / "scipy-2-uniforme.png", dpi=200)
plt.show()

print(f"Número de muestras: {muestras.size}")
print(f"Mínimo: {muestras.min():.6f}")
print(f"Máximo: {muestras.max():.6f}")
print(f"Media muestral: {muestras.mean():.6f}")
print(f"Media teórica: {uniform.mean(loc=2, scale=1):.6f}")