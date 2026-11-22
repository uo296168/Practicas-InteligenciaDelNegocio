# %% Imports
import matplotlib.pyplot as plt
import numpy as np
from scipy.datasets import ascent
from scipy.stats import norm

imagen = ascent().astype(float)

# Si no se consigue hacer el pip de pooch en el PC de clase
# import pickle
# from pathlib import Path
#
# CARPETA = Path(__file__).resolve().parent
# with (CARPETA / "ascent.dat").open("rb") as archivo:
#     imagen = np.array(pickle.load(archivo), dtype=float)

ruido = norm.rvs(loc=0, scale=16, size=imagen.shape, random_state=42)
imagen_ruido = np.clip(imagen + ruido, 0, 255)

# %% Celda 1
fig, ejes = plt.subplots(1, 2)
ejes[0].imshow(imagen, cmap="gray", vmin=0, vmax=255)
ejes[0].set_title("Original")
ejes[1].imshow(imagen_ruido, cmap="gray", vmin=0, vmax=255)
ejes[1].set_title("Ruido: desviación 16")
for eje in ejes:
    eje.axis("off")
plt.tight_layout()
plt.show()

#%% Celda 2

from pathlib import Path

CARPETA = Path(__file__).resolve().parent # Ruta de la carpeta del script
FIGURAS = CARPETA / "figuras" # Definimos la carpeta de figuras
FIGURAS.mkdir(parents=True, exist_ok=True) # Creamos la carpeta de figuras si no existe

ruido_64 = norm.rvs(loc=0, scale=64, size=imagen.shape, random_state=42) # Generamos ruido gaussiano con desviación estándar 64 para la imagen
imagen_ruido_64 = np.clip(imagen + ruido_64, 0, 255) # Sumamos el ruido a la imagen original y limitamos los valores entre 0 y 255

fig, ejes = plt.subplots(1, 3, figsize=(12, 4)) # Creamos una figura con 3 subplots para mostrar la imagen original, la imagen con ruido y la diferencia entre ambas
ejes[0].imshow(imagen, cmap="gray", vmin=0, vmax=255)
ejes[0].set_title("Original")
ejes[1].imshow(imagen_ruido, cmap="gray", vmin=0, vmax=255)
ejes[1].set_title("Ruido: desviación 16")
ejes[2].imshow(imagen_ruido_64, cmap="gray", vmin=0, vmax=255)
ejes[2].set_title("Ruido: Desviación 64")

for eje in ejes:
    eje.axis("off")

for desviacion, valores in [(16, ruido), (64, ruido_64)]: # Iteramos sobre las desviaciones estándar y los valores de ruido correspondientes
    print(
        f"Ruido con sigma={desviacion}: media={valores.mean():.6f}; "
        f"desviación observada={valores.std():.6f}"
    ) # Representamos la media y la desviación estándar observada del ruido generado

plt.tight_layout() # Ajustamos el layout de la figura para que no se solapen los elementos
plt.savefig(FIGURAS / "scipy-1-ruido.png", dpi=200) # Guardamos la figura en la carpeta de figuras con una resolución de 200 dpi
plt.show() #Mostramos la figura

    
