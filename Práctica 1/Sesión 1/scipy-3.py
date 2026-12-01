import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_1samp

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
print("Media:", diferencias.mean())
print("Desviación típica muestral:", diferencias.std(ddof=1))

plt.hist(diferencias, edgecolor="white")
plt.xlabel("Diferencia: izquierda - derecha (s)")
plt.ylabel("Frecuencia")
plt.show()

resultado = ttest_1samp(diferencias, popmean=0) # Calculamos el contraste t de Student para una muestra, comparando las diferencias con una media poblacional de 0.
print(f"t = {resultado.statistic:.3f}; p = {resultado.pvalue:.4f}")
if resultado.pvalue < 0.05:
    print("Rechazamos H0: hay evidencia de una diferencia media.")
else:
    print("No rechazamos H0: la evidencia no es suficiente.")

from scipy.stats import wilcoxon

resultado_wilcoxon = wilcoxon( 
    diferencias, zero_method="wilcox", correction=False,
    alternative="two-sided", method="asymptotic") # Calculamos el contraste de Wilcoxon para las diferencias, sin corrección de continuidad, para una prueba bilateral y usando el método asintótico.

print(f"Wilcoxon W = {resultado_wilcoxon.statistic:.6f}; p = {resultado_wilcoxon.pvalue:.8f}") # Imprimimos el estadistico W y el p-valor del contraste de Wilcoxon con 6 y 8 decimales respectivamente.
if resultado_wilcoxon.pvalue < 0.05:
    print("Wilcoxon: rechazamos H0 de diferencias simétricas alrededor de cero.") 
else:
    print("Wilcoxon: no rechazamos H0 de diferencias simétricas alrededor de cero.") # En funcion del p-valor rechazamos o no la hipótesis nula de que las diferencias son simétricas alrededor de cero.

if (resultado.pvalue < 0.05) == (resultado_wilcoxon.pvalue < 0.05):
    print("Ambos contrastes coinciden en la decisión con alpha = 0.05.") # Si ambos contrastes dan la misma decisión con alpha = 0.05, lo imprimimos.
else:
    print("Los contrastes dan decisiones distintas con alpha = 0.05.")
print("Ambos requieren independencia entre sujetos; el contraste t supone normalidad de las diferencias para su inferencia exacta.")
print("Wilcoxon usa rangos y no exige normalidad; su interpretación como contraste de localización supone simetría.")
print("El p-valor de Wilcoxon es aproximado: se ajusta por empates, se descarta el cero y no se aplica corrección de continuidad.")
                              