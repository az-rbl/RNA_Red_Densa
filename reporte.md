# Reporte de Optuna, Registro de experimentos y Regularización

Raúl Badillo Lora

Se implementó en keras una red Densa secuencial para clasificacion de dígitos con el dataset mnist.
Se utilizó optuna para realizar varios experimientos para encontrar una buena arquitectura de la red.
El espació de experimentación fué el siguiente:
* Numero de capas densas de 1 a 3
* Tamaño de las capas densas de 4 a 128 nodos, muestreados en escala logaritmica.
* Tipo de activación: relu, tanh o sigmoide
* Tipo de optimizador: RMSprop o SGD
* Tasa de aprendizaje de 1e-5 a 1e-1
* Momento de 1e-5 a 1e-1
* Decaimiento de peso de 0.85 a 0.99

Los resultados de esta exploración nos dieron el mejor modelo con los siguientes parámetros:

* Numero de capas densas de 2
* Tamaño de las capas densas de 119 en capa 1 y 127 en capa 2
* Tipo de activación: relu en capa 1 y sigmoide en capa 2
* Tipo de optimizador:  SGD
* Tasa de aprendizaje de 0.09216559519123883
* Momento de .098350265072060421

Con un accuracy de 0.97

[![28_accuracy](trial28/accuracy.png)]

![28_loss](trial28/loss.png)

Con esta configuración se probaron las siguientes configuraciónes
• Primero: regularizaci ́on L1
• Segundo: regularizaci ́on L2
• Tercero: regularizaci ́on L1-L2
• Cuarto: Dropout
• Quinto: Dropout y L1 - L2

El experimento que dió mejores resultados fue el de regularización L1 y L2 sin dropout.
La regularización no parece haver tenido ningún efecto notable en el experimento. posiblemente por que en ambos casos alcanzó un buen desempeño.

[![2_accuracy](trial2/accuracy.png)]

![2_loss](trial2/loss.png)