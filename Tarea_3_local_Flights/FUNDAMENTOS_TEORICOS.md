# Fundamentos Teóricos y Matemáticos - Predicción de Vuelos

Este documento consolida la justificación teórica y las decisiones estadísticas implementadas en el notebook `flights.ipynb`.

## 1. Integridad Espacio-Temporal y Fuga de Datos (Data Leakage)

El objetivo central es predecir si un vuelo llegará a tiempo ($ARR\_DELAY < 15$) utilizando **únicamente** la información disponible en el instante $t = t_{pushback}$ (momento en que el avión inicia su rodaje).

### Normalización a UTC
El dataset abarca aeropuertos en diversas zonas horarias. Si se utilizan las horas locales sin corrección, el modelo podría interpretar erróneamente la secuencia cronológica (ej. un vuelo de la costa este a la costa oeste que "llega" a una hora numéricamente inferior a su salida).
- **Justificación**: Se implementó una transformación al Tiempo Universal Coordinado (UTC) calculando el offset de cada aeropuerto mediante sus coordenadas ($Lat$, $Lon$). Esto permite la construcción de un eje temporal unificado, esencial para aislar los patrones reales de la hora del día (`dep_hour`) sin sesgos geográficos.

## 2. Estrategia de Validación y Selección de Modelos

Dada la naturaleza secuencial de las operaciones aéreas, la validación aleatoria tradicional introduciría un sesgo de "mirada al futuro" (*look-ahead bias*).

### Validación Cruzada Temporal (TimeSeriesSplit)
Se empleó un esquema de `TimeSeriesSplit` con $k=3$ folds, donde cada iteración expande el conjunto de entrenamiento y utiliza el bloque subsiguiente para validación:
$$CV_{t} = \{(T_1, V_2), (T_1 \cup T_2, V_3), \dots \}$$
- **Justificación**: Esto garantiza que el modelo sea evaluado bajo condiciones realistas de despliegue, donde solo el pasado está disponible para predecir el futuro.

### Selección de Modelos: XGBoost vs CatBoost
- **XGBoost**: Se sometió a una búsqueda exhaustiva de hiperparámetros vía `GridSearchCV` para optimizar su capacidad de generalización.
- **CatBoost**: Siguiendo las directrices oficiales y la evidencia empírica en datasets categóricos de gran escala, se utilizaron parámetros base, priorizando la **calibración post-entrenamiento** sobre el ajuste fino de parámetros. Esta decisión optimiza el tiempo de cómputo sin sacrificar la precisión operativa.

## 3. Manejo de Clases Moderadamente Desbalanceadas

La proporción de la clase minoritaria (vuelos con retraso) representa $\approx 25\%$ del dataset. Al ser un desbalance moderado, técnicas de remuestreo agresivo (como SMOTE) pueden distorsionar la distribución original de los datos o generar sobreajuste en áreas de baja densidad.
- **Enfoque seleccionado**: Ajuste en la función objetivo del modelo (Cost-Sensitive Learning) mediante el parámetro `scale_pos_weight`, calculado como:
  $$scale\_pos\_weight = \frac{N_{clase\_mayoritaria}}{N_{clase\_minoritaria}} \approx 0.38$$
- **Justificación**: En modelos basados en árboles, esto pondera los errores cometidos en la clase minoritaria de forma directamente proporcional al desbalance empírico, sin la penalización de aumentar el tamaño del dataset ni alterar la topología de los datos originales.

## 4. Calibración de Probabilidades (Regresión Isotónica)

Los modelos de Gradient Boosting (como CatBoost) tienden a ser excelentes *rankeadores* pero deficientes estimadores probabilísticos, dado que funciones como la *log-loss* empujan las predicciones hacia los extremos de distribución. 

### El Problema del Umbral
Se estableció un umbral de decisión estricto de $P(y=1) \ge 0.70$ para considerar un vuelo "a tiempo". Si la probabilidad entregada por el modelo no está calibrada, un valor de 0.70 carece de rigor estadístico real.

### Regresión Isotónica vs Platt Scaling
- **Platt Scaling**: Asume una transformación paramétrica (sigmoide).
- **Regresión Isotónica**: Es no paramétrica. Busca una función $g$ que minimice el error cuadrático medio:
  $$\min \sum_{i=1}^{n} (y_i - g(f(x_i)))^2$$
  Sujeta a la restricción de monotonicidad estricta $f(x_i) \leq f(x_j) \implies g(f(x_i)) \leq g(f(x_j))$.
- **Resolución (PAVA)**: Utiliza el algoritmo *Pool Adjacent Violators Algorithm* de complejidad $O(n)$.
- **Justificación**: Al contar con una gran cantidad de datos observacionales (meses completos de la BTS), se dispone de suficiente densidad para modelar la verdadera curva de fiabilidad sin depender de supuestos paramétricos. Con esto, cuando CatBoost emite un "0.7", existe garantía estadística empírica de que el 70% de esos vuelos arribaron puntualmente en el histórico.

### Validación Visual: Diagrama de Fiabilidad (Reliability Curve)
La efectividad de la calibración se valida mediante el Diagrama de Fiabilidad, que compara la probabilidad predicha ($x$) con la fracción observada de positivos ($y$). Una calibración perfecta se aproxima a la identidad $y = x$.

## 5. Interpretabilidad mediante Teoría de Juegos (SHAP)

Los métodos tradicionales de evaluación de importancia de variables en árboles de decisión se basan en el *Gain* (cuánto reduce la impureza un split). Esta métrica es agregada y heurística, sesgando el análisis hacia variables continuas con muchos valores de corte.

- **Valores SHAP (SHapley Additive exPlanations)**: Asigna a cada variable (jugador) un pago marginal basado en su contribución promedio marginal a todas las posibles coaliciones (subconjuntos de variables).
  $$\phi_i(v) = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|! (n - |S| - 1)!}{n!} (v(S \cup \{i\}) - v(S))$$
- **Justificación**: A diferencia de *Gain*, SHAP garantiza las propiedades de aditividad y consistencia, permitiendo no solo ver qué variable pesa más en promedio (ej. `dep_delay`), sino observar interacciones locales complejas para cada predicción individual de vuelo.
