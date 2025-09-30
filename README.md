
# Algoritmos de Clasificación en Machine Learning Supervisado  
**Autor:** Bunty Nanwani  
**Tarea:** Investigación y Desarrollo de Algoritmos de Clasificación  

---

## 1. ¿Qué es la clasificación en Machine Learning y cuál es su propósito?  

La **clasificación** en Machine Learning es una tarea supervisada que consiste en predecir una **etiqueta o categoría** a partir de datos de entrada.  
El propósito principal es construir un modelo capaz de aprender de datos históricos para **clasificar nuevos datos en la categoría correcta**.  

🔹 **Ejemplos prácticos reales:**  
- Detección de correos **spam vs. no spam**.  
Los algoritmos de clasificación se entrenan con ejemplos de correos etiquetados y luego clasifican nuevos correos automáticamente.  
- Sistema de Detección de Fraude en Tarjetas de Crédito **legítimas o fraudulentas**
Las empresas financieras como Visa, Mastercard y bancos utilizan modelos de clasificación para analizar transacciones en tiempo real y determinar si son legítimas o fraudulentas.

**Características analizadas:**
- Monto de la transacción
- Ubicación geográfica
- Hora del día
- Tipo de comercio
- Historial de compras del usuario
- Tiempo desde la última transacción

**Clases:** Transacción legítima (0) o Fraudulenta (1)

Este sistema procesa millones de transacciones diarias y debe decidir en milisegundos si aprobar o bloquear una compra.

---

## 2. Diferencia entre clasificación binaria y multiclase  

### Clasificación Binaria
Solo existen **dos clases posibles** (0 o 1, Sí o No, Verdadero o Falso).

**Ejemplos actuales:**
- **Diagnóstico médico**: ¿El paciente tiene diabetes? (Sí/No)
- **Email spam**: ¿Es spam o no spam?
- **Aprobación de crédito**: ¿Se aprueba o rechaza el préstamo?
- **Detección de tumores**: ¿Es benigno o maligno?

**Cuándo usar:** Cuando la decisión es dicotómica y solo hay dos resultados posibles.

### Clasificación Multiclase
Existen **tres o más clases** posibles, mutuamente excluyentes.

**Ejemplos actuales:**
- **Reconocimiento de dígitos escritos a mano**: Clasificar números del 0 al 9 (10 clases)
- **Clasificación de noticias**: Deportes, Política, Economía, Tecnología, Entretenimiento
- **Diagnóstico de enfermedades cardíacas**: Normal, Arritmia, Infarto, Insuficiencia cardíaca
- **Reconocimiento de emociones en texto**: Feliz, Triste, Enojado, Neutral, Sorprendido
- **Clasificación de imágenes de productos**: Ropa, Electrónica, Libros, Alimentos, etc.

**Cuándo usar:** Cuando hay múltiples categorías excluyentes entre sí.



---

## 3. Principales algoritmos de clasificación supervisada  

### 🔹 Regresión Logística  
**Descripción:** A pesar de su nombre, es un algoritmo de clasificación que utiliza la función sigmoide para calcular la probabilidad de que una observación pertenezca a una clase. Es simple, rápido e interpretable.
**Cómo funciona:** 
Calcula una combinación lineal de las características y la transforma con la función sigmoide para obtener probabilidades entre 0 y 1.
Funciona muy bien en **problemas binarios**.

**Caso de uso actual:**
- **Marketing digital**: Predecir si un usuario hará clic en un anuncio (CTR - Click Through Rate)
- **Medicina**: Predecir riesgo de enfermedad cardiovascular basado en factores como edad, presión arterial, colesterol
- **LinkedIn**: Predecir si un usuario aceptará una solicitud de conexión


**Ventajas:** Rápido, interpretable, funciona bien con relaciones lineales
**Desventajas:** Limitado a relaciones lineales, no captura interacciones complejas


---

### 🔹 Árboles de Decisión  
**Descripción:** Modelo que toma decisiones siguiendo una estructura de árbol, donde cada nodo interno representa una pregunta sobre una característica, y cada hoja representa una clase.(Construyen reglas de decisión en forma de árbol.)

**Son fáciles de interpretar.**

**Cómo funciona:** Divide recursivamente los datos basándose en las características que mejor separan las clases, usando métricas como Gini Impurity o Entropía.

**Caso de uso actual:**
- **Sistemas de recomendación de Netflix/Spotify**: Decidir qué contenido mostrar
- **Recursos Humanos**: Evaluar candidatos para contratación basándose en experiencia, educación, habilidades
- **Seguros**: Decidir prima de seguro según perfil del cliente (edad, historial de accidentes, tipo de vehículo)
**Banca** Clasificación de clientes para otorgar un crédito.

**Ventajas:** Son fáciles de interpretar y visualizar, no requiere normalización de datos
**Desventajas:** Propenso a overfitting, inestable ante pequeños cambios en datos



---

### 🔹 Random Forest  
**Descripción:** Conjunto (ensemble) de múltiples árboles de decisión que votan para dar una predicción final. Cada árbol se entrena con una muestra aleatoria de datos y características.

**Cómo funciona:** Crea muchos árboles de decisión con subconjuntos aleatorios de datos, y la clase final es la más votada por todos los árboles.
- Conjunto de muchos árboles de decisión.  
- Reduce sobreajuste y mejora precisión.

**Caso de uso actual:**
- **Detección de fraude bancario**: Citibank, Bank of America usan RF para analizar patrones de transacciones sospechosas
- **Diagnóstico médico**: Predecir enfermedades cardíacas combinando múltiples indicadores clínicos
- **E-commerce (Amazon)**: Predecir si un cliente devolverá un producto
- **Agricultura de precisión**: Clasificar salud de cultivos mediante imágenes de drones

**Ventajas:** Muy preciso, robusto contra overfitting, maneja bien datos no lineales
**Desventajas:** Menos interpretable, más lento que modelos simples, requiere más memoria


---

### 🔹 Support Vector Machine (SVM)  
**Descripción:** Encuentra el hiperplano óptimo que mejor separa las clases en un espacio de alta dimensión, maximizando el margen entre las clases.

**Cómo funciona:** Busca el límite de decisión que maximiza la distancia a los puntos más cercanos de cada clase (vectores de soporte). Puede usar kernels para separar datos no lineales.

**Caso de uso actual:**
- **Reconocimiento facial**: Face ID de Apple, sistemas de seguridad aeroportuaria
- **Clasificación de textos**: Análisis de sentimientos en redes sociales (Twitter/X, Instagram)
- **Bioinformática**: Clasificación de proteínas y genes
- **Detección de objetos en imágenes**: 
**En medicina** - Identificar tumores en radiografías o resonancias
Clasificación de imágenes de (ej: gatos y perros.)  

**Ventajas:** Efectivo en espacios de alta dimensión, robusto con margen claro de separación
**Desventajas:** Lento con datasets grandes, requiere selección cuidadosa del kernel, difícil de interpretar


---

### 🔹 K-Nearest Neighbors (KNN)  
**Descripción:** Algoritmo "lazy" que clasifica una observación según las clases de sus K vecinos más cercanos. No aprende un modelo explícito, solo memoriza los datos de entrenamiento.

**Cómo funciona:** Calcula la distancia (euclidiana, Manhattan, etc.) entre el nuevo punto y todos los puntos de entrenamiento, selecciona los K más cercanos, y asigna la clase mayoritaria.

**Caso de uso actual:**
- **Sistemas de recomendación**: "Clientes que compraron esto también compraron..." (Amazon, Mercado Libre)
- **Diagnóstico médico**: Clasificar pacientes basándose en similitud con casos históricos
- **Reconocimiento de escritura a mano**: Apps de digitalización de notas (Notability, GoodNotes)
- **Detección de anomalías en IoT**: Identificar comportamiento anormal en sensores industriales

**Ventajas:** Simple de implementar, no requiere entrenamiento, efectivo con datos pequeños
**Desventajas:** Muy lento en predicción con datasets grandes, sensible a escala y dimensionalidad
  

---

### 🔹 Naive Bayes  
**Descripción:** Algoritmo probabilístico basado en el Teorema de Bayes que asume independencia condicional entre las características (de ahí "naive" o ingenuo).

**Cómo funciona:** Calcula la probabilidad de cada clase dado el conjunto de características, usando el teorema de Bayes y asumiendo independencia entre features.

Muy usado en **procesamiento de texto**. 

**Caso de uso actual:**
- **Filtrado de spam en Gmail**: Uno de los usos más exitosos y conocidos
- **Análisis de sentimientos**: Twitter/X, análisis de reseñas en Amazon, TripAdvisor
- **Clasificación de documentos**: Google News, organización automática de noticias
- **Diagnóstico médico**: Sistemas expertos médicos para diagnóstico preliminar
- **Detección de idioma**: Google Translate identifica el idioma automáticamente

**Ventajas:** Muy rápido, funciona bien con datos de alta dimensión, requiere poco entrenamiento
**Desventajas:** La suposición de independencia raramente se cumple en la realidad  



---

## 4. Métricas de evaluación en clasificación  

### Accuracy (Exactitud)
**Definición:** Proporción de predicciones correctas sobre el total de predicciones.

**Fórmula:** 
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

**Cuándo usar:** Cuando las clases están balanceadas.

**Ejemplo práctico:** En un sistema de reconocimiento de dígitos (0-9) con 1000 imágenes igualmente distribuidas, si clasifica correctamente 950, la accuracy es 95%.

**Limitación:** Engañosa con datos desbalanceados. Ej: Si 95% de transacciones son legítimas, un modelo que siempre predice "legítimo" tendrá 95% accuracy pero no detectará ningún fraude.

### Precision (Precisión)
**Definición:** De todas las predicciones positivas, ¿cuántas fueron correctas? Mide la calidad de las predicciones positivas.

**Fórmula:**
```
Precision = TP / (TP + FP)
```

**Cuándo usar:** Cuando los falsos positivos son costosos.

**Ejemplo práctico:** En un sistema de detección de fraude, alta precisión significa que cuando alerta de fraude, realmente lo es. Evita bloquear transacciones legítimas (lo cual frustra a clientes).

**Aplicación real:** YouTube usa alta precisión en su sistema de detección de contenido inapropiado para no eliminar videos legítimos por error.

### Recall (Sensibilidad o Exhaustividad)
**Definición:** De todos los casos positivos reales, ¿cuántos detectamos? Mide la capacidad de encontrar todos los positivos.

**Fórmula:**
```
Recall = TP / (TP + FN)
```

**Cuándo usar:** Cuando los falsos negativos son costosos.

**Ejemplo práctico:** En diagnóstico de cáncer, alto recall es crítico porque no detectar un caso (falso negativo) puede ser mortal. Es preferible tener algunos falsos positivos que requieran pruebas adicionales.

**Aplicación real:** Los sistemas de seguridad aeroportuaria priorizan recall alto para no dejar pasar amenazas, aunque genere falsas alarmas.

### F1-Score
**Definición:** Media armónica entre Precision y Recall. Busca un balance entre ambas métricas.

**Fórmula:**
```
F1-Score = 2 × (Precision × Recall) / (Precision + Recall)
```

**Cuándo usar:** Cuando necesitas balance entre precision y recall, especialmente con clases desbalanceadas.

**Ejemplo práctico:** En sistemas de recomendación de noticias, quieres mostrar contenido relevante (precision) pero sin perder noticias importantes (recall).

**Aplicación real:** Google Search optimiza F1-Score para mostrar resultados relevantes sin omitir información importante.

### Matriz de Confusión
**Definición:** Tabla que muestra las predicciones correctas e incorrectas desglosadas por clase.

**Estructura (clasificación binaria):**
```
                Predicción
              Pos      Neg
Real  Pos     TP       FN
      Neg     FP       TN
```

- **TP (True Positive):** Predijo positivo y era positivo
- **TN (True Negative):** Predijo negativo y era negativo
- **FP (False Positive):** Predijo positivo pero era negativo (Error Tipo I)
- **FN (False Negative):** Predijo negativo pero era positivo (Error Tipo II)

**Ejemplo práctico:** Sistema de detección de COVID-19:
```
                Predicción
              COVID    Sano
Real  COVID    850      50  (FN: casos no detectados - CRÍTICO)
      Sano     100     9000 (FP: personas sanas marcadas como enfermas)
```

**Ventaja:** Visualiza exactamente dónde falla el modelo y qué tipo de errores comete.

### ROC-AUC (Receiver Operating Characteristic - Area Under Curve)
**Definición:** Curva que grafica True Positive Rate (Recall) vs False Positive Rate en diferentes umbrales de decisión. AUC mide el área bajo esta curva.

**Interpretación del AUC:**
- AUC = 1.0: Clasificador perfecto
- AUC = 0.9-0.99: Excelente
- AUC = 0.8-0.89: Muy bueno
- AUC = 0.7-0.79: Bueno
- AUC = 0.5: Random (como lanzar una moneda)

**Cuándo usar:** Para evaluar el rendimiento general del modelo y comparar diferentes modelos, especialmente con datos desbalanceados.

**Ejemplo práctico:** En sistemas de scoring crediticio, un modelo con AUC = 0.85 significa que hay 85% de probabilidad de que el modelo clasifique correctamente a un cliente moroso vs uno que paga a tiempo.

**Aplicación real:** Los modelos de detección de fraude de PayPal buscan AUC > 0.95 para garantizar alta efectividad.

---

## 5. Feature Engineering y Feature Selection  

### Feature Engineering
**Definición:** Proceso de crear nuevas características (features) a partir de datos existentes para mejorar el rendimiento del modelo.

**Técnicas comunes:**

1. **Creación de características derivadas:**
   - Edad → Grupo etario (Joven, Adulto, Senior)
   - Fecha → Día de la semana, mes, trimestre, es_fin_de_semana
   - Texto → Longitud, número de palabras, presencia de palabras clave

2. **Transformaciones matemáticas:**
   - Log, raíz cuadrada, potencias
   - Razones: Ingreso/Deuda, Precio/m²

3. **Codificación de variables categóricas:**
   - One-Hot Encoding
   - Label Encoding
   - Target Encoding

4. **Agregaciones:**
   - Suma, promedio, mínimo, máximo por grupos
   - Conteos, frecuencias

**Ejemplo práctico en e-commerce (Amazon):**

Datos originales:
- fecha_compra
- monto_compra
- producto_id

Features creadas:
- días_desde_última_compra
- total_gastado_últimos_30_días
- promedio_monto_compra
- número_compras_categoría
- es_compra_fin_de_semana
- hora_compra (mañana/tarde/noche)

Estas nuevas features ayudan a predecir si el cliente abandonará el carrito o completará la compra.

### Feature Selection
**Definición:** Proceso de seleccionar las características más relevantes y eliminar las redundantes o irrelevantes para mejorar el modelo.

**¿Por qué es importante?**
- Reduce overfitting
- Disminuye tiempo de entrenamiento
- Mejora interpretabilidad
- Reduce dimensionalidad

**Métodos principales:**

1. **Filter Methods (Métodos de Filtro):**
   - Correlación de Pearson
   - Chi-cuadrado para variables categóricas
   - ANOVA para variables numéricas
   - Mutual Information

2. **Wrapper Methods (Métodos de Envoltura):**
   - Forward Selection: Añade features una a una
   - Backward Elimination: Elimina features una a una
   - Recursive Feature Elimination (RFE)

3. **Embedded Methods (Métodos Embebidos):**
   - Lasso Regression (L1 regularization)
   - Random Forest Feature Importance
   - XGBoost Feature Importance

**Ejemplo práctico en diagnóstico médico:**

Dataset inicial: 100 características (análisis de sangre, síntomas, historial, etc.)

Proceso de selección:
1. Eliminar features con >50% valores faltantes
2. Eliminar features con varianza casi nula
3. Calcular correlación: eliminar features altamente correlacionadas (>0.95)
4. Usar Random Forest para obtener importancia de features
5. Seleccionar top 20 features más importantes
6. Validar que el modelo mantiene o mejora su rendimiento

Resultado: Modelo más simple, rápido y preciso con solo 20 características en vez de 100.

---

## 6. Hiperparámetros y su optimización  

### ¿Qué son los Hiperparámetros?
**Definición:** Parámetros que se configuran ANTES del entrenamiento y controlan el proceso de aprendizaje. No son aprendidos por el modelo, sino definidos por el usuario.

**Diferencia con parámetros:**
- **Parámetros:** Son aprendidos durante el entrenamiento (ej: pesos en regresión logística)
- **Hiperparámetros:** Son configurados manualmente (ej: número de árboles en Random Forest)

**Ejemplos por algoritmo:**

**Random Forest:**
- n_estimators: Número de árboles
- max_depth: Profundidad máxima de árboles
- min_samples_split: Mínimo de muestras para dividir nodo

**SVM:**
- C: Parámetro de regularización
- kernel: Tipo (linear, rbf, poly)
- gamma: Coeficiente del kernel

**KNN:**
- n_neighbors: Número de vecinos (k)
- metric: Distancia (euclidean, manhattan)

---

### Grid Search
**Definición:** Técnica de búsqueda exhaustiva que prueba todas las combinaciones posibles de hiperparámetros en una grilla definida.

**Cómo funciona:**
1. Defines una grilla de valores para cada hiperparámetro
2. El algoritmo prueba TODAS las combinaciones
3. Usa validación cruzada para evaluar cada combinación
4. Selecciona la mejor combinación según métrica elegida

**Ventajas:**
- Garantiza encontrar la mejor combinación en la grilla
- Sistemático y reproducible

**Desventajas:**
- Muy lento con muchos hiperparámetros
- Computacionalmente costoso
- Puede tomar horas o días con datasets grandes

**Cuándo usar:** Cuando tienes pocos hiperparámetros o recursos computacionales abundantes.


### Random Search
**Definición:** Técnica que muestrea aleatoriamente combinaciones de hiperparámetros de distribuciones definidas, en lugar de probar todas las combinaciones.

**Cómo funciona:**
1. Defines distribuciones para cada hiperparámetro
2. El algoritmo selecciona aleatoriamente N combinaciones
3. Evalúa cada combinación con validación cruzada
4. Selecciona la mejor combinación

**Ventajas:**
- Mucho más rápido que Grid Search
- Explora más ampliamente el espacio de hiperparámetros
- Puede encontrar mejores configuraciones con menos iteraciones

**Desventajas:**
- No garantiza encontrar el óptimo global
- Resultados pueden variar entre ejecuciones

**Cuándo usar:** Cuando tienes muchos hiperparámetros o el espacio de búsqueda es muy grande.


### Comparación Grid Search vs Random Search

**Escenario práctico:** Optimizar Random Forest para detección de fraude

**Grid Search:**
- Prueba: 3×4×3×2 = 72 combinaciones
- Tiempo: 6 horas
- Mejor F1-Score: 0.87

**Random Search:**
- Prueba: 50 combinaciones aleatorias
- Tiempo: 2 horas
- Mejor F1-Score: 0.86

**Conclusión:** Random Search logró un resultado casi igual en un tercio del tiempo.

---

## Resumen: ¿Qué Algoritmo Usar Según el Caso?

| Escenario | Algoritmo Recomendado | Razón |
|-----------|----------------------|-------|
| Datos pequeños y linealmente separables | Regresión Logística | Simple, rápido, interpretable |
| Necesitas interpretabilidad | Árbol de Decisión | Fácil de visualizar y explicar |
| Máxima precisión, datos tabulares | Random Forest / XGBoost | Mejor rendimiento general |
| Alta dimensión, separación compleja | SVM | Efectivo en espacios complejos |
| Sistema de recomendación | KNN | Funciona bien con similitud |
| Clasificación de texto | Naive Bayes | Rápido y efectivo con texto |
| Datos desbalanceados | Random Forest + SMOTE | Robusto ante desbalance |
| Tiempo real, baja latencia | Regresión Logística | Predicción muy rápida |

---

## Conclusión

Los algoritmos de clasificación son fundamentales en el Machine Learning moderno y se aplican en prácticamente todas las industrias. La clave está en:

1. **Entender el problema:** ¿Binario o multiclase? ¿Qué errores son más costosos?
2. **Conocer los datos:** ¿Están balanceados? ¿Cuántas características? ¿Son lineales?
3. **Elegir métricas apropiadas:** No siempre la accuracy es la mejor métrica
4. **Optimizar hiperparámetros:** Grid Search para exploración exhaustiva, Random Search para eficiencia
5. **Iterar y mejorar:** Feature engineering puede ser más importante que el algoritmo mismo

En 2025, estos algoritmos siguen siendo la base de sistemas que usamos diariamente, desde el filtro de spam en nuestro email hasta los sistemas de recomendación de Netflix y la detección de fraudes en transacciones bancarias.

La elección del algoritmo depende de los datos, el problema y el rendimiento esperado.  
