# Descripción General
El Modelo 4 utiliza el enfoque basado en TF-IDF (Term Frequency-Inverse Document Frequency) para procesar características textuales de los productos y aplica un modelo de clasificación para generar recomendaciones. Este modelo incorpora validación cruzada para evaluar su rendimiento en términos de métricas como precisión, recall y F1-score. 

# Objetivo
Evaluar el rendimiento del sistema de recomendación basado en contenido utilizando técnicas de validación cruzada y un clasificador de regresión logística para predecir productos relevantes.

Funcionamiento
1. Preprocesamiento de Texto
Convierte los textos (como títulos o descripciones de productos) en vectores numéricos mediante TF-IDF.
Elimina palabras comunes (stopwords) para reducir el ruido en los datos.
2. Clasificación de Productos
Utiliza un clasificador de Regresión Logística para predecir si un producto es relevante para el usuario.
Se etiqueta un producto como relevante si su calificación es mayor o igual al promedio de calificaciones en el dataset.
3. Validación Cruzada
Implementa un esquema de k-Fold Cross Validation para dividir los datos en varios subconjuntos.
Calcula métricas acumulativas como precisión, recall y F1-score para evaluar la estabilidad y efectividad del modelo.
4. Evaluación y Métricas
Analiza el rendimiento del modelo en cada fold y genera gráficos para visualizar las métricas acumuladas.
Implementación
Código
El código principal para este modelo se encuentra en Proyecto.py. Aquí está el fragmento relevante:

python
Copiar código

```# 1. Preprocesamiento de texto con TF-IDF
def aplicar_tfidf(df, columna_texto):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df[columna_texto].fillna(''))
    print(f"Matriz TF-IDF: {tfidf_matrix.shape}")
    return tfidf_matrix

# 2. Validación Cruzada
def validacion_cruzada_tfidf(df, tfidf_matrix, num_folds=5):
    """
    Realiza validación cruzada utilizando TF-IDF y un clasificador simple.

    :param df: DataFrame con los datos de entrada
    :param tfidf_matrix: Matriz TF-IDF
    :param num_folds: Número de folds para la validación cruzada
    :return: Diccionario con métricas promedio
    """
    # Configuración del modelo
    X = tfidf_matrix
    y = df['rating'] >= df['rating'].mean()  # Etiqueta: 1 si calificación >= promedio, 0 si no.

    # Configuración de k-Fold
    kf = KFold(n_splits=num_folds, shuffle=True, random_state=42)
    modelo = LogisticRegression(max_iter=1000)

    # Métricas a calcular
    precision_scores = cross_val_score(modelo, X, y, cv=kf, scoring=make_scorer(precision_score))
    recall_scores = cross_val_score(modelo, X, y, cv=kf, scoring=make_scorer(recall_score))
    f1_scores = cross_val_score(modelo, X, y, cv=kf, scoring=make_scorer(f1_score))

    # Calcular métricas acumuladas
    precision_acumulada = np.cumsum(precision_scores) / np.arange(1, num_folds + 1)
    recall_acumulada = np.cumsum(recall_scores) / np.arange(1, num_folds + 1)
    f1_acumulada = np.cumsum(f1_scores) / np.arange(1, num_folds + 1)

    # Graficar métricas
    plt.figure(figsize=(12, 8))
    plt.plot(range(1, num_folds + 1), precision_acumulada, marker='o', label='Precisión')
    plt.plot(range(1, num_folds + 1), recall_acumulada, marker='o', label='Recall')
    plt.plot(range(1, num_folds + 1), f1_acumulada, marker='o', label='F1-score')
    plt.xlabel('Fold', fontsize=14)
    plt.ylabel('Métricas Acumuladas', fontsize=14)
    plt.title('Validación Cruzada: Precisión, Recall y F1-score', fontsize=16)
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return {
        'precision': precision_scores.mean(),
        'recall': recall_scores.mean(),
        'f1': f1_scores.mean()
    }
```

Ejemplo de Flujo del Modelo
Entrada: Textos de los productos y sus calificaciones.
Procesamiento:
Convierte el texto a vectores con TF-IDF.
Etiqueta los productos como relevantes o no.
Evalúa el modelo mediante validación cruzada.
Salida: Métricas promedio de precisión, recall y F1-score, junto con gráficos.
Resultados
Ejemplo de Métricas Promedio
Tras realizar validación cruzada, el modelo genera las siguientes métricas promedio:

plaintext
Copiar código
Precisión Promedio: 0.85
Recall Promedio: 0.82
F1-Score Promedio: 0.83

Gráfico de Métricas
El siguiente gráfico muestra la evolución de precisión, recall y F1-score a través de los folds:

`validacion_cruzada_tfidf(df, tfidf_matrix, num_folds=5)`


# Ventajas y Limitaciones
## Ventajas
Proporciona una evaluación robusta mediante validación cruzada.
Identifica patrones basados en características textuales.
Útil para datasets con información textual rica.
## Limitaciones
Requiere un procesamiento adecuado de los textos.
La efectividad depende de la calidad de los datos y las etiquetas.
Requisitos
#Librerías utilizadas:
- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`