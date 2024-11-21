# Descripción General
El Modelo 2 combina la técnica de reducción de dimensionalidad SVD (Descomposición en Valores Singulares) con el algoritmo de k-Vecinos Más Cercanos (k-NN) para generar recomendaciones basadas en las características textuales de los productos. Este enfoque aprovecha la representación reducida de los datos para encontrar similitudes más precisas entre los productos.

## Objetivo
Recomendar productos relacionados reduciendo la complejidad computacional mediante SVD, y luego aplicar k-NN para identificar los productos más similares en la representación reducida.

## Funcionamiento
1. Preprocesamiento de Texto
TF-IDF: Se utiliza para convertir los textos del dataset (como títulos o descripciones) en vectores numéricos.
Relleno de valores faltantes: Asegura que no existan campos vacíos en las características textuales antes de aplicar TF-IDF.
1. Reducción de Dimensionalidad con SVD
SVD (Singular Value Decomposition): Reduce el tamaño de la matriz TF-IDF, capturando las relaciones más significativas entre las palabras y los productos.
Esto genera una representación más compacta y manejable de las características textuales.
1. Similitud con k-NN
El algoritmo k-NN identifica los productos más similares al analizar la distancia coseno entre los vectores reducidos.
1. Generación de Recomendaciones
Para un producto dado, se encuentra su índice en la matriz reducida.
Se calculan las similitudes con otros productos utilizando k-NN.
Se seleccionan los productos más similares y se devuelven como recomendaciones.

## Implementación
El código principal para este modelo se encuentra en `Proyecto.py`. 

Aquí está el fragmento relevante:

```
##Prueba KNN y SVD####

# 1. Preprocesamiento de texto con TF-IDF
def aplicar_tfidf(df, columna_texto):
    if columna_texto not in df.columns:
        raise ValueError(f"La columna '{columna_texto}' no se encuentra en el DataFrame.")
    
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df[columna_texto].fillna(''))
    return tfidf_matrix, tfidf

# 2. Reducción de dimensionalidad con SVD
def aplicar_svd(tfidf_matrix, n_components=55):
    if tfidf_matrix.shape[1] < n_components:
        raise ValueError(f"El número de componentes ({n_components}) excede la dimensionalidad de la matriz TF-IDF ({tfidf_matrix.shape[1]}).")
    
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    tfidf_reducida = svd.fit_transform(tfidf_matrix)
    print(f"Dimensiones reducidas: {tfidf_reducida.shape}")
    return tfidf_reducida

# 3. Recomendación con k-NN sobre las características reducidas
def knn_recommendation_svd(user_id, df, tfidf_reducida, top_n=5):
    knn = NearestNeighbors(n_neighbors=top_n + 1, metric='cosine')
    knn.fit(tfidf_reducida)

    # Seleccionar un artículo aleatorio comprado por el usuario
    usuario_articulos = df[df['user_id'] == user_id]['title'].values
    if len(usuario_articulos) == 0:
        print(f"El usuario '{user_id}' no tiene artículos asociados.")
        return []

    # Obtener el índice del primer artículo del usuario en la matriz reducida
    idx_usuario = df[df['title'] == usuario_articulos[0]].index[0] % len(tfidf_reducida)

    # Encontrar los índices de los productos más similares
    _, indices = knn.kneighbors([tfidf_reducida[idx_usuario]])

    # Concatenar ASIN y TITLE para mostrar en las recomendaciones
    recomendaciones = df.iloc[indices[0][1:]][['asin', 'title']].copy()
    recomendaciones['asin_title'] = recomendaciones['asin'] + " - " + recomendaciones['title']

    return recomendaciones['asin_title'].tolist()

# Función para graficar las recomendaciones SVD + k-NN
def plot_svd_knn_recommendations(recommendations):

    if not recommendations:
        print("No hay recomendaciones para graficar.")
        return
    
    # Crear el gráfico de barras
    plt.figure(figsize=(10, 6))
    plt.barh(recommendations, range(len(recommendations), 0, -1), color='skyblue')
    plt.xlabel('Posición en el Ranking')
    plt.ylabel('Productos Recomendados')
    plt.title('Recomendaciones con SVD + k-NN')
    plt.gca().invert_yaxis()  # Invertir el eje Y para mostrar el más relevante arriba
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.show()
```

## Ejemplo de Flujo del Modelo
* Entrada: Características textuales de los productos.
* Procesamiento:
  1. Aplica TF-IDF para convertir texto en números.
  1. Reduce las dimensiones de los vectores con SVD.
  1. Calcula similitudes con k-NN.
* Salida: Lista de productos recomendados con títulos y ASINs.

## Ventajas y Limitaciones
### Ventajas
Reduce significativamente la complejidad computacional.
Encuentra patrones más profundos al reducir el ruido de los datos originales.
Escalable para grandes datasets.
### Limitaciones
La elección del número de componentes (en SVD) afecta el rendimiento.
Depende de datos textuales ricos para ser efectivo.

## Librerías utilizadas:
- `pandas`
- `scikit-learn`
- `numpy`
- `matplotlib`