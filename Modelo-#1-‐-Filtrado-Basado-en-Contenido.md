# Descripción General
El Filtrado Basado en Contenido utiliza las características textuales de los productos (como títulos y descripciones) para generar recomendaciones personalizadas. Este modelo no depende de la interacción previa del usuario, sino que analiza las propiedades intrínsecas de los productos para encontrar similitudes.

## Objetivo
Recomendar productos similares basados en su contenido textual, utilizando técnicas de procesamiento de lenguaje natural.

## Funcionamiento
1. Preparación de las Características de los Productos:
   * Combina el título y las descripciones relevantes de los productos en una nueva columna llamada product_features.
   * Rellena valores faltantes con cadenas vacías para evitar problemas durante el procesamiento.


2. Transformación TF-IDF
  Se aplica el vectorizador TF-IDF (Term Frequency-Inverse Document Frequency) para:
   * Convertir el texto en vectores numéricos.
   * Capturar la importancia relativa de cada término dentro del dataset.

   Esto genera una matriz donde:
      * Cada fila representa un producto.
      * Cada columna representa un término único.


3. Cálculo de la Similitud Coseno
   * Se calcula la similitud entre productos utilizando la métrica de Similitud Coseno.
   * La similitud coseno mide qué tan cercanos están dos productos en términos de sus vectores TF-IDF.


4. Generación de Recomendaciones
   * Calcula las similitudes con todos los demás productos.
   * Ordena los productos por mayor similitud.
   * Devuelve los productos más similares como recomendaciones (excluyendo el producto original).

## Fragmento de código modelo #1
```
def get_content_recommendations(asin, df_filtered, cosine_sim, top_n=5):
    """
    Recomendar productos similares usando similitud coseno y TF-IDF.
    :param asin: Código ASIN del producto a buscar similitudes.
    :param df_filtered: DataFrame con los datos de productos.
    :param cosine_sim: Matriz de similitudes calculadas.
    :param top_n: Número de recomendaciones a generar.
    :return: Lista de productos similares.
    """
    try:
        if asin not in df_filtered['asin'].values:
            raise ValueError(f"El ASIN '{asin}' no se encuentra en los datos filtrados.")
        idx = df_filtered[df_filtered['asin'] == asin].index[0]  # Índice del producto en el DataFrame
        sim_scores = list(enumerate(cosine_sim[idx]))  # Calcular similitudes
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)  # Ordenar por similitud
        sim_indices = [i[0] for i in sim_scores[1:top_n+1]]  # Obtener índices de los productos más similares
        return [(df_filtered.iloc[i]['title'], df_filtered.iloc[i]['asin']) for i in sim_indices]  # Títulos y códigos
    except Exception as e:
        print(f"Error al buscar recomendaciones: {e}")
        return []
```

## Ejemplo de uso
Supongamos que el usuario selecciona un producto con el identificador ASIN-123:

1. Se localiza ASIN-123 en la matriz TF-IDF.
1. Se calculan las similitudes con otros productos.
1. Se ordenan los productos por similitud.
1. Se seleccionan los 5 más similares y se devuelven sus títulos e identificadores.

## Ventajas
1. No requiere interacción previa del usuario con los productos.
1. Se enfoca en las características intrínsecas de los productos.

## Limitaciones
1. No tiene en cuenta las preferencias del usuario.
1. Depende de la calidad de los datos textuales disponibles.
