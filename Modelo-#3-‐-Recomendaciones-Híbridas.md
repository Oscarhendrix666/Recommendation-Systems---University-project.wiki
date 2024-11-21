# Descripción General
El Modelo 3 combina dos enfoques principales: Filtrado Colaborativo Basado en Ítems (k-NN) y Filtrado Basado en Contenido (TF-IDF y Similitud Coseno). Este enfoque híbrido busca aprovechar las fortalezas de ambos métodos para generar recomendaciones más precisas y relevantes.

## Objetivo
Mejorar la precisión de las recomendaciones combinando información basada en calificaciones históricas (colaborativo) con similitudes textuales entre productos (contenido).

## Funcionamiento
1. Filtrado Colaborativo
* Utiliza el modelo k-NN para predecir calificaciones de productos que un usuario aún no ha evaluado.
* Se enfoca en las relaciones entre productos a través de las calificaciones de los usuarios.
2. Filtrado Basado en Contenido
* Analiza las características textuales de los productos utilizando TF-IDF.
* Calcula similitudes coseno entre productos para identificar similitudes intrínsecas.
3. Combinación de Recomendaciones
* Los puntajes predichos por el modelo colaborativo (cf_score) y el basado en contenido (content_score) se combinan en un puntaje híbrido:

![image](https://github.com/user-attachments/assets/adb6a802-7909-4735-a4f7-84003829aff1)  donde 𝛼 es un parámetro ajustable que controla el peso de cada método.

4. Selección de Productos Recomendados
* Los productos se ordenan según el puntaje híbrido calculado.
* Se seleccionan los productos con mayor puntaje para recomendarlos al usuario.

## Implementación Código
La lógica para las recomendaciones híbridas está implementada en Proyecto.py. Aquí está el fragmento relevante:

```
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

def hybrid_recommendation(user_id, algo, df, alpha=0.5, top_n=10):
    """
    Genera recomendaciones híbridas combinando filtrado colaborativo y contenido.
    
    :param user_id: ID del usuario
    :param algo: Modelo de filtrado colaborativo (surprise)
    :param df: DataFrame con los datos de los productos
    :param alpha: Peso para el filtrado colaborativo (0 < alpha < 1)
    :param top_n: Número de recomendaciones a generar
    :return: Lista de tuplas con las recomendaciones híbridas (nombre del producto, ASIN, puntuación híbrida)
    """
    # Filtrado colaborativo: obtener predicciones para el usuario
    user_items = df[df['user_id'] == user_id]['asin'].unique()
    item_recs = []

    for item in user_items:
        est_rating = algo.predict(user_id, item).est
        item_recs.append((item, est_rating))

    # Normalizar las calificaciones del contenido
    item_ratings = df[df['asin'].isin(user_items)].groupby('asin')['rating'].mean().reset_index()
    scaler = MinMaxScaler(feature_range=(0, 1))
    item_ratings['norm_rating'] = scaler.fit_transform(item_ratings[['rating']])

    # Filtrado de contenido: usar las calificaciones normalizadas
    content_recs = [(row['asin'], row['norm_rating']) for _, row in item_ratings.iterrows()]

    # Calcular la puntuación híbrida combinando ambas recomendaciones
    hybrid_scores = []
    for (item, cf_score), (_, content_score) in zip(item_recs, content_recs):
        hybrid_score = alpha * cf_score + (1 - alpha) * content_score
        product_name = df.loc[df['asin'] == item, 'title'].iloc[0]  # Obtener el nombre del producto
        hybrid_scores.append((product_name, item, hybrid_score))

    # Ordenar las recomendaciones híbridas por puntuación y seleccionar las mejores
    hybrid_scores.sort(key=lambda x: x[2], reverse=True)
    return hybrid_scores[:top_n]


def plot_hybrid_recommendations(hybrid_recs):
    """
    Genera un gráfico de barras para las recomendaciones híbridas con el nombre del producto y el ASIN.

    :param hybrid_recs: Lista de tuplas con (nombre del producto, ASIN, puntuación híbrida).
    """
    if not hybrid_recs or not all(isinstance(score, (int, float)) for _, _, score in hybrid_recs):
        print("Advertencia: No hay datos válidos para graficar.")
        return

    # Crear etiquetas combinando nombre del producto y ASIN
    labels = [f"{nombre} (ASIN: {asin})" for nombre, asin, _ in hybrid_recs]
    scores = [score for _, _, score in hybrid_recs]

    # Crear el gráfico de barras
    plt.figure(figsize=(12, 8))
    plt.barh(labels, scores, color='skyblue')
    plt.xlabel('Puntuación Híbrida', fontsize=14)
    plt.ylabel('Producto', fontsize=14)
    plt.title('Recomendaciones Híbridas para el Usuario', fontsize=16)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()
```

# Ventajas y Limitaciones

## Ventajas
* Combina las fortalezas del filtrado colaborativo y basado en contenido.
* Genera recomendaciones más precisas y personalizadas.
* Es adaptable mediante el ajuste del parámetro α.

## Limitaciones
* Requiere datos suficientes tanto en calificaciones como en texto.
* La configuración de α puede necesitar ajustes manuales.