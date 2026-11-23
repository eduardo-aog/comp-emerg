# Clasificación de imágenes desde cero con Keras
Este ejemplo muestra cómo realizar clasificación de imágenes desde cero, partiendo de archivos de imagen JPEG en disco, sin aprovechar pesos preentrenados ni un modelo predefinido de Keras Applications. Demostramos el flujo de trabajo con el dataset de clasificación binaria Cats vs Dogs de Kaggle.
Usamos la utilidad `image_dataset_from_directory` para generar los datasets, y empleamos las capas de preprocesamiento de imágenes de Keras para la estandarización de imágenes y el aumento de datos (data augmentation).

- Mas información en la documentación oficial: https://keras.io/examples/vision/image_classification_from_scratch/
