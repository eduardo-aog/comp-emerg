import numpy as np
import keras
from keras import layers
from tensorflow import data as tf_data
import matplotlib.pyplot as plt

# Antes de esto se debe de hacer el paso 0 (archivo: 0_clean_corrupted.py).
# Limpia los archivos no permitidos/corruptos

image_size = (180, 180)
batch_size = 64

train_ds, val_ds = keras.utils.image_dataset_from_directory(
    "PetImagesSmall",
    validation_split=0.2,
    subset="both",
    seed=100,
    image_size=image_size,
    batch_size=batch_size,
)

# Cachea las imágenes ANTES del augmentation (así no se congelan las augmentaciones)
train_ds = train_ds.cache()
val_ds = val_ds.cache()


def make_model(input_shape, num_classes):
    inputs = keras.Input(shape=input_shape)
    x = layers.Rescaling(1.0 / 255)(inputs)

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.3)(x)
    units = 1 if num_classes == 2 else num_classes
    outputs = layers.Dense(units, activation=None)(x)
    return keras.Model(inputs, outputs)


data_augmentation_layers = [
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
]


def data_augmentation(images):
    for layer in data_augmentation_layers:
        images = layer(images)
    return images


# Bloque de visualización del augmentation (opcional, descomenta si quieres verlo)
# plt.figure(figsize=(10, 10))
# for images, _ in train_ds.take(1):
#     for i in range(9):
#         augmented_images = data_augmentation(images)
#         ax = plt.subplot(3, 3, i + 1)
#         plt.imshow(np.array(augmented_images[0]).astype("uint8"))
#         plt.axis("off")
# plt.show()

# Aplica data_augmentation solo al train
train_ds = train_ds.map(
    lambda img, label: (data_augmentation(img), label),
    num_parallel_calls=2,
)

# Prefetch al final del pipeline
train_ds = train_ds.prefetch(buffer_size=tf_data.AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=tf_data.AUTOTUNE)

model = make_model(input_shape=image_size + (3,), num_classes=2)
# keras.utils.plot_model(model, show_shapes=True)

epochs = 10

callbacks = [
    keras.callbacks.ModelCheckpoint(
        "best_model.keras",
        save_best_only=True,
        monitor="val_loss",
        mode="min",
    ),
]

model.compile(
    optimizer=keras.optimizers.Adam(3e-4),
    loss=keras.losses.BinaryCrossentropy(from_logits=True),
    metrics=[keras.metrics.BinaryAccuracy(name="acc")],
)

model.fit(train_ds, epochs=epochs, callbacks=callbacks, validation_data=val_ds)

# Predicción sobre una imagen
img = keras.utils.load_img("PetImages/Cat/100.jpg", target_size=image_size)
plt.imshow(img)
plt.show()  # quita o comenta si no quieres ventana

img_array = keras.utils.img_to_array(img)
img_array = keras.ops.expand_dims(img_array, 0)  # batch axis

predictions = model.predict(img_array)
score = float(keras.ops.sigmoid(predictions[0][0]))
print(f"This image is {100 * (1 - score):.2f}% cat and {100 * score:.2f}% dog.")
