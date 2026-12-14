import keras
from keras import layers
from tensorflow import data as tf_data
import matplotlib.pyplot as plt

image_size = (160, 160)
batch_size = 64

train_ds, val_ds = keras.utils.image_dataset_from_directory(
    "PetImages",
    validation_split=0.2,
    subset="both",
    seed=100,
    image_size=image_size,
    batch_size=batch_size,
)

train_ds = train_ds.cache()
val_ds = val_ds.cache()

# Paso 1 - Data Augmentation: rotación, zoom y volteo horizontal aleatorio
data_augmentation_layers = [
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomFlip("horizontal"),
]


def data_augmentation(images):
    for layer in data_augmentation_layers:
        images = layer(images)
    return images


train_ds = train_ds.map(
    lambda img, label: (data_augmentation(img), label),
    num_parallel_calls=2,
)

train_ds = train_ds.prefetch(buffer_size=tf_data.AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=tf_data.AUTOTUNE)


def make_model(input_shape):
    # Paso 3 - Transfer learning: MobileNetV2 preentrenada en ImageNet y congelada
    base_model = keras.applications.MobileNetV2(
        input_shape=input_shape, include_top=False, weights="imagenet"
    )
    base_model.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)

    # Paso 2 - Regularización: Dropout apaga el 50% de las neuronas antes de la capa densa
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation=None)(x)
    return keras.Model(inputs, outputs)


model = make_model(input_shape=image_size + (3,))

epochs = 10

callbacks = [
    keras.callbacks.ModelCheckpoint(
        "best_model_mobilenet.keras",
        save_best_only=True,
        monitor="val_loss",
        mode="min",
    ),
]

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss=keras.losses.BinaryCrossentropy(from_logits=True),
    metrics=[keras.metrics.BinaryAccuracy(name="acc")],
)

model.fit(train_ds, epochs=epochs, callbacks=callbacks, validation_data=val_ds)

# Aquí puedes cambiar la ruta a la imagen que desees
img = keras.utils.load_img("PetImages/Cat/100.jpg", target_size=image_size)
plt.imshow(img)
plt.show()

img_array = keras.utils.img_to_array(img)
img_array = keras.ops.expand_dims(img_array, 0)

predictions = model.predict(img_array)
score = float(keras.ops.sigmoid(predictions[0][0]))
print(f"This image is {100 * (1 - score):.2f}% cat and {100 * score:.2f}% dog.")
