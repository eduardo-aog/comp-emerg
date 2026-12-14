import keras
from keras import layers
from tensorflow import data as tf_data
import matplotlib.pyplot as plt

image_size = (96, 96)
batch_size = 64

train_ds, val_ds = keras.utils.image_dataset_from_directory(
    "Emotions",
    validation_split=0.2,
    subset="both",
    seed=100,
    image_size=image_size,
    batch_size=batch_size,
)

class_names = train_ds.class_names

train_ds = train_ds.cache()
val_ds = val_ds.cache()

# Data Augmentation con el volteo horizontal y rotaciones del paso 2
data_augmentation_layers = [
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
]


def data_augmentation(images):
    for layer in data_augmentation_layers:
        images = layer(images)
    return images


# Aplica data_augmentation solo al train (comentado para entrenar más rápido inicialmente)
# train_ds = train_ds.map(lambda img, label: (data_augmentation(img), label), num_parallel_calls=2)

train_ds = train_ds.prefetch(buffer_size=tf_data.AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=tf_data.AUTOTUNE)


def make_model(input_shape, num_classes):
    # Transfer learning: MobileNetV2 preentrenada en ImageNet y congelada
    base_model = keras.applications.MobileNetV2(
        input_shape=input_shape, include_top=False, weights="imagenet"
    )
    base_model.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)

    outputs = layers.Dense(num_classes, activation=None)(x)
    return keras.Model(inputs, outputs)


model = make_model(input_shape=image_size + (3,), num_classes=len(class_names))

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
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=[keras.metrics.SparseCategoricalAccuracy(name="acc")],
)

model.fit(train_ds, epochs=epochs, callbacks=callbacks, validation_data=val_ds)

# Aquí puedes cambiar la ruta a la imagen que desees
img = keras.utils.load_img("Emotions/surprised/im7.png", target_size=image_size)
plt.imshow(img)
plt.show()

img_array = keras.utils.img_to_array(img)
img_array = keras.ops.expand_dims(img_array, 0)

predictions = model.predict(img_array)
probabilities = keras.ops.softmax(predictions[0])
results = ", ".join(
    f"{100 * float(probabilities[i]):.2f}% {class_names[i]}"
    for i in range(len(class_names))
)
print(f"This image is {results}.")
