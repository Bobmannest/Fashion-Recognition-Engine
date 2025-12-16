from common import tf, k, lay
import tempfile, zipfile, os

(train_images, train_labels), (test_images, test_labels) = k.datasets.mnist.load_data()

train_images = train_images / 255
test_images  = test_images / 255

model = k.Sequential([
    lay.InputLayer(input_shape=(28, 28)),
    lay.Reshape(target_shape=(28, 28, 1)),
    lay.Conv2D(filters=12, kernel_size=(3, 3), activation=tf.nn.relu),
    lay.MaxPooling2D(pool_size=(2, 2)),
    lay.Flatten(),
    lay.Dense(10)
]); print('Model layers created')

model.compile(optimizer='adam',
              loss=k.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])
print('Model Compiled')

model.fit(
    train_images,
    train_labels,
    validation_split=0.1,
    epochs=10
); print('Model trained')