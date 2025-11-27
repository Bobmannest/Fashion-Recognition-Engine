from common import tf, k, np
import tempfile, zipfile, os

(train_images, train_labels), (test_images, test_labels) = k.datasets.mnist.load_data()

train_images = train_images / 255
test_images  = test_images / 255

model = k.Sequential([
    k.layers.InputLayer(input_shape=(28, 28)),
    k.layers.Reshape(target_shape=(28, 28, 1)),
    k.layers.Conv2D(filters=12, kernel_size=(3, 3), activation=tf.nn.relu),
    k.layers.MaxPooling2D(pool_size=(2, 2)),
    k.layers.Flatten(),
    k.layers.Dense(10)
])