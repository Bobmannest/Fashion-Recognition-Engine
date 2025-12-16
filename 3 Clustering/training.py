from common import tf, k, lay
from color_codes import *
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

model.compile(
    optimizer='adam',
    loss=k.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
); print('Model Compiled')

model.fit(
    train_images,
    train_labels,
    validation_split=0.1, #0.1 or 10% of the data is used for validation the rest is training
    epochs=10
); print('Model trained')

# Underscore is intentionally used to ignore the first value
_, baseline_model_accuracy = model.evaluate(test_images, test_labels, verbose=0)
print('Baseline test accuracy:', baseline_model_accuracy)

_, keras_file = tempfile.mkstemp('.keras')
print('Saving model to: ', keras_file )

try:
    # Saves the model for later use remember this!
    k.models.save_model(model, keras_file, include_optimizer=False)
    print(f'{Colors.SUCCESS}Model saved successfully!{Colors.END}')
except Exception as Ex:
  print(f'{Colors.FAIL}Unable to save the model:', Ex, {Colors.END})

