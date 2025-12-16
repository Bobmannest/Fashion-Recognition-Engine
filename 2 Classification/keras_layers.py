from common import tf, k, lay

fashion_model = k.Sequential([
    lay.Input(shape=(28, 28)),
    lay.Flatten(),
    lay.Dense(128, activation="relu"),
    lay.Dense(10)
])

fashion_model.compile(
    optimizer='adam',
    # Loss function to minimize
    # Logits are raw data values from the model that can be positive or negative
    loss=k.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy'],
)

