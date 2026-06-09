from common import tf, k, lay
from color_codes import *

def build_fashion_model():
    fashion_model = k.Sequential([
        lay.Input(shape=(28, 28)),
        lay.Flatten(),
        lay.Dense(128, activation="relu"),
        lay.Dense(10)
    ])

    fashion_model.compile(
        optimizer='adam',
        loss=k.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy'],
    )
    print(f'{Colors.SUCCESS}Keras Layer Creation Successful{Colors.END}')
    return fashion_model

