from tensorflow.keras.layers import StringLookup

from common import np, pd, plt, lay, tf
from titanic_dataset import dftrain, dfeval, y_train, y_eval

categorical = ['sex', 'n_siblings_spouses', 'parch', 'class', 'deck', 'embark_town', 'alone']
numeric = ['age', 'fare']

inputs = {}
encoded_features = []

#Each category gets a layer
for name in categorical:
    vocab = dftrain[name].fillna("").astype(str).unique()

    #Keras input layer with each feature being a string
    input_layer = tf.keras.Input(shape=(1,), dtype=tf.string, name=name)
    inputs[name] = input_layer

    #String lookup to numerical, one hot seems to be an output mode
    lookup_layer = tf.keras.layers.StringLookup(
        vocabulary = vocab,
        output_mode = 'one_hot',
        name = f'{name}_lookup'
    )

    encoded = lookup_layer(input_layer)
    encoded_features.append(encoded)

concatenated = tf.keras.layers.concatenate(encoded_features)
x = tf.keras.layers.Dense(32, activation='relu')(concatenated)
output = tf.keras.layers.Dense(1, activation='sigmoid')(x)

model = tf.keras.Model(inputs=inputs, outputs=output)

