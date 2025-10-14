from tensorflow.keras.layers import StringLookup

from common import np, pd, plt, lay, tf
from tensor import dftrain, dfeval

categorical = ['sex', 'n_siblings_spouses', 'parch', 'class', 'deck', 'embark_town', 'alone']
numeric = ['age', 'fare']

inputs = {}
encoded_features = []

#Cycles through categorical
for name in categorical:
    #Vocab is extracted
    vocab = dftrain[name].fillna("").astype(str).unique()

    #Keras input layer with each feature being a string
    input_layer = tf.keras.Input(shape=(1,), dtype=tf.string, name=name)
    inputs[name] = input_layer

    #String lookup to numerical
    lookup_layer = tf.keras.layers.StringLookup(
        vocabulary = vocab,
        output_mode = 'one_hot',
        name = f'{name}_lookup'
    )

    encoded = lookup_layer(input_layer)
    encoded_features.append(encoded)

concatenated = tf.keras.layers.concatenate(encoded_features)

#Dense layers
x = tf.keras.layers.Dense(32, activation='relu')(concatenated)
output = tf.keras.layers.Dense(1, activation='sigmoid')(x)

model = tf.keras.Model(inputs=inputs, outputs=output)

model.summary()