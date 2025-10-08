from tensorflow.keras.layers import StringLookup

from common import np, pd, plt, lay, tf
from tensor import dftrain, dfeval

categorical = ['sex', 'n_siblings_spouses', 'parch', 'class', 'deck', 'embark_town', 'alone']
numeric = ['age', 'fare']

feature_columns = []
for name in categorical:
    vocab = dftrain[name].unique()

    input_layer = tf.keras.Input(shape=(1,), dtype=tf.string, name=name)
    lookup = StringLookup(vocabulary=vocab, output_mode='one_hot', name=name)(input_layer)
    feature_columns.append(lookup)


print(feature_columns)