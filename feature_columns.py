from common import np, pd, plt, tf
from tensor import dftrain, dfeval

import tensorflow.compat.v2.feature_column as fc

categorical = ['sex', 'n_siblings_spouses', 'parch', 'class', 'deck', 'embark_town', 'alone']
numeric = ['age', 'fare']

feature_columns = []
for feature in categorical:
    vocab = dftrain[feature].unique()
    feature_columns.append(tf.feature_column.categorical_column_with_vocabulary_list(feature, vocab))

for feature in numeric:
    feature_columns.append(tf.feature_column.numeric_column(feature, dtype=tf.float32))

print(feature_columns)

print(dftrain['embark_town'].unique())