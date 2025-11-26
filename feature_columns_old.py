#This is the outdated version for training
'''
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


def make_input(data_df, label_df, epochs=10, shuffle=True, batch_size=32):
    def input_fn():
        dataset = tf.data.Dataset.from_tensor_slices((dict(data_df), label_df))
        if shuffle:
            dataset = dataset.shuffle(1000)
        dataset = dataset.batch(batch_size).repeat(epochs)
        return dataset

    return input_fn

#These 2 aren't regular variables but functions which can be called!
train_input_fn = make_input(dftrain, y_train)
eval_input_fn = make_input(dfeval, y_eval, epochs = 1, shuffle = False)

linear_est = tf.estimator.LinearClassifier(feature_columns=feature_columns)

'''