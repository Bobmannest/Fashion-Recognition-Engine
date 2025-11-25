from tensorflow.keras.layers import Normalization
from common import *
from iris_database import train, test, y_train, y_test

normal = tf.keras.layers.Normalization(axis=-1, mean=None, variance=None, invert=False, **kwargs)