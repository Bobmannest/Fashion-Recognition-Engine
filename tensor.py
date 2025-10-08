from __future__ import absolute_import, division, print_function, unicode_literals

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import clear_output
from six.moves import urllib

import tensorflow.compat.v2.feature_column as tc
import tensorflow as tf

#Datasets
dftrain = pd.read_csv('https://storage.googleapis.com/tf-datasets/titanic/train.csv')
dfeal = pd.read_csv('https://storage.googleapis.com/tf-datasets/titanic/eval.csv')

print(dftrain.head())
print('\n')
plt.hist(dftrain.survived)
y_train = dftrain.pop('survived')
y_eal = dfeal.pop('survived')
#print(dftrain.loc[dftrain.shape[0]-1])

plt.show()
