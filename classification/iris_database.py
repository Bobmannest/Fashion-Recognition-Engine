from common import *

names = ['SepalLength', 'SepalWidth', 'PetalLength', 'PetalWidth', 'Species']
species = ['Setosa', 'Versicolor', 'Virginica']

train = pd.read_csv('https://storage.googleapis.com/download.tensorflow.org/data/iris_training.csv')
test = pd.read_csv('https://storage.googleapis.com/download.tensorflow.org/data/iris_test.csv')

#print(train.head())

train = train.pop('Species')
test = test.pop('Species')