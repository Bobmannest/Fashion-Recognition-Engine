from common import *

names = ['SepalLength', 'SepalWidth', 'PetalLength', 'PetalWidth', 'Species']
species = ['Setosa', 'Versicolor', 'Virginica']

train = pd.read_csv('https://storage.googleapis.com/download.tensorflow.org/data/iris_training.csv', names=names, header=0)
test = pd.read_csv('https://storage.googleapis.com/download.tensorflow.org/data/iris_test.csv', names=names, header=0)

print(train) nm,

y_train = train.pop('Species')
y_test = test.pop('Species')