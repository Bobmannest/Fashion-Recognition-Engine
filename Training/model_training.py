from common import np, pd, plt, lay, tf
<<<<<<<< HEAD:Training/model_training.py
from tensor import dftrain, dfeval, y_train, y_eval
from keras_layers import categorical, model
========
from titanic_dataset import dftrain, dfeval, y_train, y_eval
from keras_layers import categorical, numeric, model
>>>>>>>> c0643be36236a61de4e9c3b4c03c6389fabf654f:1st Dataset/model_training.py

#Converts pandas columns to NumPy arrays and stores them in a dictionary
xdict = {name: dftrain[name].astype(str).values for name in categorical}
xdict_eval = {name: dfeval[name].astype(str).values for name in categorical}

model.compile(
    optimizer='adam',  # Optimizer
    # Loss function to minimize
    loss='binary_crossentropy',
    # List of metrics to monitor
    metrics=['accuracy'],
)

#Fits model on training data and returns a history
print(xdict.keys())
print([i.name.split(':')[0] for i in model.inputs])

history = model.fit(
    x = xdict,
    y = y_train,
    validation_data = (xdict_eval, y_eval),
    batch_size = 32,
    epochs = 100,
)