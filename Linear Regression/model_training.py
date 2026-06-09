from common import np, pd, plt, lay, tf
from dataset import df_train, df_test, y_train, y_test

from keras_layers import categorical, numeric, model

#Converts pandas columns to NumPy arrays and stores them in a dictionary
xdict = {name: df_train[name].astype(str).values for name in categorical}
xdict_eval = {name: df_test[name].astype(str).values for name in categorical}

model.compile(
    optimizer='adam',
    # Loss function to minimize
    loss='binary_crossentropy',
    metrics=['accuracy'],
)

#Fits model on training data and returns a history
print(xdict.keys())
print([i.name.split(':')[0] for i in model.inputs])

history = model.fit(
    x = xdict,
    y = y_train,
    validation_data = (xdict_eval, y_test),
    batch_size = 32,
    epochs = 100,
)