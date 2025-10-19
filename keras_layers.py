from tensorflow.keras.layers import StringLookup

from common import np, pd, plt, lay, tf
from tensor import dftrain, dfeval, y_train, y_eval

categorical = ['sex', 'n_siblings_spouses', 'parch', 'class', 'deck', 'embark_town', 'alone']
numeric = ['age', 'fare']

xdict = {name: dftrain[name].astype(str).values for name in categorical}
xdict_eval = {name: dfeval[name].astype(str).values for name in categorical}

inputs = {}
encoded_features = []

#Cycles through categorical
for name in categorical:
    vocab = dftrain[name].fillna("").astype(str).unique()

    #Keras input layer with each feature being a string
    input_layer = tf.keras.Input(shape=(1,), dtype=tf.string, name=name)
    inputs[name] = input_layer

    #String lookup to numerical, one hot seems to be an output mode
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

#model.summary()

#Training the model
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
    epochs = 2,
)
