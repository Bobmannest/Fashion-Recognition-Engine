from common import np, pd, plt, lay, tf, k
from dataset import df_train, df_test, y_train, y_test

string_lookup = lay.StringLookup()

categorical = ['Pclass', 'Name', 'Sex' , 'SiblingsOrSpousesAboard', 'ParentsOrChildrenAboard']
numeric = ['Age', 'Fare']

inputs = {}
encoded_features = []

#Each category gets a layer
for name in categorical:
    vocab = df_train[name].fillna("").astype(str).unique()

    #Keras input layer with each feature being a string
    input_layer = k.Input(shape=(1,), dtype=tf.string, name=name)
    inputs[name] = input_layer

    #String lookup to numerical, one hot seems to be an output mode
    lookup_layer = k.layers.StringLookup(
        vocabulary = vocab,
        output_mode = 'one_hot',
        name = f'{name}_lookup'
    )

    encoded = lookup_layer(input_layer)
    encoded_features.append(encoded)

concatenated = lay.concatenate(encoded_features)
x = lay.Dense(32, activation='relu')(concatenated)
output = lay.Dense(1, activation='sigmoid')(x)

model = k.Model(inputs=inputs, outputs=output)

