from common import tf, k, lay, os
from color_codes import *
import tensorflow_model_optimization as tfmop

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

model = k.models.load_model("models/model.h5")

print('Begin Clustering...')
cluster_weights = tfmop.clustering.keras.cluster_weights
CentroidInitialization = tfmop.clustering.keras.CentroidInitialization

clustered_model = cluster_weights(model, number_of_clusters=16, cluster_centroids_init=CentroidInitialization.LINEAR)

# Specialised learning rate for clustered model
opt = k.optimizers.Adam(learning_rate=1e-5)

clustered_model.compile(
    loss=k.losses.SparseCategoricalCrossentropy(from_logits=True),
    optimizer=opt,
    metrics=['accuracy']
)

clustered_model.summary()