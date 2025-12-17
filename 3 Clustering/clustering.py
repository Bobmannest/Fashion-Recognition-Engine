from common import tf, k
from training import model
from color_codes import *
import tensorflow_model_optimization as tfmop

print('\nBegin Clustering...')
cluster_weights = tfmop.clustering.k.cluster_weights
CentroidInitialization = tfmop.clustering.k.CentroidInitialization

clustering_params = {'number_of_clusters': 16, 'cluster_centroids_init': CentroidInitialization.LINEAR}
clustered_model = cluster_weights(model, **clustering_params)

# Specialised learning rate for clustered model
opt = k.optimizers.Adam(learning_rate=1e-5)

clustered_model.compile(
    loss=k.losses.SparseCategoricalCrossentropy(from_logits=True),
    optimizer=opt,
    metrics=['accuracy']
)

clustered_model.summary()
