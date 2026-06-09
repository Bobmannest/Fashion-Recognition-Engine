from dataset import load_dataset
from keras_layers import build_fashion_model
from model_training import train_and_evaluate

#Run this file to execute the full pipeline (training and evaluating the fashion model)
train_images, train_labels, test_images, test_labels, class_names = load_dataset()
fashion_model = build_fashion_model()
train_and_evaluate(fashion_model, train_images, train_labels, test_images, test_labels, class_names)