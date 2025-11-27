from common import tf, k, np
from color_codes import *
from dataset import train_images, train_labels, test_images, test_labels
from keras_layers import fashion_model

fashion_model.fit(train_images, train_labels, epochs=10)
print('Training Successful\n')

test_loss, test_acc = fashion_model.evaluate(test_images, test_labels, verbose=2)
print('Testing Successful\n')

probability_model = k.Sequential([fashion_model, k.layers.Softmax()])
predictions = probability_model.predict(test_images)

#Outcomes
for num in range(len(predictions)):
    if test_labels[num] == np.argmax(predictions[num]):
        outcome = f'{Colors.SUCCESS}Correct{Colors.END}'
    else:
        outcome = f'{Colors.FAIL}Incorrect{Colors.END}'

    print(str(num) + ") Prediction:", np.argmax(predictions[num]), "| Actual:", test_labels[num], "| Outcome:", outcome)
print("\n")

image_id = 45
prediction_image = test_images[image_id]
#This is only necessary because keras is designed to make predictions based on batches
prediction_image = (np.expand_dims(prediction_image,0))
prediction = probability_model.predict(prediction_image)

if test_labels[image_id] == np.argmax(prediction):
    outcome = f'{Colors.SUCCESS}Correct{Colors.END}'
else:
    outcome = f'{Colors.FAIL}Incorrect{Colors.END}'
print("TEST) Prediction:", np.argmax(prediction), "| Actual:", test_labels[image_id], "| Outcome:", outcome)
