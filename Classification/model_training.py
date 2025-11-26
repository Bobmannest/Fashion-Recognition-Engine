from common import tf, k, np
from dataset import train_images, train_labels, test_images, test_labels
from keras_layers import fashion_model

class Bcolors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    SUCCESS = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    END = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

fashion_model.fit(train_images, train_labels, epochs=10)
print('Training Successful\n')

test_loss, test_acc = fashion_model.evaluate(test_images, test_labels, verbose=2)
print('Testing Successful\n')

probability_model = k.Sequential([fashion_model, k.layers.Softmax()])
predictions = probability_model.predict(test_images)

#Outcomes
for num in range(len(predictions)):
    if test_labels[num] == np.argmax(predictions[num]):
        outcome = f'{Bcolors.SUCCESS}Correct{Bcolors.END}'
    else:
        outcome = f'{Bcolors.FAIL}Incorrect{Bcolors.END}'

    print(str(num) + ") Prediction:", np.argmax(predictions[num]), "| Actual:", test_labels[num], "| Outcome:", outcome)