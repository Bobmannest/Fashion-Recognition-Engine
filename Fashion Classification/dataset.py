from common import tf, k

def load_dataset():
    fashion_mnist = k.datasets.fashion_mnist
    (train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    train_images = train_images / 255
    test_images = test_images / 255

    print('Dataset processing Successful')
    return train_images, train_labels, test_images, test_labels, class_names