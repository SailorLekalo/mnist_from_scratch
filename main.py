import math
import numpy as np
import random
from tqdm import tqdm
from tensorflow.keras.datasets import mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data("C:/Users/Haruhifag/PycharmProjects/MLProjects/mnist_from_scratch/ml_cache/datasets/mnist.npz")

x_train = x_train/255.0 #нормализовать веса
x_test = x_test/255.0

class Neuron:
    def __init__(self, inputs: int):
        limit = math.sqrt(2 / inputs)  # n_inputs = 784
        self.weights = [random.uniform(-limit, limit) for _ in range(inputs)]
        self.last_input = None


class Layer:
    def __init__(self, size: int, prev_size: int = 1):
        self.neurons = [Neuron(prev_size) for _ in range(size)]


    def forward(self, prev):
        output = []
        for neuron in self.neurons:
            neuron.last_input = prev
            temp = 0
            for x, w in zip(prev, neuron.weights):
                temp += x*w
            output.append(max(0,temp)) #наружу идёт или 0, или положительное число. Это relu
        return output

    def backward(self, grad_output, lr=0.01):
        grad_input = [0 for _ in range(len(self.neurons[0].weights))]
        for neuron_id, neuron in enumerate(self.neurons):
            for i, x in enumerate(neuron.last_input):
                grad_weight = grad_output[neuron_id]*x
                neuron.weights[i] -= lr*grad_weight
                grad_input[i] += grad_output[neuron_id]*neuron.weights[i]
        return grad_input


class Model:
    def __init__(self, layers: list[Layer]):
        self.layers = layers

    def forward(self, input_list):
        stage_1 = self.layers[0].forward(input_list)
        stage_2 = self.layers[1].forward(stage_1)
        stage_3 = self.layers[2].forward(stage_2)
        return softmax(stage_3)


    def backward(self, prediction, target):
        grad_out = [p - t for p, t in zip(prediction, target)]
        grad_2 = self.layers[2].backward(grad_out, lr=0.01)
        self.layers[1].backward(grad_2, lr=0.01)

    def save_weights(self, path="weights.npz"):
        weights_dict = {}
        for l_idx, layer in enumerate(self.layers):
            for n_idx, neuron in enumerate(layer.neurons):
                weights_dict[f"layer{l_idx}_neuron{n_idx}"] = np.array(neuron.weights)
        np.savez(path, **weights_dict)

    def load_weights(self, path="weights.npz"):
        data = np.load(path)
        for l_idx, layer in enumerate(self.layers):
            for n_idx, neuron in enumerate(layer.neurons):
                neuron.weights = data[f"layer{l_idx}_neuron{n_idx}"].tolist()

def square_to_vector(square: list[list[int]]):
    return [item for row in square for item in row]

def softmax(input_list):
    max_val = max(input_list)  # стабилизация
    exp_values = [math.exp(x - max_val) for x in input_list]
    exp_sum = sum(exp_values)
    return [x / exp_sum for x in exp_values]

mnist_model = Model([
        Layer(784,784),
        Layer(256,784),
        Layer(10, 256)
     ])

num_epochs = 10
num_samples = 1000

def train(mnist_model: Model):
    for epoch in range(1, num_epochs + 1):
        correct_count = 0
        print(f"\nЭпоха {epoch}/{num_epochs}")
        with tqdm(range(num_samples*epoch, num_samples*epoch+num_samples), desc="Обучение", ncols=100, leave=False) as pbar:
            for i in pbar:
                x = x_train[i]
                y_true = y_train[i]

                variances = mnist_model.forward(square_to_vector(x))
                target = [0 if idx != y_true else 1 for idx in range(10)]
                mnist_model.backward(variances, target)

                if np.argmax(variances) == y_true:
                    correct_count += 1
                accuracy = correct_count / (i + 1) * 100
                if accuracy > 99:
                    break
                pbar.set_postfix(accuracy=f"{accuracy:.2f}%")
        print()
        print(f"Точность после эпохи {epoch}: {correct_count / num_samples * 100:.2f}%")
    mnist_model.save_weights()

def load(mnist_model: Model):
    mnist_model.load_weights()

load(mnist_model)

correct_count = 0
with tqdm(range(num_samples), desc="Тестирование", ncols=100, leave=False) as pbar:
    for i in pbar:
        variances = mnist_model.forward(square_to_vector(x_test[i]))
        if np.argmax(variances) == y_test[i]:
            correct_count += 1

accuracy = correct_count / num_samples * 100
print(f"Точность на тесте: {accuracy:.2f}%")