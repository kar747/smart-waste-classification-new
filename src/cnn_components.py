
"""Basic CNN operations implemented using NumPy."""

import numpy as np


def convolution(image, kernel):
    image_height, image_width = image.shape
    kernel_height, kernel_width = kernel.shape

    output_height = image_height - kernel_height + 1
    output_width = image_width - kernel_width + 1

    output = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):
            region = image[
                i:i + kernel_height,
                j:j + kernel_width
            ]
            output[i, j] = np.sum(region * kernel)

    return output


def relu(x):
    return np.maximum(0, x)


def max_pooling(image, pool_size=2):
    height, width = image.shape

    output_height = height // pool_size
    output_width = width // pool_size

    output = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):
            region = image[
                i * pool_size:(i + 1) * pool_size,
                j * pool_size:(j + 1) * pool_size
            ]
            output[i, j] = np.max(region)

    return output


def flatten(image):
    return image.flatten()


def dense(inputs, weights, bias):
    return np.dot(inputs, weights) + bias


def softmax(x):
    exp_values = np.exp(x - np.max(x))
    return exp_values / np.sum(exp_values)


def cross_entropy(probabilities, true_label):
    return -np.log(probabilities[true_label] + 1e-9)
