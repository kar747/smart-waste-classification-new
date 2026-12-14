# Smart Waste Classification Using CNN


## 1. Project Overview

This project focuses on classifying waste images into six categories using Convolutional Neural Networks (CNNs).

The goal is to explore how CNNs can automatically identify different types of waste from images and support smarter

 waste sorting.

This project uses the TrashNet dataset and implements two custom CNN architectures from scratch using PyTorch. Both

 models use newly initialized weights without pretrained models.




### Waste Categories

- Cardboard

- Glass

- Metal

- Paper

- Plastic

- Trash



## 2. Dataset Information

This project uses the [TrashNet dataset](https://github.com/garythung/trashnet).

- **Total Images:** 2,527

- **Image Size:** 64 x 64 pixels

- **Image Format:** RGB

- **Number of Classes:** 6

### Dataset Distribution

| Waste Category | Number of Images |

|---|---:|

| Cardboard | 403 |

| Glass | 501 |

| Metal | 410 |

| Paper | 594 |

| Plastic | 482 |

| Trash | 137 |

| **Total** | **2,527** |


### Data Splitting

The dataset was divided using stratified splitting:

- Training: 1,768 images

- Validation: 379 images

- Testing: 380 images



## 3. CNN Model Architectures

Two custom CNN models were implemented and trained from scratch using PyTorch.

### Model 1: Baseline CNN (2 Convolutional Layers)

- Convolutional Layer 1: 3 input channels to 16 filters

- ReLU activation

- Max Pooling

- Convolutional Layer 2: 16 to 32 filters

- ReLU activation

- Max Pooling

- Flatten layer

- Fully Connected Layer: 8192 to 128

- Output Layer: 128 to 6 classes


### Model 2: Deeper CNN (3 Convolutional Layers)


- Convolutional Layer 1: 3 to 16 filters

- ReLU activation and Max Pooling

- Convolutional Layer 2: 16 to 32 filters

- ReLU activation and Max Pooling

- Convolutional Layer 3: 32 to 64 filters

- ReLU activation and Max Pooling

- Flatten layer

- Fully Connected Layer: 4096 to 128

- Dropout: 0.5

- Output Layer: 128 to 6 classes



### Training Configuration

- Loss Function: Cross-Entropy Loss

- Optimizer: Adam

- Learning Rate: 0.001

- Batch Size: 32

- Epochs: 10

- Weight Initialization: Newly initialized weights

- Pretrained Models: Not used



## 4. Experimental Results

Both CNN models were evaluated using the same test dataset of 380 images.

### Model Comparison

| Metric | Model 1 (2 Conv Layers) | Model 2 (3 Conv Layers) |


|---|---:|---:|

| Test Accuracy | 63.42% | 56.84% |

| Macro-F1 Score | 0.6038 | 0.5511 |

| Test Loss | 1.02 | 1.1206 |



### Results Analysis

Model 1 achieved better overall performance than Model 2.

- Model 1 achieved 63.42% test accuracy.

- Model 1 achieved a Macro-F1 score of 0.6038.

- Model 2 achieved 56.84% test accuracy
.
- Model 2 achieved a Macro-F1 score of 0.5511.

The deeper CNN did not improve classification performance in this experiment. The baseline CNN performed better on 

the test dataset.

Therefore, Model 1 was the better-performing model in this experiment.

## 5. Project Structure



```text

smart-waste-classification-new/
|
|-- data/

|   |-- dataset_info.md
|
|-- models/

|   |-- waste_cnn_model1.pth

|   |-- waste_cnn_model2.pth
|
|-- notebooks/

|   |-- README.md
|
|-- results/

|   |-- model_comparison.csv

|   |-- real_world_prediction.csv
|
|-- src/
|   |-- cnn_components.py

|   |-- dataset.py

|   |-- evaluate.py

|   |-- model_baseline.py

|   |-- model_deeper.py

|   |-- predict.py

|   |-- preprocess.py

|   |-- train.py
|
|-- Smart_Waste_Classification.ipynb


|-- requirements.txt


|-- README.md
```

## 6. Installation and Usage

### Requirements

- Python 3.10 or later


- PyTorch

- NumPy

- Matplotlib

- Scikit-learn

- Pillow

- Torchvision

### Step 1: Clone the Repository

```bash

git clone https://github.com/kar747/smart-waste-classification-new.git


cd smart-waste-classification-new
```

### Step 2: Install Dependencies

```bash

pip install -r requirements.txt
```

### Step 3: Run the Notebook

Open the notebook using Jupyter Notebook or Google Colab:


`Smart_Waste_Classification.ipynb`

### Trained Models

The trained model weights are available in the `models/` directory:

- `waste_cnn_model1.pth`

- `waste_cnn_model2.pth`

### Evaluation Results

The experimental results are available in the `results/` directory.

## 7. Conclusion

This project explored the use of custom Convolutional Neural Networks for waste classification.

Two CNN architectures were implemented and evaluated. The baseline CNN with two convolutional layers achieved 

better results than the deeper CNN in this experiment.

The project provided practical experience with image preprocessing, CNN architecture design, model training,

 evaluation, feature visualization, and real-world image prediction.

## 8. References

1. TrashNet Dataset: https://github.com/garythung/trashnet

2. PyTorch Documentation: https://pytorch.org/docs/stable/index.html

3. NumPy Documentation: https://numpy.org/doc/

