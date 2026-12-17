# Learning-MLP
A learning project that focused on building a simple neural network from scratch with numpy. This was used with the MNIST dataset from https://www.kaggle.com/datasets/hojjatk/mnist-dataset?resource=download.

This was run on Python 3.14.5

## Architecture
The neural network has the following simple architecture:

Input(batch, 784) -> LinearLayer(784, 128) -> ReLU -> LinearLayer(128, 10) -> Softmax -> Cross-entropy
- Uses a simple SGD for optimisation
- 101770 parameters

## How to run
1. Make a folder called dataset
2. Add to the folder the files for train and val splits.
   - train-images.idx3-ubyte, train-labels.idx1-ubyte
   - t10k-images.idx3-ubyte, t10k-labels.idx1-ubyte
3. pip install -r requirements.txt
4. Then you can just run the cells on notebook

## Results
Plot of the training loss.
<img width="567" height="454" alt="image" src="https://github.com/user-attachments/assets/59ad3a75-e18a-48ac-a2fc-1582dd78b581" />

Additionally 0.073 loss was obtained on the val split which seems to be good for this approach. The next major improvement would be adding a convolutional layer to help with the size of first layer's weights.
