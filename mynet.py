import numpy as np

rng = np.random.default_rng()

# HELPER FUNCTIONS

def count_params(model):
    t = 0
    for layer in model:
        if hasattr(layer, "W"): t += layer.W.size
        if hasattr(layer, "B"): t += layer.B.size
    return t

def forward(model, X):
    batch = X
    for layer in model:
        batch = layer.forward(batch)
    return batch

def backward(model, grad):
    out = grad
    for layer in reversed(model):
        out = layer.backward(out)
    return out

# Training function maybe needs a rewrite when adding a sequential class.
def train(model, epochs, batch_size, training_data, training_labels, lossf, optimiser):
    dl = training_data.shape[0]
    history = []
    for epoch in range(epochs):
        shuffled = rng.permutation(dl)
        losses_epoch = []
        for i in range(0, dl, batch_size):
            idx = shuffled[i : i + batch_size]
            batch_X = training_data[idx]
            batch_Y = training_labels[idx]
            probs = forward(model, batch_X)
            loss = lossf.forward(probs, batch_Y)
            grad = lossf.backward()
            backward(model, grad)
            optimiser.step()
            losses_epoch.append(loss)
        history.append((epoch, np.mean(losses_epoch)))
    return history


# NEURAL NET COMPONENTS

# Linear layer made with gaussian distribution. 
class LinearLayer:
    def __init__(self, dim_in, dim_out):
        self.W = rng.standard_normal((dim_in, dim_out)) * np.sqrt(2/dim_in)
        self.B = np.zeros(dim_out)
        self.Value = None

    def forward(self, X):
        self.Value = X
        return X @ self.W + self.B
    # X(batch, dim_in) @ W(dim_in, dim_out) + B(dim_out)
    # So B summs into each batch separately and out becomes Y(batch, dim_out)

    def backward(self, out): # out(batch, dim_out)
        if self.Value is not None:
            self.dW = self.Value.T @ out # X.T @ out
            self.dX = out @ self.W.T # X @ W.T
            self.dB = out.sum(axis=0) # Sum up the rows into columns so each neuron has their own value across the batches.
            return self.dX # We return dX so we can use it with the chain rule later.

# ReLU as activation function
class ReLU:
    def forward(self, X):
        self.Value = X
        return np.maximum(0, X)

    # For ReLU each position where x>0 needs to take value of out
    def backward(self, out):
        return (self.Value > 0) * out

# Softmax layer
class Softmax:
    def forward(self, X):
        e = np.exp(X)
        self.probs = e / e.sum(axis=1, keepdims=True) # Sum up the columns into rows and normalise across the batches.
        return self.probs

    def backward(self, out):
        A = (out - (self.probs * out).sum(axis=1, keepdims=True))
        return self.probs * A

# Cross-entropy loss function.
class CrossEntropy:
    def forward(self, X, Y):
        self.X = X
        self.Y = Y
        self.guesses = X[np.arange(X.shape[0]), Y]
        return (-np.log(self.guesses)).mean()

    def backward(self):
        A = np.zeros_like(self.X)
        A[np.arange(A.shape[0]), self.Y] += - 1 / self.guesses
        return A / self.X.shape[0]

# Optimiser
class SimpleSGD:
    def __init__(self, model, learningRate=0.1):
        self.model = model
        self.lr = learningRate

    def step(self):
        for layer in self.model:
            if hasattr(layer, "W"): layer.W -= self.lr * layer.dW
            if hasattr(layer, "B"): layer.B -= self.lr * layer.dB