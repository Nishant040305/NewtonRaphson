import numpy as np

class MLP:
    def __init__(self, input_dim=785, hidden_dim=128, output_dim=10, learning_rate=0.001):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Initialize weights (Xavier/Glorot)
        limit1 = np.sqrt(6 / (input_dim + hidden_dim))
        self.W1 = np.random.uniform(-limit1, limit1, (input_dim, hidden_dim))
        
        limit2 = np.sqrt(6 / (hidden_dim + output_dim))
        self.W2 = np.random.uniform(-limit2, limit2, (hidden_dim, output_dim))
        
    def relu(self, z):
        return np.maximum(0, z)
    
    def relu_derivative(self, z):
        return (z > 0).astype(float)

    def softmax(self, z):
        shift_z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(shift_z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def forward(self, X):
        # Layer 1
        self.z1 = X @ self.W1
        self.a1 = self.relu(self.z1)
        
        # Layer 2
        self.z2 = self.a1 @ self.W2
        self.a2 = self.softmax(self.z2)
        
        return self.a2

    def compute_loss(self, y_one_hot, output):
        m = y_one_hot.shape[0]
        epsilon = 1e-15
        loss = -np.sum(y_one_hot * np.log(output + epsilon)) / m
        
        # Optional L2 Regularization could be added here
        # reg_lambda = 0.0001
        # reg = (reg_lambda / 2) * (np.sum(self.W1**2) + np.sum(self.W2**2))
        
        return loss

    # --- Methods for SciPy Optimizer (L-BFGS) ---

    def get_params(self):
        """Returns all parameters as a single 1D array."""
        return np.concatenate([self.W1.ravel(), self.W2.ravel()])

    def set_params(self, flat_params):
        """Restores parameters from a single 1D array."""
        # W1 size
        w1_size = self.input_dim * self.hidden_dim
        
        # Slice
        self.W1 = flat_params[:w1_size].reshape((self.input_dim, self.hidden_dim))
        self.W2 = flat_params[w1_size:].reshape((self.hidden_dim, self.output_dim))

    def compute_loss_grad(self, flat_params, X, y_one_hot):
        """
        Computes loss and gradient for the given flat parameters.
        Returns (loss, flat_grad)
        """
        # 1. Update weights with current params
        self.set_params(flat_params)
        
        m = X.shape[0]
        
        # 2. Forward Pass
        output = self.forward(X)
        loss = self.compute_loss(y_one_hot, output)
        
        # 3. Backward Pass
        # Gradient of Loss w.r.t z2 (output logits)
        dz2 = (output - y_one_hot) / m
        
        # Gradient w.r.t W2
        dW2 = self.a1.T @ dz2
        
        # Gradient w.r.t a1
        da1 = dz2 @ self.W2.T
        
        # Gradient w.r.t z1 (backprop through ReLU)
        dz1 = da1 * self.relu_derivative(self.z1)
        
        # Gradient w.r.t W1
        dW1 = X.T @ dz1
        
        # Flatten gradients
        flat_grad = np.concatenate([dW1.ravel(), dW2.ravel()])
        
        # For L-BFGS, gradients must be double precision (float64) usually, 
        # but float32 is often okay. SciPy uses float64 by default.
        return loss, flat_grad.astype(np.float64)

    def predict_proba(self, X):
        return self.forward(X)

    def predict(self, X):
        probas = self.predict_proba(X)
        return np.argmax(probas, axis=1)

    def score(self, X, y):
        y_pred = self.predict(X)
        return np.mean(y_pred == y)
