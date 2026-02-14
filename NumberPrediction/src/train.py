import numpy as np
from src.data_loader import load_data
from src.model import MLP
import pickle
import os
import time
from scipy.optimize import minimize

def to_categorical(y, num_classes=10):
    """ 1-hot encodes a tensor """
    return np.eye(num_classes, dtype='uint8')[y]

def train():
    # Load data
    print("Loading data...")
    X_train, X_test, y_train, y_test = load_data()
    
    # One-hot encode targets for training
    y_train_one_hot = to_categorical(y_train)
    
    # Hyperparameters
    hidden_dim = 128
    
    # Initialize model
    print("Initializing MLP model for L-BFGS...")
    model = MLP(input_dim=X_train.shape[1], hidden_dim=hidden_dim, output_dim=10)
    
    # Initial parameters
    initial_params = model.get_params()
    
    print(f"Training with L-BFGS Optimizer (Quasi-Newton)...")
    print(f"Parameters: {len(initial_params)}")
    
    start_time = time.time()
    
    # Callback to print progress
    iteration = 0
    def callback(params):
        nonlocal iteration
        iteration += 1
        if iteration % 10 == 0:
            loss, _ = model.compute_loss_grad(params, X_train, y_train_one_hot)
            # Create a temporary model instance to check accuracy (expensive, so maybe skip)
            # Just print loss for speed
            print(f"Iteration {iteration}: Loss {loss:.6f}")

    # L-BFGS Optimization
    # We pass the flattened function
    # args=(X_train, y_train_one_hot) are passed to compute_loss_grad
    # jac=True means the function returns (loss, gradient)
    res = minimize(
        fun=model.compute_loss_grad,
        x0=initial_params,
        args=(X_train, y_train_one_hot),
        method='L-BFGS-B',
        jac=True,
        callback=callback,
        options={'maxiter': 700, 'disp': True} 
    )
    
    print(f"Optimization finished in {time.time()-start_time:.2f}s")
    print(f"Success: {res.success}")
    print(f"Message: {res.message}")
    
    # Set final parameters
    model.set_params(res.x)

    # Final Evaluation
    print("Final Evaluation...")
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print(f"Train Accuracy: {train_acc * 100:.2f}%")
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    
    # Save model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/mnist_lbfgs_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train()
