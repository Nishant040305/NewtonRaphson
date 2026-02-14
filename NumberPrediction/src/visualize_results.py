import numpy as np
import matplotlib.pyplot as plt
from src.data_loader import load_data
from src.model import MLP
import pickle
import sys

def visualize_performance(model_path='models/mnist_lbfgs_model.pkl', num_samples=20):
    # Load data
    print("Loading data...")
    _, X_test, _, y_test = load_data()
    
    # Load model
    print(f"Loading model from {model_path}...")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    # Select random samples
    indices = np.random.choice(len(X_test), num_samples, replace=False)
    X_sample = X_test[indices]
    y_sample = y_test[indices]
    
    # Predict
    # NOTE: MLP.predict expects (N, 785) input. X_test is already (N, 785).
    # SoftmaxRegression.predict also expected (N, 785).
    y_pred = model.predict(X_sample)
    
    # Plot
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    axes = axes.ravel()
    
    for i in range(num_samples):
        # Reshape to 28x28 (remove bias term first)
        img = X_sample[i, 1:].reshape(28, 28)
        
        ax = axes[i]
        ax.imshow(img, cmap='gray')
        
        # Color title green if correct, red if wrong
        color = 'green' if y_pred[i] == y_sample[i] else 'red'
        ax.set_title(f"True: {y_sample[i]} | Pred: {y_pred[i]}", color=color)
        ax.axis('off')
        
    plt.tight_layout()
    output_file = 'results_lbfgs.png'
    plt.savefig(output_file)
    print(f"Visualization saved to {output_file}")

if __name__ == "__main__":
    visualize_performance()
