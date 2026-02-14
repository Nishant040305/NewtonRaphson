import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data():
    """
    Loads MNIST data, normalizes it, and adds a bias term.
    Returns:
        X_train, X_test, y_train, y_test
    """
    print("Loading MNIST data... (this might take a while)")
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    X = mnist.data.astype('float32')
    y = mnist.target.astype('int')

    # Normalize pixel values to be between 0 and 1
    X /= 255.0

    # Split into training and test sets
    # Use a smaller subset for faster training if needed, but here we use full data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Add bias term (column of 1s)
    X_train = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
    X_test = np.hstack([np.ones((X_test.shape[0], 1)), X_test])

    print(f"Data loaded. Training shape: {X_train.shape}, Test shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    load_data()
