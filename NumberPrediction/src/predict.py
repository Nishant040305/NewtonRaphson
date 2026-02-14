import numpy as np
import pickle
import sys
from PIL import Image

def load_model(model_path='models/mnist_lbfgs_model.pkl'):
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model

def preprocess_image(image_path):
    """
    Load image, convert to grayscale, resize to 28x28, flatten, and normalize.
    """
    img = Image.open(image_path).convert('L')
    img = img.resize((28, 28))
    img_array = np.array(img)
    
    # Invert colors if needed (MNIST is white on black background)
    # Usually real world images are black digit on white paper.
    # We should invert if the mean pixel value is high (white background)
    if img_array.mean() > 128:
        img_array = 255 - img_array

    # Center the image using center of mass (CRITICAL for matching MNIST)
    from src.utils import center_image
    img_array = center_image(img_array)
        
    # Flatten
    img_flat = img_array.reshape(1, -1)
    
    # Normalize
    img_flat = img_flat.astype('float32') / 255.0
    
    # Add bias term
    img_flat = np.hstack([np.ones((1, 1)), img_flat])
    
    return img_flat

def predict(image_path):
    try:
        model = load_model()
    except FileNotFoundError:
        print("Model file not found. Please train the model first.")
        return

    X = preprocess_image(image_path)
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    
    print(f"Predicted Digit: {prediction}")
    print("Probabilities:")
    for i, prob in enumerate(probabilities):
        print(f"Digit {i}: {prob:.4f}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <path_to_image>")
    else:
        predict(sys.argv[1])
