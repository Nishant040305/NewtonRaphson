import numpy as np
from scipy.ndimage import center_of_mass
import math

def center_image(img_array):
    """
    Centers the image based on center of mass.
    Args:
        img_array: 28x28 numpy array (grayscale).
    Returns:
        Centered 28x28 numpy array.
    """
    # Computes the center of mass of the pixels
    cy, cx = center_of_mass(img_array)
    
    if math.isnan(cy) or math.isnan(cx):
        return img_array # Return original if empty
        
    rows, cols = img_array.shape
    shiftx = np.round(cols/2.0-cx).astype(int)
    shifty = np.round(rows/2.0-cy).astype(int)
    
    # Translation matrix logic (or just slicing/padding)
    # We'll use simple array slicing/padding
    M = np.float32([[1, 0, shiftx], [0, 1, shifty]])
    
    # For simple numpy implementation without cv2 (to minimize deps), we shift manually
    centered = np.zeros_like(img_array)
    
    # Source indices
    src_y, src_x = np.indices(img_array.shape)
    
    # Destination indices
    dst_x = src_x + shiftx
    dst_y = src_y + shifty
    
    # Valid mask
    mask = (dst_x >= 0) & (dst_x < cols) & (dst_y >= 0) & (dst_y < rows)
    
    centered[dst_y[mask], dst_x[mask]] = img_array[src_y[mask], src_x[mask]]
    
    return centered
