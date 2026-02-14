import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import Image, ImageDraw
import pickle
from src.predict import preprocess_image # We might need to adapt this or copy logic

class DigitPredictorApp:
    def __init__(self, root, model_path='models/mnist_lbfgs_model.pkl'):
        self.root = root
        self.root.title("Newton-Raphson MNIST Predictor")
        
        # Load model
        try:
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            print("Model loaded successfully.")
        except FileNotFoundError:
            print("Model not found!")
            self.model = None

        # Layout
        self.main_frame = ttk.Frame(root, padding="10")
        self.main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Drawing Canvas
        self.canvas_size = 280
        self.canvas = tk.Canvas(self.main_frame, width=self.canvas_size, height=self.canvas_size, bg='black', cursor="cross")
        self.canvas.grid(row=0, column=0, rowspan=11, padx=10, pady=10)
        
        # Drawing state
        self.last_x = None
        self.last_y = None
        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.stop_draw)
        
        # Image for model input (draw on this invisible PIL image too)
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        self.draw_obj = ImageDraw.Draw(self.image)
        
        # Prediction Display
        self.pred_label = ttk.Label(self.main_frame, text="Prediction: ?", font=("Helvetica", 24, "bold"))
        self.pred_label.grid(row=0, column=1, columnspan=2, pady=10)
        
        # Probability Bars (The "Multiple Blocks")
        self.bars = []
        self.labels = []
        for i in range(10):
            # Digit label
            lbl = ttk.Label(self.main_frame, text=f"{i}:", font=("Helvetica", 12))
            lbl.grid(row=i+1, column=1, sticky=tk.E, padx=5)
            
            # Progress bar for probability
            bar = ttk.Progressbar(self.main_frame, orient=tk.HORIZONTAL, length=200, mode='determinate')
            bar.grid(row=i+1, column=2, padx=5, pady=2)
            self.bars.append(bar)
            
            # Percentage label
            pct_lbl = ttk.Label(self.main_frame, text="0.0%", width=6)
            pct_lbl.grid(row=i+1, column=3, sticky=tk.W)
            self.labels.append(pct_lbl)
            
        # Buttons
        self.btn_frame = ttk.Frame(self.main_frame)
        self.btn_frame.grid(row=12, column=0, columnspan=4, pady=10)
        
        ttk.Button(self.btn_frame, text="Clear", command=self.clear_canvas).pack(side=tk.LEFT, padx=5)
        ttk.Button(self.btn_frame, text="Predict", command=self.predict).pack(side=tk.LEFT, padx=5)
    
    def start_draw(self, event):
        self.last_x = event.x
        self.last_y = event.y

    def draw(self, event):
        x, y = event.x, event.y
        if self.last_x and self.last_y:
            # Draw on canvas
            # Thickness 20 to simulate thick brush
            self.canvas.create_line(self.last_x, self.last_y, x, y, width=20, fill='white', capstyle=tk.ROUND, smooth=tk.TRUE)
            # Draw on PIL image
            self.draw_obj.line([self.last_x, self.last_y, x, y], fill=255, width=20, joint='curve')
        
        self.last_x = x
        self.last_y = y
        
        # Real-time prediction (optional, can be slow)
        # self.predict()

    def stop_draw(self, event):
        self.last_x = None
        self.last_y = None
        self.predict() # Predict on release

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        self.draw_obj = ImageDraw.Draw(self.image)
        self.pred_label.config(text="Prediction: ?")
        for bar, lbl in zip(self.bars, self.labels):
            bar['value'] = 0
            lbl.config(text="0.0%")

    def predict(self):
        if not self.model:
            return
            
        # Resize and preprocess
        img_resized = self.image.resize((28, 28))
        img_array = np.array(img_resized)
        
        # Center the image (Critial for GUI accuracy)
        from src.utils import center_image
        img_array = center_image(img_array)
        
        # Flatten and normalize
        img_flat = img_array.reshape(1, -1).astype('float32') / 255.0
        
        # Add bias
        img_flat = np.hstack([np.ones((1, 1)), img_flat])
        
        # Predict
        probs = self.model.predict_proba(img_flat)[0]
        prediction = np.argmax(probs)
        
        # Update UI
        self.pred_label.config(text=f"Prediction: {prediction}")
        
        for i, prob in enumerate(probs):
            self.bars[i]['value'] = prob * 100
            self.labels[i].config(text=f"{prob*100:.1f}%")

if __name__ == "__main__":
    root = tk.Tk()
    app = DigitPredictorApp(root)
    root.mainloop()
