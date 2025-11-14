# pyright: reportMissingImports=false

import tkinter as tk
import PIL
from PIL import Image, ImageDraw, ImageOps
import numpy as np
import os

model_path = "mnist_model.h5"
if not os.path.exists(model_path):
    print("Model not found.")
    model = None
else:
    from tensorflow.keras.models import load_model
    model = load_model(model_path)

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Handwritten Digit Recognizer")
        self.geometry("400x400")
        self.canvas = tk.Canvas(self, width=280, height=280, bg="white")
        self.canvas.pack(pady=10)

        self.button_frame = tk.Frame(self)
        self.button_frame.pack()

        tk.Button(self.button_frame, text="Predict", command=self.predict).grid(row=0, column=0, padx=10)
        tk.Button(self.button_frame, text="Clear", command=self.clear).grid(row=0, column=1, padx=10)

        self.result_label = tk.Label(self, text="", font=("Arial", 16))
        self.result_label.pack(pady=10)

        self.image = PIL.Image.new("L", (280, 280), 255)
        self.draw = ImageDraw.Draw(self.image)

        self.canvas.bind("<B1-Motion>", self.paint)

    def paint(self, event):
        x, y = event.x, event.y
        self.canvas.create_oval(x-8, y-8, x+8, y+8, fill="black")
        self.draw.ellipse((x-8, y-8, x+8, y+8), fill=0)

    def clear(self):
        self.canvas.delete("all")
        self.image = PIL.Image.new("L", (280, 280), 255)
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text="")

    def predict(self):
        if model is None:
            self.result_label.config(text="Model not loaded")
            return
        try:
            img = self.image.resize((28, 28))
            img = ImageOps.invert(img)
            img = np.array(img) / 255.0
            img = img.reshape(1, 28, 28, 1)
            prediction = model.predict(img, verbose=0)
            digit = np.argmax(prediction)
            self.result_label.config(text=f"Predicted Digit: {digit}")
        except Exception as e:
            self.result_label.config(text=f"Error: {str(e)}")

if __name__ == "__main__":
    app = App()
    app.mainloop()