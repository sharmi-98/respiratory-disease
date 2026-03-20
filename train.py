from app import train_model
from tensorflow.keras.models import save_model
import os

ml_directory = "C:/Users/aksha/Desktop/classification"
model = train_model(ml_directory)
model.save("trained_model.h5")
print("Training finished and model saved to trained_model.h5")