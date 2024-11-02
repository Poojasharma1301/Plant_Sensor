import cv2
import os
import numpy as np
import pandas as pd

# Function to extract height and leaf count from an image
def extract_features(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        plant_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(plant_contour)
        height = h
        
        # Assuming that the number of leaves corresponds to the number of contours
        leaf_count = len(contours)
        
        return height, leaf_count
    
    return 0, 0

# Function to determine the stage based on height
def determine_stage(height):
    if height < 500:
        return 'Stage 1'
    elif height < 1000:
        return 'Stage 2'
    else:
        return 'Stage 3'

# Path to the dataset
dataset_path = 'Data'

# List to store the data
data = []

# Iterate over each folder in the dataset
for folder_name in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder_name)
    
    # Check if it is a directory
    if os.path.isdir(folder_path):
        # Iterate over the images in the folder
        for image_name in os.listdir(folder_path):
            image_path = os.path.join(folder_path, image_name)
            height, leaf_count = extract_features(image_path)
            stage = determine_stage(height)
            data.append([image_name, height, leaf_count, stage, folder_name])

# Create a DataFrame
df = pd.DataFrame(data, columns=['ImageName', 'Height', 'LeafCount', 'Stage', 'Label'])

# Save to CSV
df.to_csv('plant_stages.csv', index=False)
