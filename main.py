# Import Necessary packages
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image as PILImage
from fastai import *

import torch
import cv2
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import skimage

from skimage.morphology import *
from skimage.feature import blob_dog
from skimage.segmentation import clear_border
from skimage import measure
from statistics import mode, mean
from fastai.vision import *

import paho.mqtt.client as mqtt   # NEW

# MQTT configuration
MQTT_BROKER = "broker.emqx.io"
MQTT_PORT = 1883
MQTT_TOPIC = "floodalert"

# Parameters to adjust
threshold = 150  # Set the threshold value
model = load_learner("./")

# Euclidean Distance between two points
def euclidean_distance(p1, p2):
    dist = np.sum(np.square(p1 - p2))
    return int(dist)


covert_idx_rank = {
    0: 3,
    2: 2,
    1: 1
}

intensity_rank = {
    1: 'Low',
    2: 'Medium',
    3: 'High'
}

# NEW: helper to send MQTT alert
def send_mqtt_alert(payload="1"):
    try:
        client = mqtt.Client()
        client.connect(MQTT_BROKER, MQTT_PORT, 60)
        client.publish(MQTT_TOPIC, payload, qos=1, retain=False)
        client.disconnect()
    except Exception as e:
        print(f"MQTT publish error: {e}")

def sendalert(msg):
    try:
        client = mqtt.Client()
        client.connect(MQTT_BROKER, MQTT_PORT, 60)
        payload = "{\"title\":\"EMERGENCY ALERT\" , \"body\":\"" + msg + "\"}"
        client.publish("cyclonealert", payload , qos=1, retain=False)
        client.disconnect()
    except Exception as e:
        print(f"MQTT publish error: {e}") 


# Cyclone Detection
def detect_cyclone(img):
    st_images = []
    st_caption = []

    input_image = np.array(img)
    img_fastai = Image(pil2tensor(input_image, dtype=np.float32).div_(255))
    pred,idx,outputs = model.predict(img_fastai)

    # Convert the image to Grayscale
    img = img.convert('L')
    img = np.array(img)
    orig = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    st_images.append(img.copy())
    st_caption.append('Grayscale Image')
    
    # Image Thresholding 
    img = img > threshold
    img = np.array(img) * 255
    st_images.append(img.copy())
    st_caption.append('Image Thresholding')
    
    # Morphological operations 
    footprint = disk(2) 
    img = erosion(img, footprint)  # Noise removal
    
    footprint = square(4) 
    img = opening(img, footprint)  # Opening operation on binary image
    
    footprint = square(4) 
    img = closing(img, footprint)  # Closing operation on binary image
    
    footprint = disk(12) 
    img = dilation(img, footprint)  # Dilation operation on binary image
    st_images.append(img.copy())
    st_caption.append('Morphological Operations')
    
    # Clear border region 
    img = clear_border(img)
    img = img.astype(np.uint8) * 255 
    img = np.array(img) * 255
    st_images.append(img.copy())
    st_caption.append('Clear Border regions')
    
    # Blob Detection 
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(img)
    min_area = 100  # Small object removal
    filtered_labels = []
    for label in range(1, num_labels):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            filtered_labels.append(label)
    
    class_label = ""
    sizes = [0]
    # Loop over the connected components and find the center and radius of each component 
    for label in filtered_labels:        
        # Create a binary image containing only the current component 
        component_image = (labels == label).astype('uint8')

        # Find the contours of the component 
        contours, _ = cv2.findContours(component_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        center, size = cv2.minEnclosingCircle(contours[0])
        size = int(size)
        dist = cv2.norm(np.array((int(center[0]), int(center[1]))), np.array([img.shape[0]//2, img.shape[1]//2]))

        # Filter Blobs and draw circle around the cyclone
        if dist <= size:
            # Draw a circle around the component 
            if size < 45:
                class_label = "normal"
                cv2.circle(orig, (int(center[0]), int(center[1])), size, (135, 206, 235), thickness=3, lineType=8, shift=0)
            elif size >= 45 and size <= 75:
                class_label = "moderate"
                cv2.circle(orig, (int(center[0]), int(center[1])), size, (252, 245, 95), thickness=3, lineType=8, shift=0)
            elif size > 75:
                class_label = "severe"
                cv2.circle(orig, (int(center[0]), int(center[1])), size, (255, 87, 51), thickness=4, lineType=8, shift=0)
                
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("Horizontal Position", f"{round(center[0], 2)}")
            col2.metric("Vertical Position", f"{round(center[1], 2)}")
            col3.metric("Size", f"{size}")
            sizes.append(size)
            if class_label == "normal":
                col4.write(f'Size Classification <p><b style="font-size:26px; color:rgb(135, 206, 235);">{class_label}</b></p>', unsafe_allow_html=True)
            elif class_label == "moderate":
                col4.write(f'Size Classification <p><b style="font-size:26px; color:rgb(252, 245, 95);">{class_label}</b></p>', unsafe_allow_html=True)
            else:
                col4.write(f'Size Classification <p><b style="font-size:26px; color:rgb(255, 87, 51);">{class_label}</b></p>', unsafe_allow_html=True)
            col5.metric("Intensity Classification", f"{pred}")
    
    st_images.append(orig.copy())
    st_caption.append('Blob Detection')
    st.image(st_images, st_caption, use_column_width="never", width=350)
    return idx, max(sizes)
    

# Main function
def main():        
    st.title("Flood Detection and Classification")
    st.write('**Step 1:** Choose an image...')
    # Upload Images of .jpg, .jpeg, .png and .bmp formats 
    uploaded_files = st.file_uploader('', type=['jpg', 'jpeg', 'png', 'bmp'], accept_multiple_files=True)

    if uploaded_files:
        st.image([PILImage.open(x) for x in  uploaded_files], caption=[f"Input Image {i+1}" for i in range(len(uploaded_files))] , use_column_width="auto", clamp=True, width=200)

    if st.button('Detect Flood 🔍', key=1):
        if uploaded_files:
            sizes = []
            intensities = []
            for image in uploaded_files:
                image = PILImage.open(image)
                if image is not None:
                    with st.spinner("Detecting..."):
                        intensity, size = detect_cyclone(image)
                        intensities.append(intensity)
                        sizes.append(size)
                else:
                    st.write('Upload an image first!')
                    
            mean_size = round(mean(sizes))
            if mean_size < 45:
                class_label = "Normal"
                sendalert("Flood - Normal")
            elif mean_size >= 45 and mean_size <= 75:
                class_label = "Moderate"
                sendalert("Flood - Moderate")
            else:
                class_label = "Severe"
                # NEW: send MQTT alert when Severe
                send_mqtt_alert("1")
                sendalert("Life-threatening flash floods. Move to higher ground immediately.")

            intensities = [covert_idx_rank[int(x)] for x in intensities]
            st.subheader(
                f'Overall Size Classification:  :blue[{class_label}] '
                f'(Avg. Size: {mean_size}) \t  Overall Intensity Classification:  '
                f':blue[{intensity_rank[(max(intensities))]}]'
            )

if __name__ == '__main__':
    st.set_page_config(page_title="Flood Detection & ML Classification", layout="wide")
    main()
