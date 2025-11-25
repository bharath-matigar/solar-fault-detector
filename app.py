import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

# ⚠️ NEW IMPORT: We need 'gdown' to download the large file from Google Drive
import gdown 

st.set_page_config(page_title="Solar AI Inspector", page_icon="☀️")

# 1. Load the trained model (MODIFIED FOR GOOGLE DRIVE)
@st.cache_resource
def load_model():
    # -------------------------------------------------------------------
    # ⚠️ 1. PASTE YOUR UNIQUE GOOGLE DRIVE FILE ID HERE ⚠️
    FILE_ID = "1q7ixgGxib0Ar_YQUx0ULc-ih5ZQbeKgZ" 
    # -------------------------------------------------------------------
    
    # Define the output path and the download URL
    model_path = "solar_model.h5"
    url = f"https://drive.google.com/uc?id={FILE_ID}"
    
    # 2. Use gdown to download the file from Google Drive
    # The Streamlit server will download this file before the app starts.
    try:
        st.write("Downloading model from Google Drive...")
        gdown.download(url, model_path, quiet=False)
        st.write("Download complete.")
    except Exception as e:
        st.error(f"Error downloading model: {e}")
        return None # Return None if download fails

    # 3. Load the model from the temporary downloaded path
    model = tf.keras.models.load_model(model_path)
    return model

# Check if model loaded successfully before proceeding
model = load_model()
if model is None:
    st.stop() # Stop the script if the model failed to load

# 2. Define the classes EXACTLY as they appear in your dataset folder
class_names = ['Bird-drop', 'Clean', 'Dusty', 'Electrical-damage', 'Physical-Damage', 'Snow-Covered']

st.title("☀️ Solar Panel Fault Detector")
st.write("Upload an image to detect: **Bird Drops, Dust, Physical Damage, Electrical Damage, or Snow.**")

# 3. File Upload
file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

def import_and_predict(image_data, model):
    size = (180, 180)    
    image = ImageOps.fit(image_data, size, Image.Resampling.LANCZOS)
    img = np.asarray(image)
    img = img / 255.0
    img_reshape = np.expand_dims(img, axis=0)
    prediction = model.predict(img_reshape)
    return prediction

if file is None:
    st.text("Please upload an image file")
else:
    image = Image.open(file)
    st.image(image, use_column_width=True)
    
    if st.button("Analyze Panel"):
        predictions = import_and_predict(image, model)
        score = tf.nn.softmax(predictions[0])
        predicted_class = class_names[np.argmax(predictions)]
        confidence = 100 * np.max(score)
        
        st.subheader(f"Result: {predicted_class}")
        st.write(f"Confidence: {confidence:.2f}%")
        
        if predicted_class == "Clean":
            st.success("✅ Panel is Healthy!")
        else:
            st.error(f"⚠️ Fault Detected: {predicted_class}")
            st.info("Recommendation: Schedule maintenance check.")