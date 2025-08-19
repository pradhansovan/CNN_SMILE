import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image

# Define model architecture (same as training)
def build_model():

    model = nn.Sequential()

    model.add_module('conv1', nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1))
    model.add_module('relu1', nn.ReLU())        
    model.add_module('pool1', nn.MaxPool2d(kernel_size=2))  
    model.add_module('dropout1', nn.Dropout(p=0.5)) 

    model.add_module('conv2', nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1))
    model.add_module('relu2', nn.ReLU())        
    model.add_module('pool2', nn.MaxPool2d(kernel_size=2))   
    model.add_module('dropout2', nn.Dropout(p=0.5)) 

    model.add_module('conv3', nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1))
    model.add_module('relu3', nn.ReLU())        
    model.add_module('pool3', nn.MaxPool2d(kernel_size=2))   

    model.add_module('conv4', nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1))
    model.add_module('relu4', nn.ReLU()) 
    model.add_module('pool4', nn.AvgPool2d(kernel_size=8)) 
    model.add_module('flatten', nn.Flatten()) 
    model.add_module('fc', nn.Linear(256, 1)) 
    model.add_module('sigmoid', nn.Sigmoid()) 



    return model

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model()
model.load_state_dict(torch.load("models/celeba_cnn.pth", map_location=device))
model.to(device)
model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((64, 64)),  # match your training input size
    transforms.ToTensor(),
])

# # Streamlit app
# st.title("😊 Smile Detection App")

# uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "png", "jpeg"])

# if uploaded_file is not None:
#     image = Image.open(uploaded_file).convert("RGB")
#     st.image(image, caption="Uploaded Image", use_container_width=True)

#     img_tensor = transform(image).unsqueeze(0).to(device)

#     with torch.no_grad():
#         output = model(img_tensor).item()
#         prediction = "Smiling 😃" if output > 0.5 else "Not Smiling 😐"

#     st.subheader(f"Prediction: {prediction}")
# Streamlit app
st.title("😊 Smile Detection App")

uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)[:, 0]  # shape [1]
        smile_prob = output.item() * 100  # convert to percentage

    prediction = "Smiling 😃" if smile_prob > 50 else "Not Smiling 😐"

    st.subheader(f"Prediction: {prediction}")
    st.write(f"**Smile Probability:** {smile_prob:.2f}%")
