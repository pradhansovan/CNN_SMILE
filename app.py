import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image

# Define model architecture (same as training)
def build_model():

    model = nn.Sequential()

    # First conv block
    model.add_module('conv1', nn.Conv2d(3, 32, 3, padding=1))
    model.add_module('bn1', nn.BatchNorm2d(32))
    model.add_module('relu1', nn.ReLU())        
    model.add_module('pool1', nn.MaxPool2d(2))  
    model.add_module('dropout1', nn.Dropout(p=0.25))   
    
    # Second conv block
    model.add_module('conv2', nn.Conv2d(32, 64, 3, padding=1))
    model.add_module('bn2', nn.BatchNorm2d(64))
    model.add_module('relu2', nn.ReLU())        
    model.add_module('pool2', nn.MaxPool2d(2))   
    model.add_module('dropout2', nn.Dropout(p=0.35))   
    
    # Third conv block
    model.add_module('conv3', nn.Conv2d(64, 128, 3, padding=1))
    model.add_module('bn3', nn.BatchNorm2d(128))
    model.add_module('relu3', nn.ReLU())        
    model.add_module('pool3', nn.MaxPool2d(2))   
    model.add_module('dropout3', nn.Dropout(p=0.4))    
    
    # Fourth conv block
    model.add_module('conv4', nn.Conv2d(128, 256, 3, padding=1))
    model.add_module('bn4', nn.BatchNorm2d(256))
    model.add_module('relu4', nn.ReLU()) 
    model.add_module('pool4', nn.MaxPool2d(2))   
    model.add_module('dropout4', nn.Dropout(p=0.5))    
    
    # Flatten before fully connected layers
    model.add_module('flatten', nn.Flatten()) 
    
    # Fully connected layers
    model.add_module('fc1', nn.Linear(256*4*4, 512))  
    model.add_module('bn_fc1', nn.BatchNorm1d(512))
    model.add_module('relu_fc1', nn.ReLU())
    model.add_module('dropout_fc1', nn.Dropout(p=0.5))
    
    model.add_module('fc2', nn.Linear(512, 128))
    model.add_module('bn_fc2', nn.BatchNorm1d(128))
    model.add_module('relu_fc2', nn.ReLU())
    model.add_module('dropout_fc2', nn.Dropout(p=0.5))
    
    model.add_module('fc_out', nn.Linear(128, 1)) 
    model.add_module('sigmoid', nn.Sigmoid()) 

 


    return model

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model()
model.load_state_dict(torch.load("models/celeba-cnn(with_batchnorm).pth", map_location=device))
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
