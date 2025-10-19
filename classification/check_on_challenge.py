import os
import shutil
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.io import read_image
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import torch.nn.functional as F


model_path = 'image_classifier.pth'   
data_root = '../../datasets/challenge-dataset/' 
output_root = '../../datasets/classification_check_on_challengedata/'  

# Create output subfolders for each class
for class_id in range(3):
    os.makedirs(os.path.join(output_root, str(class_id)), exist_ok=True)

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_classes = 3
model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(torch.load(model_path))
model = model.cuda()
model.eval()

# Image pre-processing
transform = transforms.Compose([
    transforms.Resize((224, 224)),  
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],  
                         std=[0.229, 0.224, 0.225])
])

def process_image(image_path):
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        predicted_class = output.argmax(dim=1).item()

    # Copy to class folder
    output_path = os.path.join(output_root, str(predicted_class), os.path.basename(image_path))
    shutil.copy(image_path, output_path)

# Walk through all subfolders and process images
for root, dirs, files in os.walk(data_root):
    for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            image_path = os.path.join(root, file)
            process_image(image_path)

print("Classification and copying complete.")
