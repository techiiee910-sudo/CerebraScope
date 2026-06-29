import torch
import timm
import torch.nn as nn
import torchvision.models as models
from sklearn.metrics import classification_report
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

# 1. SETUP DATA (Standard preprocessing used in your training [cite: 1, 4])
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Ensure this points to your actual test data folder [cite: 1]
test_dir = 'data/test' 
test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
class_names = ['glioma', 'meningioma', 'no_tumor', 'pituitary']

# 2. DEFINE THE RESNET18 ARCHITECTURE (Matches your saved weights )
def get_resnet18_model():
    """Reconstructs ResNet18 with the specific 512-unit head."""
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential( # type: ignore
        nn.Linear(512, 512), 
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512, 4)
    )
    return model

# 3. EVALUATION FUNCTION
def get_metrics(model, model_path, name):
    print(f"\n--- Results for {name} ---")
    if not os.path.exists(model_path):
        print(f"❌ Error: {model_path} not found.")
        return
        
    try:
        # Load the weights into the model [cite: 1, 4]
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        model.eval()
        
        y_true, y_pred = [], []
        with torch.no_grad():
            for imgs, labels in test_loader:
                outputs = model(imgs)
                y_pred.extend(torch.argmax(outputs, 1).tolist())
                y_true.extend(labels.tolist())
        
        # Generates Precision, Recall, and F1-Score for the paper [cite: 2, 7]
        print(classification_report(y_true, y_pred, target_names=class_names))
    except Exception as e:
        print(f"❌ Error loading {name}: {e}")

# 4. RUN FOR BEST PERFORMING MODELS
if __name__ == "__main__":
    # EfficientNet-b0: Current SOTA for your project (95.15% Acc) [cite: 2, 4]
    eff_model = timm.create_model('efficientnet_b0', num_classes=4)
    get_metrics(eff_model, 'models/best_efficientnet.pt', "EfficientNet-b0")

    # ResNet18: Baseline transfer learning model (85% Acc) 
    res_model = get_resnet18_model()
    get_metrics(res_model, 'models/best_model.pt', "ResNet18")