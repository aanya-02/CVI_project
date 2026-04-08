import torch
import torchvision
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os

device = torch.device("cpu")

# Load model
model = torchvision.models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

# Hooks
gradients = []
activations = []

def forward_hook(module, input, output):
    activations.append(output)

def backward_hook(module, grad_in, grad_out):
    gradients.append(grad_out[0])

# Register hooks
model.layer4.register_forward_hook(forward_hook)
model.layer4.register_backward_hook(backward_hook)

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

# Pick few images
folder = "dataset/val/ulcer"
images = os.listdir(folder)[:3]

for idx, img_name in enumerate(images):

    gradients.clear()
    activations.clear()

    img_path = os.path.join(folder, img_name)
    img = Image.open(img_path).convert("RGB")

    input_img = transform(img).unsqueeze(0)

    output = model(input_img)
    pred_class = output.argmax()

    model.zero_grad()
    output[0, pred_class].backward()

    grads = gradients[0].detach().numpy()[0]
    acts = activations[0].detach().numpy()[0]

    weights = np.mean(grads, axis=(1,2))

    cam = np.zeros(acts.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * acts[i]

    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)

    cam = np.array(Image.fromarray(cam).resize((224,224)))

    img_np = np.array(img.resize((224,224)))

    # 🔥 Overlay using matplotlib only
    plt.figure()
    plt.imshow(img_np)
    plt.imshow(cam, cmap='jet', alpha=0.5)
    plt.title(f"Grad-CAM {idx+1}")
    plt.axis('off')

    plt.savefig(f"gradcam_{idx+1}.png")
    plt.close()

print("Grad-CAM images saved!")