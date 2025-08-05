import os
import torch
import numpy as np
from tqdm import tqdm
from torchvision import models, transforms
from PIL import Image
from glob import glob

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Preprocessing pipeline
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # standard input for most CNNs
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],  # ImageNet mean
                         [0.229, 0.224, 0.225])   # ImageNet std
])

def load_model(model_name):
    if model_name == "vgg16":
        model = models.vgg16(pretrained=True).features
        out_dim = 512
    elif model_name == "densenet121":
        model = models.densenet121(pretrained=True).features
        out_dim = 1024
    elif model_name == "inception_v3":
        model = models.inception_v3(pretrained=True, aux_logits=False)
        model = torch.nn.Sequential(*list(model.children())[:-1])
        out_dim = 2048
    else:
        raise ValueError("Unsupported model")

    model.eval().to(device)
    return model, out_dim

def extract_features(model, img_tensor):
    with torch.no_grad():
        img_tensor = img_tensor.unsqueeze(0).to(device)
        features = model(img_tensor)
        if features.ndim == 4:
            features = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1)).squeeze()
        else:
            features = features.squeeze()
    return features.cpu().numpy()

def extract_and_save(input_folder, output_path):
    model_names = ["vgg16", "densenet121", "inception_v3"]
    models_dict = {name: load_model(name) for name in model_names}

    feature_dict = {}

    image_paths = glob(os.path.join(input_folder, "*.png"))
    for img_path in tqdm(image_paths, desc="Extracting features"):
        img = Image.open(img_path).convert("RGB")
        img_tensor = transform(img)

        all_feats = []
        for name in model_names:
            model, _ = models_dict[name]
            feat = extract_features(model, img_tensor)
            all_feats.append(feat)

        # Concatenate all model features
        fused_feat = np.concatenate(all_feats)
        img_id = os.path.splitext(os.path.basename(img_path))[0]
        feature_dict[img_id] = fused_feat

    # Save to .npz format
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez_compressed(output_path, **feature_dict)
    print(f"Saved fused features to {output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/enhanced", help="Folder of enhanced PNG images")
    parser.add_argument("--output", default="features/fused_cnn_features.npz", help="Path to save extracted features")
    args = parser.parse_args()

    extract_and_save(args.input, args.output)
