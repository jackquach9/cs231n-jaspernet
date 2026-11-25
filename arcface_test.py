import json
import modal
import torch
import torch.nn as nn
import os
import subprocess
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

#AI was used to help integrate arcface into Jack's starter he gave me
#also for helpful printouts
MODEL_NAME = "vit_base_patch14_dinov2.lvd142m" # official huggingface/timms name for the model
SHORT_MODEL_NAME = "dinov2" # our code name for the model to keep things clear
BUCKET = "jasper-wildlife" # don't change
VERSION = "full_free_fine_arcface_pipeline_run" # additional information
APP_NAME = f"TEST_{SHORT_MODEL_NAME}_v{str(VERSION)}" # to see different runs in Modal
PRODUCT_NAME = "dino_v2_cropped_full_free_fine_arcface_pipeline_run" # this specifies our model weights, change if you want to restart training
NOTHING = 21 
NUM_CLASSES = 35
print('modified5')

metrics_path = f"/models/{PRODUCT_NAME}_history.json"
checkpoint_path = f"/models/{PRODUCT_NAME}_wildlife.pth"

app_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.0.0",
        "torchvision",
        "timm>=0.9.0",
        "datasets",            
        "Pillow",
        "torchmetrics",
        "scikit-learn",
        "pytorch-metric-learning"

    )
)

app = modal.App(name=APP_NAME, image=app_image)
model_volume = modal.Volume.from_name("wildlife-model-storage", create_if_missing=True)
cropped_volume = modal.Volume.from_name("cropped-images-storage", create_if_missing=False)

class CroppedWildlifeDataset(torch.utils.data.Dataset):
    def __init__(self, HF_split_data, split_name="test", transform=None):
        self.data = HF_split_data
        self.split_name = split_name
        self.transform = transform
        
        self.nones = [i for i, item in enumerate(self.data) if item["label"] == NOTHING]
        self.none_idx = self.nones[0] if self.nones else 0

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        local_path = f"/data/cropped-images-storage/{item['filename']}"
        
        try:
            img = Image.open(local_path)
            img.load() 
        except Exception:
            print(f"Error loading preprocessed image at index {idx} ({local_path}). Returning 'none' image instead.")
            if idx == self.none_idx:
                print("Error loading the 'none' image. Returning a blank image instead.")
                return torch.zeros(3, 224, 224), self.data[idx]["label"]
            return self.__getitem__(self.none_idx)
            
        if self.transform:
            img = self.transform(img)
            
        return img, item["label"]

@app.function(
    gpu="L40S", 
    cpu=8,
    timeout=3600,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={
        "/models": model_volume,
        "/data": cropped_volume
    }
)
def test(dataset_dict, batch_size=64, test=False):
    import timm
    import numpy as np
    import torch.nn.functional as F
    from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score, top_k_accuracy_score
    from pytorch_metric_learning import losses
    arcface_loss = losses.ArcFaceLoss(
        num_classes= NUM_CLASSES, 
        embedding_size=768, 
        margin=0.3, 
        scale=30
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}")
    
    # Extract the test split from the incoming full dataset dictionary
    split = "test" if test else "validation"
    if split in dataset_dict:
        test_split = dataset_dict[split]
    else:
        raise KeyError(f"The provided dataset_dict does not contain a '{split}' split.")
    # 1. Initialize and load model
    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0, img_size=224)
    if os.path.exists(checkpoint_path):
        print(f"Loading weights from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        print("Loss State keys:", checkpoint["loss_state"].keys())
        model.load_state_dict(checkpoint["model_state"])
        epoch_evaluated = checkpoint.get("epoch", "unknown")
        print(f"Loaded checkpoint from epoch {epoch_evaluated}")
        if "loss_state" in checkpoint:
            arcface_loss.load_state_dict(checkpoint["loss_state"])
            print("ArcFace loss weights loaded successfully!")
            
        # optimizer.load_state_dict(checkpoint["optimizer_state"])
    else:
        raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}. Train the model first.")
        
    model = model.to(device)
    arcface_loss.to(device).eval()
    model.eval()

    data_config = timm.data.resolve_model_data_config(model=model, args={'img_size': 224})
    test_transforms = timm.data.create_transform(**data_config, is_training=False)
    test_dataset = CroppedWildlifeDataset(test_split, split_name="test", transform=test_transforms)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=8)

    all_logits = []
    all_preds = []
    all_labels = []
    
    print("Gathering test predictions...")
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f"{split.capitalize()} Split"):
            images = images.to(device)
            
            embeddings = model(images)
            
            outputs = arcface_loss.get_logits(embeddings.float())
            
            probs = F.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_logits.extend(probs.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_score = np.array(all_logits) 
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))
 
    top5_acc = float(top_k_accuracy_score(y_true, y_score, k=5, labels=list(range(NUM_CLASSES))))
    
    report_dict = classification_report(
        y_true, 
        y_pred, 
        output_dict=True, 
        labels=list(range(NUM_CLASSES)), 
        zero_division=0
    )
    
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    test_results = {
        "top_1_accuracy": report_dict["accuracy"], 
        "top_5_accuracy": top5_acc,
        "balanced_accuracy": balanced_acc,
        "macro_avg": {
            "precision": report_dict["macro avg"]["precision"],
            "recall": report_dict["macro avg"]["recall"],
            "f1-score": report_dict["macro avg"]["f1-score"]
        },
        "per_class": {},
        "confusion_matrix": cm.tolist() 
    }

    for class_id in range(NUM_CLASSES):
        str_id = str(class_id)
        if str_id in report_dict:
            test_results["per_class"][str_id] = {
                "precision": report_dict[str_id]["precision"],
                "recall": report_dict[str_id]["recall"],
                "f1-score": report_dict[str_id]["f1-score"],
                "support": int(report_dict[str_id]["support"])
            }

    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics_history = json.load(f)
    else:
        metrics_history = {}

    metrics_history["test_split_evaluation"] = test_results

    with open(metrics_path, "w") as f:
        json.dump(metrics_history, f, indent=4)
    
    model_volume.commit() 
    #ai used for printouts
    print(f"\n================ TEST SPLIT SUMMARY ================")
    print(f"Top-1 Accuracy:    {report_dict['accuracy']:.4f}")
    print(f"Top-5 Accuracy:    {top5_acc:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"Macro Precision:   {report_dict['macro avg']['precision']:.4f}")
    print(f"Macro Recall:      {report_dict['macro avg']['recall']:.4f}")
    print(f"Macro F1-Score:    {report_dict['macro avg']['f1-score']:.4f}")
    print(f"====================================================\n")

    return f"Test metrics appended successfully to {metrics_path}"

@app.function(
    gpu="L40S", 
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={
        "/models": model_volume,
        "/data": cropped_volume
    }
)
def predict(image_filenames: list[str], top_k: int = 5):
    import timm
    import torch.nn.functional as F
    from pytorch_metric_learning import losses
    arcface_loss = losses.ArcFaceLoss(
      num_classes= NUM_CLASSES, 
      embedding_size=768, 
      margin=0.3, 
      scale=30
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0, img_size=224)
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint["model_state"])
        if "loss_state" in checkpoint:
            arcface_loss.load_state_dict(checkpoint["loss_state"])
            print("ArcFace loss weights loaded successfully!")
    else:
        raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}")
        
    model = model.to(device)
    model.eval()
    arcface_loss.to(device).eval()

    data_config = timm.data.resolve_model_data_config(model=model, args={'img_size': 224})
    transforms = timm.data.create_transform(**data_config, is_training=False)

    results = []

    print("\n================ STARTING PREDICTIONS ================")

    with torch.no_grad():
        for filename in image_filenames:
            local_path = f"/data/cropped-images-storage/{filename}"
            if not os.path.exists(local_path):
                print(f"\nFile: {filename}")
                print("  Error: File not found")
                results.append({"filename": filename, "error": "File not found"})
                continue
                
            try:
                img = Image.open(local_path).convert("RGB")
                input_tensor = transforms(img).unsqueeze(0).to(device)
                
                embeddings = model(input_tensor)
                
                outputs = arcface_loss.get_logits(embeddings.float())
                
                probs = F.softmax(outputs, dim=1).squeeze(0)
                
                top_probs, top_indices = torch.topk(probs, k=top_k)
                
                distributions = [
                    {"class_id": int(idx), "probability": float(prob)}
                    for prob, idx in zip(top_probs, top_indices)
                ]
                
                print(f"\nFile: {filename}")
                print(f"  Predicted Class: {int(top_indices[0])} (Confidence: {float(top_probs[0]):.4f})")
                print("  Probability Distribution:")
                for dist in distributions:
                    print(f"     Class {dist['class_id']:2d}: {dist['probability']:.4f}")

                results.append({
                    "filename": filename,
                    "predicted_class": int(top_indices[0]),
                    "confidence": float(top_probs[0]),
                    "top_distribution": distributions
                })
            except Exception as e:
                print(f"\nFile: {filename}")
                print(f"  Error: {str(e)}")
                results.append({"filename": filename, "error": str(e)})

    print("\n================  FINISHED PREDICTIONS ================")
    return results