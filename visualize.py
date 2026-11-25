import json
import modal
import torch
import torch.nn as nn
import os
import subprocess
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

#AI used to generate starter code , for graphing mainly
MODEL_NAME = "vit_base_patch14_dinov2.lvd142m"
SHORT_MODEL_NAME = "dinov2"
BUCKET = "jasper-wildlife"
VERSION = "full_free_fine_generalized_run_splitfix"
APP_NAME = f"viz_{SHORT_MODEL_NAME}_v{str(VERSION)}"
PRODUCT_NAME = "dino_v2_cropped_full_free_fine_generalized_run_splitfix"
NOTHING = 21
NUM_CLASSES = 35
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
        'matplotlib',
        'numpy'
    )
)

app = modal.App(name=APP_NAME, image=app_image)
model_volume = modal.Volume.from_name("wildlife-model-storage", create_if_missing=True)
cropped_volume = modal.Volume.from_name("cropped-images-storage", create_if_missing=False)
viz_volume = modal.Volume.from_name("visualization-storage", create_if_missing=True)

print('check1')

@app.function(
    gpu="L40S",
    volumes={
        "/models": model_volume,
        "/data": cropped_volume,
        "/viz": viz_volume,
    })
def visualize_features(
    image_filenames: list[str],
    mode: str = "patch_pca",   
    top_k_pca: int = 3,
    folder_name: str = ''
):
    print('in the function')
    import timm, numpy as np, torch
    from sklearn.decomposition import PCA
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import os
    print('imports done')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0, img_size=224)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = {k: v for k, v in checkpoint["model_state"].items() if not k.startswith("head")}
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    print('model loaded')
    data_config = timm.data.resolve_model_data_config(model=model, args={"img_size": 224})
    transforms = timm.data.create_transform(**data_config, is_training=False)

    patch_tokens = []
    raw_images   = []
    print('check2')
    with torch.no_grad():
        for fname in image_filenames:
            path = f"/data/cropped-images-storage/{fname}"
            img = Image.open(path).convert("RGB")
            raw_images.append(img.resize((224, 224)))
            x = transforms(img).unsqueeze(0).to(device)

            feats = model.forward_features(x)        
            patch_tokens.append(feats[:, 1:, :].squeeze(0).cpu().float().numpy())

    patch_tokens = np.stack(patch_tokens)  
    N, P, D = patch_tokens.shape
    h = w = int(P ** 0.5)                

    pca = PCA(n_components=top_k_pca)
    projected = pca.fit_transform(patch_tokens.reshape(-1, D)) 
    projected = projected.reshape(N, P, top_k_pca)             

    os.makedirs("/viz", exist_ok=True)
    os.makedirs(f"/viz/{folder_name}", exist_ok=True)
    saved_paths = []

    component_colors = np.array([
        mcolors.hsv_to_rgb([i / top_k_pca, 0.9, 1.0])
        for i in range(top_k_pca)
    ])  # (top_k_pca, 3)

    for i, fname in enumerate(image_filenames):
        stem = os.path.basename(fname).split(".")[0]
        out_path = f"/viz/{folder_name}/patch_pca_{stem}.png"

        proj = projected[i]

        proj_pos = np.maximum(proj, 0) 

        comp_max = proj_pos.max(axis=0, keepdims=True) + 1e-8
        proj_norm = proj_pos / comp_max   

        rgb_map = proj_norm @ component_colors 

        alpha = proj_norm.max(axis=1)     

        rgb_grid   = rgb_map.reshape(h, w, 3)
        alpha_grid = alpha.reshape(h, w)

        def upscale(arr, out_h=224, out_w=224, mode=Image.NEAREST):
            if arr.ndim == 2:
                return np.array(Image.fromarray(arr.astype(np.float32)).resize(
                    (out_w, out_h), mode)) 
            # 3-channel
            ch = [np.array(Image.fromarray(arr[:, :, c].astype(np.float32)).resize(
                    (out_w, out_h), mode)) for c in range(arr.shape[2])]
            return np.stack(ch, axis=-1)

        rgb_up   = upscale(rgb_grid)       
        alpha_up = upscale(alpha_grid)     

        fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))

        axes[0].imshow(raw_images[i])
        axes[0].axis("off")
        axes[0].set_title("original", fontsize=9)

        axes[1].imshow(raw_images[i])
        overlay = np.dstack([np.clip(rgb_up, 0, 1), alpha_up]) 
        axes[1].imshow(overlay, alpha=0.65)
        axes[1].axis("off")
        axes[1].set_title(f"PCA heatmap ({top_k_pca} components)", fontsize=9)

        legend_patches = [
            plt.Rectangle((0, 0), 1, 1, fc=component_colors[c], label=f"comp {c}")
            for c in range(top_k_pca)
        ]
        axes[1].legend(
            handles=legend_patches,
            loc="lower right",
            fontsize=7,
            framealpha=0.6,
            handlelength=1.0,
            handleheight=0.8,
        )

        fig.suptitle(stem[:30], fontsize=9, y=1.01)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)
        print(f"Saved {out_path}")

    viz_volume.commit()
    return saved_paths
