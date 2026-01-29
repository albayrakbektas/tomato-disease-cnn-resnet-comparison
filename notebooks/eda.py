from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

# === Paths ===
# Bu dosya notebooks/eda.py içinde, çalışma dizini proje kökü (tomato-cnn-thesis) olacak şekilde ayarladığımızı varsayıyorum.
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw" / "train"
FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

print("BASE_DIR :", BASE_DIR)
print("DATA_DIR :", DATA_DIR)
print("FIGURES_DIR :", FIGURES_DIR)

# === Class names & image counts ===
class_dirs = sorted([d for d in DATA_DIR.iterdir() if d.is_dir()])
class_names = [d.name for d in class_dirs]

image_counts = []
for d in class_dirs:
    n_images = sum(1 for f in d.glob("*") if f.is_file())
    image_counts.append(n_images)

print("\nClass counts:")
for name, count in zip(class_names, image_counts):
    print(f"{name}: {count}")

# === Bar chart: class distribution ===
x = np.arange(len(class_names))

plt.figure(figsize=(10, 5))
plt.bar(x, image_counts)
plt.xticks(x, class_names, rotation=45, ha="right")
plt.ylabel("Number of images")
plt.title("Class distribution in the tomato leaf disease dataset")
plt.tight_layout()

class_counts_fig = FIGURES_DIR / "eda_class_counts.png"
plt.savefig(class_counts_fig, dpi=300)
print("\nSaved class distribution figure to:", class_counts_fig)
plt.show()

# === Sample grid: one image per class ===
n_classes = len(class_dirs)
n_cols = 5
n_rows = int(np.ceil(n_classes / n_cols))

plt.figure(figsize=(15, 6))

for idx, d in enumerate(class_dirs):
    # Her sınıftan ilk dosyayı örnek al
    sample_image_path = next(d.glob("*"))
    img = Image.open(sample_image_path)

    ax = plt.subplot(n_rows, n_cols, idx + 1)
    ax.imshow(img)
    ax.set_title(d.name, fontsize=8)
    ax.axis("off")

plt.suptitle("Sample images from each tomato leaf class", fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.95])

sample_grid_fig = FIGURES_DIR / "eda_sample_grid.png"
plt.savefig(sample_grid_fig, dpi=300)
print("Saved sample grid figure to:", sample_grid_fig)
plt.show()
