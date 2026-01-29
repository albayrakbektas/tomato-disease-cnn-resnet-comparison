from pathlib import Path
import random
import shutil

# === Parametreler ===
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

# === Path'ler ===
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw" / "train"
PROC_DIR = BASE_DIR / "data" / "processed"

TRAIN_DIR = PROC_DIR / "train"
VAL_DIR = PROC_DIR / "val"
TEST_DIR = PROC_DIR / "test"

print("BASE_DIR:", BASE_DIR)
print("RAW_DIR :", RAW_DIR)
print("PROC_DIR:", PROC_DIR)

random.seed(RANDOM_SEED)

# Hedef klasörleri oluştur
for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    split_dir.mkdir(parents=True, exist_ok=True)

# Tüm sınıf klasörlerini al (raw/train altındaki klasörler)
class_dirs = sorted([d for d in RAW_DIR.iterdir() if d.is_dir()])
class_names = [d.name for d in class_dirs]

print("\nClasses found:")
for name in class_names:
    print(" -", name)

def split_and_copy_class(class_dir: Path):
    """Belirli bir sınıfa ait görüntüleri train/val/test'e böl ve kopyala."""
    class_name = class_dir.name

    # Bu sınıfa ait tüm dosyalar
    image_paths = [p for p in class_dir.iterdir() if p.is_file()]
    n_total = len(image_paths)

    if n_total == 0:
        print(f"[WARN] No images found for class '{class_name}'")
        return

    # Karıştır
    random.shuffle(image_paths)

    # Split sayıları
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)
    n_test = n_total - n_train - n_val  # kalan

    train_paths = image_paths[:n_train]
    val_paths = image_paths[n_train:n_train + n_val]
    test_paths = image_paths[n_train + n_val:]

    assert len(train_paths) + len(val_paths) + len(test_paths) == n_total

    # Hedef klasörler (sınıf bazlı alt klasörler)
    train_class_dir = TRAIN_DIR / class_name
    val_class_dir = VAL_DIR / class_name
    test_class_dir = TEST_DIR / class_name

    train_class_dir.mkdir(parents=True, exist_ok=True)
    val_class_dir.mkdir(parents=True, exist_ok=True)
    test_class_dir.mkdir(parents=True, exist_ok=True)

    # Kopyalama fonksiyonu
    def copy_list(paths, dst_dir: Path):
        for src in paths:
            dst = dst_dir / src.name
            shutil.copy2(src, dst)

    print(f"\nClass '{class_name}': total={n_total}, "
          f"train={len(train_paths)}, val={len(val_paths)}, test={len(test_paths)}")

    copy_list(train_paths, train_class_dir)
    copy_list(val_paths, val_class_dir)
    copy_list(test_paths, test_class_dir)

# Tüm sınıflar için uygula
for class_dir in class_dirs:
    split_and_copy_class(class_dir)

print("\nDone. Processed data saved under:", PROC_DIR)
