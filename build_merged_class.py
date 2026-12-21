import os
import random
import shutil
from pathlib import Path
from collections import defaultdict

# ---- UPDATE THIS PATH to your extracted Roboflow v3 YOLOv8 folder ----
ROBOFLOW_EXPORT_DIR = Path(
    r"C:\Users\Olivares\Downloads\philippine_traffic_sign_image_prototype\philippine_traffic_sign_image_prototype\PH Traffic Sign Recognition.v3-robopuff-ph-traffic-signs.yolov8"
)
FILTERED_5CLASS_DIR = Path(
    r"C:\Users\Olivares\Downloads\philippine_traffic_sign_image_prototype\filtered_5class"
)
OUTPUT_DIR = Path(
    r"C:\Users\Olivares\Downloads\philippine_traffic_sign_image_prototype\merged_5class"
)
UNSEEN_OUT_DIR = Path(r"philippine_traffic_sign_image_prototype/unseen-test")

# Master class order locked to filtered_5class (matches midterm_best.pt)
MASTER_NAMES = {
    0: "STOP",
    1: "NO_ENTRY",
    2: "PEDESTRIAN_CROSSING",
    3: "TURN_LEFT",
    4: "TURN_RIGHT",
}

# Roboflow v3 ID -> filtered_5class master ID
RF_TO_MASTER = {
    2: 0,  # STOP
    0: 1,  # NO_ENTRY
    1: 2,  # PEDESTRIAN_CROSSING
    3: 3,  # TURN_LEFT
    4: 4,  # TURN_RIGHT
}

CAP_PER_CLASS = 75
SEED = 42


def make_dirs(root: Path, subsplits=("train", "val", "test")):
    for s in subsplits:
        (root / s / "images").mkdir(parents=True, exist_ok=True)
        (root / s / "labels").mkdir(parents=True, exist_ok=True)


def remap_label_file(src_lbl: Path, dst_lbl: Path, mapping: dict):
    if not src_lbl.exists():
        dst_lbl.write_text("")
        return
    raw = src_lbl.read_text().strip()
    if not raw:
        dst_lbl.write_text("")
        return
    out_lines = []
    for line in raw.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        old_id = int(parts[0])
        if old_id not in mapping:
            continue
        parts[0] = str(mapping[old_id])
        out_lines.append(" ".join(parts))
    dst_lbl.write_text("\n".join(out_lines) + ("\n" if out_lines else ""))


def route_ov2640_export():
    """Routes Roboflow v3 OV2640 images by session prefix (S01/S02/S03/S_UNSEEN)."""
    (UNSEEN_OUT_DIR / "images").mkdir(parents=True, exist_ok=True)
    (UNSEEN_OUT_DIR / "labels").mkdir(parents=True, exist_ok=True)

    counts = defaultdict(int)
    for rf_split in ("train", "valid", "test"):
        img_dir = ROBOFLOW_EXPORT_DIR / rf_split / "images"
        lbl_dir = ROBOFLOW_EXPORT_DIR / rf_split / "labels"
        if not img_dir.exists():
            continue

        for img_path in img_dir.iterdir():
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            name_up = img_path.name.upper()
            lbl_path = lbl_dir / f"{img_path.stem}.txt"

            if "S_UNSEEN" in name_up:
                dst_img = UNSEEN_OUT_DIR / "images" / img_path.name
                dst_lbl = UNSEEN_OUT_DIR / "labels" / f"{img_path.stem}.txt"
                target = "unseen_test"
            elif "S02" in name_up:
                dst_img = OUTPUT_DIR / "val" / "images" / img_path.name
                dst_lbl = OUTPUT_DIR / "val" / "labels" / f"{img_path.stem}.txt"
                target = "val"
            elif "S03" in name_up:
                dst_img = OUTPUT_DIR / "test" / "images" / img_path.name
                dst_lbl = OUTPUT_DIR / "test" / "labels" / f"{img_path.stem}.txt"
                target = "test"
            else:
                # Default: S01 or other train captures
                dst_img = OUTPUT_DIR / "train" / "images" / img_path.name
                dst_lbl = OUTPUT_DIR / "train" / "labels" / f"{img_path.stem}.txt"
                target = "train"

            shutil.copy2(img_path, dst_img)
            remap_label_file(lbl_path, dst_lbl, RF_TO_MASTER)
            counts[target] += 1

    return counts


def add_capped_filtered_train():
    """Samples up to CAP_PER_CLASS images per class from filtered_5class/train."""
    random.seed(SEED)
    img_dir = FILTERED_5CLASS_DIR / "train" / "images"
    lbl_dir = FILTERED_5CLASS_DIR / "train" / "labels"

    by_class = defaultdict(list)
    for img_path in img_dir.iterdir():
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        raw = lbl_path.read_text().strip()
        if not raw:
            continue
        cls_id = int(raw.splitlines()[0].split()[0])
        by_class[cls_id].append(img_path)

    added = 0
    for cls_id in sorted(MASTER_NAMES):
        pool = by_class[cls_id]
        random.shuffle(pool)
        selected = pool[:CAP_PER_CLASS]
        for img_path in selected:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            shutil.copy2(
                img_path, OUTPUT_DIR / "train" / "images" / f"rflegacy_{img_path.name}"
            )
            shutil.copy2(
                lbl_path,
                OUTPUT_DIR / "train" / "labels" / f"rflegacy_{img_path.stem}.txt",
            )
            added += 1
        print(
            f"  Legacy class {cls_id} ({MASTER_NAMES[cls_id]}): copied {len(selected)}/{len(pool)}"
        )
    return added


def write_data_yaml():
    yaml_text = (
        f"path: {OUTPUT_DIR}\n"
        f"train: train/images\n"
        f"val: val/images\n"
        f"test: test/images\n"
        f"nc: 5\n"
        f"names:\n" + "\n".join(f"  {k}: {v}" for k, v in MASTER_NAMES.items()) + "\n"
    )
    (OUTPUT_DIR / "data.yaml").write_text(yaml_text)


def main():
    make_dirs(OUTPUT_DIR)
    print("1. Routing & remapping Roboflow v3 OV2640 export...")
    ov_counts = route_ov2640_export()
    for k, v in sorted(ov_counts.items()):
        print(f"   OV2640 -> {k}: {v} images")

    print(
        f"2. Adding capped legacy filtered_5class/train (cap={CAP_PER_CLASS}/class, seed={SEED})..."
    )
    legacy_added = add_capped_filtered_train()
    print(f"   Total legacy train added: {legacy_added}")

    write_data_yaml()
    print(f"\nDone! data.yaml written to: {OUTPUT_DIR / 'data.yaml'}")


if __name__ == "__main__":
    main()
