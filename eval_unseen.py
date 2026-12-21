from pathlib import Path
import shutil
import yaml
from ultralytics import YOLO

# === EDIT THESE TWO PATHS ONLY ===
WINNER_WEIGHTS = Path(
    r"C:\Users\Olivares\Downloads\philippine_traffic_sign_image_prototype\runs_finetune\yolov8n_merged_5class_optB\weights\best.pt"
)  # Swap folder to yolov8n_merged_5class_v2_adamw_w0 if w0 wins S03

UNSEEN_EXPORT_DIR = Path(
    r"C:\Users\Olivares\Downloads\philippine_traffic_sign_image_prototype\unseen_test"
)  # Unzipped Roboflow YOLOv8 export folder (contains data.yaml)

OUT_PROJECT = Path(
    r"C:\Users\Olivares\Downloads\philippine_traffic_sign_image_prototype\runs_finetune"
)
# =================================


def normalize_name(name: str) -> str:
    return name.strip().upper().replace(" ", "_").replace("-", "_")


def load_yaml_names(yaml_path: Path) -> dict[int, str]:
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    return {int(k): str(v) for k, v in names.items()}


def gather_image_label_pairs(export_dir: Path) -> list[tuple[Path, Path]]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    pairs = []
    found_sub = False
    for sub in ["test", "valid", "train"]:
        img_dir = export_dir / sub / "images"
        lbl_dir = export_dir / sub / "labels"
        if img_dir.is_dir() and lbl_dir.is_dir():
            found_sub = True
            imgs = [
                p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in exts
            ]
            print(f"  Found {len(imgs)} images in {sub}/images")
            for p in imgs:
                pairs.append((p, lbl_dir / f"{p.stem}.txt"))
    if (
        not found_sub
        and (export_dir / "images").is_dir()
        and (export_dir / "labels").is_dir()
    ):
        img_dir = export_dir / "images"
        lbl_dir = export_dir / "labels"
        imgs = [
            p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in exts
        ]
        print(f"  Found {len(imgs)} images in images/")
        for p in imgs:
            pairs.append((p, lbl_dir / f"{p.stem}.txt"))
    if not pairs:
        raise FileNotFoundError(f"No images/labels folders found in {export_dir}")
    return pairs


def main():
    model = YOLO(str(WINNER_WEIGHTS))
    model_names = {int(k): str(v) for k, v in model.names.items()}
    model_norm_to_id = {normalize_name(v): k for k, v in model_names.items()}
    print("Model classes (target order):", model_names)

    src_yaml = UNSEEN_EXPORT_DIR / "data.yaml"
    if not src_yaml.is_file():
        raise FileNotFoundError(f"Missing data.yaml inside {UNSEEN_EXPORT_DIR}")
    unseen_names = load_yaml_names(src_yaml)
    print("Unseen export classes:", unseen_names)

    id_map = {}
    for old_id, old_name in unseen_names.items():
        key = normalize_name(old_name)
        if key not in model_norm_to_id:
            raise ValueError(
                f"Class '{old_name}' (id {old_id}) not in model classes: {model_names}"
            )
        id_map[old_id] = model_norm_to_id[key]
    print("ID remap (unseen -> model):", id_map)

    pairs = gather_image_label_pairs(UNSEEN_EXPORT_DIR)

    # Copy to a clean staging folder (leaves original Roboflow export untouched)
    clean_dir = UNSEEN_EXPORT_DIR.parent / "_s_unseen_eval_ready"
    if clean_dir.exists():
        shutil.rmtree(clean_dir)
    dst_img = clean_dir / "images"
    dst_lbl = clean_dir / "labels"
    dst_img.mkdir(parents=True)
    dst_lbl.mkdir(parents=True)

    empty_count = 0
    seen_ids = set()
    used_names = set()
    for img_path, src_txt in pairs:
        dst_name = img_path.name
        if dst_name in used_names:
            dst_name = f"{img_path.parent.parent.name}_{img_path.name}"
        used_names.add(dst_name)
        dst_stem = Path(dst_name).stem

        shutil.copy2(img_path, dst_img / dst_name)
        dst_txt = dst_lbl / f"{dst_stem}.txt"
        if not src_txt.is_file() or not src_txt.read_text(encoding="utf-8").strip():
            dst_txt.write_text("", encoding="utf-8")
            empty_count += 1
            continue

        new_lines = []
        for line in src_txt.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            new_cls = id_map[int(parts[0])]
            seen_ids.add(new_cls)
            parts[0] = str(new_cls)
            new_lines.append(" ".join(parts))
        dst_txt.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    print(
        f"\nPrepared {len(pairs)} images | {empty_count} empty (clutter negatives) | "
        f"mapped class IDs seen: {sorted(seen_ids)}"
    )
    if len(pairs) < 50:
        print("WARNING: Fewer than 50 images (minimum is 50)!")
    if empty_count < 10:
        print("WARNING: Fewer than 10 empty background-negative frames!")

    merged_imgs = UNSEEN_EXPORT_DIR.parent / "merged_5class" / "images"
    if merged_imgs.is_dir():
        existing = {p.name for p in merged_imgs.rglob("*") if p.is_file()}
        overlap = sorted(existing & used_names)
        print(f"Filename overlap with merged_5class: {len(overlap)}")
        if overlap:
            print("WARNING overlapping files (first 5):", overlap[:5])

    # Isolated YAML (never modifies merged_5class/data.yaml)
    eval_yaml = clean_dir / "unseen_eval.yaml"
    yaml_cfg = {
        "path": str(clean_dir.resolve()).replace("\\", "/"),
        "train": "images",
        "val": "images",
        "test": "images",
        "nc": len(model_names),
        "names": model_names,
    }
    eval_yaml.write_text(yaml.safe_dump(yaml_cfg, sort_keys=False), encoding="utf-8")

    # 1. Standard benchmark (mAP@50, mAP@50-95, PR curves)
    print("\n=== 1. STANDARD BENCHMARK (conf=0.001) ===")
    m_std = model.val(
        data=str(eval_yaml),
        split="test",
        imgsz=416,
        conf=0.001,
        workers=0,
        plots=True,
        project=str(OUT_PROJECT),
        name="eval_S_UNSEEN_std",
        exist_ok=False,
    )
    print("Per-class mAP@50-95:", m_std.box.maps)

    # 2. Live robot operating gate (matches run_autonomous.py)
    print("\n=== 2. ROBOT OPERATING GATE (conf=0.72, agnostic_nms=True) ===")
    model.val(
        data=str(eval_yaml),
        split="test",
        imgsz=416,
        conf=0.72,
        agnostic_nms=True,
        workers=0,
        plots=True,
        project=str(OUT_PROJECT),
        name="eval_S_UNSEEN_conf72",
        exist_ok=False,
    )


if __name__ == "__main__":
    main()
