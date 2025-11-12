import os
import shutil

# Please Provide ImageNet File Path
IMAGENET_TRAIN_ROOT = "you_path/Imagenet/train"
IMAGENET_VAL_ROOT ="you_path/Imagenet/val"
TARGET_ROOT = "you_path/Imagenet100"

def copy_files_from_txt(txt_path, source_root, split_name):
    with open(txt_path, 'r') as f:
        lines = f.read().splitlines()

    current_class = ""
    for line in lines:
        if '/' not in line:  # class name
            current_class = line
        else:
            src_path = os.path.join(source_root, line)
            tgt_path = os.path.join(TARGET_ROOT, split_name, line)
            os.makedirs(os.path.dirname(tgt_path), exist_ok=True)
            try:
                shutil.copyfile(src_path, tgt_path)
                print(f"✅ Copied: {line}")
            except Exception as e:
                print(f"❌ Failed to copy {line}: {e}")

copy_files_from_txt("train.txt", IMAGENET_TRAIN_ROOT, "train")
copy_files_from_txt("eval.txt", IMAGENET_VAL_ROOT, "val")
