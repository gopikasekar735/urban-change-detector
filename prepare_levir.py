import os
import glob
import zipfile
import cv2
import numpy as np

base = os.path.expanduser(r"~\.cache\kagglehub\datasets\mdrifaturrahman33\levir-cd")
archives = glob.glob(os.path.join(base, "*.archive"))
if not archives:
    raise SystemExit("1.archive not found. Re-run the kagglehub download once.")
archive = archives[0]
print("Using:", archive)

N_PAIRS = 5

with zipfile.ZipFile(archive) as zf:
    # Index files as {split: {folder: {filename: zip_path}}}
    index = {}
    for name in zf.namelist():
        if name.endswith("/"):
            continue
        parts = name.replace("\\", "/").split("/")
        if len(parts) < 3:
            continue
        folder = parts[-2].lower()
        split = parts[-3].lower()
        if folder in ("a", "b", "label"):
            index.setdefault(split, {}).setdefault(folder, {})[parts[-1]] = name

    print("Splits found:", {k: {f: len(v) for f, v in d.items()} for k, d in index.items()})

    split = "test" if "test" in index else next(iter(index), None)
    if split is None:
        raise SystemExit("No A/B/label folders found in the archive.")

    d = index[split]
    common = sorted(set(d.get("a", {})) & set(d.get("b", {})) & set(d.get("label", {})))
    print(f"Using split '{split}', {len(common)} complete pairs")

    os.makedirs("samples", exist_ok=True)

    def read_img(path, flag):
        data = np.frombuffer(zf.read(path), np.uint8)
        return cv2.imdecode(data, flag)

    for i, fname in enumerate(common[:N_PAIRS], start=1):
        before = read_img(d["a"][fname], cv2.IMREAD_COLOR)
        after = read_img(d["b"][fname], cv2.IMREAD_COLOR)
        label = read_img(d["label"][fname], cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(f"samples/pair{i}_before.jpg", before)
        cv2.imwrite(f"samples/pair{i}_after.jpg", after)
        cv2.imwrite(f"samples/pair{i}_label.png", label)
        print("Saved pair", i, "from", fname)