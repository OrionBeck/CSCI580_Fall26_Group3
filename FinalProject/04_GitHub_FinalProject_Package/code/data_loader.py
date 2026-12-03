from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
BASE = ROOT if (ROOT / "digits").exists() else ROOT.parent
DIGITS_DIR = BASE / "digits"
DATA_DIR = BASE.parent / "data"


# Task 3: [0, 255] -> [0, 1] -> [-1, 1]
def get_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,), inplace=False),
    ])


def enhance_digit(gray_arr):
    arr = np.asarray(gray_arr, dtype=np.float32)

    # somebody drew black ink on a white background (group 8), flip it before the model panics
    border = np.concatenate([arr[0, :], arr[-1, :], arr[1:-1, 0], arr[1:-1, -1]])
    if np.median(border) > 127.0 or arr.mean() > 127.0:
        arr = 255.0 - arr

    # kill off-black background haze and stretch faint pencil strokes back to 255
    bg = float(np.percentile(arr, 10))
    arr = np.clip(arr - bg, 0.0, 255.0)
    peak = float(arr.max())
    if peak > 5.0:
        arr = arr * (255.0 / peak)

    # 35 looks like a magic number because it is. lower than this grabs random edge fuzz.
    ys, xs = np.where(arr > 35.0)
    if len(ys) == 0:
        return arr.astype(np.uint8)

    # MNIST digits live inside a 20x20 box centered in the 28x28 frame.
    # raw MS Paint drawings definitely do not, so do it ourselves.
    crop = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    crop_img = Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8), mode="L")
    fitted_img = crop_img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    fitted = np.asarray(fitted_img, dtype=np.float32)

    # 1px brush strokes basically evaporate after bicubic resize, puff them up if barely anything survived
    if (fitted > 80.0).sum() < 36:
        dilated = np.asarray(fitted_img.filter(ImageFilter.MaxFilter(3)), dtype=np.float32)
        fitted = np.clip(0.65 * dilated + 0.35 * fitted, 0.0, 255.0)

    if fitted.max() > 5.0:
        fitted = fitted * (255.0 / float(fitted.max()))

    canvas = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = fitted

    # center by pixel mass, not bounding box, otherwise '1' and '7' end up parked weirdly
    total = float(canvas.sum())
    if total > 0.0:
        gy, gx = np.indices((28, 28), dtype=np.float32)
        cy = float((gy * canvas).sum() / total)
        cx = float((gx * canvas).sum() / total)

        ink_y, ink_x = np.where(canvas > 25.0)
        dy = int(round(13.5 - cy))
        dx = int(round(13.5 - cx))
        # clamp shift so we don't shove parts of the digit off the 28x28 cliff
        dy = max(-int(ink_y.min()), min(27 - int(ink_y.max()), dy))
        dx = max(-int(ink_x.min()), min(27 - int(ink_x.max()), dx))

        shifted = np.zeros_like(canvas)
        y0, y1 = max(0, -dy), min(28, 28 - dy)
        x0, x1 = max(0, -dx), min(28, 28 - dx)
        shifted[y0 + dy : y1 + dy, x0 + dx : x1 + dx] = canvas[y0:y1, x0:x1]
        canvas = shifted

    return np.clip(np.round(canvas), 0, 255).astype(np.uint8)


def load_png(path, enhance=False):
    im = Image.open(path)
    # flatten RGBA onto black first, otherwise transparent background turns into mystery RGB values
    if im.mode == "RGBA":
        bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
        im = Image.alpha_composite(bg, im).convert("L")
    elif im.mode != "L":
        im = im.convert("L")

    # spec said 28x28. we got 117x117 and 24x24 anyway. trust nothing.
    if im.size != (28, 28):
        im = im.resize((28, 28), Image.Resampling.BICUBIC)

    arr = np.asarray(im, dtype=np.uint8)
    if enhance:
        arr = enhance_digit(arr)
    return arr


# Task 2: read <label>-<groupID>-<memberID>.png into numpy arrays
def ProjectDataLoader(digits_dir=None, return_groups=False, enhance=False):
    folder = DIGITS_DIR if digits_dir is None else Path(digits_dir)
    images, labels, groups, members, filenames = [], [], [], [], []

    for path in sorted(folder.glob("*.png")):
        parts = path.stem.split("-")
        # skip anything named weird so one typo doesn't nuke the whole run
        if len(parts) != 3 or not all(p.isdigit() for p in parts):
            continue
        digit, group_id, member_id = int(parts[0]), int(parts[1]), int(parts[2])
        if not (0 <= digit <= 9):
            continue

        images.append(load_png(path, enhance=enhance))
        labels.append(digit)
        groups.append(group_id)
        members.append(member_id)
        filenames.append(path.name)

    images_np = np.stack(images, axis=0).astype(np.uint8)
    labels_np = np.asarray(labels, dtype=np.int64)

    if return_groups:
        return (
            images_np,
            labels_np,
            np.asarray(groups, dtype=np.int64),
            np.asarray(members, dtype=np.int64),
            filenames,
        )
    return images_np, labels_np


class ClassDigitsDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = get_transform() if transform is None else transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = Image.fromarray(self.images[idx], mode="L")
        return self.transform(img), int(self.labels[idx])


def get_mnist_loaders(batch_size=64, val_size=10000, seed=42):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tf = get_transform()
    full_train = datasets.MNIST(str(DATA_DIR), download=True, train=True, transform=tf)
    testset = datasets.MNIST(str(DATA_DIR), download=True, train=False, transform=tf)

    gen = torch.Generator().manual_seed(seed)
    trainset, valset = random_split(full_train, [len(full_train) - val_size, val_size], generator=gen)

    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(valset, batch_size=256, shuffle=False)
    testloader = DataLoader(testset, batch_size=256, shuffle=False)
    return trainloader, valloader, testloader


if __name__ == "__main__":
    imgs, lbls, grps, _, _ = ProjectDataLoader(return_groups=True, enhance=False)
    imgs_aligned, _ = ProjectDataLoader(enhance=True)
    print(f"Loaded {len(imgs)} PNGs from {len(np.unique(grps))} groups")
    print(f"Raw shape:     {imgs.shape}, dtype={imgs.dtype}, range=[{imgs.min()}, {imgs.max()}]")
    print(f"Aligned shape: {imgs_aligned.shape}, dtype={imgs_aligned.dtype}, range=[{imgs_aligned.min()}, {imgs_aligned.max()}]")

    ds = ClassDigitsDataset(imgs_aligned, lbls)
    x0, y0 = ds[0]
    print(f"Sample tensor: shape={tuple(x0.shape)}, range=[{x0.min():.2f}, {x0.max():.2f}], label={y0}")
