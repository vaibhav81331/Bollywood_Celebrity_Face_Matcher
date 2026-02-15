from collections import defaultdict
import os

import torch
import torch.nn.functional as F
from facenet_pytorch import MTCNN, InceptionResnetV1
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision import datasets

DATA_DIR = "celebrities_images"
OUTPUT_PATH = "celebrity_embeddings.pt"
DETECTION_THRESHOLD = 0.90
BATCH_SIZE = 32

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device}")
print(f"PyTorch: {torch.__version__} | CUDA build: {torch.version.cuda}")
if device.type != "cuda":
    print("CUDA not available. Install CUDA-enabled torch wheel for GPU usage.")

mtcnn = MTCNN(
    image_size=160,
    margin=0,
    min_face_size=20,
    thresholds=[0.6, 0.7, 0.7],
    factor=0.709,
    post_process=True,
    device=device,
)
resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)


def collate_fn(batch):
    return batch[0]


if not os.path.isdir(DATA_DIR):
    raise FileNotFoundError(f"Data folder not found: {DATA_DIR}")

dataset = datasets.ImageFolder(DATA_DIR)
dataset.idx_to_class = {idx: name for name, idx in dataset.class_to_idx.items()}
loader = DataLoader(dataset, collate_fn=collate_fn, num_workers=0)

aligned_faces = []
names = []
skipped = 0

print("Building database... this may take a while.")

detect_progress = tqdm(
    loader,
    total=len(dataset),
    desc="Detecting faces",
    unit="img",
    dynamic_ncols=True,
)

for img, label_idx in detect_progress:
    try:
        aligned, prob = mtcnn(img, return_prob=True)
        if aligned is None or prob is None or prob < DETECTION_THRESHOLD:
            skipped += 1
            detect_progress.set_postfix(kept=len(aligned_faces), skipped=skipped)
            continue

        aligned_faces.append(aligned)
        names.append(dataset.idx_to_class[label_idx])
        detect_progress.set_postfix(kept=len(aligned_faces), skipped=skipped)
    except Exception as exc:
        skipped += 1
        print(f"Skipped an image due to error: {exc}")
        detect_progress.set_postfix(kept=len(aligned_faces), skipped=skipped)

if not aligned_faces:
    raise RuntimeError("No usable faces were detected in the dataset.")

aligned_stack = torch.stack(aligned_faces).to(device)

image_embeddings = []
num_batches = (len(aligned_stack) + BATCH_SIZE - 1) // BATCH_SIZE
with torch.no_grad():
    embed_progress = tqdm(
        range(0, len(aligned_stack), BATCH_SIZE),
        total=num_batches,
        desc="Computing embeddings",
        unit="batch",
        dynamic_ncols=True,
    )
    for start_idx in embed_progress:
        batch = aligned_stack[start_idx : start_idx + BATCH_SIZE]
        emb = resnet(batch)
        emb = F.normalize(emb, p=2, dim=1).cpu()
        image_embeddings.append(emb)
        processed = min(start_idx + BATCH_SIZE, len(aligned_stack))
        embed_progress.set_postfix(processed=f"{processed}/{len(aligned_stack)}")

all_embeddings = torch.cat(image_embeddings)

grouped = defaultdict(list)
for emb, name in zip(all_embeddings, names):
    grouped[name].append(emb)

centroid_names = sorted(grouped.keys())
centroid_embeddings = []
sample_counts = {}

for name in centroid_names:
    stack = torch.stack(grouped[name])
    centroid = F.normalize(stack.mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
    centroid_embeddings.append(centroid)
    sample_counts[name] = int(stack.size(0))

payload = {
    "version": 2,
    "embedding_type": "class_centroid",
    "distance_metric": "cosine_similarity",
    "detection_threshold": DETECTION_THRESHOLD,
    "embeddings": torch.stack(centroid_embeddings),
    "names": centroid_names,
    "sample_counts": sample_counts,
}
torch.save(payload, OUTPUT_PATH)

print(
    f"Saved {len(centroid_names)} identities from {len(names)} detected faces "
    f"to '{OUTPUT_PATH}'. Skipped {skipped} images."
)
