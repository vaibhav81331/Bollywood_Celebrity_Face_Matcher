import os
from collections import defaultdict

import streamlit as st
import torch
import torch.nn.functional as F
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image, ImageOps

st.set_page_config(page_title="Bollywood AI", layout="centered")

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DB_PATH = "celebrity_embeddings.pt"
DATASET_DIR = "celebrities_images"


@st.cache_resource
def load_models():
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
    return mtcnn, resnet


def _aggregate_to_class_centroids(embeddings, names):
    grouped_embeddings = defaultdict(list)

    for emb, name in zip(embeddings, names):
        grouped_embeddings[str(name)].append(emb)

    centroid_names = sorted(grouped_embeddings.keys())
    centroid_embeddings = []
    sample_counts = {}

    for name in centroid_names:
        stack = torch.stack(grouped_embeddings[name])
        centroid = F.normalize(stack.mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
        centroid_embeddings.append(centroid)
        sample_counts[name] = int(stack.size(0))

    return torch.stack(centroid_embeddings), centroid_names, sample_counts


@st.cache_resource
def load_database(db_path, db_mtime):
    payload = torch.load(db_path, map_location="cpu")

    if isinstance(payload, dict):
        embeddings = payload.get("embeddings")
        names = payload.get("names")
        sample_counts = payload.get("sample_counts", {})
    elif isinstance(payload, (list, tuple)) and len(payload) == 2:
        embeddings, names = payload
        sample_counts = {}
    else:
        raise ValueError("Invalid database format. Rebuild with build_database.py.")

    if embeddings is None or names is None:
        raise ValueError("Database missing embeddings or names.")

    if not torch.is_tensor(embeddings):
        embeddings = torch.tensor(embeddings)

    embeddings = embeddings.float()
    names = [str(name) for name in names]

    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got shape: {tuple(embeddings.shape)}")
    if embeddings.size(0) != len(names):
        raise ValueError(
            f"Embedding/name count mismatch: {embeddings.size(0)} vs {len(names)}"
        )

    embeddings = F.normalize(embeddings, p=2, dim=1)

    # Legacy databases store one embedding per image, which can bias to a fixed label.
    if len(set(names)) != len(names):
        embeddings, names, sample_counts = _aggregate_to_class_centroids(embeddings, names)

    if not sample_counts:
        sample_counts = {name: 1 for name in names}

    return embeddings, names, sample_counts


mtcnn, resnet = load_models()

if not os.path.exists(DB_PATH):
    st.error("Database not found. Run build_database.py first.")
    st.stop()

try:
    db_mtime = os.path.getmtime(DB_PATH)
    saved_embeddings, saved_names, sample_counts = load_database(DB_PATH, db_mtime)
except Exception as exc:
    st.error(f"Failed to load database: {exc}")
    st.stop()

st.title("Bollywood Doppelganger (PyTorch Edition)")
if device.type != "cuda":
    st.warning(
        "GPU is not being used. Install CUDA-enabled PyTorch to run on NVIDIA GPU."
    )
st.write(
    f"Database loaded with {len(saved_names)} identities "
    f"from {sum(sample_counts.values())} face samples."
)

match_threshold = st.slider(
    "Minimum match confidence (cosine similarity)",
    min_value=0.20,
    max_value=0.95,
    value=0.55,
    step=0.01,
)

option = st.radio("Select Input:", ("Webcam", "Upload"))
image_input = None

if option == "Webcam":
    img_file = st.camera_input("Take a selfie")
    if img_file:
        image_input = Image.open(img_file)
else:
    img_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])
    if img_file:
        image_input = Image.open(img_file)

if image_input is not None:
    image_input = ImageOps.exif_transpose(image_input).convert("RGB")
    st.image(image_input, caption="You", width=300)

    if st.button("Find Match"):
        with st.spinner("Running face match..."):
            img_cropped, detect_prob = mtcnn(image_input, return_prob=True)

            if img_cropped is None:
                st.error("No face detected. Try a clearer, front-facing image.")
                st.stop()

            with torch.no_grad():
                img_embedding = resnet(img_cropped.unsqueeze(0).to(device)).cpu()
                img_embedding = F.normalize(img_embedding, p=2, dim=1).squeeze(0)

            similarities = torch.mv(saved_embeddings, img_embedding)
            top_k = min(5, similarities.numel())
            top_scores, top_indices = torch.topk(similarities, k=top_k)

            best_score = float(top_scores[0].item())
            best_name = saved_names[int(top_indices[0].item())]

            if best_score >= match_threshold:
                st.success(f"Best Match: **{best_name.replace('_', ' ')}**")
            else:
                st.warning(
                    "No reliable match found for this face. "
                    "Try lowering threshold or using a clearer photo."
                )

            st.info(
                f"Best cosine similarity: {best_score:.4f} "
                f"(face detection confidence: {float(detect_prob):.4f})"
            )

            col1, col2 = st.columns(2)
            with col1:
                st.write("You")
                st.image(image_input, width=250)

            with col2:
                st.write(f"Closest: {best_name.replace('_', ' ')}")
                celebrity_folder = os.path.join(DATASET_DIR, best_name)
                if os.path.exists(celebrity_folder):
                    cel_images = sorted(
                        [
                            file_name
                            for file_name in os.listdir(celebrity_folder)
                            if file_name.lower().endswith(("png", "jpg", "jpeg"))
                        ]
                    )
                    if cel_images:
                        st.image(os.path.join(celebrity_folder, cel_images[0]), width=250)
                    else:
                        st.write("(No reference image found)")

            top_rows = []
            for score, idx in zip(top_scores, top_indices):
                celeb_name = saved_names[int(idx.item())]
                top_rows.append(
                    {
                        "Name": celeb_name.replace("_", " "),
                        "Cosine Similarity": f"{float(score.item()):.4f}",
                        "Samples Used": sample_counts.get(celeb_name, 1),
                    }
                )
            st.table(top_rows)
