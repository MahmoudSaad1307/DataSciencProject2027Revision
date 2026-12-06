#!/usr/bin/env python3
"""
Self-contained offline Oral-Defense & Course Revision Portal Generator
for the FCIS Data Science BRISC 2025 Brain MRI Classification Project.

Reads project metadata/figures dynamically from D:\\Tech\\DataScience (or parent dir)
and builds a single-file, offline-ready dark-UI bilingual (EN + Mixed Arabic RTL)
revision portal at study_portal/index.html.

Usage:
    python study_portal/generate_portal.py
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

try:
    from PIL import Image
except ImportError:
    Image = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PORTAL_DIR = Path(__file__).resolve().parent
OUTPUT_HTML = PORTAL_DIR / "index.html"


def load_audit_summary() -> dict[str, Any]:
    audit_path = PROJECT_ROOT / "data" / "audit_summary.json"
    if audit_path.is_file():
        return json.loads(audit_path.read_text(encoding="utf-8"))
    return {
        "total_images": 6000,
        "train_images": 5000,
        "test_images": 1000,
        "corrupt_images": 0,
        "exact_duplicate_extra_files": 50,
        "cross_split_exact_duplicate_groups": 7,
        "near_duplicate_pairs_total": 1349,
        "cross_split_near_duplicate_pairs": 440,
        "train_imbalance_ratio": 1.366,
        "modes": {"RGB": 3134, "L": 2866},
        "unique_resolutions": 183,
    }


def encode_figures() -> list[dict[str, str]]:
    figure_specs = [
        (
            "01_class_distribution.png",
            "Class Distribution by Official Split",
            "Official 5,000 train (glioma 1,147 | meningioma 1,329 | pituitary 1,457 | no_tumor 1,067) vs 1,000 test (254 | 306 | 300 | 140).",
            "توزيع الـ 4 classes في الـ official train (5,000) والـ test (1,000). أقصى imbalance ratio في التدريب 1.366 وده قريب من التوازن.",
        ),
        (
            "02_plane_class_heatmap.png",
            "MRI Plane vs Class Heatmap",
            "Balanced representation across Axial (ax), Coronal (co), and Sagittal (sa) slices for every tumor class — motivating label_plane stratification.",
            "توزيع الـ MRI planes (ax, co, sa) مع كل class؛ ده السبب إننا عملنا stratification على (label + plane) في 02_preprocess.py.",
        ),
        (
            "03_image_dimensions.png",
            "Image Width & Height Distributions",
            "183 unique resolutions spanning width 174–1365 px and height 195–1427 px (4,881 images are 512×512) — proving why deterministic Resize(224, 224) is mandatory.",
            "أحجام الصور متغيرة جداً (183 unique resolution؛ أغلبها 512×512 لكن فيه صور 174×195 لحد 1365×1427)، عشان كده لازم Resize(224×224).",
        ),
        (
            "04_intensity_distribution.png",
            "Normalized Pixel Intensity by Class",
            "Mean normalized grayscale intensity [0, 1] varies subtly by class (glioma ~0.131 vs no_tumor ~0.197), motivating conservative ColorJitter(0.1, 0.1).",
            "توزيع شدة الإضاءة (pixel intensity) مختلف شوية بين الـ classes (مثلاً glioma أغمق شوية ~0.131)، وده بيبرر ليه استخدمنا ColorJitter خفيف 0.1 بس.",
        ),
        (
            "05_sample_images.png",
            "Sample MRI Slices per Class & Plane",
            "4×4 visual audit confirming T1-weighted MRI anatomy across Axial, Coronal, and Sagittal views — proving vertical flips would break anatomy.",
            "عينات حقيقية لكل class عبر الـ 3 planes. واضح إن الدماغ ليها اتجاه تشريحي ثابت فوق/تحت، عشان كده ممنوع RandomVerticalFlip.",
        ),
        (
            "06_duplicate_pairs.png",
            "Cross-Split Near-Duplicate Audit (pHash)",
            "Actual train vs test pairs with perceptual hash Hamming distance d ≤ 4 — direct visual proof of potential cross-split leakage.",
            "أمثلة حقيقية لصور شبه متطابقة (pHash Hamming distance ≤ 4) ظاهرة في الـ train والـ test مع بعض — وده سبب إنشاء test_clean (674 صورة).",
        ),
        (
            "07_augmented_samples.png",
            "Augmented Training Batch Sanity Check",
            "Post-transform denormalized training batch (Rotate ±10°, HFlip 0.5, RandomResizedCrop 0.9–1.0, ColorJitter 0.1) confirming anatomy remains intact.",
            "فحص عملي لـ batch بعد الـ training augmentation وإرجاع الـ normalization للعرض؛ شكل الورم وتشريح المخ واضحين من غير تشويه.",
        ),
    ]
    encoded: list[dict[str, str]] = []
    fig_dir = PROJECT_ROOT / "figures"
    for fname, title, cap_en, cap_ar in figure_specs:
        fpath = fig_dir / fname
        if not fpath.is_file():
            continue
        raw_bytes = fpath.read_bytes()
        mime = "image/png"
        if Image is not None:
            try:
                with Image.open(fpath) as im:
                    im_copy = im.copy()
                    max_w = 1050
                    if im_copy.width > max_w:
                        new_h = int(im_copy.height * (max_w / im_copy.width))
                        im_copy = im_copy.resize((max_w, new_h), Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    im_copy.save(buf, format="WEBP", quality=86, method=4)
                    raw_bytes = buf.getvalue()
                    mime = "image/webp"
            except Exception:
                mime = "image/png"
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        encoded.append(
            {
                "filename": f"figures/{fname}",
                "title": title,
                "caption_en": cap_en,
                "caption_ar": cap_ar,
                "data_uri": f"data:{mime};base64,{b64}",
            }
        )
    return encoded


LABS_DATA: list[dict[str, Any]] = [
    {
        "id": "lab1",
        "num": "Lab 1",
        "source": "Lab 1 Data Science.pdf (36 slides)",
        "title_en": "Deep Learning Foundations, Perceptron Math & Vectorized Forward Pass",
        "title_ar": "أساسيات الـ Deep Learning، معادلات الـ Neuron، والـ Forward Propagation بالـ Matrices",
        "summary_en": (
            "Lab 1 introduces Deep Learning as a hierarchy of representation learning inside ML/AI (Slides 2–3). "
            "Shallow linear classifiers struggle with image variations (position, orientation, lighting), so Deep Neural Networks "
            "stack layers of artificial neurons: Input Layer (feature vector x), Hidden Layers (non-linear activations σ), "
            "and Output Layer (ŷ via softmax). Slides 19–20 define net input z = b + Σ xᵢwᵢ and activation a = f(z), "
            "followed by a concrete sigmoid neuron calculation (Slides 25–28: z = 0.9(2)+0.2(3)+0.3(-1)+0.5 = 2.6 -> σ(2.6) ≈ 0.93). "
            "Slides 31–33 generalize computation to weight matrices W^(l) and stacked mini-batch matrices X (n × d)."
        ),
        "summary_ar": (
            "Lab 1 بيشرح ليه بنحتاج Deep Learning بدل الـ shallow ML models في الصور (Slides 2–3): لأن الـ linear classifiers بتفشل لما مكان الورم أو الإضاءة أو الزاوية تتغير. "
            "الـ Feedforward Neural Network بتتكون من Input Layer و Hidden Layers و Output Layer، وكل Neuron بيحسب net input (z) عن طريق ضرب الـ inputs في الـ weights + bias، وبعدين يطبق activation function عشان يطلع a = f(z) (Slides 19–20). "
            "كمان الـ Lab بيوضح إزاي نحول الحسابات من neuron واحد لـ Matrix multiplication عشان نعالج batch من الصور مرة واحدة (Slides 31–33)."
        ),
        "formulas": [
            {"label": "Single Neuron Net Input (Slide 20)", "expr": "z = b + Σᵢ₌₁ᵐ xᵢ wᵢ ,   a = f(z)"},
            {"label": "Sigmoid & Logistic Link (Slides 22–23)", "expr": "σ(z) = 1 / (1 + e⁻ᶻ)   ∈ (0, 1)"},
            {"label": "Worked Sigmoid Example (Slides 26–27)", "expr": "z = 0.9(2) + 0.2(3) + 0.3(-1) + 0.5 = 2.6  ⇒  σ(2.6) ≈ 0.93"},
            {"label": "Matrix Forward Pass (Slides 32–33)", "expr": "z⁽²⁾ = XW⁽¹⁾,  a⁽²⁾ = σ(z⁽²⁾),  ...,  ŷ = softmax(z⁽⁴⁾)"},
        ],
        "slides": [
            "Slides 2–3: DL vs shallow ML on position, orientation & lighting invariance",
            "Slides 7–12: Feedforward structure & weight matrices W⁽¹⁾, W⁽²⁾, W⁽³⁾",
            "Slides 13–28: Neuron anatomy + numeric sigmoid example (z=2.6 → 0.93)",
            "Slides 21: Sigmoid, tanh, ReLU = max(0,x), Leaky ReLU = max(0.1x, x)",
            "Slides 29–33: Stacking n samples into an (n × d) matrix for vectorized batches",
        ],
        "project_bridge_en": (
            "In our BRISC 2025 project, shallow pixel-level linear models cannot handle 183 image resolutions or tumor shifts across "
            "axial/coronal/sagittal planes. Every nn.Conv2d and nn.Linear layer in src/models/custom_cnn.py and "
            "src/models/pretrained_efficientnet.py executes the exact vectorized affine + activation pipeline (z = Wx + b -> ReLU/SiLU) "
            "over mini-batches of shape (B, 3, 224, 224) (B = 32 in config.py or 16 in 03_train_pretrained.py), producing (B, 4) raw logits."
        ),
        "project_bridge_ar": (
            "في مشروعنا، أي linear model مش هيقدر يميز الورم عبر 3 زوايا تصوير (ax, co, sa) ومقاسات مختلفة. "
            "عشان كده كل layer في src/models/custom_cnn.py (زي Linear(256, 4)) و EfficientNet-B0 بتطبق نفس مبدأ Lab 1: "
            "بتاخد الـ batch كـ Tensor واحد (B, 3, 224, 224) وتنفذ matrix/tensor operations وتطبق ReLU ثم تطلع (B, 4) logits."
        ),
        "mcqs": [
            {
                "q": "In Lab 1 (Slides 26–27), if inputs are x=[0.9, 0.2, 0.3], weights w=[2, 3, -1], and bias b=0.5, what is z and σ(z)?",
                "options": ["z = 2.6, σ(z) ≈ 0.93", "z = 1.8, σ(z) ≈ 0.86", "z = 2.1, σ(z) ≈ 0.89", "z = 3.1, σ(z) ≈ 0.96"],
                "ans": 0,
                "exp_en": "0.9×2 + 0.2×3 + 0.3×(-1) + 0.5 = 1.8 + 0.6 - 0.3 + 0.5 = 2.6; 1/(1+e^-2.6) ≈ 0.93.",
                "exp_ar": "بالتعويض المباشر: 1.8 + 0.6 - 0.3 + 0.5 = 2.6، والـ sigmoid لـ 2.6 تقريباً 0.93.",
            },
            {
                "q": "Why does Lab 1 (Slide 3) state shallow linear classifiers fail on image classification?",
                "options": [
                    "They cannot handle spatial variations in position, orientation, or lighting",
                    "They cannot compute matrix multiplications",
                    "They require softmax instead of sigmoid",
                    "They only work on RGB images, not grayscale",
                ],
                "ans": 0,
                "exp_en": "Linear classifiers operate directly on raw feature positions without hierarchical spatial abstraction.",
                "exp_ar": "الـ shallow models بتفشل لما مكان الجسم أو الإضاءة أو الزاوية تتغير لأنها مش بتبني hierarchical features.",
            },
            {
                "q": "In Lab 1 Slide 33, when stacking n data points each with 3 features before W⁽¹⁾ (3×4), what is the input matrix shape?",
                "options": ["(n × 3)", "(3 × n)", "(n × 4)", "(4 × 3)"],
                "ans": 0,
                "exp_en": "Each row is one sample (length 3), so stacking n samples creates an (n × 3) matrix; XW⁽¹⁾ gives (n × 4).",
                "exp_ar": "كل صف عبارة عن sample بطول 3، فلما نجمع n samples يبقى الشكل (n × 3) ولما يتضرب في W⁽¹⁾ (3×4) يطلع (n × 4).",
            },
        ],
    },
    {
        "id": "lab2",
        "num": "Lab 2",
        "source": "Lab 2 Data Science.pdf (35 slides)",
        "title_en": "Loss vs Cost, Backpropagation, Chain Rule & Non-Linear Activations",
        "title_ar": "الفرق بين الـ Loss والـ Cost، الـ Backpropagation بالـ Chain Rule، ودوال الـ Activation",
        "summary_en": (
            "Lab 2 explains how a neural network learns weights via Forward Propagation + Loss Evaluation + Backpropagation + Gradient Descent (Slides 2–12). "
            "Slide 13 distinguishes a single-record Loss L = (yᵢ - ŷᵢ)² from the dataset-wide Cost C = (1/N)Σ(yᵢ - ŷᵢ)². "
            "Slides 15–25 derive partial derivatives via the Chain Rule (e.g., ∂L/∂w₁ = (∂L/∂e)(∂e/∂ŷ)(∂ŷ/∂w₁) = -2e·area) and update w₁ ← w₁ - α·∂L/∂w₁. "
            "Slides 27–33 contrast Tanh (range [-1,1], zero-centered), ReLU (max(0,z), mitigates vanishing gradient), and Leaky ReLU (max(αz,z), α=0.1 prevents dead neurons)."
        ),
        "summary_ar": (
            "Lab 2 بيشرح دورة التدريب الكاملة: Forward pass -> حساب الـ Loss -> الـ Backpropagation باستخدام الـ Chain Rule عشان نعرف كل weight ساهم قد إيه في الغلطة -> وبعدين Gradient Descent update (Slides 4, 14–22). "
            "كمان بيفرق في Slide 13 بين الـ Loss (لسجل واحد) والـ Cost (متوسط الـ losses على الداتا كلها). "
            "وفي آخر اللاب (Slides 28–33) بيشرح Tanh و ReLU = max(0, z) و Leaky ReLU = max(αz, z) اللي بتحل مشكلة موت الـ neurons لما z < 0."
        ),
        "formulas": [
            {"label": "Single Loss vs Cost (Slide 13)", "expr": "L = (yᵢ - ŷᵢ)² ,    C = (1/N) Σᵢ₌₁ᴺ (yᵢ - ŷᵢ)²"},
            {"label": "Gradient Descent Step (Slide 19)", "expr": "w₁ ← w₁ - lr · (∂L / ∂w₁)"},
            {"label": "Chain Rule Example (Slide 22)", "expr": "∂L/∂w₁ = (∂L/∂e)·(∂e/∂ŷ)·(∂ŷ/∂w₁) = (2e)·(-1)·(area) = -2e·area"},
            {"label": "Tanh / ReLU / Leaky ReLU (Slides 28–33)", "expr": "tanh(z) = (e²ᶻ-1)/(e²ᶻ+1) | ReLU(z)=max(0,z) | LReLU(z)=max(αz,z)"},
        ],
        "slides": [
            "Slides 4–12: 5-step training loop (Predict → Loss → Gradients → Step opposite → Iterate)",
            "Slide 13: Loss (per-sample) vs Cost (mean across training dataset)",
            "Slides 15–25: Chain rule computational graph (house price & z=4x+3y partial derivatives)",
            "Slides 28–33: Hyperbolic Tangent (-1..1), ReLU (0 for z<0), Leaky ReLU (α=0.1)",
        ],
        "project_bridge_en": (
            "In 03_train.py (lines 65–75) and 03_train_pretrained.py (lines 66–80), every training batch executes Lab 2's exact steps: "
            "optimizer.zero_grad(set_to_none=True) -> logits = model(images) -> loss = criterion(logits, labels) -> loss.backward() (PyTorch autograd chain rule) -> optimizer.step(), "
            "while accumulating total_loss += loss.item() * labels.size(0) and dividing by len(loader.dataset) for exact dataset Cost! "
            "CustomCNN uses nn.ReLU(inplace=True) paired with Kaiming Normal initialization (custom_cnn.py:29,54), while EfficientNet-B0 uses SiLU (Swish)."
        ),
        "project_bridge_ar": (
            "السطور 65–75 في 03_train.py و 66–80 في 03_train_pretrained.py هي التطبيق الحرفي لـ Lab 2: بنصفر الـ gradients بـ optimizer.zero_grad(set_to_none=True)، نحسب الـ logits والـ loss، وبعدين loss.backward() تحسب الـ Chain Rule أوتوماتيك، وبعدين optimizer.step() تحدث الأوزان. "
            "ولاحظ إننا بنضرب loss.item() * labels.size(0) ونقسم على len(loader.dataset) عشان نجيب الـ Cost الحقيقي صح حتى لو آخر batch أصغر من 32!"
        ),
        "mcqs": [
            {
                "q": "According to Lab 2 Slide 13, what is the difference between a Loss function and a Cost function?",
                "options": [
                    "Loss measures error for a single record; Cost aggregates/averages error over the whole dataset",
                    "Loss is used for classification; Cost is used only for regression",
                    "Cost has no derivative; Loss uses the chain rule",
                    "They are identical terms for ReLU outputs",
                ],
                "ans": 0,
                "exp_en": "Slide 13 explicitly defines Loss for a single record and Cost as the average of losses over N examples.",
                "exp_ar": "Slide 13 بتفرق بوضوح: الـ Loss لمثال واحد (single record) والـ Cost هو المتوسط على الداتا كلها.",
            },
            {
                "q": "In Lab 2 Slide 24, given x = a² + 7b and z = 4x + 3y, what is ∂z/∂a?",
                "options": ["8a", "4a²", "2a", "28"],
                "ans": 0,
                "exp_en": "By chain rule: ∂z/∂a = (∂z/∂x)(∂x/∂a) = 4 × 2a = 8a.",
                "exp_ar": "بالـ Chain Rule: مشتقة z بالنسبة لـ x هي 4، ومشتقة x بالنسبة لـ a هي 2a، يبقى الناتج 8a.",
            },
            {
                "q": "Why does Leaky ReLU (Slide 32–33) multiply negative inputs by α (e.g., 0.1) instead of 0?",
                "options": [
                    "To keep a small non-zero gradient for z < 0 so neurons do not permanently die",
                    "To force outputs into [0, 1] probabilities",
                    "To double the parameter count of Conv layers",
                    "To eliminate the need for backpropagation",
                ],
                "ans": 0,
                "exp_en": "Standard ReLU has 0 gradient for z < 0; Leaky ReLU preserves slope α so weights can still recover.",
                "exp_ar": "لأن ReLU العادية مشتقتها 0 لو z < 0 فممكن الـ neuron يموت، بينما α بتخلي فيه gradient صغير يحافظ على التعلم.",
            },
        ],
    },
    {
        "id": "lab3",
        "num": "Lab 3",
        "source": "Lab 3.pdf (31 slides) + Lab_3_DS.ipynb",
        "title_en": "Mini-Batch GD, Shuffling, Softmax, Cross-Entropy & Input Scaling",
        "title_ar": "الـ Mini-batch GD والـ Shuffling، الـ Softmax مع Cross-Entropy، وتوحيد مقياس الداتا (Scaling)",
        "summary_en": (
            "Lab 3 covers training mechanics and multiclass classification. Slides 3–8 compare Full-Batch GD (1 step/epoch, slow), "
            "SGD (n steps/epoch, noisy, implicit regularization), and Mini-Batch GD (typical batch sizes 16 or 32 on Slide 5!). "
            "Slides 9 & 17–18 emphasize shuffling after every epoch to prevent cyclical trajectories. "
            "Lab_3_DS.ipynb demonstrates building a 3-layer Sequential Dense net (3→4→4→3 = 16+20+15 = 51 params). "
            "Slides 26–28 introduce One-Hot targets, Softmax probabilities, Categorical Cross-Entropy, and the clean combined gradient (ŷᵢ - yᵢ). "
            "Slides 29–30 cover Min-Max [0,1], [-1,1], and Standardization (x - x̄)/σ."
        ),
        "summary_ar": (
            "Lab 3 بيغطي أهم أساسيات التدريب العملي: الفرق بين Full-batch و SGD و Mini-batch (واللـ Slide 5 بتقول إن أشهر batch sizes هي 16 و 32!). "
            "كمان Slide 9 بتؤكد على أهمية الـ Shuffling بعد كل epoch عشان الموديل مايحفظش ترتيب الباتشات. "
            "في Slides 26–28 بيشرح التصنيف متعدد الفئات: Softmax بيحول الـ logits لاحتمالات مجموعها 1، ومع الـ Categorical Cross-Entropy مشتقته بتطلع بسيطة جداً (ŷᵢ - yᵢ). "
            "وأخيراً Slides 29–30 بتشرح طرق الـ Scaling: [0,1] و [-1,1] والـ Standardization (x - mean)/std."
        ),
        "formulas": [
            {"label": "Mini-Batch Steps per Epoch (Slide 8)", "expr": "steps/epoch = n / batch_size"},
            {"label": "Softmax Activation (Slide 27)", "expr": "softmax(zᵢ) = e^{zᵢ} / Σ_{k=1}^{K} e^{zₖ}"},
            {"label": "Categorical Cross-Entropy & Gradient (Slide 28)", "expr": "C.E. = -Σᵢ yᵢ log(ŷᵢ) ,   ∂C.E./∂zᵢ = ŷᵢ - yᵢ"},
            {"label": "Min-Max [0,1] & Z-Score Standardization (Slides 29–30)", "expr": "x' = (x - x_min)/(x_max - x_min)  |  x' = (x - x̄)/σ"},
        ],
        "slides": [
            "Slides 3–8: Full-batch vs SGD vs Mini-batch (typical batch sizes 16, 32)",
            "Slides 9, 17–18: Epoch definition & shuffling training data every epoch",
            "Lab_3_DS.ipynb: Sequential Dense(4, in=3)→Dense(4)→Dense(3) = 16+20+15 = 51 params",
            "Slides 26–28: One-hot encoding, Softmax, Categorical Cross-Entropy, gradient (ŷᵢ - yᵢ)",
            "Slides 29–30: Scaling to [0,1], [-1,1], and Standardization (x - x̄)/σ",
        ],
        "project_bridge_en": (
            "Four core Lab 3 practices run directly in our project: "
            "(1) Mini-batch sizes from Slide 5: BATCH_SIZE=32 in config.py (CustomCNN) and --batch-size 16 in 03_train_pretrained.py (EfficientNet-B0); "
            "(2) Shuffling from Slide 9: shuffle=True ONLY on loaders['train'], while val/test/test_clean keep shuffle=False (src/data.py:82,89,96,103); "
            "(3) Softmax + Cross-Entropy from Slides 27–28: models return raw 4-class logits (no Softmax in forward) because PyTorch nn.CrossEntropyLoss applies LogSoftmax + NLLLoss in one numerically stable step; "
            "(4) Dual-stage scaling from Slides 29–30: T.ToTensor() scales uint8 [0..255] to [0, 1], then T.Normalize(IMAGENET_MEAN, IMAGENET_STD) standardizes channels using (x - μ)/σ."
        ),
        "project_bridge_ar": (
            "أربع حاجات من Lab 3 موجودة بالحرف في كودنا: "
            "1) الـ Mini-batch sizes من Slide 5: استخدمنا 32 للـ Custom CNN و 16 للـ EfficientNet-B0. "
            "2) الـ Shuffling في Slide 9: عملنا shuffle=True للـ train loader بس و False للـ val/test في src/data.py. "
            "3) Softmax + Cross-Entropy: الموديلات بترجع raw logits (من غير softmax في الـ forward) لأن nn.CrossEntropyLoss في PyTorch بتحسب LogSoftmax + NLLLoss مع بعض بدقة حسابية أعلى! "
            "4) الـ Scaling من Slides 29–30: ToTensor() بتقسم على 255 عشان تحول لـ [0,1]، وبعدها Normalize() بتعمل Standardization بـ IMAGENET_MEAN و IMAGENET_STD."
        ),
        "mcqs": [
            {
                "q": "In Lab 3 Slide 5, which mini-batch sizes are explicitly cited as typical defaults (both used in our project)?",
                "options": ["16 and 32", "2 and 4", "256 and 1024", "1 and N"],
                "ans": 0,
                "exp_en": "Lab 3 Slide 5 states 'Typical mini batch sizes are 16, 32' — matching EfficientNet-B0 (16) and CustomCNN (32).",
                "exp_ar": "Slide 5 بتقول نصاً إن أشهر الـ batch sizes هي 16 و 32، وده بالظبط اللي استخدمناه في المشروع.",
            },
            {
                "q": "Why does CustomCNN.forward() NOT end with nn.Softmax(dim=1) even though Lab 3 Slide 27 puts Softmax on the final layer?",
                "options": [
                    "PyTorch's nn.CrossEntropyLoss expects raw logits and fuses LogSoftmax + NLLLoss for numerical stability",
                    "Brain MRI has 4 classes so softmax cannot be used",
                    "PyTorch does not support softmax on GPU",
                    "Softmax removes all trainable parameters",
                ],
                "ans": 0,
                "exp_en": "Applying Softmax before CrossEntropyLoss would apply log(softmax(softmax(x))) and hurt gradients and numerical stability.",
                "exp_ar": "لأن nn.CrossEntropyLoss في PyTorch بتنفذ LogSoftmax داخلياً؛ لو حطيت Softmax في الموديل هتعمل Softmax مرتين وتبوظ الـ gradients.",
            },
            {
                "q": "In Lab_3_DS.ipynb, why does Dense(units=4, input_dim=3) have 16 parameters and the next Dense(units=4) have 20 parameters?",
                "options": [
                    "16 = (3×4 + 4 biases) and 20 = (4×4 + 4 biases)",
                    "16 = (4×4) and 20 = (4×5)",
                    "16 = (3×4) + 4 ReLU params",
                    "Because Keras adds batch normalization automatically",
                ],
                "ans": 0,
                "exp_en": "Each Dense layer has (in_features × out_features) weights + out_features biases: 3×4+4=16, 4×4+4=20, 4×3+3=15 (Total 51).",
                "exp_ar": "القانون هو (in × out + out bias): الطبقة الأولى 3×4+4=16، والثانية 4×4+4=20، والثالثة 4×3+3=15، والمجموع 51.",
            },
        ],
    },
    {
        "id": "lab4",
        "num": "Lab 4",
        "source": "Lab 4.pdf (26 slides) + Lab_4_Data_Science_mnist.ipynb",
        "title_en": "Convolutional Neural Networks: Kernels, Padding, Stride, Depth & Pooling",
        "title_ar": "الشبكات الالتفافية (CNNs): الـ Kernels، الـ Padding، الـ Stride، العمق (Depth)، والـ Pooling",
        "summary_en": (
            "Lab 4 motivates CNNs because flattening a 200×200×3 RGB image into a Dense layer creates 120,000 inputs and destroys 2D pixel topology (Slides 2–4). "
            "CNNs learn shared 2D/3D kernels (local feature detectors for edges, shapes, textures) yielding translation invariance and massive parameter savings (Slides 5–10). "
            "Slides 13–22 formalize kernel size k (odd for a center pixel), zero-padding p (fixes edge-effect shrinkage), stride s, input/output channel depth, "
            "and the output spatial formula n_out = ⌊(n_in - k + 2p)/s⌋ + 1 (Slide 18). "
            "Slides 23–25 explain Max-Pool vs Average-Pool (downsamples with 0 learnable parameters). "
            "Lab_4_Data_Science_mnist.ipynb trains a 2-conv + 3-FC CNN on MNIST (369,174 params, 94.33% val_acc) — illustrating that Flatten + large Dense (1200→256 = 307,456 params) dominates parameter count!"
        ),
        "summary_ar": (
            "Lab 4 بيشرح ليه الـ Dense layers ما تنفعش لوحدها للصور: صورة 200×200×3 معناها 120,000 input وبنفقد العلاقات المكانية بين البكسلات (Slides 2–4). "
            "الـ CNN بتستخدم Kernels صغيرة مشتركة على الصورة كلها (translation invariance + عدد weights أقل بكتير). "
            "أهم معادلة في اللاب هي معادلة حساب مقاس الـ output في Slide 18، مع مفهوم إن كل filter بياخد كل الـ input channels (depth)، وأن الـ Pooling بيصغر المقاس من غير أي parameters (Slides 21–25). "
            "وفي نوتبوك MNIST بنشوف إن الـ Flatten + Dense خد 83% من إجمالي الـ parameters (307,456 من أصل 369,174)!"
        ),
        "formulas": [
            {"label": "Conv2D Spatial Output Size (Slide 18)", "expr": "n_out = ⌊(n_in - k + 2p) / s⌋ + 1"},
            {"label": "Conv2D Weights per Layer (Slides 18, 21–22)", "expr": "Params = C_out × (k_h × k_w × C_in [+ 1 if bias])"},
            {"label": "Example without/with Padding (Slides 15–16)", "expr": "(5-3+0)/1 + 1 = 3  |  (5-3+2·1)/1 + 1 = 5 (Same)"},
            {"label": "MNIST Notebook Params Breakdown", "expr": "Conv1(832) + Conv2(38,448) + Dense1(307,456) + Dense2(21,588) + Out(850) = 369,174"},
        ],
        "slides": [
            "Slides 2–4: Pixel topology, translation/scale invariance, FC explosion (200×200×3 = 120k)",
            "Slides 5–10: Kernels as local edge/corner detectors + weight sharing",
            "Slides 13–20: Odd kernel k, zero-padding p, stride s, output formula n_out",
            "Slides 21–22: Kernel depth = input channels (5×5×3 = 75 weights), output depth = #kernels",
            "Slides 23–25: 2×2 MaxPool & AvgPool (0 parameters); MNIST notebook (94.33% val_acc)",
        ],
        "project_bridge_en": (
            "CustomCNN in src/models/custom_cnn.py directly applies and improves upon Lab 4: "
            "Every ConvBlock uses two 3×3 kernels with padding=1, stride=1 (so (n - 3 + 2)/1 + 1 = n preserves spatial size), "
            "followed by MaxPool2d(2) (halving 224 → 112 → 56 → 28 → 14 with 0 parameters). "
            "Crucially, unlike Lab 4's MNIST notebook where Flatten(5×5×48 = 1,200) -> Dense(256) consumed 307,456 params (83% of model), "
            "our CustomCNN replaces huge Flatten+Dense with nn.AdaptiveAvgPool2d(1) -> Linear(256, 4), cutting the classifier head to just 1,028 params (0.088% of the 1,174,244 total)!"
        ),
        "project_bridge_ar": (
            "كود CustomCNN في src/models/custom_cnn.py مبني مباشرة على Lab 4 مع تحسين ذكي جداً: "
            "كل ConvBlock فيه اتنين Conv2d مقاس 3×3 و padding=1 (عشان المقاس يفضل ثابت حسب معادلة Slide 18)، وبعدهم MaxPool2d(2) تقسم الطول والعرض على 2 من غير parameters لحد ما نوصل لـ 14×14. "
            "والأذكى من نوتبوك MNIST: بدل ما نعمل Flatten لـ 256×14×14 (= 50,176) ونحط Dense ضخم يضرب الـ parameters في السما، استخدمنا AdaptiveAvgPool2d(1) فخلينا الـ classifier كله 1,028 parameter بس!"
        ),
        "mcqs": [
            {
                "q": "Using Lab 4 Slide 18's formula, what is the output size of Conv2d(in=56, k=3, p=1, s=1) followed by MaxPool2d(k=2, s=2)?",
                "options": ["28 × 28", "54 × 54", "27 × 27", "14 × 14"],
                "ans": 0,
                "exp_en": "Conv: (56 - 3 + 2×1)/1 + 1 = 56. MaxPool: (56 - 2 + 0)/2 + 1 = 28. Matches ConvBlock 1→2 in custom_cnn.py!",
                "exp_ar": "الـ Conv بـ padding=1 يحافظ على 56×56، وبعدين MaxPool(2, stride=2) ينزلها لـ 28×28، وده اللي بيحصل في Block 2 عندنا.",
            },
            {
                "q": "How many learnable parameters does MaxPool2d(kernel_size=2) have (Lab 4 Slide 23 & LeNet Slide 15)?",
                "options": ["0 parameters", "4 parameters", "2 parameters per channel", "k × k × C_in parameters"],
                "ans": 0,
                "exp_en": "Pooling is a fixed mathematical operation (max or average over a patch) with zero learnable weights.",
                "exp_ar": "الـ Pooling عملية ثابتة (بتاخد أكبر قيمة أو المتوسط) فملهاش أي weights بتتعلمها (0 parameters).",
            },
            {
                "q": "In ConvBlock 3 of our project (Conv2d(128, 256, k=3, pad=1, bias=False)), how many weights does that single Conv2d have?",
                "options": ["294,912 weights", "295,168 weights", "147,456 weights", "589,824 weights"],
                "ans": 0,
                "exp_en": "256 × (3 × 3 × 128) = 256 × 1,152 = 294,912 (no bias because BatchNorm2d follows immediately).",
                "exp_ar": "256 × 128 × 3 × 3 = 294,912 (ومفيش bias عشان BatchNorm2d بعدها بتعوض الـ shift).",
            },
        ],
    },
    {
        "id": "lab5",
        "num": "Lab 5",
        "source": "Lab 5 Data Science.pdf (39 slides) + Lab_5_Data_Science.ipynb",
        "title_en": "LeNet-5 Parameter Counting, Transfer Learning & Fine-Tuning Principles",
        "title_ar": "تشريح شبكة LeNet-5، حساب الـ Parameters، ومبادئ الـ Transfer Learning والـ Fine-Tuning",
        "summary_en": (
            "Lab 5 has two major pillars: (1) Complete LeNet-5 walkthrough (Slides 3–27): Input 32×32×1 -> Conv1(5×5,6) = 156 params -> Pool -> Conv3(5×5,16) = 2,416 params -> Pool -> Flatten(400) -> FC(120, 84, 10) = 61,706 total params, proving Conv layers have far fewer weights than FC layers! "
            "(2) Transfer Learning (Slides 28–38): early layers learn generic primitive edges/textures (hardest to train due to vanishing gradients), while later layers learn task-specific semantics. "
            "Slides 36–38 state 3 Fine-Tuning Guiding Principles (similarity, target dataset size, domain gap). "
            "Lab_5_Data_Science.ipynb demonstrates 2-stage VGG16 transfer learning on CIFAR-10 (40k/10k/10k): Stage 1 frozen base (Adam 1e-3, val_acc=0.6005) -> Stage 2 unfreeze last 4 layers with smaller LR Adam(1e-5) (val_acc=0.7324, test_acc=0.7267)."
        ),
        "summary_ar": (
            "Lab 5 مقسوم لجزئين أساسيين: أولاً تتبع كامل لـ LeNet-5 وحساب عدد الـ parameters لكل طبقة (المجموع 61,706: 2,572 فقط في الـ Conv مقابل 59,134 في الـ FC!). "
            "ثانياً شرح الـ Transfer Learning (Slides 28–38): الطبقات الأولى بتتعلم features عامة (edges, textures) وصعب تدريبها من الصفر بسبب vanishing gradient، فنقدر نستغل أوزان مدربة على ImageNet ونعيد تدريب الطبقات الأخيرة. "
            "كمان Slides 36–38 بتدي 3 قواعد ذهبية للـ Fine-Tuning، ونوتبوك CIFAR-10 بيطبقها بـ VGG16 على مرحلتين: تجميد الـ base ثم فك آخر 4 طبقات بـ Learning Rate أصغر (1e-5) عشان مانبوظش الـ features."
        ),
        "formulas": [
            {"label": "LeNet-5 Conv1 & Conv3 Params (Slides 11, 18–19)", "expr": "Conv1: 6×(1×5×5 + 1) = 156  |  Conv3: 16×(6×5×5 + 1) = 2,416"},
            {"label": "LeNet-5 FC Params Dominance (Slide 27)", "expr": "FC1(400×120+120=48,120) + FC2(10,164) + FC3(850) = 59,134 / 61,706 (95.8%)"},
            {"label": "Differential Fine-Tuning LR Ratio (Project)", "expr": "lr_backbone = 1e-4 (0.1×)  vs  lr_head = 1e-3 (1.0×)"},
        ],
        "slides": [
            "Slides 4–27: LeNet-5 shape & weight trace (32×32×1 → 28×28×6 → 14×14×6 → 10×10×16 → 5×5×16 → 400 → 120 → 84 → 10)",
            "Slides 28–31: Why early Conv filters generalize (Gabor edges) & Transfer Learning intuition",
            "Slides 32–35: Fine-tuning options (head-only vs top blocks vs full network)",
            "Slides 36–38: 3 Guiding Principles (domain similarity, dataset size, domain mismatch)",
            "Lab_5_Data_Science.ipynb: VGG16 on CIFAR-10 (train_test_split 80/20, Dropout(0.5), 1e-3 → 1e-5)",
        ],
        "project_bridge_en": (
            "Our entire pretrained track (src/models/pretrained_efficientnet.py + 03_train_pretrained.py) is an upgraded PyTorch implementation of Lab 5! "
            "Because BRISC 2025 has 4,000 training images (moderate size) and grayscale T1 MRIs (domain shift from natural ImageNet photos — Guiding Principles 2 & 3), "
            "freezing the entire backbone would underfit MRI-specific textures, while high LR on the backbone would destroy ImageNet primitives. "
            "So 03_train_pretrained.py loads EfficientNet_B0_Weights.DEFAULT, replaces classifier[1] with Linear(1280, 4), sets Dropout(0.3), and trains the full network with Differential Learning Rates: "
            "features lr=1e-4 and classifier lr=1e-3 — jumping test accuracy from 86.90% (scratch CustomCNN) to 99.50% (+12.60%)!"
        ),
        "project_bridge_ar": (
            "مسار EfficientNet-B0 في مشروعنا (03_train_pretrained.py و pretrained_efficientnet.py) هو التطبيق العملي لـ Lab 5 بالظبط: "
            "طبقاً لمبادئ Slides 36–38، صور الـ MRI مختلفة في طبيعتها عن صور ImageNet الطبيعية وحجم الداتا بتاعنا متوسط (4,000 صورة)، فعملنا fine-tuning للشبكة كلها لكن بـ Differential Learning Rates: "
            "الـ backbone بـ lr قليل (1e-4) عشان نحافظ على الـ edge/texture filters الجاهزة، والـ classifier الجديد (Linear 1280→4 مع Dropout 0.3) بـ lr أسرع (1e-3)، وده رفع دقة الـ test من 86.90% لـ 99.50%!"
        ),
        "mcqs": [
            {
                "q": "In Lab 5 Slide 27 (LeNet-5), how many total weights are in the network and which part has the most?",
                "options": [
                    "61,706 total; FC layers have 59,134 (95.8%) while Conv layers have only 2,572",
                    "61,706 total; Conv layers have 95.8% of the weights",
                    "14,714,688 total; split equally between Conv and Pool",
                    "156 total; all in Conv1",
                ],
                "ans": 0,
                "exp_en": "Slide 27 shows Conv1=156, Conv3=2,416, FC1=48,120, FC2=10,164, FC3=850 -> Total=61,706; 'Convolutional Layers have relatively few weights.'",
                "exp_ar": "في Slide 27 المجموع 61,706، والـ Conv layers واخدة 2,572 بس بينما الـ FC واخد 59,134.",
            },
            {
                "q": "Why did Lab 5 Notebook (Cell 22) lower the optimizer learning rate from Adam default (1e-3) to 1e-5 during Stage 2 fine-tuning?",
                "options": [
                    "To make gentle updates so pretrained convolutional filters are not overwritten destructively",
                    "Because TensorFlow requires 1e-5 whenever Dropout is present",
                    "To freeze the Dense output layer",
                    "To convert categorical cross-entropy into MSE",
                ],
                "ans": 0,
                "exp_en": "Large gradients at 1e-3 would destroy carefully learned ImageNet features; our project applies the same principle using lr=1e-4 on model.features.",
                "exp_ar": "عشان الـ learning rate العالي ممكن يبوظ الأوزان الجاهزة اللي اتدربت على ImageNet؛ ونفس الفكرة طبقناها في المشروع بوضع lr=1e-4 على model.features.",
            },
            {
                "q": "According to Lab 5 Slide 37–38, when you have 4,000 MRI images (different modality from ImageNet), which fine-tuning strategy makes sense?",
                "options": [
                    "Adapt deeper layers gently with a small learning rate while training the new classification head faster",
                    "Discard ImageNet weights completely because MRI is grayscale",
                    "Freeze the classifier head and randomize Conv1",
                    "Use zero epochs on the training set",
                ],
                "ans": 0,
                "exp_en": "4,000 images is enough to adapt later/backbone features with low lr=1e-4 while benefiting from ImageNet early edge/shape detectors.",
                "exp_ar": "بسبب اختلاف الدومين (MRI عن ImageNet) ووجود 4,000 صورة، بنعدل الـ features بـ lr هادئ (1e-4) ونعلم الـ classifier head بـ lr أعلى (1e-3).",
            },
        ],
    },
    {
        "id": "lab6",
        "num": "Lab 6 (Week 6)",
        "source": "Week6_Regularization Dropout.pdf (24 slides)",
        "title_en": "Overfitting, L1/L2 Regularization, Dropout, Early Stopping & Optimizers",
        "title_ar": "الـ Overfitting، طرق الـ Regularization (L1/L2, Dropout, Early Stopping)، والـ Optimizers لحد Adam",
        "summary_en": (
            "Week 6 diagnoses Overfitting (Slide 2: Train Acc 99% vs Val Acc 70% — Validation Loss rises while Training Loss falls) and introduces 4 regularizers (Slide 3): "
            "(1) L1 Lasso (λΣ|wᵢ|, sparse zeros) & L2 Ridge (λΣwᵢ², shrinks large weights; too large λ causes Underfitting, Slides 4–6); "
            "(2) Dropout (Slides 7–9: randomly zero out fraction p of units per batch, disabled & rescaled at eval/predict); "
            "(3) Early Stopping (Slides 10–11: monitor val metric with patience=5 and restore best weights); "
            "(4) Advanced Optimizers (Slides 12–23): Momentum (running average of gradients), AdaGrad (per-parameter adaptive scaling, decays too aggressively), RMSProp (exponential decay of squared gradients), and Adam (1st + 2nd moments with bias correction)."
        ),
        "summary_ar": (
            "Lab 6 بيشرح الـ Overfitting (لما الموديل يحفظ الـ train ويفشل في الـ val والـ val_loss يبدأ يطلع) وأربع حلول أساسية: "
            "1) عقوبة الأوزان الكبيرة: L1 (بتصفر أوزان وتعمل feature selection) و L2 (بتصغر الأوزان الكبيرة، ودي فكرة الـ weight_decay). "
            "2) Dropout: بيعطل نسبة p من الـ neurons عشوائياً في كل training batch عشان الشبكة ماتعتمدش على مسار واحد، وبيقف أوتوماتيك وقت الـ eval. "
            "3) Early Stopping: نراقب الـ validation ولو متحسنش لعدد patience من الـ epochs نوقف ونرجع أحسن أوزان (best checkpoint). "
            "4) تطور الـ Optimizers من SGD -> Momentum -> AdaGrad -> RMSProp -> Adam اللي بيجمع بين الـ 1st moment والـ 2nd moment مع bias correction."
        ),
        "formulas": [
            {"label": "L1 & L2 Regularized Cost (Slides 4–6)", "expr": "J_L1(W) = Loss + λ Σ|wᵢ|   |   J_L2(W) = Loss + λ Σwᵢ²"},
            {"label": "Momentum Update (Slide 14)", "expr": "vₜ = η·vₜ₋₁ - α·∇J ,   W := W - vₜ"},
            {"label": "AdaGrad Update (Slides 17, 19)", "expr": "Gₜ = Σ_{δ=1}^t (∇J_δ)² ,   W := W - (η / √(Gₜ + ε)) ⊙ ∇J"},
            {"label": "Adam Optimizer (Slides 21–22)", "expr": "m̂ₜ = mₜ/(1-β₁ᵗ),  v̂ₜ = vₜ/(1-β₂ᵗ),  W := W - (η / (√v̂ₜ + ε)) ⊙ m̂ₜ"},
        ],
        "slides": [
            "Slide 2: Overfitting curve (Train 99% vs Val 70%; turning point where val_loss rises)",
            "Slides 4–6: Penalized cost J(W) = Loss + λ·Penalty(W), L1 vs L2, Underfitting if λ too big",
            "Slides 7–9: Dropout (p=0.30 disables 30%, keeps 70%; active in fit, off in evaluate/predict)",
            "Slides 10–11: EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)",
            "Slides 12–23: Momentum, AdaGrad shortcoming (vanishing lr), RMSProp, Adam (m_t + v_t)",
        ],
        "project_bridge_en": (
            "Week 6 is baked into EVERY training run in our project: "
            "(1) Dropout upgrade from cnn_v1 (0.0) -> cnn_v2: Dropout2d(0.1) after every ConvBlock (drops entire feature channels spatially!) + Dropout(0.4) before Linear(256, 4); EfficientNet-B0 sets classifier[0].p = 0.3; "
            "(2) model.train(is_training) toggles Dropout and BatchNorm cleanly between train and val/test; "
            "(3) L2 weight decay via AdamW(..., weight_decay=1e-4) (decoupled weight decay — cleaner than vanilla Adam + L2); "
            "(4) Early Stopping with patience=5 and best-checkpoint restoration in BOTH 03_train.py (monitors val_macro_f1) and 03_train_pretrained.py (monitors val_loss with 1e-4 delta), plus ReduceLROnPlateau(factor=0.5, patience=2)."
        ),
        "project_bridge_ar": (
            "تقريباً كل حتة في كود التدريب بتطبق Week 6: "
            "• في custom_cnn.py طورنا cnn_v1 لـ cnn_v2 بإضافة Dropout2d(0.1) بعد كل ConvBlock + Dropout(0.4) في الـ classifier، وفي EfficientNet-B0 رفعنا الـ Dropout لـ 0.3. "
            "• بننادي model.train(is_training) عشان Dropout يشتغل في التدريب ويقف في الـ validation والـ test. "
            "• استخدمنا AdamW مع weight_decay=1e-4 (النسخة المحسنة من Adam + L2 regularization). "
            "• طبقنا Early Stopping بـ patience=5 واسترجاع أحسن checkpoint قبل اختبار الـ test set!"
        ),
        "mcqs": [
            {
                "q": "What is the key shortcoming of AdaGrad (Week 6 Slide 19) that RMSProp and Adam solved?",
                "options": [
                    "AdaGrad accumulates all squared gradients monotonically, causing the effective learning rate to shrink toward zero",
                    "AdaGrad ignores the sign of gradients",
                    "AdaGrad cannot compute gradients for Conv2d layers",
                    "AdaGrad increases learning rate exponentially to infinity",
                ],
                "ans": 0,
                "exp_en": "G_t keeps growing monotonically across steps, so η/√(G_t+ε) decays to nearly 0; RMSProp/Adam use exponentially weighted moving averages instead.",
                "exp_ar": "في AdaGrad المقام G_t بيفضل يزيد على طول فمعدل التعلم بيصغر لحد ما يقف؛ RMSProp و Adam حلوا ده بـ exponential decay.",
            },
            {
                "q": "Why does our CustomCNN (cnn_v2) use nn.Dropout2d(0.1) inside ConvBlocks instead of regular 1D Dropout?",
                "options": [
                    "Adjacent pixels in a 2D feature map are strongly correlated, so dropping entire channels (Dropout2d) breaks spatial co-adaptation",
                    "Dropout2d only works on 1D text sequences",
                    "Dropout2d doubles the number of feature maps",
                    "Regular Dropout cannot be turned off during model.eval()",
                ],
                "ans": 0,
                "exp_en": "Neighboring pixels share almost identical information in feature maps; zeroing an entire channel forces the CNN to not rely on a single feature detector.",
                "exp_ar": "لأن البكسلات المتجاورة في الـ feature map مرتبطة ببعض، فـ Dropout العادي مش بيمنع الـ co-adaptation؛ Dropout2d بيطفي channel كاملة.",
            },
            {
                "q": "In Week 6 Slide 11, EarlyStopping sets restore_best_weights=True. How is that implemented in 03_train.py & 03_train_pretrained.py?",
                "options": [
                    "Saving checkpoint_path on each validation improvement and running torch.load(checkpoint_path) before evaluating test & test_clean",
                    "Using the weights from the very last epoch after early stopping triggers",
                    "Averaging weights of all 20 epochs",
                    "Re-initializing weights with Kaiming Normal before testing",
                ],
                "ans": 0,
                "exp_en": "Lines 202–203 in 03_train.py and lines 238–240 in 03_train_pretrained.py reload the best validation checkpoint before touching test/test_clean.",
                "exp_ar": "بنحفظ أحسن checkpoint كل ما الـ validation يتحسن، وبعد ما التدريب يقف بنعمل torch.load لأحسن checkpoint قبل ما نختبر على الـ test.",
            },
        ],
    },
    {
        "id": "lab7",
        "num": "Lab 7",
        "source": "Lab 7  RNN.pdf (22 slides)",
        "title_en": "Recurrent Neural Networks (RNNs), Unrolling, BPTT & Many-to-One Classification",
        "title_ar": "الشبكات المتكررة (RNNs)، فك الشبكة عبر الزمن (Unrolling)، والاعتماد على الـ Final Output",
        "summary_en": (
            "Lab 7 introduces sequence modeling when ordering and context matter (Slides 2–4). "
            "An RNN unrolls across time steps w₁..w_T using three shared weight matrices across all positions (Slides 10–18): "
            "U (s×r, input-to-hidden), W (s×s, hidden-to-hidden recurrent), and V (t×s, hidden-to-output). "
            "At step i: sᵢ = f(Uwᵢ + Wsᵢ₋₁) and oᵢ = softmax(Vsᵢ). "
            "Slide 19 highlights crucial practical rules: (1) Many-to-one tasks often train using ONLY the 'final' output and ignore intermediate outputs; "
            "(2) Training uses Backpropagation Through Time (BPTT); (3) Long sequences suffer from vanishing/exploding gradients (motivating LSTMs on Slide 21)."
        ),
        "summary_ar": (
            "Lab 7 بيشرح إزاي نتعامل مع البيانات المتسلسلة (sequences) اللي الترتيب والسياق فيها مهمين. "
            "الـ RNN بتمر على العناصر خطوة بخطوة وتحتفظ بـ state (sᵢ) يلخص كل اللي فات باستخدام نفس الـ weight matrices (U, W, V) في كل الخطوات (weight sharing عبر الزمن). "
            "وفي Slide 19 نقطتين مهمين جداً لمشروعنا: في التصنيف غالباً بنستخدم الـ 'final' output بس ونتجاهل المخرجات الوسطية (many-to-one)، والـ RNN العادية بتعاني من vanishing/exploding gradient مع التسلسلات الطويلة."
        ),
        "formulas": [
            {"label": "Core RNN State & Output (Slide 16)", "expr": "sᵢ = f(U·wᵢ + W·sᵢ₋₁) ,    oᵢ = softmax(V·sᵢ)"},
            {"label": "Shared Matrix Dimensions (Slide 18)", "expr": "U ∈ ℝ^{s×r} (kernel),  W ∈ ℝ^{s×s} (recurrent),  V ∈ ℝ^{t×s} (dense)"},
        ],
        "slides": [
            "Slides 2–4: Variable-length sequences & context dependence",
            "Slides 9–15: Unrolling the RNN; Keras naming ('kernel'=U, 'recurrent'=W, Dense=V)",
            "Slides 16–18: Mathematical recurrence sᵢ = f(Uwᵢ + Wsᵢ₋₁) & weight sharing across time",
            "Slide 19: Using only the 'final' output, BPTT, vanishing/exploding gradients, padding/truncation",
            "Slide 21: Weakness of standard RNNs — distant past signal decays through repeated W multiplication",
        ],
        "project_bridge_en": (
            "CNNLSTM in src/models/custom_cnn.py (lines 85–125) literally cites Lab 7 in its docstring: "
            "'Uses only the final output for classification (Lab 7).' "
            "After the 4-block CNN extracts a (B, 256, 14, 14) spatial feature map, height_pool = AdaptiveAvgPool2d((1, None)) collapses height "
            "and permute(0, 2, 1) converts the 14 horizontal image columns into a fixed 14-timestep sequence (B, 14, 256) — turning a 2D MRI slice into a spatial sequence! "
            "Then instead of averaging all 14 step outputs, it reads ONLY the final hidden states h_n from the recurrent pass to classify the tumor."
        ),
        "project_bridge_ar": (
            "كلاس CNNLSTM في src/models/custom_cnn.py بيستشهد بـ Lab 7 بالنص في الـ docstring! "
            "بعد ما الـ CNN بتطلع feature map مقاسها (B, 256, 14, 14)، بنعمل AdaptiveAvgPool2d((1, None)) عشان نحافظ على الـ 14 عمود أفقي كأنهم 14 timestep (B, 14, 256). "
            "وبعدين بدل ما ناخد outputs كل الخطوات الـ 14، بناخد الـ final hidden state بس (h_n) للتصنيف — تطبيق مباشر لـ Lab 7 Slide 19!"
        ),
        "mcqs": [
            {
                "q": "In Lab 7 Slide 18, if input vector dim r=256, hidden state dim s=128, and output dim t=4, what is the shape of recurrent matrix W?",
                "options": ["128 × 128 (s × s)", "128 × 256 (s × r)", "4 × 128 (t × s)", "256 × 256 (r × r)"],
                "ans": 0,
                "exp_en": "Slide 18 defines U as s×r (128×256), W as s×s (128×128), and V as t×s (4×128), shared across all time steps.",
                "exp_ar": "في Slide 18: مصفوفة W بتربط الـ hidden state القديم بالجديد فمقاسها دايماً s × s يعني 128 × 128.",
            },
            {
                "q": "Which practical rule from Lab 7 Slide 19 is explicitly cited in CNNLSTM's docstring in src/models/custom_cnn.py?",
                "options": [
                    "Train using only the 'final' recurrent output for classification rather than intermediate outputs",
                    "Always pad sequences to 1,000 tokens",
                    "Never share weights across time steps",
                    "Replace convolutions with 1D embeddings",
                ],
                "ans": 0,
                "exp_en": "Line 89 of custom_cnn.py states: 'Uses only the final output for classification (Lab 7).'",
                "exp_ar": "سطر 89 في custom_cnn.py كاتب بالنص إننا بنستخدم الـ final output بس في التصنيف (Lab 7 Slide 19).",
            },
        ],
    },
    {
        "id": "lab8",
        "num": "Lab 8",
        "source": "Lab 8 LSTM.pdf (21 slides)",
        "title_en": "LSTM Architecture: Cell State, Forget/Input/Output Gates & Parameter Cost",
        "title_ar": "شبكات الـ LSTM: الـ Cell State، البوابات الثلاثة (Forget, Input, Output)، وتكلفة الـ Parameters",
        "summary_en": (
            "Lab 8 solves vanilla RNNs' short memory (repeated transition matrix multiplication weakens distant signals, Slide 2) with Long Short-Term Memory (LSTM). "
            "LSTM introduces a dedicated Cell State Cₜ (conveyor belt where remembering is the default, Slide 3) controlled by three sigmoid gates taking concatenated [hₜ₋₁, xₜ] (Slides 8–18): "
            "(1) Forget Gate fₜ = σ(Wf[hₜ₋₁,xₜ]+bf) scales down obsolete memory; "
            "(2) Input Gate iₜ = σ(Wi[hₜ₋₁,xₜ]+bi) & candidate C'ₜ = tanh(Wc[hₜ₋₁,xₜ]+bc) add new info via Cₜ = fₜ⊙Cₜ₋₁ + iₜ⊙C'ₜ; "
            "(3) Output Gate oₜ = σ(Wo[hₜ₋₁,xₜ]+bo) produces hₜ = oₜ⊙tanh(Cₜ). "
            "Slide 20 emphasizes that LSTMs have considerably more parameters than plain RNNs (4× gate projections) and mentions GRU."
        ),
        "summary_ar": (
            "Lab 8 بيحل مشكلة نسيان الـ RNN العادية باستخدام الـ LSTM. الفكرة الجوهرية هي وجود مسار منفصل للذاكرة طويلة المدى اسمه Cell State (Cₜ) التذكر فيه هو الأصل، والتعديل عليه بيحصل اختيارياً عبر بوابات (Gates) بتاخد [hₜ₋₁, xₜ]: "
            "• Forget gate (fₜ): تقرر نمسح إيه من الذاكرة القديمة. "
            "• Input gate (iₜ) + Candidate (C'ₜ): تقرر نضيف إيه من المعلومة الجديدة لـ Cₜ. "
            "• Output gate (oₜ): تحدد إيه اللي يخرج كـ hidden state (hₜ). "
            "و Slide 20 بتنبه إن الـ LSTM ليها parameters أكتر بكتير من الـ RNN العادية (بسبب وجود 4 مجموعات أوزان بدل واحدة)."
        ),
        "formulas": [
            {"label": "Forget Gate (Slides 9–10)", "expr": "fₜ = σ(Wf · [hₜ₋₁, xₜ] + bf)"},
            {"label": "Input Gate & Candidate (Slides 11–13)", "expr": "iₜ = σ(Wi · [hₜ₋₁, xₜ] + bi) ,   C'ₜ = tanh(Wc · [hₜ₋₁, xₜ] + bc)"},
            {"label": "Cell State Update (Slides 14–16)", "expr": "Cₜ = fₜ ⊙ Cₜ₋₁ + iₜ ⊙ C'ₜ   (element-wise *)"},
            {"label": "Output Gate & Hidden State (Slides 17–18)", "expr": "oₜ = σ(Wo · [hₜ₋₁, xₜ] + bo) ,   hₜ = oₜ ⊙ tanh(Cₜ)"},
        ],
        "slides": [
            "Slides 2–3: Why vanilla RNN forgets & LSTM's 'remembering by default' cell state",
            "Slides 8–10: Vector concatenation [hₜ₋₁, xₜ] and Forget Gate fₜ",
            "Slides 11–16: Input gate iₜ, candidate C'ₜ, and additive cell state update Cₜ",
            "Slides 17–18: Output gate oₜ and tanh(Cₜ) (Note on Slide 18: 'No weights here' on tanh(Cₜ)!)",
            "Slide 20: GRU flavor & LSTMs having considerably more parameters than plain RNNs",
        ],
        "project_bridge_en": (
            "In src/models/custom_cnn.py (lines 105–125), CNNLSTM implements a 1-layer Bidirectional LSTM head: "
            "nn.LSTM(input_size=256, hidden_size=128, num_layers=1, batch_first=True, bidirectional=True). "
            "Because it processes the 14 spatial columns left-to-right AND right-to-left, h_n has shape (2, B, 128), and we concatenate "
            "torch.cat([h_n[-2], h_n[-1]], dim=1) -> (B, 256) before Dropout(0.4) -> Linear(256, 4). "
            "Consistent with Lab 8 Slide 20, this single BiLSTM head adds 395,264 parameters on top of the 1,173,216 CNN backbone (total 1,569,508 params vs 1,174,244 in cnn_v2)!"
        ),
        "project_bridge_ar": (
            "في CNNLSTM (ملف custom_cnn.py سطر 105–125) طبقنا Bidirectional LSTM بـ input_size=256 و hidden_size=128 على الـ 14 عمود من الـ CNN عشان تقرأ السياق الأفقي للورم من الشمال لليمين ومن اليمين للشمال، وبعدين نعمل torch.cat([h_n[-2], h_n[-1]], dim=1) فيطلع (B, 256). "
            "وزي ما Lab 8 Slide 20 حذرت، الـ BiLSTM لوحده زود 395,264 parameter على الشبكة (4 بوابات × اتجاهين) مقارنة بـ 1,028 parameter بس في رأس cnn_v2!"
        ),
        "mcqs": [
            {
                "q": "In Lab 8 Slide 18, which activation inside the LSTM cell diagram explicitly carries the note 'No weights here'?",
                "options": [
                    "The tanh applied to the updated cell state Cₜ before multiplying by oₜ",
                    "The forget gate σ",
                    "The input gate σ",
                    "The candidate tanh(Wc[hₜ₋₁, xₜ] + bc)",
                ],
                "ans": 0,
                "exp_en": "Slide 18 points directly to the pink oval tanh(Cₜ) in hₜ = oₜ * tanh(Cₜ) with 'Note: No weights here' — only the 4 linear projections Wf, Wi, Wc, Wo have weights.",
                "exp_ar": "Slide 18 بتشاور على tanh(Cₜ) اللي قبل الضرب في oₜ وتنبه إنها من غير weights؛ الـ weights كلها في البوابات الأربعة.",
            },
            {
                "q": "How many parameters does CNNLSTM's BiLSTM(input_size=256, hidden_size=128, bidirectional=True) have in PyTorch?",
                "options": ["395,264 parameters", "197,632 parameters", "1,028 parameters", "98,304 parameters"],
                "ans": 0,
                "exp_en": "Per direction: 4 × (256×128 + 128×128 + 128 + 128) = 4 × 49,408 = 197,632. Bidirectional (×2) = 395,264.",
                "exp_ar": "في الاتجاه الواحد: 4 بوابات × (256×128 + 128×128 + 256 biases) = 197,632، وبما إنه Bidirectional نضرب في 2 = 395,264.",
            },
            {
                "q": "Why does CNNLSTM concatenate h_n[-2] and h_n[-1] along dim=1 in custom_cnn.py:124?",
                "options": [
                    "h_n[-2] is the final forward hidden state and h_n[-1] is the final backward hidden state of the top BiLSTM layer",
                    "To average the 14 columns back to 1",
                    "To double the batch size B",
                    "Because PyTorch LSTM does not return cell state C_n",
                ],
                "ans": 0,
                "exp_en": "For 1-layer bidirectional LSTM, h_n has shape (2, B, 128): index 0 (-2) is forward final state (left→right) and index 1 (-1) is backward final state (right→left).",
                "exp_ar": "لأن الـ BiLSTM بترجع h_n بمقاس (2, B, 128): العنصر -2 هو آخر hidden state للاتجاه الأمامي و -1 للاتجاه العكسي، فدمجهم بيدينا تمثيل 256 كامل.",
            },
        ],
    },
]


TASK_SPEC: dict[str, Any] = {
    "source": "Task/Data science Task Description.pdf (Ain Shams University — FCIS)",
    "requirements": [
        {
            "req": "Kaggle classification dataset ≥ 5,000 images",
            "status": "Met (6,000 total: 5,000 official train + 1,000 official test)",
            "file": "00_download_data.py, data/audit_summary.json",
            "ar": "الشرط كان 5,000 صورة على الأقل؛ BRISC 2025 فيها 6,000 صورة (5,000 train + 1,000 test) على 4 فئات.",
        },
        {
            "req": "Implement own DL model from scratch",
            "status": "Met (CustomCNN cnn_v1, cnn_v2, cnn_lstm with Kaiming init)",
            "file": "src/models/custom_cnn.py, 03_train.py",
            "ar": "بنينا 3 متغيرات from scratch في custom_cnn.py: cnn_v1 و cnn_v2 (الأساسي) و cnn_lstm.",
        },
        {
            "req": "Apply suitable pretrained model",
            "status": "Met (ImageNet-pretrained EfficientNet-B0 with differential LRs)",
            "file": "src/models/pretrained_efficientnet.py, 03_train_pretrained.py",
            "ar": "استخدمنا EfficientNet-B0 مدرب على ImageNet وعدلنا آخر Classifier لـ 4 classes مع differential learning rates.",
        },
        {
            "req": "Preprocessing + Train / Validation / Test split",
            "status": "Met (4,000 train / 1,000 val via StratifiedGroupKFold + 1,000 test + 674 test_clean)",
            "file": "01_eda.py, 02_preprocess.py, src/transforms.py, src/data.py",
            "ar": "قسمنا الـ 5,000 لـ 4,000 train و 1,000 val من غير duplicate leakage، ومعانا 1,000 official test و 674 test_clean.",
        },
        {
            "req": "Evaluate models & modify layers to prevent overfitting/underfitting",
            "status": "Met (Accuracy, Macro/Weighted F1, Confusion Matrices; cnn_v1 → cnn_v2 Dropout2d+Dropout; EffNet dropout=0.3)",
            "file": "src/evaluation.py, src/models/custom_cnn.py, README.md",
            "ar": "قارنّا بـ Accuracy و Macro-F1 و Confusion Matrix، وضفنا Dropout2d(0.1) و Dropout(0.4/0.3) و AdamW weight_decay و Early Stopping.",
        },
    ],
}


PROJECT_PARTS: list[dict[str, Any]] = [
    {
        "id": "part0",
        "step": "Part 0 · Foundation & Config",
        "files": ["config.py", "00_download_data.py", "src/utils.py", "requirements.txt"],
        "title_en": "Project Configuration, Safe Dataset Loading & Reproducibility",
        "title_ar": "إعدادات المشروع المركزية (config.py)، تحميل الداتا، وضمان الـ Reproducibility",
        "summary_en": (
            "config.py centralizes every path, class label, normalization constant, and hardware-friendly hyperparameter. "
            "DATASET_DIR defaults to dataset/brisc2025/ and falls back to data/brisc2025/ if already stored there. "
            "CLASSES is fixed as ['glioma', 'meningioma', 'pituitary', 'no_tumor'] (indices 0..3). "
            "SEED = 42 feeds set_seed() in src/utils.py (seeding Python random, NumPy, PyTorch CPU/CUDA, and setting cudnn.deterministic=True, cudnn.benchmark=False). "
            "00_download_data.py downloads briscdataset/brisc2025 via kagglehub only if missing, refuses to clobber an incomplete folder, and audits exact split/class file counts. "
            "parse_brisc_filename() extracts split, sample_id, tumor_code (gl/me/pi/nt), MRI plane (ax/co/sa), and sequence (t1) from filenames like brisc2025_train_00001_gl_ax_t1.jpg."
        ),
        "summary_ar": (
            "ملف config.py بيجمع كل الثوابت في مكان واحد عشان مفيش file paths أو hyperparameters تتكرر غلط: "
            "ترتيب الـ 4 classes ثابت ['glioma', 'meningioma', 'pituitary', 'no_tumor']، المقاس IMAGE_SIZE=224، وثوابت ImageNet normalization. "
            "وفي src/utils.py دالة set_seed(42) بتثبت الـ random seeds في Python و NumPy و PyTorch مع cudnn.deterministic=True عشان النتائج تتكرر بنفس الأرقام. "
            "وكمان BATCH_SIZE=32 و NUM_WORKERS=0 و PIN_MEMORY=True متظبطين عشان يشتغلوا بأمان على Windows وعلى كروت VRAM 4GB زي Quadro P2000."
        ),
        "details": [
            "config.py:21–38 → CLASSES (4), SEED=42, IMAGE_SIZE=224, IMAGENET_MEAN=(0.485,0.456,0.406), IMAGENET_STD=(0.229,0.224,0.225), VAL_FRACTION=0.20, PHASH_THRESHOLD=4, BATCH_SIZE=32, NUM_WORKERS=0, PIN_MEMORY=True.",
            "00_download_data.py:12–43 → find_classification_root() + FileExistsError guard against overwriting incomplete dataset dirs + kagglehub download.",
            "src/utils.py:33–48 → parse_brisc_filename() splits 'brisc2025_train_00001_gl_ax_t1.jpg' into tumor_code='gl', plane='ax', sequence='t1'.",
            "requirements.txt → torch>=2.2.0, torchvision>=0.17.0, pandas, numpy, scikit-learn, matplotlib, seaborn, pillow, opencv-python, imagehash, kagglehub, tqdm.",
        ],
    },
    {
        "id": "part1",
        "step": "Part 1 · EDA & Data Quality Audit",
        "files": ["01_eda.py", "data/audit_summary.json", "data/metadata_audit.csv", "data/near_duplicate_pairs.csv"],
        "title_en": "Image Integrity Scan, Exact SHA-256 & Perceptual Hash (pHash) Leakage Audit",
        "title_ar": "فحص جودة الصور واكتشاف التكرار المتطابق (SHA-256) والشبه متطابق (pHash) لمنع الـ Leakage",
        "summary_en": (
            "01_eda.py scans all 6,000 images with Image.verify() (0 corrupt files found!), records width/height/mode, computes grayscale intensity mean/std, "
            "computes exact byte-level SHA-256 hashes, and calculates 64-bit perceptual hashes (imagehash.phash). "
            "find_near_duplicates() compares all pairs using vectorized uint64 XOR + np.unpackbits(...).reshape(-1, 64).sum(axis=1) with PHASH_THRESHOLD = 4 (≥93.75% hash similarity). "
            "Critical discovery: 3,134 images are encoded as RGB while 2,866 are L (grayscale); 183 unique resolutions exist (4,881 are 512×512, ranging 174×195 to 1365×1427); "
            "50 exact duplicate extra files (7 cross-split exact groups) and 1,349 near-duplicate pairs (d=0: 205, d=2: 295, d=4: 849), including 440 cross-split train↔test pairs!"
        ),
        "summary_ar": (
            "في 01_eda.py عملنا فحص شامل للـ 6,000 صورة: النتيجة 0 صور بايظة، لكن اكتشفنا 3 حقائق خطيرة كانت هتضرب دقة المشروع لو تجاهلناها: "
            "1) نص الصور تقريباً (2,866) محفوظة كـ Grayscale (mode L) و 3,134 كـ RGB! "
            "2) فيه 183 مقاس مختلف (أغلبهم 512×512 = 4,881 صورة، لكن فيه من 174×195 لحد 1365×1427). "
            "3) والأهم: اكتشفنا 50 ملف مكرر بالظبط (SHA-256) منهم 7 مجموعات عابرة بين train و test، و 1,349 زوج شبه مكرر (pHash Hamming distance ≤ 4) منهم 440 زوج بين train و test! ده يثبت إن فيه risk كبير للـ data leakage."
        ),
        "details": [
            "Exact stats (data/audit_summary.json): total=6000, train=5000, test=1000, corrupt=0, train_imbalance_ratio=1.366.",
            "Modes & Resolutions: RGB=3,134, L=2,866 | 183 unique resolutions; top 3: (512,512)=4,881, (369,369)=363, (216,369)=354.",
            "Normalized Mean Intensity by Class: glioma=0.1308±0.034, meningioma=0.1761±0.063, pituitary=0.1920±0.032, no_tumor=0.1971±0.055.",
            "Near-duplicate Hamming distances (near_duplicate_pairs.csv): d=0 → 205 pairs, d=2 → 295 pairs, d=4 → 849 pairs (total 1,349).",
        ],
    },
    {
        "id": "part2",
        "step": "Part 2 · Splitting, Transforms & Loaders",
        "files": ["02_preprocess.py", "src/data.py", "src/transforms.py", "data/splits.csv"],
        "title_en": "UnionFind Group Clustering, StratifiedGroupKFold & Anatomy-Preserving Transforms",
        "title_ar": "تجميع المكررات بـ UnionFind، التقسيم بـ StratifiedGroupKFold، والـ Transforms المناسبة للـ MRI",
        "summary_en": (
            "02_preprocess.py builds connected components of exact SHA-256 duplicates + near-duplicate pHash pairs (d ≤ 4) using a path-halving UnionFind structure, "
            "reducing 6,000 images to 4,886 unique dup_groups. It then splits the 5,000 official training images via StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) "
            "stratifying on strat_col = label + '_' + plane (12 strata: 4 classes × 3 MRI views) and grouping by dup_group. "
            "Result: 4,000 train (3,384 groups) and 1,000 val (845 groups) with ZERO group overlap (asserted!). "
            "It also flags is_cross_split_dup = True on 326 official test images sharing a dup_group with train/val (meningioma=148, pituitary=114, glioma=62, no_tumor=2), creating the 674-image test_clean evaluation split! "
            "src/transforms.py enforces T.Grayscale(num_output_channels=3) to unify L/RGB encodings, resizes to 224×224, applies conservative training augmentations (±10° rotation, p=0.5 horizontal flip, RandomResizedCrop 0.90–1.0, ColorJitter 0.1 brightness/contrast — NO vertical flip, NO hue shift), and normalizes with ImageNet stats. "
            "Crucially, src/data.py's compute_class_weights() only activates inverse-frequency weights if max/min ratio > 1.5; since our 4,000-train split ratio is 1166/853 = 1.367 ≤ 1.5, class_weights returns None."
        ),
        "summary_ar": (
            "عشان نمنع أي صورة شبه مكررة تتسرب بين الـ train والـ val، ملف 02_preprocess.py استخدم UnionFind عشان يربط كل الصور المتشابهة (SHA-256 + pHash d ≤ 4) في 4,886 مجموعة (dup_group). "
            "بعدين قسم الـ 5,000 train بـ StratifiedGroupKFold (5 folds) مع stratification على (label + '_' + plane) يعني الـ 4 أورام × الـ 3 زوايا، فطلع 4,000 train و 1,000 val بـ 0 تداخل (متأكد بـ assert). "
            "وكمان علم على 326 صورة في الـ official test مشتركين في dup_group مع الـ train/val، فبقى عندنا test_clean فيها 674 صورة نظيفة تماماً. "
            "في src/transforms.py حطينا Grayscale(num_output_channels=3) عشان نعالج اختلاف L vs RGB ونمنع الموديل يعتمد على لون الملف، واستخدمنا augmentation محافظ (±10°، قلب أفقي بس لأن القلب الرأسي يبوظ تشريح المخ، و crop بسيط 0.9–1.0). "
            "وملاحظة ذكية للمناقشة: دالة compute_class_weights في src/data.py بترجع None لو نسبة الـ imbalance ≤ 1.5؛ وبما إن نسبتنا 1166/853 = 1.367 فالتدريب فعلياً اشتغل من غير class weights!"
        ),
        "details": [
            "Splits breakdown (splits.csv): train=4,000 (glioma 917, meningioma 1064, pituitary 1166, no_tumor 853) | val=1,000 (230, 265, 291, 214) | test=1,000 (254, 306, 300, 140) | test_clean=674 (192, 158, 186, 138).",
            "src/data.py:26–30 → Path portability fix: replaces Windows '\\' with '/' and resolves legacy dataset/brisc2025 paths even if stored under data/brisc2025.",
            "src/data.py:39–50 → compute_class_weights() returns None when max/min <= 1.5 (observed train ratio = 1.3669 → None).",
            "src/transforms.py:14–37 → Train: Grayscale(3)→Resize(224)→Rot(10)→HFlip(0.5)→RRC(224,0.9-1.0)→Jitter(0.1,0.1)→ToTensor→Normalize; Eval: Grayscale(3)→Resize(224)→ToTensor→Normalize.",
        ],
    },
    {
        "id": "part3",
        "step": "Part 3 · Custom Architectures & Shapes",
        "files": ["src/models/custom_cnn.py"],
        "title_en": "CustomCNN (cnn_v1, cnn_v2) & Hybrid CNNLSTM Architecture + Tensor Shape Trace",
        "title_ar": "تصميم الموديلات من الصفر (cnn_v1, cnn_v2, cnn_lstm) وتتبع مقاسات الـ Tensors خطوة بخطوة",
        "summary_en": (
            "src/models/custom_cnn.py provides three modular architectures sharing a 4-stage ConvBlock backbone (channels = 32, 64, 128, 256). "
            "Each ConvBlock runs [Conv2d(3×3, pad=1, bias=False) -> BatchNorm2d -> ReLU(inplace=True)] × 2 -> MaxPool2d(2) -> optional Dropout2d(p=drop2d). "
            "bias=False is deliberate because BatchNorm2d immediately adds a learnable shift β, making Conv bias redundant. "
            "Across the 4 blocks, spatial resolution halves cleanly: (B,3,224,224) → (B,32,112,112) → (B,64,56,56) → (B,128,28,28) → (B,256,14,14) with 1,173,216 parameters. "
            "CustomCNN (cnn_v1: dropout=0.0, drop2d=0.0; cnn_v2: dropout=0.4, drop2d=0.1) finishes with AdaptiveAvgPool2d(1) -> Flatten -> Dropout -> Linear(256, 4) = 1,174,244 total params (classifier is just 1,028 params!). "
            "CNNLSTM replaces AdaptiveAvgPool2d(1) with AdaptiveAvgPool2d((1, None)) -> squeeze(2) -> permute(0,2,1) -> (B, 14, 256) sequence of 14 spatial columns, "
            "feeds a 1-layer Bidirectional LSTM(256, hidden=128) (395,264 params), concatenates forward+backward final hidden states [h_n[-2], h_n[-1]] -> (B, 256) -> Dropout(0.4) -> Linear(256, 4) = 1,569,508 params. "
            "Weights are initialized via _init_weights(): Kaiming Normal (fan_out, relu) for Conv2d, ones/zeros for BatchNorm2d, and Normal(0, 0.01)/zeros for Linear."
        ),
        "summary_ar": (
            "ملف src/models/custom_cnn.py بيبني 3 موديلات من الصفر بنفس الـ backbone المكون من 4 ConvBlocks قنواتهم (32, 64, 128, 256). "
            "كل بلوك فيه طبقتين Conv2d(3×3, padding=1, bias=False) + BatchNorm2d + ReLU + MaxPool2d(2) + (اختياري Dropout2d). "
            "ليه bias=False؟ لأن BatchNorm2d فيها shift parameter (β) بتلغي أثر أي bias قبلها وتوفر عمليات. "
            "الشكل بيتدرج من 224×224 لـ 112 → 56 → 28 → 14 والـ channels لـ 256 (بعدد 1,173,216 params). "
            "في cnn_v1 (بدون dropout) و cnn_v2 (مع Dropout2d=0.1 و Dropout=0.4) بنعمل AdaptiveAvgPool2d(1) بدل Flatten ضخم، فالـ Linear(256, 4) بياخد 1,028 param بس (الإجمالي 1,174,244)! "
            "أما cnn_lstm فبيحول الـ (B, 256, 14, 14) لـ sequence من 14 عمود (B, 14, 256) ويدخلهم على Bidirectional LSTM(hidden=128) وياخد آخر hidden state من الاتجاهين [h_n[-2], h_n[-1]] عشان يصنف (الإجمالي 1,569,508 params)."
        ),
        "details": [
            "Block params: Block0(3→32)=10,208 | Block1(32→64)=55,552 | Block2(64→128)=221,696 | Block3(128→256)=885,760 | Classifier=1,028.",
            "Buffers: 1,928 BatchNorm running buffers across 8 BatchNorm2d layers (running_mean + running_var + num_batches_tracked).",
            "CNNLSTM BiLSTM params: 395,264 = 2 directions × 4 gates × (256×128 + 128×128 + 128 + 128).",
            "Initialization: kaiming_normal_(mode='fan_out', nonlinearity='relu') matches ReLU variance scaling.",
        ],
    },
    {
        "id": "part4",
        "step": "Part 4 · Transfer Learning (EfficientNet-B0)",
        "files": ["src/models/pretrained_efficientnet.py"],
        "title_en": "ImageNet-Pretrained EfficientNet-B0 Adaptation & Parameter Footprint",
        "title_ar": "تكييف موديل EfficientNet-B0 (Transfer Learning) مع تصنيف أورام المخ",
        "summary_en": (
            "src/models/pretrained_efficientnet.py loads torchvision's efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT) (~4.01M total params vs ~14.7M in Lab 5's VGG16!). "
            "Input (B, 3, 224, 224) passes through 9 feature stages (features[0..8], 4,007,548 params, using MBConv depthwise-separable inverted residuals + Squeeze-and-Excitation + SiLU) "
            "to produce (B, 1280, 7, 7), then avgpool -> (B, 1280, 1, 1) -> flatten -> (B, 1280). "
            "We adapt the head by preserving in_features=1280, setting classifier[0].p = 0.3 (up from torchvision default 0.2 for stronger MRI regularization), "
            "and replacing classifier[1] with nn.Linear(1280, 4) (5,124 params). Total trainable parameters: 4,012,672."
        ),
        "summary_ar": (
            "اخترنا EfficientNet-B0 لأنه خفيف ودقيق جداً (~4.01 مليون parameter مقارنة بـ 14.7 مليون في VGG16 اللي في Lab 5) ومناسب لحجم الداتا والـ 4GB VRAM. "
            "الصورة (B, 3, 224, 224) بتعدي على features[0..8] وتطلع (B, 1280, 7, 7)، ثم avgpool و flatten تبقى (B, 1280). "
            "التعديل في pretrained_efficientnet.py بسيط ومباشر: بنرفع الـ Dropout في classifier[0].p من 0.2 لـ 0.3 عشان نقلل الـ overfitting، ونبدل classifier[1] بطبقة Linear(1280, 4) بـ 5,124 parameter بس (إجمالي 4,012,672)."
        ),
        "details": [
            "Stage shapes on (B,3,224,224): f[0]→(B,32,112,112), f[1]→(B,16,112,112), f[2]→(B,24,56,56), f[3]→(B,40,28,28), f[4]→(B,80,14,14), f[5]→(B,112,14,14), f[6]→(B,192,7,7), f[7]→(B,320,7,7), f[8]→(B,1280,7,7).",
            "Why EfficientNet-B0 over VGG16? Compound scaling (depth/width/resolution) + MBConv + Squeeze-and-Excitation gives higher ImageNet accuracy with 3.6× fewer params than VGG16.",
            "Head parameters: 1280 × 4 + 4 = 5,124 (0.13% of model).",
        ],
    },
    {
        "id": "part5",
        "step": "Part 5 · Training Loops & Evaluation",
        "files": ["03_train.py", "03_train_pretrained.py", "src/evaluation.py"],
        "title_en": "Optimization, Differential Learning Rates, LR Scheduling, Early Stopping & Metrics",
        "title_ar": "مقارنة حلقة التدريب بين الموديلين، الـ Differential Learning Rates، الـ Early Stopping، والمقاييس",
        "summary_en": (
            "Both trainers share AdamW (weight_decay=1e-4), nn.CrossEntropyLoss(weight=class_weights), max epochs=20, early stopping patience=5, zero_grad(set_to_none=True), and best-checkpoint reload before testing. "
            "Key differences reflect scratch training vs fine-tuning: "
            "(1) Batch size: 32 in 03_train.py vs 16 in 03_train_pretrained.py (conservative VRAM footprint for EfficientNet activations); "
            "(2) Learning rates: uniform lr=1e-3 for CustomCNN vs Differential LRs for EfficientNet (features: 1e-4, classifier: 1e-3); "
            "(3) Scheduler & Selection: CustomCNN monitors val_macro_f1 with ReduceLROnPlateau(mode='max', factor=0.5, patience=2) and saves best val_f1 > best_val_f1; "
            "EfficientNet monitors val_loss with ReduceLROnPlateau(mode='min', factor=0.5, patience=2) and saves when val_loss < best_val_loss - 1e-4. "
            "src/evaluation.py computes exact accuracy, macro & weighted precision/recall/F1, per-class classification_report, confusion_matrix, and renders PNG plots."
        ),
        "summary_ar": (
            "السكريبتين 03_train.py و 03_train_pretrained.py بيشتركوا في AdamW(weight_decay=1e-4) و CrossEntropyLoss و 20 epoch و patience=5، وبيعيدوا تحميل أحسن checkpoint قبل اختبار الـ test و test_clean. "
            "لكن فيه 3 فروق مقصودة بين التدريب من الصفر والـ Transfer Learning: "
            "1) الـ batch size: 32 للـ CustomCNN مقابل 16 للـ EfficientNet (عشان الـ activations بتاعتها بتستهلك VRAM أكتر). "
            "2) الـ Learning Rate: موحد 1e-3 للـ CustomCNN، لكن Differential في EfficientNet (1e-4 للـ features عشان مانمسحش أوزان ImageNet، و 1e-3 للـ classifier head). "
            "3) معيار الـ Scheduler والـ Early Stopping: الـ CustomCNN بيراقب val_macro_f1 (mode='max') بينما EfficientNet بيراقب val_loss (mode='min' بحد تحسن 1e-4)؛ والاتنين بيستخدموا ReduceLROnPlateau(factor=0.5, patience=2)."
        ),
        "details": [
            "03_train.py:94 vs 03_train_pretrained.py:58 → CustomCNN evaluate() uses torch.inference_mode(); run_epoch() uses torch.set_grad_enabled(is_training).",
            "Note on CustomCNN val_macro_f1 vs EffNet val_loss: monitoring Macro-F1 treats all 4 tumor classes equally even when meningioma/no_tumor differ in difficulty; val_loss captures calibrated probability confidence.",
            "Outputs: models/{cnn_v2_best.pth | pretrained_efficientnet_b0.pth}, results/*_metrics.json, figures/*_{validation|test|test_clean}_confusion_matrix.png (gitignored by .gitignore).",
        ],
    },
    {
        "id": "part6",
        "step": "Part 6 · Experimental Results & Findings",
        "files": ["README.md"],
        "title_en": "Benchmark Results: Custom CNN (cnn_v2) vs EfficientNet-B0 Across Validation, Test & Test Clean",
        "title_ar": "النتائج التجريبية وتحليل الأخطاء: تفوق EfficientNet-B0 وتفسير فرق الـ Official Test عن Test Clean",
        "summary_en": (
            "Per README.md, ImageNet-pretrained EfficientNet-B0 dramatically outperforms scratch Custom CNN (cnn_v2) on every split: "
            "Validation (1,000 imgs): 99.70% acc / 0.9971 Macro-F1 vs 93.40% acc / 0.9340 Macro-F1. "
            "Official Test (1,000 imgs): 99.50% acc / 0.9952 Macro-F1 (test loss = 0.0162) vs 86.90% acc / 0.8676 Macro-F1 (+12.60 percentage points!). "
            "Test Clean (674 duplicate-free imgs): 99.41% acc / 0.9941 Macro-F1 vs 88.43% acc / 0.8845 Macro-F1. "
            "Per-class Official Test F1 for EfficientNet-B0: Glioma 0.9941, Meningioma 0.9934, Pituitary 0.9967, No Tumor 0.9964 — whereas Custom CNN struggled most on Meningioma (F1 = 0.7889). "
            "Crucial scientific nuance: EfficientNet-B0 maintained 99.41% on test_clean (only -0.09% from 99.50%), proving accuracy wasn't carried by the 326 flagged pHash duplicates — yet as README.md honestly notes, removing pHash d≤4 pairs does NOT guarantee patient-level split independence."
        ),
        "summary_ar": (
            "النتائج المسجلة في README.md بتثبت تفوق كاسح للـ Transfer Learning: "
            "• على الـ Official Test (1,000 صورة): EfficientNet-B0 جاب 99.50% Accuracy و 0.9952 Macro-F1 (و test loss = 0.0162)، مقارنة بـ 86.90% و 0.8676 لـ cnn_v2 — فرق +12.60 نقطة مئوية! "
            "• على مستوى الفئات: EfficientNet-B0 عدى 0.993 F1 في كل الأورام (أقلهم Meningioma = 0.9934 وأعلاهم Pituitary = 0.9967)، بينما cnn_v2 عانى في Meningioma (F1 = 0.7889). "
            "• على الـ test_clean (674 صورة بعد استبعاد الـ 326 cross-split duplicates): EfficientNet-B0 حافظ على 99.41% (نفس الأداء تقريباً)، و cnn_v2 ارتفع من 86.90% لـ 88.43% (لأن الـ 326 صورة المكررة فيها نسبة كبيرة meningioma=148). "
            "• الأمانة العلمية (مهم جداً للدكتور): ثبات النتيجة على test_clean بيثبت إن الدقة العالية مش بسبب الـ pHash duplicates، لكنه لوحده مايثبتش استقلالية المرضى (patient-level independence) لو فيه صور لنفس المريض بزوايا أوسع من threshold 4."
        ),
        "details": [
            "cnn_v2 generalization gap: 93.40% (val) → 86.90% (official test) = -6.50% drop; recovers to 88.43% on test_clean.",
            "Why did cnn_v2 improve on test_clean? Cross-split duplicate test images are disproportionately meningioma (148/326 = 45.4%) and pituitary (114/326 = 35.0%), and meningioma is cnn_v2's weakest class (F1=0.7889).",
            "Note on variants: cnn_v1 and cnn_lstm are fully implemented and runnable via 03_train.py --model, while README.md reports experimental benchmark tables for cnn_v2 and EfficientNet-B0.",
        ],
    },
]


MODEL_TRACES: dict[str, Any] = {
    "cnn_v2": {
        "name": "CustomCNN (cnn_v1 / cnn_v2)",
        "total_params": 1174244,
        "buffers": 1928,
        "layers": [
            {"layer": "Input Tensor", "op": "BRISCDataset + transforms.py", "out": "(B, 3, 224, 224)", "params": 0},
            {"layer": "features.0 (ConvBlock)", "op": "Conv(3→32, k=3, p=1)×2 + BN + ReLU + MaxPool(2) + [Drop2d(0.1)]", "out": "(B, 32, 112, 112)", "params": 10208},
            {"layer": "features.1 (ConvBlock)", "op": "Conv(32→64, k=3, p=1)×2 + BN + ReLU + MaxPool(2) + [Drop2d(0.1)]", "out": "(B, 64, 56, 56)", "params": 55552},
            {"layer": "features.2 (ConvBlock)", "op": "Conv(64→128, k=3, p=1)×2 + BN + ReLU + MaxPool(2) + [Drop2d(0.1)]", "out": "(B, 128, 28, 28)", "params": 221696},
            {"layer": "features.3 (ConvBlock)", "op": "Conv(128→256, k=3, p=1)×2 + BN + ReLU + MaxPool(2) + [Drop2d(0.1)]", "out": "(B, 256, 14, 14)", "params": 885760},
            {"layer": "pool", "op": "AdaptiveAvgPool2d(1)", "out": "(B, 256, 1, 1)", "params": 0},
            {"layer": "classifier.0–1", "op": "Flatten() + Dropout(0.0 in v1 / 0.4 in v2)", "out": "(B, 256)", "params": 0},
            {"layer": "classifier.2", "op": "Linear(256 → 4, bias=True)", "out": "(B, 4)", "params": 1028},
        ],
    },
    "cnn_lstm": {
        "name": "CNNLSTM (cnn_lstm)",
        "total_params": 1569508,
        "buffers": 1928,
        "layers": [
            {"layer": "Input Tensor", "op": "BRISCDataset + transforms.py", "out": "(B, 3, 224, 224)", "params": 0},
            {"layer": "features[0..3]", "op": "Same 4 ConvBlocks (3→32→64→128→256, Drop2d=0.1)", "out": "(B, 256, 14, 14)", "params": 1173216},
            {"layer": "height_pool + squeeze + permute", "op": "AdaptiveAvgPool2d((1, None)) → squeeze(2) → permute(0,2,1)", "out": "(B, 14, 256)", "params": 0},
            {"layer": "lstm", "op": "LSTM(256, 128, layers=1, bidirectional=True) → cat([h_n[-2], h_n[-1]])", "out": "(B, 256)", "params": 395264},
            {"layer": "classifier", "op": "Dropout(0.4) + Linear(256 → 4)", "out": "(B, 4)", "params": 1028},
        ],
    },
    "efficientnet_b0": {
        "name": "EfficientNet-B0 (Transfer Learning)",
        "total_params": 4012672,
        "buffers": 0,
        "layers": [
            {"layer": "Input Tensor", "op": "BRISCDataset + transforms.py (B=16 default)", "out": "(B, 3, 224, 224)", "params": 0},
            {"layer": "features[0..1]", "op": "Stem Conv2dNormActivation (3→32, s=2) + MBConv1 (32→16)", "out": "(B, 16, 112, 112)", "params": 2376},
            {"layer": "features[2..3]", "op": "MBConv6 stages (16→24→40)", "out": "(B, 40, 28, 28)", "params": 63354},
            {"layer": "features[4..5]", "op": "MBConv6 stages (40→80→112)", "out": "(B, 112, 14, 14)", "params": 786078},
            {"layer": "features[6..7]", "op": "MBConv6 stages (112→192→320)", "out": "(B, 320, 7, 7)", "params": 2743580},
            {"layer": "features[8]", "op": "1×1 Conv2dNormActivation projection (320→1280)", "out": "(B, 1280, 7, 7)", "params": 412160},
            {"layer": "avgpool + flatten", "op": "AdaptiveAvgPool2d(1) + Flatten(1)", "out": "(B, 1280)", "params": 0},
            {"layer": "classifier", "op": "Dropout(p=0.3) + Linear(1280 → 4)", "out": "(B, 4)", "params": 5124},
        ],
    },
}


RESULTS_DATA: dict[str, Any] = {
    "splits": [
        {
            "model": "Custom CNN (cnn_v2)",
            "split": "Validation (1,000)",
            "acc": 93.40,
            "p_macro": 0.9365,
            "r_macro": 0.9327,
            "f1_macro": 0.9340,
            "p_weighted": 0.9343,
            "r_weighted": 0.9340,
            "f1_weighted": 0.9335,
            "loss": None,
        },
        {
            "model": "Custom CNN (cnn_v2)",
            "split": "Official Test (1,000)",
            "acc": 86.90,
            "p_macro": 0.8660,
            "r_macro": 0.8838,
            "f1_macro": 0.8676,
            "p_weighted": 0.8770,
            "r_weighted": 0.8690,
            "f1_weighted": 0.8670,
            "loss": None,
        },
        {
            "model": "Custom CNN (cnn_v2)",
            "split": "Test Clean (674)",
            "acc": 88.43,
            "p_macro": 0.8894,
            "r_macro": 0.8883,
            "f1_macro": 0.8845,
            "p_weighted": 0.8918,
            "r_weighted": 0.8843,
            "f1_weighted": 0.8831,
            "loss": None,
        },
        {
            "model": "EfficientNet-B0",
            "split": "Validation (1,000)",
            "acc": 99.70,
            "p_macro": 0.9969,
            "r_macro": 0.9973,
            "f1_macro": 0.9971,
            "p_weighted": 0.9970,
            "r_weighted": 0.9970,
            "f1_weighted": 0.9970,
            "loss": None,
        },
        {
            "model": "EfficientNet-B0",
            "split": "Official Test (1,000)",
            "acc": 99.50,
            "p_macro": 0.9945,
            "r_macro": 0.9959,
            "f1_macro": 0.9952,
            "p_weighted": 0.9950,
            "r_weighted": 0.9950,
            "f1_weighted": 0.9950,
            "loss": 0.0162,
        },
        {
            "model": "EfficientNet-B0",
            "split": "Test Clean (674)",
            "acc": 99.41,
            "p_macro": 0.9940,
            "r_macro": 0.9941,
            "f1_macro": 0.9941,
            "p_weighted": 0.9941,
            "r_weighted": 0.9941,
            "f1_weighted": 0.9941,
            "loss": None,
        },
    ],
    "eff_per_class_f1": [
        {"class": "glioma", "f1": 0.9941},
        {"class": "meningioma", "f1": 0.9934},
        {"class": "pituitary", "f1": 0.9967},
        {"class": "no_tumor", "f1": 0.9964},
    ],
    "cnn_weakest_f1": {"class": "meningioma", "f1": 0.7889},
}


DEFENSE_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "Q01",
        "category": "Dataset & Task Alignment",
        "difficulty": "Core",
        "prompt_bilingual": (
            "EN: Why did you choose BRISC 2025, and how does it satisfy the FCIS Data Science project constraints?\n"
            "AR (مع المصطلحات): ليه اخترتوا dataset اسمها BRISC 2025 بالتحديد، وإزاي بتحقق شروط الـ Task Description بتاع الكلية؟"
        ),
        "lab_hint": "Task Description (Data science Task Description.pdf, Page 1): Kaggle dataset ≥ 5,000 observations + classification task + scratch model + pretrained model + train/val/test.",
        "answer_en": (
            "BRISC 2025 contains 6,000 radiologist-reviewed T1-weighted brain MRI slices (5,000 official train + 1,000 official test), "
            "exceeding the 5,000-image minimum while offering a realistic 4-class medical classification task (glioma, meningioma, pituitary, no_tumor) "
            "across three anatomical views (axial, coronal, sagittal). Crucially, it comes with an official held-out test split and structured metadata filenames, "
            "letting us benchmark a from-scratch CustomCNN against an ImageNet-pretrained EfficientNet-B0 under an identical preprocessing and evaluation protocol."
        ),
        "answer_ar": (
            "داتا BRISC 2025 فيها 6,000 صورة T1-weighted brain MRI (5,000 official train و 1,000 official test)، وده بيعدي شرط الكلية (minimum 5,000 images). "
            "كمان بتقدم 4 classes واضحة (glioma, meningioma, pituitary, no_tumor) متوزعة على 3 anatomical planes (axial, coronal, sagittal)، ومفصولة رسمياً لـ train و test، "
            "وده سمح لنا نقارن بشكل عادل بين Custom CNN مبني from scratch وموديل EfficientNet-B0 pretrained على نفس الـ pipeline."
        ),
        "evidence": "config.py:21 (CLASSES), data/audit_summary.json (total_images: 6000, train: 5000, test: 1000, corrupt: 0), dataset/brisc2025/README.md.",
        "code": 'CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]\nVAL_FRACTION = 0.20  # 20% of official 5,000 train -> 4,000 train / 1,000 val',
    },
    {
        "id": "Q02",
        "category": "Dataset & Task Alignment",
        "difficulty": "Core",
        "prompt_bilingual": (
            "EN: Why is your class order fixed in config.py, and what happens if a dataset folder order changes?\n"
            "AR (مع المصطلحات): ليه ثبتّوا ترتيب الـ CLASSES في config.py ومسبتوش PyTorch ImageFolder يرتبهم لوحده؟"
        ),
        "lab_hint": "Lab 3 Slide 26–27 (One-hot & fixed class indices) + Task Description (consistent evaluation across models).",
        "answer_en": (
            "Hardcoding CLASSES = ['glioma', 'meningioma', 'pituitary', 'no_tumor'] with CLASS_TO_IDX and IDX_TO_CLASS ensures label index 0..3 stays identical "
            "across 01_eda.py, 02_preprocess.py, CustomCNN, EfficientNet-B0, saved checkpoints, and confusion matrices. "
            "Note that alphabetical ImageFolder ordering would swap 'no_tumor' (index 2) before 'pituitary' (index 3), which would silently corrupt cross-model comparisons or checkpoint loading."
        ),
        "answer_ar": (
            "لو سيبنا ImageFolder يرتب بالـ alphabetical order كان هيحط no_tumor قبل pituitary (index 2 بدل 3)! "
            "تثبيت CLASSES في config.py وربطه بـ CLASS_TO_IDX و IDX_TO_CLASS بيضمن إن نفس الـ index (0..3) ثابت من أول الـ EDA لحد الـ checkpoints والـ confusion matrices في الموديلين."
        ),
        "evidence": "config.py:20–23 (CLASSES, CLASS_TO_IDX, IDX_TO_CLASS), 01_eda.py:63, 03_train.py:192, 03_train_pretrained.py:214.",
        "code": 'CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]\nCLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}\nIDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}',
    },
    {
        "id": "Q03",
        "category": "Dataset & Task Alignment",
        "difficulty": "Trick",
        "prompt_bilingual": (
            "EN: Your EfficientNet-B0 reached 99.50% test accuracy. Can doctors deploy this model directly for brain tumor diagnosis?\n"
            "AR (مع المصطلحات): الموديل جاب 99.50% على الـ test set — ده معناه إننا نقدر نستخدمه طبياً في المستشفيات لتشخيص الأورام؟"
        ),
        "lab_hint": "Lab 5 Slides 36–38 (Domain generalization limits) & README.md Sections 1, 10.2, 12.",
        "answer_en": (
            "No — and we explicitly warn against clinical claims in README.md. First, 2D T1 slices from a single public benchmark lack patient demographics, clinical history, T2/FLAIR sequences, and 3D volumetric context. "
            "Second, while test_clean removes pHash d≤4 cross-split duplicates, it still does not prove patient-level independence or external-hospital generalization. High benchmark accuracy proves transfer learning efficacy, not clinical validity."
        ),
        "answer_ar": (
            "لأ طبعاً، وإحنا كاتبين disclaimer صريح في README.md. أولاً الصور دي 2D T1 slices من dataset تعليمية مش 3D volumes ولا فيها T2/FLAIR أو بيانات المريض الإكلينيكية. "
            "ثانياً حتى بعد ما شيلنا الـ pHash near-duplicates في test_clean، ده لوحده مش بيثبت إن مفيش شرائح تانية لنفس المريض بزوايا أبعد أو إنها هتعمم على أجهزة أشعة في مستشفيات مختلفة."
        ),
        "evidence": "README.md:19, 429, 507.",
        "code": '# README.md:429\n"However, removing flagged duplicates alone does not establish complete independence or rule out every possible form of dataset leakage."',
    },
    {
        "id": "Q04",
        "category": "EDA & Leakage Prevention",
        "difficulty": "Core",
        "prompt_bilingual": (
            "EN: Why did you audit BOTH SHA-256 and perceptual hash (pHash) in 01_eda.py? Isn't SHA-256 enough?\n"
            "AR (مع المصطلحات): ليه في 01_eda.py دورتوا على التكرار بـ SHA-256 وكمان pHash؟ مش SHA-256 كفاية لوحده؟"
        ),
        "lab_hint": "Lab 4 Slide 2 (Pixel sensitivity / lighting & tiny shifts) + 01_eda.py audit pipeline.",
        "answer_en": (
            "SHA-256 only detects byte-identical files (we found 50 extra exact duplicate files and 7 cross-split exact groups). "
            "However, re-saving a JPEG, resizing from 512×512 to 369×369, or shifting brightness by 1% changes every byte and defeats SHA-256! "
            "Perceptual hashing (imagehash.phash) computes a 64-bit DCT frequency fingerprint invariant to minor compression/resizing, revealing 1,349 near-duplicate pairs (including 440 cross-split pairs) at Hamming distance ≤ 4."
        ),
        "answer_ar": (
            "الـ SHA-256 بيلقط الملفات المتطابقة byte-for-byte بس (ولقى 50 ملف مكرر بالظبط). لكن لو نفس صورة الـ MRI اتعملها resize أو JPEG re-compression أو تعديل بسيط في الإضاءة، الـ SHA-256 هيتغير تماماً! "
            "عشان كده استخدمنا perceptual hash (phash) اللي بيبص على الترددات البصرية للصورة (DCT)، وده كشف 1,349 زوج شبه متطابق (Hamming distance ≤ 4) منهم 440 زوج بين الـ train والـ test!"
        ),
        "evidence": "01_eda.py:21–26 (sha256_file), 01_eda.py:51–52, 79–99 (find_near_duplicates), config.py:33 (PHASH_THRESHOLD=4), data/audit_summary.json.",
        "code": 'phash_hex = str(imagehash.phash(gray))\n# Vectorized Hamming distance over uint64:\nxor = hashes[i + 1:] ^ hashes[i]\ndists = np.unpackbits(xor.view(np.uint8)).reshape(-1, 64).sum(axis=1)\nmatches = np.where(dists <= threshold)[0]',
    },
    {
        "id": "Q05",
        "category": "EDA & Leakage Prevention",
        "difficulty": "Deep",
        "prompt_bilingual": (
            "EN: Explain how UnionFind works in 02_preprocess.py and why you needed it before StratifiedGroupKFold.\n"
            "AR (مع المصطلحات): اشرح لي دور الـ UnionFind في 02_preprocess.py وليه معملتش group ID بسيط من الـ hash وخلاص؟"
        ),
        "lab_hint": "Lab 5 Notebook Cell 3 (naive train_test_split) vs project leakage-free engineering in 02_preprocess.py.",
        "answer_en": (
            "Near-duplication is transitive across pairs: if image A is within pHash distance ≤ 4 of B, and B is within ≤ 4 of C, then A, B, and C belong to the same similarity cluster even if d(A, C) = 6. "
            "UnionFind merges every exact SHA-256 group and every near-duplicate pair (idx_a, idx_b) into 4,886 connected components (dup_group). "
            "Passing groups=train_pool['dup_group'] into StratifiedGroupKFold guarantees the entire transitive cluster stays together in either train or val — verified by assert train_groups.isdisjoint(val_groups)."
        ),
        "answer_ar": (
            "لأن التشابه علاقة متعدية (transitive): ممكن صورة A قريبة من B (d≤4) و B قريبة من C (d≤4)، فلو مقسمناش على مستوى الـ connected component ممكن A تروح train و C تروح val! "
            "الـ UnionFind (مع path compression) بيجمع كل المتطابقين بالـ SHA-256 وكل أزواج الـ near_duplicate_pairs.csv في 4,886 مجموعة مترابطة (dup_group)، "
            "وبعدين نديها لـ StratifiedGroupKFold مع assert إنها متتقسمش بين train و val."
        ),
        "evidence": "02_preprocess.py:16–43 (UnionFind, assign_duplicate_groups), 02_preprocess.py:98–120 (StratifiedGroupKFold & disjoint assertion).",
        "code": 'df["dup_group"] = assign_duplicate_groups(df, pairs_df)\nsgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.SEED)\ntrain_idx, val_idx = next(sgkf.split(train_pool, y_strat, groups=train_pool["dup_group"]))\nassert train_groups.isdisjoint(val_groups)',
    },
    {
        "id": "Q06",
        "category": "EDA & Leakage Prevention",
        "difficulty": "Core",
        "prompt_bilingual": (
            "EN: Why did you stratify on label + '_' + plane instead of just label when splitting train and val?\n"
            "AR (مع المصطلحات): ليه عملت stratification على label + '_' + plane بدل الـ tumor label لوحده؟"
        ),
        "lab_hint": "Lab 5 Notebook Cell 3 (80/20 split) + EDA Figure 02 (02_plane_class_heatmap.png).",
        "answer_en": (
            "MRI appearance changes drastically between axial (top-down), coronal (front-back), and sagittal (side) planes — e.g., pituitary tumors look completely different in sagittal vs axial views. "
            "Stratifying on all 12 combinations (4 tumor classes × 3 planes) ensures the 1,000-image validation split mirrors the exact class-AND-viewpoint distribution of the 4,000-image training split, "
            "with a smart fallback to label-only if any stratum ever had fewer than 5 unique dup_groups."
        ),
        "answer_ar": (
            "شكل المخ والورم بيختلف جذرياً بين الـ axial والـ coronal والـ sagittal؛ مثلاً الـ pituitary واضح جداً في الـ sagittal عن الـ axial. "
            "فلو قسمنا على الـ class بس ممكن الـ val يقع فيها نسبة أكبر من زاوية واحدة! عشان كده عملنا strat_col = label + '_' + plane (12 فئة مركبة) مع fallback ذكي لو أي فئة فيها أقل من 5 مجموعات."
        ),
        "evidence": "02_preprocess.py:91–96, figures/02_plane_class_heatmap.png.",
        "code": 'strat_col = train_pool["label"] + "_" + train_pool["plane"]\nmin_groups_per_stratum = train_pool.groupby(strat_col)["dup_group"].nunique().min()\ny_strat = strat_col if min_groups_per_stratum >= 5 else train_pool["label"]',
    },
    {
        "id": "Q07",
        "category": "EDA & Leakage Prevention",
        "difficulty": "Deep",
        "prompt_bilingual": (
            "EN: What is test_clean, why are 326 images removed from it, and why did you still report the full 1,000-image official test?\n"
            "AR (مع المصطلحات): إيه فكرة الـ test_clean (674 صورة)؟ وليه مسحتوش الـ 326 صورة من الـ official test من الأول وخلاص؟"
        ),
        "lab_hint": "Task Description (comparable test evaluation) + 02_preprocess.py:107–108 + README.md Sections 2 & 9.",
        "answer_en": (
            "We NEVER delete official test images because benchmark comparability requires reporting on all 1,000 official test samples. "
            "Instead, 02_preprocess.py flags the 326 official test images whose dup_group overlaps with train/val (is_cross_split_dup=True: meningioma=148, pituitary=114, glioma=62, no_tumor=2), "
            "and src/data.py builds a 4th DataLoader ('test_clean', 674 images). Reporting BOTH proves whether accuracy came from memorizing leaked duplicates or genuine generalization."
        ),
        "answer_ar": (
            "إحنا ممنوع نعدل في الـ official test (1,000 صورة) عشان نقدر نقارن شغلنا بأي بحث تاني استخدم BRISC 2025. "
            "اللي عملناه إننا علمنا على 326 صورة في الـ test طلع ليهم near-duplicates في الـ train/val بعمود is_cross_split_dup، وعملنا loader إضافي اسمه test_clean فيه الـ 674 صورة الباقية. "
            "عرض النتيجتين مع بعض بيكشف هل الموديل كان حافظ صور متسربة ولا فعلاً اتعلم!"
        ),
        "evidence": "02_preprocess.py:107–108, src/data.py:71, 100–106, README.md:58–68, 418–430.",
        "code": 'trainval_groups = set(df.loc[df["split"].isin(["train", "val"]), "dup_group"])\ndf["is_cross_split_dup"] = (df["split"] == "test") & df["dup_group"].isin(trainval_groups)\ntest_clean_df = df[(df["split"] == "test") & (~df["is_cross_split_dup"])]',
    },
    {
        "id": "Q08",
        "category": "EDA & Leakage Prevention",
        "difficulty": "Trick",
        "prompt_bilingual": (
            "EN: Look at 01_eda.py line 91–94 — why is np.unpackbits reshaped to (-1, 64) after an earlier commented reshape(-1, 8)?\n"
            "AR (مع المصطلحات): في 01_eda.py ليه الـ vectorized pHash distance عملت reshape(-1, 64) على xor.view(np.uint8)؟"
        ),
        "lab_hint": "Code inspection of 01_eda.py:82–95 (Data science vectorization / binary Hamming distance).",
        "answer_en": (
            "Each 16-hex-character pHash is stored as one uint64 (8 bytes = 64 bits). Viewing the uint64 array as uint8 yields 8 bytes per hash, "
            "and np.unpackbits turns each byte into 8 bits — meaning 64 bits per image! Reshaping to (-1, 8) would only sum 1 byte instead of the full 64-bit hash; "
            "reshaping to (-1, 64).sum(axis=1) accurately computes the 64-bit Hamming distance across all N−i−1 candidate images in microseconds without Python nested loops."
        ),
        "answer_ar": (
            "لأن كل pHash طوله 64 bit (يعني uint64 = 8 bytes). لما نحول الـ uint64 لـ uint8 عشان نستخدم np.unpackbits، كل uint64 بيتفك لـ 64 bit. "
            "لو عملنا reshape(-1, 8) كان هيجمع كل byte لوحده مش الـ 64 bit كاملة، فعملنا reshape(-1, 64).sum(axis=1) عشان نحسب الـ Hamming distance لكل الصور بسرعة عالية بالـ vectorization."
        ),
        "evidence": "01_eda.py:83–95 (find_near_duplicates).",
        "code": 'xor = hashes[i + 1:] ^ hashes[i]\ndists = np.unpackbits(xor.view(np.uint8)).reshape(-1, 64).sum(axis=1)',
    },
    {
        "id": "Q09",
        "category": "Preprocessing & Transforms",
        "difficulty": "Core",
        "prompt_bilingual": (
            "EN: Why do you call im.convert('RGB') in BRISCDataset and IMMEDIATELY apply T.Grayscale(num_output_channels=3) in transforms.py?\n"
            "AR (مع المصطلحات): ليه في BRISCDataset بتحول الصورة لـ RGB وبعدها في transforms.py بتحولها تاني لـ Grayscale(num_output_channels=3)؟ ده مش تناقض؟"
        ),
        "lab_hint": "Lab 4 Slide 21 (Channel depth) + EDA audit_summary.json (3,134 RGB vs 2,866 L).",
        "answer_en": (
            "It looks redundant at first glance, but it is a deliberate anti-shortcut guarantee! "
            "Our EDA audit showed 3,134 images are saved in 'RGB' JPEG mode and 2,866 in 'L' (grayscale) mode. "
            "First calling T.Grayscale(num_output_channels=3) guarantees every image has identical grayscale intensity replicated across R=G=B (eliminating any spurious JPEG chroma artifact), "
            "while providing the 3 input channels expected by both CustomCNN(in_ch=3) and ImageNet-pretrained EfficientNet-B0."
        ),
        "answer_ar": (
            "لا مش تناقض ده تفكير هندسي لحماية الموديل! الـ EDA كشف إن 3,134 صورة محفوظة RGB و 2,866 محفوظة L (grayscale). "
            "لو سيبنا صور الـ RGB زي ما هي ممكن يكون فيها أي chroma/color artifacts تفرقها عن صور الـ L. "
            "استخدام Grayscale(num_output_channels=3) بيجبر كل الصور تبقى R=G=B بالظبط عشان يبقوا موحدين، وفي نفس الوقت يدوا 3 channels اللي EfficientNet-B0 متعود عليهم."
        ),
        "evidence": "src/data.py:32, src/transforms.py:15, 33, data/audit_summary.json:11–14.",
        "code": '# src/transforms.py\nT.Grayscale(num_output_channels=3),\nT.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),',
    },
    {
        "id": "Q10",
        "category": "Preprocessing & Transforms",
        "difficulty": "Core",
        "prompt_bilingual": (
            "EN: Why did you use IMAGENET_MEAN and IMAGENET_STD even for CustomCNN trained from scratch, and what did Lab 3 teach about normalization?\n"
            "AR (مع المصطلحات): ليه استخدمت IMAGENET_MEAN و IMAGENET_STD حتى مع الـ CustomCNN اللي بيتدرب from scratch؟ وإيه علاقته بـ Lab 3؟"
        ),
        "lab_hint": "Lab 3 Slides 29–30 (Min-Max [0,1] scaling and Z-score Standardization (x - x̄)/σ).",
        "answer_en": (
            "Lab 3 Slides 29–30 cover two scaling steps: scaling to [0,1] (done by T.ToTensor(), dividing uint8 by 255) and Z-score standardization (x - μ)/σ (done by T.Normalize). "
            "For EfficientNet-B0, ImageNet mean=(0.485,0.456,0.406) and std=(0.229,0.224,0.225) are mandatory to match pretrained weight statistics. "
            "We kept the exact same eval/train transforms for CustomCNN so both models receive bit-identical standardized input tensors (documented in custom_cnn.py's contract), ensuring a fair, controlled comparison — while BatchNorm2d inside CustomCNN immediately adapts per-channel scale anyway."
        ),
        "answer_ar": (
            "في Lab 3 Slides 29–30 اتعلمنا مرحلتين: تحويل لـ [0,1] (وده اللي بتعمله ToTensor) وبعدين Standardization بـ (x - μ)/σ (وده Normalize). "
            "طبعاً EfficientNet-B0 لازم ياخد ImageNet stats عشان متدرب عليها. لكننا وحدنا نفس الـ transforms مع CustomCNN عشان المقارنة تبقى عادلة 100% بنفس المدخلات بالظبط، وكمان CustomCNN فيه BatchNorm2d في أول بلوك بيظبط التوزيع أول بأول."
        ),
        "evidence": "config.py:30–31, src/transforms.py:25–26, 35–36, src/models/custom_cnn.py:5.",
        "code": 'IMAGENET_MEAN = (0.485, 0.456, 0.406)\nIMAGENET_STD = (0.229, 0.224, 0.225)\n# transforms.py:\nT.ToTensor(),\nT.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)',
    },
    {
        "id": "Q11",
        "category": "Preprocessing & Transforms",
        "difficulty": "Core",
        "prompt_bilingual": (
            "EN: Explain every data augmentation in get_train_transforms() — why no RandomVerticalFlip and why no augmentation on val/test?\n"
            "AR (مع المصطلحات): ليه عملت HorizontalFlip و Rotation ±10° بس ومستخدمتش VerticalFlip أو Hue jitter؟ وليه مفيش augmentation على الـ val/test؟"
        ),
        "lab_hint": "Lab 1 Slide 3 & Lab 4 Slide 2 (position/orientation/lighting invariance) + Medical MRI domain constraints.",
        "answer_en": (
            "MRI brain anatomy is approximately left-right symmetric (making RandomHorizontalFlip(p=0.5) anatomically realistic), "
            "and patient head tilt/zoom/scanner gain justify RandomRotation(10°), RandomResizedCrop(scale=0.90–1.0, ratio=0.95–1.05), and mild ColorJitter(brightness=0.1, contrast=0.1). "
            "RandomVerticalFlip would flip superior-to-inferior anatomy upside down (invalid brain MRI, e.g., pituitary sits inferiorly), and hue/saturation jitter makes no sense for grayscale T1 scans. "
            "Validation and test splits use get_eval_transforms() (deterministic resize + normalize only) so evaluation metrics measure real performance on unaltered scans."
        ),
        "answer_ar": (
            "تشريح المخ متماثل يمين-شمال فـ HorizontalFlip(0.5) منطقي جداً طبياً، وميل الرأس البسيط أو فرق زوم/إضاءة الجهاز مبرر لـ Rotation(±10°) و RandomResizedCrop(0.9-1.0) و ColorJitter(0.1). "
            "لكن RandomVerticalFlip هيقلب المخ رأس على عقب (وده مستحيل طبياً ويبوظ تمييز مكان الـ pituitary مثلاً)، والـ Hue ملوش معنى في صور أبيض وأسود. "
            "وطبعاً الـ validation والـ test لازم يكونوا deterministic من غير augmentation عشان نقيس الأداء الحقيقي."
        ),
        "evidence": "src/transforms.py:8–37, src/data.py:73–76, figures/07_augmented_samples.png.",
        "code": 'T.RandomRotation(degrees=10),\nT.RandomHorizontalFlip(p=0.5),\nT.RandomResizedCrop(size=config.IMAGE_SIZE, scale=(0.90, 1.0), ratio=(0.95, 1.05)),\nT.ColorJitter(brightness=0.1, contrast=0.1)',
    },
    {
        "id": "Q12",
        "category": "Preprocessing & Transforms",
        "difficulty": "Trick",
        "prompt_bilingual": (
            "EN: Did your training actually use weighted CrossEntropyLoss? Check your compute_class_weights() logic carefully!\n"
            "AR (مع المصطلحات): في التدريب الفعلي، هل CrossEntropyLoss اشتغلت بـ class weights ولا لأ؟ ركز في الشرط اللي في compute_class_weights!"
        ),
        "lab_hint": "Data audit ratio (audit_summary.json) + src/data.py:39–50 + README.md Section 3.5.",
        "answer_en": (
            "Great catch — NO, it ran unweighted! In src/data.py, compute_class_weights() intentionally returns None whenever max_count / min_count <= 1.5. "
            "In our 4,000-image training split, counts are pituitary=1,166, meningioma=1,064, glioma=917, no_tumor=853, giving ratio = 1166 / 853 = 1.3669 <= 1.5! "
            "So class_weights returned None and nn.CrossEntropyLoss(weight=None) was used — avoiding unnecessary gradient distortion on a nearly balanced dataset while keeping the safeguard ready if a future subset ever exceeds 1.5× imbalance."
        ),
        "answer_ar": (
            "سؤال فخ ممتاز! الإجابة: لأ، التدريب الفعلي اشتغل من غير class weights (weight=None)! "
            "لأن دالة compute_class_weights في src/data.py حاطة شرط: if ratio <= 1.5: return None. "
            "وفي الـ train split بتاعنا (4,000 صورة)، أكبر class هي pituitary (1,166) وأصغرها no_tumor (853)، والنسبة 1.367 أقل من 1.5؛ فالدالة رجعت None عشان مانعوجش الـ gradients عالفاضي."
        ),
        "evidence": "src/data.py:39–50, 03_train.py:129–132, 03_train_pretrained.py:138–140, data/audit_summary.json:10.",
        "code": 'ratio = float(counts.max() / counts.min())  # 1166 / 853 = 1.3669\nif ratio <= 1.5:\n    return None',
    },
    {
        "id": "Q13",
        "category": "Custom CNN & CNN-LSTM",
        "difficulty": "Core",
        "prompt_bilingual": (
            "EN: Trace the tensor shapes from input to output in CustomCNN (cnn_v2) and verify why bias=False is set on Conv2d.\n"
            "AR (مع المصطلحات): امشي معايا على الـ tensor shapes في CustomCNN من أول (B,3,224,224) لحد الـ logits، وقولي ليه حطيت bias=False في Conv2d؟"
        ),
        "lab_hint": "Lab 4 Slide 18 (output size formula) & Slides 23–24 (MaxPool) + Lab 5 Slide 27 (Conv vs FC params).",
        "answer_en": (
            "Input is (B, 3, 224, 224). Each ConvBlock applies two 3×3 Convs with padding=1, stride=1 — by Lab 4 Slide 18: (n - 3 + 2·1)/1 + 1 = n, so spatial size stays unchanged — then MaxPool2d(2) halves H and W: "
            "Block0 -> (B, 32, 112, 112), Block1 -> (B, 64, 56, 56), Block2 -> (B, 128, 28, 28), Block3 -> (B, 256, 14, 14). "
            "Then AdaptiveAvgPool2d(1) -> (B, 256, 1, 1) -> Flatten -> (B, 256) -> Dropout(0.4) -> Linear(256, 4) -> (B, 4). "
            "We set bias=False on Conv2d because BatchNorm2d immediately subtracts the channel mean (cancelling any constant bias) and learns its own shift β!"
        ),
        "answer_ar": (
            "المدخل (B, 3, 224, 224). كل ConvBlock بيعمل اتنين Conv2d(3×3, padding=1) فالمقاس يثبت (تطبيق معادلة Lab 4 Slide 18)، وبعدين MaxPool2d(2) يقسم الطول والعرض على 2: "
            "112×112 (32 ch) → 56×56 (64 ch) → 28×28 (128 ch) → 14×14 (256 ch). بعدها AdaptiveAvgPool2d(1) و Flatten تدينا (B, 256) ثم Linear(256, 4) يطلع (B, 4). "
            "وحطينا bias=False في Conv2d لأن BatchNorm2d بعدها بتطرح الـ mean (فبتلغي الـ bias) وبتحط shift parameter β خاص بيها."
        ),
        "evidence": "src/models/custom_cnn.py:21–82 (ConvBlock, _make_features, CustomCNN).",
        "code": 'nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),  # BatchNorm supplies bias shift\nnn.BatchNorm2d(out_ch),\nnn.ReLU(inplace=True),\n...\nnn.MaxPool2d(kernel_size=2)',
    },
    {
        "id": "Q14",
        "category": "Custom CNN & CNN-LSTM",
        "difficulty": "Deep",
        "prompt_bilingual": (
            "EN: Why did you use AdaptiveAvgPool2d(1) instead of Flatten() + Dense(256) like Lab 4's MNIST notebook?\n"
            "AR (مع المصطلحات): ليه استخدمت AdaptiveAvgPool2d(1) قبل الـ Linear ومستعملتش Flatten() مباشرة زي نوتبوك MNIST بتاع Lab 4؟"
        ),
        "lab_hint": "Lab 4 MNIST Notebook (Dense 1200→256 = 307,456 = 83% params) & Lab 5 Slide 27 (LeNet FC = 95.8% params).",
        "answer_en": (
            "Before pooling, features outputs (B, 256, 14, 14) — flattening directly gives 256 × 14 × 14 = 50,176 features! "
            "Connecting 50,176 to even a 256-unit Dense layer would explode the head to 12.8 MILLION parameters — 11× larger than the entire CNN backbone and guaranteed to overfit 4,000 images! "
            "AdaptiveAvgPool2d(1) spatially averages each of the 256 feature maps down to (B, 256), cutting classifier parameters to just 1,028 (256×4+4 = 0.088% of the 1,174,244 total) while adding spatial translation robustness."
        ),
        "answer_ar": (
            "في Lab 4 و Lab 5 شوفنا إن الـ Flatten + Dense بياخد 83% لـ 96% من أوزان الشبكة! عند مقاسنا (256×14×14 = 50,176)، لو عملنا Flatten مع Dense(256) كنا هنضيف 12.8 مليون parameter وده هيعمل overfitting فوراً على 4,000 صورة. "
            "استخدام AdaptiveAvgPool2d(1) حولهم لـ 256 رقم بس، فبقت طبقة الـ Linear(256, 4) فيها 1,028 parameter فقط (أقل من 0.1% من الموديل)!"
        ),
        "evidence": "src/models/custom_cnn.py:73–78; Lab 4 Notebook Cell 22; Lab 5 Slide 27.",
        "code": 'self.pool = nn.AdaptiveAvgPool2d(1)\nself.classifier = nn.Sequential(\n    nn.Flatten(),\n    nn.Dropout(p=dropout),\n    nn.Linear(channels[-1], num_classes),  # 256*4 + 4 = 1,028 params\n)',
    },
    {
        "id": "Q15",
        "category": "Custom CNN & CNN-LSTM",
        "difficulty": "Core",
        "prompt_bilingual": (
            "EN: Compare cnn_v1 vs cnn_v2 — what architectural change improved regularization and how do Dropout2d and Dropout differ?\n"
            "AR (مع المصطلحات): إيه الفرق بين cnn_v1 و cnn_v2 في الكود، وليه استخدمت Dropout2d في الـ ConvBlocks و Dropout عادي في الـ classifier؟"
        ),
        "lab_hint": "Week 6 Slides 7–9 (Dropout) + Task Description Step 8 (Modify layers to prevent overfitting).",
        "answer_en": (
            "Both cnn_v1 and cnn_v2 have identical parameter counts (1,174,244), but cnn_v1 has dropout=0.0 and drop2d=0.0 (unregularized baseline), "
            "while cnn_v2 adds Dropout2d(p=0.1) at the end of all 4 ConvBlocks and Dropout(p=0.4) before Linear(256, 4). "
            "Standard Dropout zeros isolated pixels, which fails in CNNs because adjacent pixels in a 2D feature map are highly correlated and leak the same signal. "
            "Dropout2d drops entire 2D feature channels during training, forcing convolutional filters not to co-adapt."
        ),
        "answer_ar": (
            "الموديلين cnn_v1 و cnn_v2 ليهم نفس عدد الـ parameters (1,174,244)، بس cnn_v1 من غير أي Dropout. في cnn_v2 ضفنا Dropout2d(0.1) جوه كل ConvBlock و Dropout(0.4) قبل الـ Linear. "
            "الفرق المهم: في الـ 2D feature maps البكسلات المتجاورة شايلة نفس المعلومة تقريباً، فلو طفيت بكسلات عشوائية بالـ Dropout العادي المعلومات هتتسرب من اللي جنبها؛ إنما Dropout2d بيطفي channel كاملة فبيجبر الشبكة تعتمد على features متنوعة."
        ),
        "evidence": "src/models/custom_cnn.py:35–36, 76, 128–133.",
        "code": 'if name == "cnn_v1": return CustomCNN(dropout=0.0, drop2d=0.0)\nif name == "cnn_v2": return CustomCNN(dropout=0.4, drop2d=0.1)',
    },
    {
        "id": "Q16",
        "category": "Custom CNN & CNN-LSTM",
        "difficulty": "Deep",
        "prompt_bilingual": (
            "EN: How can an LSTM work on 2D brain MRI images in CNNLSTM, and where do the 395,264 LSTM parameters come from?\n"
            "AR (مع المصطلحات): إزاي أصلاً دخلت صور 2D MRI على LSTM في cnn_lstm (وهي بتاعت sequences!)، وجبت رقم 395,264 parameter إزاي؟"
        ),
        "lab_hint": "Lab 7 Slide 19 (final output classification) & Lab 8 Slides 9–20 (4 gates, parameter growth).",
        "answer_en": (
            "In CNNLSTM, the CNN backbone extracts a (B, 256, 14, 14) spatial grid. AdaptiveAvgPool2d((1, None)) collapses height while keeping the 14 horizontal columns: (B, 256, 1, 14) -> squeeze(2) -> permute(0, 2, 1) -> (B, 14, 256). "
            "We treat those 14 left-to-right columns as 14 sequence steps (each a 256-d spatial summary), letting a Bidirectional LSTM scan anatomical asymmetry across the brain and read only the final forward+backward states [h_n[-2], h_n[-1]] -> (B, 256) (citing Lab 7!). "
            "Per Lab 8 Slide 20, LSTMs have 4 gate projections (f_t, i_t, C'_t, o_t): per direction 4 × (256×128 + 128×128 + 128 + 128) = 197,632; ×2 directions = 395,264 parameters!"
        ),
        "answer_ar": (
            "الفكرة إن الـ CNN بتطلع خريطة (B, 256, 14, 14)؛ بنعمل AdaptiveAvgPool2d((1, None)) عشان نضغط الارتفاع ونسيب الـ 14 عمود أفقي، ونقلبهم بـ permute(0,2,1) فيبقوا (B, 14, 256) — يعني 14 timestep من شمال المخ ليمينه! "
            "بعدها Bidirectional LSTM(256, 128) بيمشي في الاتجاهين وناخد الـ final hidden state بس [h_n[-2], h_n[-1]] (زي Lab 7 Slide 19). "
            "وحسب Lab 8 فيها 4 gates (forget, input, cell candidate, output) ففي الاتجاه الواحد: 4 × (256×128 + 128×128 + 256) = 197,632، وبما إنه Bidirectional نضرب في 2 = 395,264 parameter."
        ),
        "evidence": "src/models/custom_cnn.py:85–125 (CNNLSTM), custom_cnn.py:89 (Lab 7 reference).",
        "code": 'x = self.features(x)                # (B, 256, 14, 14)\nx = self.height_pool(x).squeeze(2)  # (B, 256, 14)\nx = x.permute(0, 2, 1)              # (B, 14, 256)\n_, (h_n, _) = self.lstm(x)          # h_n: (2, B, 128)\nh = torch.cat([h_n[-2], h_n[-1]], dim=1)  # (B, 256)',
    },
    {
        "id": "Q17",
        "category": "Transfer Learning & EfficientNet-B0",
        "difficulty": "Core",
        "prompt_bilingual": (
            "EN: Why did you choose EfficientNet-B0 over heavier models like VGG16 (used in Lab 5) or ResNet-50?\n"
            "AR (مع المصطلحات): ليه اخترت EfficientNet-B0 بالذات للـ Transfer Learning ومستعملتش VGG16 زي Lab 5 أو ResNet-50؟"
        ),
        "lab_hint": "Lab 5 Slides 30–31 + Lab 5 Notebook (VGG16 = 14.7M base params) + config.py hardware note (4GB VRAM).",
        "answer_en": (
            "VGG16's convolutional base alone has 14,714,688 parameters (Lab 5 Notebook Cell 13) and ResNet-50 has ~23.5M parameters, while EfficientNet-B0 achieves superior ImageNet representations with only 4,012,672 parameters total (3.67× smaller than VGG16 alone)! "
            "Because BRISC 2025 has 4,000 training images and our workstation budget includes 4GB VRAM GPUs (Quadro P2000 note in config.py), EfficientNet-B0's compound scaling + MBConv + Squeeze-and-Excitation gives faster convergence, lower memory usage, and less overfitting risk."
        ),
        "answer_ar": (
            "في Lab 5 نوتبوك شفنا إن VGG16 لوحده بدون الـ head كان 14.7 مليون parameter، وكمان ResNet-50 تقيل (~23.5 مليون). "
            "لكن EfficientNet-B0 بـ 4.01 مليون parameter بس (أصغر 3.6 مرة من VGG16) بيستخدم MBConv و Squeeze-and-Excitation عشان يدينا تمثيل أقوى بـ VRAM أقل (مناسب لـ 4GB VRAM) وخطر overfitting أقل على 4,000 صورة."
        ),
        "evidence": "src/models/pretrained_efficientnet.py:10–22, config.py:35, README.md:182, Lab 5 Notebook Cell 13.",
        "code": 'weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None\nmodel = efficientnet_b0(weights=weights)\ninput_features = model.classifier[1].in_features  # 1280\nmodel.classifier[1] = nn.Linear(input_features, num_classes)  # 4\nmodel.classifier[0].p = dropout  # 0.3',
    },
    {
        "id": "Q18",
        "category": "Transfer Learning & EfficientNet-B0",
        "difficulty": "Core",
        "prompt_bilingual": (
            "EN: Why didn't you freeze the EfficientNet backbone completely like Stage 1 of Lab 5? How did you apply Lab 5's fine-tuning rules?\n"
            "AR (مع المصطلحات): ليه مجمدتش الـ features في EfficientNet-B0 خالص زي ما عملنا في Stage 1 في Lab 5؟ وإزاي طبقت قواعد Fine-Tuning بتاعت Lab 5؟"
        ),
        "lab_hint": "Lab 5 Slides 34–38 (3 Guiding Principles for Fine-Tuning) & Lab 5 Notebook Cell 22 (smaller LR 1e-5).",
        "answer_en": (
            "By Lab 5 Guiding Principles 2 & 3 (Slides 37–38): ImageNet is natural color photos whereas BRISC is grayscale T1 brain MRIs (domain shift), AND we have 4,000 training images (enough to adapt deeper filters without catastrophic overfitting). "
            "Freezing the backbone completely limits us to ImageNet high-level object detectors (dog/car parts). "
            "Instead of freezing, 03_train_pretrained.py uses Differential Learning Rates in AdamW: features get lr=1e-4 (10× smaller, preserving low-level Gabor/edge primitives) while the newly initialized Linear(1280, 4) classifier gets lr=1e-3 (adapting rapidly)!"
        ),
        "answer_ar": (
            "حسب القاعدة التانية والتالتة في Lab 5 Slides 37–38: الداتا بتاعتنا MRI مختلفة عن صور ImageNet الطبيعية (domain gap) وفي نفس الوقت عندنا 4,000 صورة يكفوا لتعديل الأوزان العميقة. "
            "فبدل ما نجمد الـ backbone خالص، استخدمنا Differential Learning Rates في AdamW: الـ features بتاخد lr=1e-4 (عشان نعدلها بهدوء من غير ما ندمر الأوزان الجاهزة)، والـ classifier الجديد بياخد lr=1e-3 عشان يتعلم بسرعة."
        ),
        "evidence": "03_train_pretrained.py:142–154, Lab 5 Slides 36–38.",
        "code": 'optimizer = AdamW([\n    {"params": model.features.parameters(), "lr": 1e-4},\n    {"params": model.classifier.parameters(), "lr": 1e-3},\n], weight_decay=1e-4)',
    },
    {
        "id": "Q19",
        "category": "Transfer Learning & EfficientNet-B0",
        "difficulty": "Deep",
        "prompt_bilingual": (
            "EN: How does ImageNet pretraining help Brain MRI when ImageNet has dogs and cars, not brain tumors?\n"
            "AR (مع المصطلحات): دكتور ممكن يسأل: ImageNet كلها قطط وعربيات، إزاي فادت الموديل في أشعة أورام المخ لدرجة إنه فرق +12.6% عن Custom CNN؟"
        ),
        "lab_hint": "Lab 5 Slides 28–31 (Early layers learn universal primitive edges/textures; hardest to train from scratch due to vanishing gradients).",
        "answer_en": (
            "As Lab 5 Slides 28–31 explain, early CNN layers learn universal primitive features — oriented edges, intensity gradients, corners, and boundary textures — which are notoriously slow and noisy to learn from scratch on only 4,000 images due to gradient attenuation across deep layers. "
            "Brain MRI tumor classification heavily depends on precisely those boundary textures, contrast transitions, and subtle morphological contours (e.g., dural tail/capsular edges in meningioma vs infiltrative glioma margins). "
            "Pretrained EfficientNet-B0 starts with crystal-clear multiscale edge/texture filters on Epoch 1, then gently adapts its upper MBConv stages with lr=1e-4."
        ),
        "answer_ar": (
            "زي ما Lab 5 Slides 28–31 بتوضح، الطبقات الأولى في أي CNN بتتعلم primitive visual features عامة زي الحواف والزوايا وتدرجات الإضاءة والـ textures، ودي أصعب حاجة تتعلم من الصفر على 4,000 صورة بس. "
            "تشخيص أورام المخ في الـ MRI بيعتمد بالأساس على حدود الورم والـ texture بتاعه (مثلاً الفرق بين حواف الـ meningioma الواضحة وتغلغل الـ glioma). "
            "فـ EfficientNet-B0 بدأ التدريب وعنده فلاتر بصرية ممتازة جاهزة من Epoch 1، ومحتاج بس يظبط الطبقات العليا بـ lr=1e-4."
        ),
        "evidence": "Lab 5 Slides 28–31, README.md:406–417 (+12.60 percentage points test gap).",
        "code": '# EfficientNet-B0 Official Test: 99.50% (loss 0.0162) vs CustomCNN cnn_v2: 86.90%',
    },
    {
        "id": "Q20",
        "category": "Transfer Learning & EfficientNet-B0",
        "difficulty": "Trick",
        "prompt_bilingual": (
            "EN: Why does 03_train_pretrained.py default to batch_size=16 when config.BATCH_SIZE is 32?\n"
            "AR (مع المصطلحات): ليه سكريبت 03_train_pretrained.py حط default batch_size=16 رغم إن config.py كاتب BATCH_SIZE=32؟"
        ),
        "lab_hint": "Lab 3 Slide 5 (Typical mini batch sizes are 16, 32) + config.py:35–36 (4GB VRAM Quadro P2000).",
        "answer_en": (
            "Both 16 and 32 are recommended mini-batch sizes in Lab 3 Slide 5. While CustomCNN has only 8 Conv2d layers (~1.17M params), "
            "EfficientNet-B0 runs 16 MBConv inverted residual blocks (expanding channels by 6× internally before depthwise conv!) plus Squeeze-and-Excitation layers, storing much larger intermediate activation tensors for backpropagation. "
            "Using batch_size=16 keeps peak GPU memory safely within 4GB VRAM (e.g., Quadro P2000) while giving 250 noisy-yet-regularizing gradient updates per epoch instead of 125."
        ),
        "answer_ar": (
            "الاتنين من الأحجام القياسية في Lab 3 Slide 5 (16 و 32). لكن EfficientNet-B0 رغم إن أوزانه 4 مليون بس، إلا إن بلوكات الـ MBConv بتوسع الـ channels 6 أضعاف داخلياً أثناء الـ forward pass، فبتحجز VRAM أكبر بكتير للـ activations أثناء الـ backprop! "
            "عشان كده --batch-size 16 بيحمي كارت الـ 4GB VRAM من Out-of-Memory وكمان بيزود عدد خطوات التحديث في الـ epoch لـ 250 خطوة بدل 125."
        ),
        "evidence": "03_train_pretrained.py:110, config.py:35–36, Lab 3 Slide 5.",
        "code": '# 03_train_pretrained.py:110\nparser.add_argument("--batch-size", type=int, default=16, help="Batch size for all data splits.")',
    },
    {
        "id": "Q21",
        "category": "Training, Regularization & Metrics",
        "difficulty": "Core",
        "prompt_bilingual": (
            "EN: Why did you choose AdamW(weight_decay=1e-4) instead of plain SGD or standard Adam?\n"
            "AR (مع المصطلحات): ليه استخدمت AdamW مع weight_decay=1e-4 بدل SGD أو Adam العادي؟"
        ),
        "lab_hint": "Week 6 Slides 5–6 (L2 penalty) & Slides 14–22 (Momentum, RMSProp, Adam) + 03_train.py:133.",
        "answer_en": (
            "As Week 6 Slides 21–22 show, Adam combines Momentum (1st moment m_t) and RMSProp (2nd moment v_t) with bias correction, converging much faster than plain SGD without per-layer step tuning. "
            "However, adding L2 penalty directly inside standard Adam's loss couples weight decay with the adaptive gradient scaling (1/√v̂_t), weakening regularization on weights with large gradients. "
            "AdamW decouples L2 weight decay (1e-4) directly into the parameter update step, giving clean, consistent regularization across both CustomCNN and EfficientNet-B0."
        ),
        "answer_ar": (
            "في Week 6 شفنا إن Adam بيجمع بين Momentum و RMSProp فبيوصل للحل أسرع بكتير من SGD. "
            "لكن المشكلة في Adam العادي إنه لما تحطله L2 regularization بيقسم عقوبة الأوزان على √v̂_t فبتتأثر بالـ adaptive scaling. "
            "الـ AdamW بيفصل الـ weight_decay=1e-4 مباشرة في خطوة تحديث الوزن (decoupled weight decay)، فبيدي regularization أنظف وأثبت."
        ),
        "evidence": "03_train.py:133–137, 03_train_pretrained.py:142–154, Week 6 Slides 5–6, 21–22.",
        "code": 'optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)',
    },
    {
        "id": "Q22",
        "category": "Training, Regularization & Metrics",
        "difficulty": "Deep",
        "prompt_bilingual": (
            "EN: Why did 03_train.py monitor val_macro_f1 (mode='max') while 03_train_pretrained.py monitored val_loss (mode='min')?\n"
            "AR (مع المصطلحات): ليه Custom CNN بيراقب val_macro_f1 للـ Scheduler و الـ Early Stopping بينما EfficientNet بيراقب val_loss؟"
        ),
        "lab_hint": "Week 6 Slide 2 & 11 (val_loss early stopping) + evaluation criteria for multi-class problems.",
        "answer_en": (
            "On a from-scratch CustomCNN with mild class imbalance (no_tumor=853 vs pituitary=1,166), monitoring val_macro_f1 forces the scheduler and checkpoint selector to wait until ALL 4 classes improve equally rather than favoring majority classes. "
            "Conversely, EfficientNet-B0 reaches ~99.5%+ accuracy quickly — at that ceiling, accuracy/F1 changes become discrete plateaus (one single validation image flips F1 by ~0.001), whereas continuous Cross-Entropy val_loss (with 1e-4 min improvement threshold) remains smooth and selects the best-calibrated, most confident checkpoint!"
        ),
        "answer_ar": (
            "في CustomCNN اللي لسه بيتعلم من الصفر، val_macro_f1 بيضمن إن الموديل يحسن الـ 4 فئات بالتساوي وميسيبش الـ no_tumor أو meningioma. "
            "أما في EfficientNet-B0 فالدقة بتوصل فوق 99% بسرعة، وعند المستوى ده val_accuracy أو F1 بيتحركوا قفزات صغيرة متقطعة (صورة واحدة من 1000 تفرق 0.1%)، بينما الـ val_loss مستمر وحساس حتى لثقة الاحتمالات (calibration)، فمراقبته (بشرط تحسن 1e-4) بتختار أحسن وأثبت checkpoint."
        ),
        "evidence": "03_train.py:138–143, 182–200 vs 03_train_pretrained.py:156, 200–236.",
        "code": '# CustomCNN: ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2) on val_f1\n# EffNet-B0: ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2) on val_loss (< best_val_loss - 1e-4)',
    },
    {
        "id": "Q23",
        "category": "Training, Regularization & Metrics",
        "difficulty": "Core",
        "prompt_bilingual": (
            "EN: Why do you evaluate using Macro-F1 in addition to Accuracy and Weighted-F1, and what does torch.inference_mode() do?\n"
            "AR (مع المصطلحات): ليه مهتمين بالـ Macro-F1 جنب الـ Accuracy والـ Weighted-F1؟ وإيه لازمة torch.inference_mode() و model.eval()؟"
        ),
        "lab_hint": "Week 6 Slide 9 (dropout off in eval) + Lab 3/Evaluation best practices + src/evaluation.py.",
        "answer_en": (
            "Accuracy and Weighted-F1 weight classes by sample size (e.g., test set has 306 meningioma & 300 pituitary vs only 140 no_tumor), so poor performance on a smaller class can hide behind overall accuracy. "
            "Macro-F1 averages F1 equally across all 4 tumor classes (1/4 weight each), instantly exposing CustomCNN's meningioma weakness (F1=0.7889). "
            "During evaluation, model.eval() freezes BatchNorm running stats and disables Dropout (Week 6 Slide 9), while torch.inference_mode() (or set_grad_enabled(False)) disables autograd tracking and view-versioning for faster, lower-memory inference."
        ),
        "answer_ar": (
            "الـ Accuracy والـ Weighted-F1 بيدوا وزن أكبر للكلاسات الكبيرة (مثلاً في الـ test الـ meningioma 306 والـ no_tumor 140 بس)، إنما Macro-F1 بيدي ربع الوزن لكل كلاس بالتساوي فبيكشف لو الموديل ضعيف في فئة واحدة (زي meningioma في cnn_v2 = 0.7889). "
            "ووقت التقييم: model.eval() بتطفي الـ Dropout وتثبت إحصائيات الـ BatchNorm، و torch.inference_mode() بتمنع بناء الـ computation graph فبتوفر RAM ووقت."
        ),
        "evidence": "src/evaluation.py:44–92, 03_train.py:85–101, 03_train_pretrained.py:46, 58.",
        "code": 'model.eval()\nwith torch.inference_mode():\n    logits = model(images)',
    },
    {
        "id": "Q24",
        "category": "Experimental Results & Analysis",
        "difficulty": "Deep",
        "prompt_bilingual": (
            "EN: Look closely at your README results: why did CustomCNN drop from 93.40% (val) to 86.90% (official test), yet JUMP UP to 88.43% on test_clean?\n"
            "AR (مع المصطلحات): سؤال دقيق جداً من نتايجكم في README.md: ليه CustomCNN وقع من 93.40% في الـ val لـ 86.90% في الـ official test، لكنه زاد لـ 88.43% على الـ test_clean (اللي أصلاً شيلنا منه المكررات)؟"
        ),
        "lab_hint": "Week 6 Slide 2 (generalization gap) + Dataset audit (splits.csv cross-split dup distribution + per-class F1).",
        "answer_en": (
            "Two verified facts in our data explain both shifts! First, the 6.50-point drop from val (93.40%) to official test (86.90%) shows domain shift between the official train/val distribution and the harder official test split (especially meningioma, where CustomCNN's F1 fell to 0.7889). "
            "Second, inspecting splits.csv reveals that the 326 cross-split duplicate test images are NOT uniform across classes: 148 are meningioma (45.4% of flagged images!) and 114 are pituitary, while only 2 are no_tumor! "
            "Removing 148 hard meningioma images in test_clean shifts test_clean's class mix slightly toward easier classes (glioma=192, no_tumor=138), raising cnn_v2 from 86.90% to 88.43% — whereas EfficientNet-B0 scores >0.993 on ALL classes so its score stays flat (99.50% → 99.41%)."
        ),
        "answer_ar": (
            "إجابة مبنية 100% على الأرقام اللي طلعناها من splits.csv و README.md! "
            "أولاً الهبوط من 93.40% (val) لـ 86.90% (test) في cnn_v2 معناه إن الـ test أصعب وفيه generalization gap، وأصعب فئة فيه كانت الـ meningioma (F1 = 0.7889). "
            "ثانياً ليه زاد في test_clean لـ 88.43%؟ لما فحصنا الـ 326 صورة اللي اتشالوا من test_clean لقينا نصهم تقريباً (148 صورة = 45.4%) من فئة الـ meningioma الصعبة على cnn_v2 (و 2 فقط no_tumor)! "
            "فلما اتشالوا نسبة meningioma قلت في test_clean فدقة cnn_v2 ارتفعت، بعكس EfficientNet-B0 اللي أداؤه ثابت فوق 0.993 في الـ 4 فئات ففضل ثابت تقريباً (99.50% → 99.41%)."
        ),
        "evidence": "README.md:370–443, data/splits.csv (is_cross_split_dup counts: meningioma 148, pituitary 114, glioma 62, no_tumor 2).",
        "code": '# Observed splits.csv cross-split duplicates:\n# meningioma: 148/306 | pituitary: 114/300 | glioma: 62/254 | no_tumor: 2/140\n# cnn_v2: val 93.40% -> test 86.90% -> test_clean 88.43%\n# EffNet-B0: val 99.70% -> test 99.50% -> test_clean 99.41%',
    },
]


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>BRISC 2025 · Oral-Defense &amp; Deep Learning Revision Portal</title>
  <style>
    :root {
      --bg: #080c14;
      --bg-elev: #0f1624;
      --card: #131c2e;
      --card-2: #19243b;
      --border: #24324f;
      --border-hi: #38507d;
      --text: #eef2ff;
      --text-dim: #9aa9c7;
      --text-muted: #6f81a6;
      --cyan: #38bdf8;
      --cyan-soft: rgba(56, 189, 248, 0.14);
      --emerald: #10b981;
      --emerald-soft: rgba(16, 185, 129, 0.15);
      --amber: #f59e0b;
      --amber-soft: rgba(245, 158, 11, 0.14);
      --violet: #a78bfa;
      --violet-soft: rgba(167, 139, 250, 0.14);
      --rose: #fb7185;
      --rose-soft: rgba(251, 113, 133, 0.14);
      --mono: 'JetBrains Mono', 'Cascadia Code', 'Fira Code', Consolas, monospace;
      --sans: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
      --ar: 'Cairo', 'Segoe UI', Tahoma, Arial, sans-serif;
      --radius: 14px;
      --shadow: 0 14px 36px rgba(0, 0, 0, 0.45);
    }

    * { box-sizing: border-box; }
    html { scroll-behavior: smooth; }
    body {
      margin: 0;
      font-family: var(--sans);
      background:
        radial-gradient(1000px 500px at 10% -10%, rgba(56, 189, 248, 0.08), transparent 60%),
        radial-gradient(900px 500px at 90% -15%, rgba(167, 139, 250, 0.08), transparent 60%),
        var(--bg);
      color: var(--text);
      line-height: 1.6;
      min-height: 100vh;
    }

    /* Scrollbars */
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: var(--bg); }
    ::-webkit-scrollbar-thumb { background: var(--border-hi); border-radius: 99px; }

    /* Top Header */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(8, 12, 20, 0.88);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
    }
    .topbar-inner {
      max-width: 1420px;
      margin: 0 auto;
      padding: 12px 20px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 14px;
      justify-content: space-between;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .brand-badge {
      width: 40px;
      height: 40px;
      border-radius: 11px;
      background: linear-gradient(135deg, rgba(56,189,248,0.22), rgba(16,185,129,0.22));
      border: 1px solid rgba(56,189,248,0.45);
      display: grid;
      place-items: center;
      color: var(--cyan);
      font-weight: 800;
      font-family: var(--mono);
      font-size: 14px;
      letter-spacing: -0.5px;
    }
    .brand h1 {
      margin: 0;
      font-size: 16px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .brand p {
      margin: 0;
      font-size: 12px;
      color: var(--text-dim);
    }

    .controls-cluster {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      flex: 1;
      justify-content: flex-end;
    }

    .search-wrap {
      position: relative;
      flex: 1 1 280px;
      max-width: 440px;
    }
    .search-input {
      width: 100%;
      background: var(--bg-elev);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 10px;
      padding: 9px 70px 9px 36px;
      font-size: 13.5px;
      outline: none;
      transition: border-color 0.2s, box-shadow 0.2s;
    }
    .search-input:focus {
      border-color: var(--cyan);
      box-shadow: 0 0 0 3px var(--cyan-soft);
    }
    .search-icon {
      position: absolute;
      left: 11px;
      top: 50%;
      transform: translateY(-50%);
      color: var(--text-muted);
      font-size: 14px;
      pointer-events: none;
    }
    .search-kbd {
      position: absolute;
      right: 10px;
      top: 50%;
      transform: translateY(-50%);
      font-family: var(--mono);
      font-size: 11px;
      color: var(--text-muted);
      background: var(--card);
      border: 1px solid var(--border);
      padding: 2px 6px;
      border-radius: 6px;
    }
    .search-dropdown {
      position: absolute;
      top: calc(100% + 6px);
      left: 0;
      right: 0;
      background: var(--card);
      border: 1px solid var(--border-hi);
      border-radius: 12px;
      box-shadow: var(--shadow);
      max-height: 440px;
      overflow-y: auto;
      z-index: 60;
      display: none;
    }
    .search-dropdown.open { display: block; }
    .search-item {
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
      cursor: pointer;
      transition: background 0.15s;
    }
    .search-item:last-child { border-bottom: none; }
    .search-item:hover { background: var(--card-2); }
    .search-item-type {
      font-size: 10.5px;
      font-family: var(--mono);
      text-transform: uppercase;
      color: var(--cyan);
      letter-spacing: 0.05em;
    }
    .search-item-title {
      font-size: 13.5px;
      font-weight: 600;
      margin: 2px 0;
    }
    .search-item-sub {
      font-size: 12px;
      color: var(--text-dim);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .seg-group {
      display: inline-flex;
      background: var(--bg-elev);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 3px;
      gap: 2px;
    }
    .seg-btn {
      background: transparent;
      border: none;
      color: var(--text-dim);
      font-size: 12px;
      font-weight: 600;
      padding: 6px 10px;
      border-radius: 7px;
      cursor: pointer;
      transition: all 0.15s;
    }
    .seg-btn.active {
      background: var(--cyan-soft);
      color: var(--cyan);
      border: 1px solid rgba(56,189,248,0.35);
    }

    .readiness-pill {
      display: flex;
      align-items: center;
      gap: 8px;
      background: var(--bg-elev);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 6px 12px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
    }
    .readiness-bar-mini {
      width: 54px;
      height: 7px;
      border-radius: 99px;
      background: var(--card-2);
      overflow: hidden;
    }
    .readiness-bar-mini > span {
      display: block;
      height: 100%;
      background: linear-gradient(90deg, var(--cyan), var(--emerald));
      width: 0%;
      transition: width 0.3s ease;
    }

    /* Navigation Tabs */
    .nav-tabs {
      max-width: 1420px;
      margin: 0 auto;
      padding: 0 20px 10px;
      display: flex;
      gap: 8px;
      overflow-x: auto;
    }
    .nav-tab {
      background: transparent;
      border: 1px solid transparent;
      color: var(--text-dim);
      font-size: 13.5px;
      font-weight: 600;
      padding: 8px 14px;
      border-radius: 10px;
      cursor: pointer;
      white-space: nowrap;
      transition: all 0.15s;
      display: inline-flex;
      align-items: center;
      gap: 7px;
    }
    .nav-tab:hover { color: var(--text); background: var(--bg-elev); }
    .nav-tab.active {
      background: var(--card-2);
      color: var(--cyan);
      border-color: var(--border-hi);
    }
    .nav-count {
      font-family: var(--mono);
      font-size: 11px;
      padding: 1px 6px;
      border-radius: 99px;
      background: var(--bg);
      color: var(--text-dim);
    }

    /* Main Layout */
    .main {
      max-width: 1420px;
      margin: 0 auto;
      padding: 22px 20px 70px;
    }
    .section-view { display: none; }
    .section-view.active { display: block; animation: fadeIn 0.2s ease; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

    /* Cards & Grids */
    .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }
    .grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 16px; }

    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 18px 20px;
      box-shadow: 0 4px 18px rgba(0, 0, 0, 0.22);
    }
    .card-elev { background: var(--card-2); }
    .card h2, .card h3 { margin-top: 0; letter-spacing: -0.015em; }

    .kpi-card {
      position: relative;
      overflow: hidden;
    }
    .kpi-label { font-size: 12px; color: var(--text-dim); font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }
    .kpi-val { font-size: 28px; font-weight: 800; font-family: var(--mono); margin: 6px 0 4px; }
    .kpi-sub { font-size: 12.5px; color: var(--text-dim); }
    .kpi-cyan { color: var(--cyan); }
    .kpi-emerald { color: var(--emerald); }
    .kpi-amber { color: var(--amber); }
    .kpi-violet { color: var(--violet); }

    /* Badges & Chips */
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-family: var(--mono);
      font-size: 11.5px;
      font-weight: 600;
      padding: 3px 9px;
      border-radius: 99px;
      border: 1px solid var(--border);
      background: var(--bg-elev);
      color: var(--text-dim);
    }
    .badge-cyan { color: var(--cyan); background: var(--cyan-soft); border-color: rgba(56,189,248,0.35); }
    .badge-emerald { color: var(--emerald); background: var(--emerald-soft); border-color: rgba(16,185,129,0.35); }
    .badge-amber { color: var(--amber); background: var(--amber-soft); border-color: rgba(245,158,11,0.35); }
    .badge-violet { color: var(--violet); background: var(--violet-soft); border-color: rgba(167,139,250,0.35); }
    .badge-rose { color: var(--rose); background: var(--rose-soft); border-color: rgba(251,113,133,0.35); }

    .pill-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }
    .filter-pill {
      background: var(--bg-elev);
      border: 1px solid var(--border);
      color: var(--text-dim);
      padding: 6px 12px;
      border-radius: 99px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s;
    }
    .filter-pill:hover { border-color: var(--border-hi); color: var(--text); }
    .filter-pill.active {
      background: var(--cyan-soft);
      border-color: var(--cyan);
      color: var(--cyan);
    }

    /* Bilingual EN + Arabic Mixed Blocks */
    .bilingual-box {
      display: grid;
      grid-template-columns: 1fr;
      gap: 10px;
      margin: 10px 0;
    }
    .en-block {
      background: rgba(15, 22, 36, 0.72);
      border-left: 3px solid var(--cyan);
      padding: 12px 14px;
      border-radius: 0 10px 10px 0;
      font-size: 14px;
      color: var(--text);
    }
    .ar-block {
      direction: rtl;
      text-align: right;
      unicode-bidi: plaintext;
      font-family: var(--ar);
      background: rgba(16, 185, 129, 0.07);
      border-right: 3px solid var(--emerald);
      padding: 12px 15px;
      border-radius: 10px 0 0 10px;
      font-size: 15px;
      line-height: 1.9;
      color: #e6f4ef;
    }
    .lang-tag {
      display: inline-block;
      font-family: var(--mono);
      font-size: 10.5px;
      font-weight: 700;
      padding: 1px 6px;
      border-radius: 5px;
      margin-bottom: 4px;
      letter-spacing: 0.04em;
    }
    .lang-tag-en { background: var(--cyan-soft); color: var(--cyan); }
    .lang-tag-ar { background: var(--emerald-soft); color: var(--emerald); margin-left: 6px; }

    body.mode-en .ar-block,
    body.mode-en .ar-title,
    body.mode-en .q-prompt-ar { display: none; }
    body.mode-ar .en-block,
    body.mode-ar .en-title,
    body.mode-ar .q-prompt-en { display: none; }
    body.mode-ar .q-prompt-ar { border-top: none; padding-top: 0; }
    .ar-title {
      direction: rtl;
      text-align: right;
      unicode-bidi: plaintext;
      font-family: var(--ar);
      background: rgba(16, 185, 129, 0.07);
      border-right: 3px solid var(--emerald);
      padding: 6px 10px;
      border-radius: 10px 0 0 10px;
      font-size: 14px;
      font-weight: 700;
      margin: 4px 0 0;
      color: #e6f4ef;
    }
    body.mode-ar .ar-title {
      font-size: 18px;
      padding: 6px 12px;
      margin: 8px 0 2px;
      color: #f8fafc;
    }

    /* Formulas & Code */
    .formula-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 10px; margin: 12px 0; }
    .formula-card {
      background: var(--bg-elev);
      border: 1px solid var(--border);
      border-left: 3px solid var(--violet);
      border-radius: 10px;
      padding: 10px 14px;
    }
    .formula-label { font-size: 11.5px; color: var(--violet); font-weight: 600; margin-bottom: 4px; }
    .formula-expr { font-family: var(--mono); font-size: 13.5px; color: #f8fafc; overflow-x: auto; }

    pre.code-box {
      background: #060910;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      font-family: var(--mono);
      font-size: 12.5px;
      line-height: 1.55;
      color: #cbd5e1;
      overflow-x: auto;
      margin: 8px 0 0;
    }

    .bridge-card {
      background: linear-gradient(135deg, rgba(56,189,248,0.08), rgba(167,139,250,0.08));
      border: 1px solid rgba(56,189,248,0.35);
      border-radius: 12px;
      padding: 14px 16px;
      margin-top: 14px;
    }
    .bridge-title {
      font-size: 12.5px;
      font-family: var(--mono);
      color: var(--cyan);
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      margin-bottom: 6px;
    }

    /* Tables */
    .table-wrap { overflow-x: auto; border-radius: 10px; border: 1px solid var(--border); margin-top: 10px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); }
    th { background: var(--bg-elev); color: var(--text-dim); font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: rgba(255,255,255,0.02); }
    .num { font-family: var(--mono); text-align: right; }

    /* MCQs */
    .mcq-item {
      background: var(--bg-elev);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
      margin-top: 10px;
    }
    .mcq-q { font-weight: 600; font-size: 14px; margin-bottom: 10px; }
    .mcq-opts { display: grid; gap: 7px; }
    .mcq-opt {
      text-align: left;
      background: var(--card);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 9px 12px;
      border-radius: 9px;
      font-size: 13px;
      cursor: pointer;
      transition: all 0.15s;
    }
    .mcq-opt:hover { border-color: var(--cyan); }
    .mcq-opt.correct { background: var(--emerald-soft); border-color: var(--emerald); color: #a7f3d0; }
    .mcq-opt.wrong { background: var(--rose-soft); border-color: var(--rose); color: #fecdd3; }
    .mcq-exp {
      margin-top: 10px;
      padding: 10px 12px;
      border-radius: 9px;
      background: rgba(16,185,129,0.08);
      border: 1px solid rgba(16,185,129,0.3);
      font-size: 13px;
      display: none;
    }
    .mcq-exp.show { display: block; }

    /* Buttons */
    .btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: var(--card-2);
      border: 1px solid var(--border-hi);
      color: var(--text);
      font-size: 12.5px;
      font-weight: 600;
      padding: 7px 13px;
      border-radius: 9px;
      cursor: pointer;
      transition: all 0.15s;
    }
    .btn:hover { border-color: var(--cyan); color: var(--cyan); }
    .btn-primary { background: var(--cyan-soft); border-color: var(--cyan); color: var(--cyan); }
    .btn-emerald { background: var(--emerald-soft); border-color: var(--emerald); color: var(--emerald); }
    .btn-amber { background: var(--amber-soft); border-color: var(--amber); color: var(--amber); }
    .btn-rose { background: var(--rose-soft); border-color: var(--rose); color: var(--rose); }

    /* Defense Question Cards */
    .q-card { margin-bottom: 16px; }
    .q-header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; }
    .q-prompt-unified {
      background: linear-gradient(135deg, rgba(19,28,46,0.95), rgba(25,36,59,0.95));
      border: 1px solid var(--border-hi);
      border-radius: 12px;
      padding: 14px 16px;
      margin-bottom: 12px;
    }
    .q-prompt-en { font-size: 15.5px; font-weight: 700; color: #f8fafc; margin-bottom: 8px; }
    .q-prompt-ar {
      direction: rtl;
      text-align: right;
      unicode-bidi: plaintext;
      font-family: var(--ar);
      font-size: 15.5px;
      font-weight: 600;
      color: #a5f3fc;
      line-height: 1.8;
      border-top: 1px dashed var(--border);
      padding-top: 8px;
    }
    .lab-hint-box {
      background: var(--amber-soft);
      border: 1px solid rgba(245,158,11,0.35);
      color: #fde68a;
      border-radius: 10px;
      padding: 9px 13px;
      font-size: 13px;
      margin-bottom: 12px;
    }
    .answer-drawer.hidden { display: none; }
    .hidden { display: none !important; }

    /* Figures Gallery */
    .fig-card img {
      width: 100%;
      border-radius: 10px;
      border: 1px solid var(--border);
      cursor: zoom-in;
      background: #fff;
      display: block;
    }
    .modal-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(3, 6, 12, 0.9);
      z-index: 90;
      display: none;
      align-items: center;
      justify-content: center;
      padding: 20px;
    }
    .modal-backdrop.open { display: flex; }
    .modal-inner { max-width: 1100px; max-height: 92vh; text-align: center; }
    .modal-inner img { max-width: 100%; max-height: 82vh; border-radius: 10px; background: #fff; }
    .modal-cap { color: var(--text); margin-top: 10px; font-size: 14px; }

    /* Calculator & Flashcard Controls */
    .calc-inputs { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; margin: 12px 0; }
    .field label { display: block; font-size: 11.5px; color: var(--text-dim); margin-bottom: 4px; font-family: var(--mono); }
    .field input, .field select {
      width: 100%;
      background: var(--bg-elev);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 8px 10px;
      border-radius: 8px;
      font-family: var(--mono);
      font-size: 13px;
    }
    .flashcard-stage {
      min-height: 360px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }
    .timer-bar { height: 6px; background: var(--bg-elev); border-radius: 99px; overflow: hidden; margin: 10px 0; }
    .timer-bar > span { display: block; height: 100%; background: var(--cyan); transition: width 0.25s linear; }

    ul.clean-list { margin: 8px 0; padding-left: 18px; }
    ul.clean-list li { margin-bottom: 5px; font-size: 13.5px; color: var(--text-dim); }
    ul.clean-list li strong { color: var(--text); }

    .section-title { font-size: 21px; font-weight: 800; margin: 0 0 6px; letter-spacing: -0.02em; }
    .section-desc { font-size: 14px; color: var(--text-dim); margin: 0 0 18px; }

    @media (max-width: 720px) {
      .topbar-inner { padding: 10px 14px; }
      .main { padding: 14px 12px 60px; }
      .grid-2 { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body class="mode-ar">
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <div class="brand-badge">MRI</div>
        <div>
          <h1>BRISC 2025 · Oral-Defense &amp; Labs Portal</h1>
          <p>FCIS Data Science · Custom CNN (86.90%) vs EfficientNet-B0 (99.50%) · Offline Edition</p>
        </div>
      </div>

      <div class="controls-cluster">
        <div class="search-wrap">
          <span class="search-icon">🔍</span>
          <input id="globalSearch" class="search-input" type="text" placeholder="Search Labs 1–8, formulas, files, or 24 defense Qs..." autocomplete="off" />
          <span class="search-kbd">Ctrl+K</span>
          <div id="searchDropdown" class="search-dropdown"></div>
        </div>

        <div class="seg-group" title="Language Display Mode">
          <button class="seg-btn active" data-lang-mode="ar">عربي Mixed</button>
          <button class="seg-btn" data-lang-mode="both">EN + عربي</button>
          <button class="seg-btn" data-lang-mode="en">EN Only</button>
        </div>

        <div class="readiness-pill" id="jumpReadiness" title="Click to view Readiness Tracker">
          <span>Readiness</span>
          <span id="readinessPctText" class="kpi-cyan" style="font-family:var(--mono)">0%</span>
          <div class="readiness-bar-mini"><span id="readinessBarMini"></span></div>
        </div>
      </div>
    </div>

    <nav class="nav-tabs" id="navTabs">
      <button class="nav-tab active" data-tab="overview">📊 Overview &amp; Readiness</button>
      <button class="nav-tab" data-tab="labs">📚 Labs 1–8 <span class="nav-count">8</span></button>
      <button class="nav-tab" data-tab="project">🧬 Project Deep-Dive <span class="nav-count">7 Parts</span></button>
      <button class="nav-tab" data-tab="defense">🎓 Oral-Defense Simulator <span class="nav-count">24 Qs</span></button>
      <button class="nav-tab" data-tab="drills">⚡ Interactive Drills &amp; Calculators</button>
    </nav>
  </header>

  <main class="main">
    <!-- TAB 1: OVERVIEW -->
    <section id="tab-overview" class="section-view active"></section>

    <!-- TAB 2: ALL LABS -->
    <section id="tab-labs" class="section-view"></section>

    <!-- TAB 3: PROJECT DEEP DIVE -->
    <section id="tab-project" class="section-view"></section>

    <!-- TAB 4: ORAL DEFENSE SIMULATOR -->
    <section id="tab-defense" class="section-view"></section>

    <!-- TAB 5: INTERACTIVE DRILLS -->
    <section id="tab-drills" class="section-view"></section>
  </main>

  <div id="imgModal" class="modal-backdrop">
    <div class="modal-inner">
      <img id="modalImg" src="" alt="Project Figure" />
      <div id="modalCap" class="modal-cap"></div>
      <div style="margin-top:10px"><button class="btn" id="closeModalBtn">Close (Esc)</button></div>
    </div>
  </div>

  <script>
    const PORTAL_DATA = __PORTAL_DATA_JSON__;

    const STORAGE_KEY = "brisc2025_oral_defense_state_v1";
    const defaultState = {
      langMode: "ar",
      langDefaultMigrated: true,
      activeTab: "overview",
      activeLab: "all",
      defenseCat: "All",
      defenseStatus: "All",
      blindMode: false,
      labsReviewed: {},
      partsMastered: {},
      mcqAnswers: {},
      defenseRatings: {}, // qid -> 'confident' | 'review'
      flashIndex: 0,
      flashOnlyWeak: false,
    };

    let state = (() => {
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return { ...defaultState };
        const parsed = JSON.parse(raw);
        if (!parsed.langDefaultMigrated) {
          parsed.langMode = "ar";
          parsed.langDefaultMigrated = true;
        }
        return { ...defaultState, ...parsed };
      } catch {
        return { ...defaultState };
      }
    })();

    function saveState() {
      try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch {}
      updateReadinessHud();
    }

    function escHtml(s) {
      return String(s ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function applyLangMode(mode) {
      state.langMode = mode;
      document.body.classList.remove("mode-en", "mode-ar");
      if (mode === "en") document.body.classList.add("mode-en");
      if (mode === "ar") document.body.classList.add("mode-ar");
      document.querySelectorAll("[data-lang-mode]").forEach(b => {
        b.classList.toggle("active", b.dataset.langMode === mode);
      });
      saveState();
    }

    function switchTab(tab) {
      state.activeTab = tab;
      document.querySelectorAll(".nav-tab").forEach(t => t.classList.toggle("active", t.dataset.tab === tab));
      document.querySelectorAll(".section-view").forEach(v => v.classList.toggle("active", v.id === `tab-${tab}`));
      saveState();
      window.scrollTo({ top: 0, behavior: "smooth" });
    }

    function computeReadiness() {
      const totalLabs = PORTAL_DATA.labs.length;
      const labsDone = PORTAL_DATA.labs.filter(l => state.labsReviewed[l.id]).length;
      const totalParts = PORTAL_DATA.projectParts.length;
      const partsDone = PORTAL_DATA.projectParts.filter(p => state.partsMastered[p.id]).length;
      const totalQs = PORTAL_DATA.defenseQuestions.length;
      const qsConf = PORTAL_DATA.defenseQuestions.filter(q => state.defenseRatings[q.id] === "confident").length;
      const qsReview = PORTAL_DATA.defenseQuestions.filter(q => state.defenseRatings[q.id] === "review").length;

      let totalMcqs = 0, mcqsCorrect = 0;
      PORTAL_DATA.labs.forEach(l => l.mcqs.forEach((m, idx) => {
        totalMcqs++;
        const chosen = state.mcqAnswers[`${l.id}_${idx}`];
        if (chosen === m.ans) mcqsCorrect++;
      }));

      const pct = Math.round(
        ((labsDone / totalLabs) * 20) +
        ((partsDone / totalParts) * 20) +
        ((mcqsCorrect / Math.max(1, totalMcqs)) * 20) +
        ((qsConf / totalQs) * 40)
      );
      return { totalLabs, labsDone, totalParts, partsDone, totalQs, qsConf, qsReview, totalMcqs, mcqsCorrect, pct };
    }

    function updateReadinessHud() {
      const r = computeReadiness();
      document.getElementById("readinessPctText").textContent = `${r.pct}%`;
      document.getElementById("readinessBarMini").style.width = `${r.pct}%`;
    }

    /* ================= RENDER: OVERVIEW ================= */
    function renderOverview() {
      const el = document.getElementById("tab-overview");
      const a = PORTAL_DATA.audit;
      const r = computeReadiness();
      const weakQs = PORTAL_DATA.defenseQuestions.filter(q => state.defenseRatings[q.id] !== "confident").slice(0, 5);

      el.innerHTML = `
        <div class="section-title">Executive Readiness &amp; Project Telemetry</div>
        <p class="section-desc">Live overview of your BRISC 2025 Brain MRI codebase, experimental benchmarks, FCIS requirement checklist, and oral-defense preparation saved in <code>localStorage</code>.</p>

        <div class="grid-4" style="margin-bottom:16px">
          <div class="card kpi-card">
            <div class="kpi-label">BRISC 2025 Dataset</div>
            <div class="kpi-val kpi-cyan">${a.total_images.toLocaleString()}</div>
            <div class="kpi-sub">${a.train_images.toLocaleString()} official train (4,000/1,000 split) + ${a.test_images.toLocaleString()} test · ${a.corrupt_images} corrupt</div>
          </div>
          <div class="card kpi-card">
            <div class="kpi-label">Leakage Audit (pHash ≤ 4)</div>
            <div class="kpi-val kpi-amber">${a.near_duplicate_pairs_total.toLocaleString()}</div>
            <div class="kpi-sub">${a.cross_split_near_duplicate_pairs} cross-split pairs → 326 flagged test imgs → <strong>674 test_clean</strong></div>
          </div>
          <div class="card kpi-card">
            <div class="kpi-label">EfficientNet-B0 Official Test</div>
            <div class="kpi-val kpi-emerald">99.50%</div>
            <div class="kpi-sub">Macro-F1 0.9952 · Loss 0.0162 · Test Clean 99.41% (+12.60 pts vs Custom CNN)</div>
          </div>
          <div class="card kpi-card">
            <div class="kpi-label">Your Oral-Defense Readiness</div>
            <div class="kpi-val kpi-violet">${r.pct}%</div>
            <div class="kpi-sub">Labs ${r.labsDone}/${r.totalLabs} · Parts ${r.partsDone}/${r.totalParts} · MCQs ${r.mcqsCorrect}/${r.totalMcqs} · Qs ${r.qsConf}/${r.totalQs}</div>
          </div>
        </div>

        <div class="grid-2" style="margin-bottom:16px">
          <div class="card">
            <h3 style="margin-bottom:8px">Experimental Accuracy Comparison (SVG Chart)</h3>
            <p style="font-size:12.5px;color:var(--text-dim);margin-top:0">Exact metrics reported in <code>README.md</code> across Validation (1,000), Official Test (1,000), and Duplicate-Clean Test (674).</p>
            ${renderBenchmarkSvg()}
          </div>

          <div class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">
              <h3 style="margin:0">Readiness Progress &amp; Next Drills</h3>
              <div style="display:flex;gap:8px">
                <button class="btn" onclick="exportProgress()">Export JSON</button>
                <button class="btn btn-rose" onclick="resetProgress()">Reset</button>
              </div>
            </div>
            <div class="bilingual-box" style="margin-top:12px">
              <div class="en-block"><span class="lang-tag lang-tag-en">TRACKER</span> You have rated <strong>${r.qsConf}/${r.totalQs}</strong> defense questions as Confident (${r.qsReview} flagged for review) and answered <strong>${r.mcqsCorrect}/${r.totalMcqs}</strong> Lab MCQs correctly.</div>
              <div class="ar-block"><span class="lang-tag lang-tag-ar">متابعة المذاكرة</span> خلصت <strong>${r.labsDone} من ${r.totalLabs}</strong> لابات و <strong>${r.partsDone} من ${r.totalParts}</strong> أجزاء من المشروع، وجاهز في <strong>${r.qsConf} من ${r.totalQs}</strong> سؤال من أسئلة الدكتور.</div>
            </div>
            <div style="font-size:12.5px;color:var(--text-dim);margin:10px 0 6px;font-weight:600">Priority Questions to Drill Next:</div>
            <div style="display:grid;gap:6px">
              ${weakQs.length ? weakQs.map(q => `
                <button class="mcq-opt" style="display:flex;justify-content:space-between;align-items:center" onclick="jumpToQuestion('${q.id}')">
                  <span><strong style="color:var(--cyan)">${q.id}</strong> · ${escHtml(q.category)}</span>
                  <span class="badge ${state.defenseRatings[q.id]==='review'?'badge-amber':'badge-rose'}">${state.defenseRatings[q.id]==='review'?'Needs Review':'Unseen'}</span>
                </button>
              `).join("") : `<div class="badge badge-emerald">All 24 Oral-Defense questions marked Confident! Run Flashcard Blind Drill to stay sharp.</div>`}
            </div>
          </div>
        </div>

        <div class="card">
          <h3 style="margin-bottom:6px">FCIS Project Task Alignment (${escHtml(PORTAL_DATA.taskSpec.source)})</h3>
          <div class="table-wrap">
            <table>
              <thead>
                <tr><th>Course Requirement</th><th>Our Project Implementation</th><th>Evidence Files</th></tr>
              </thead>
              <tbody>
                ${PORTAL_DATA.taskSpec.requirements.map(row => `
                  <tr>
                    <td><strong>${escHtml(row.req)}</strong><div class="ar-block" style="margin-top:6px;padding:6px 10px;font-size:13px">${escHtml(row.ar)}</div></td>
                    <td><span class="badge badge-emerald">✓ ${escHtml(row.status)}</span></td>
                    <td><code>${escHtml(row.file)}</code></td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        </div>
      `;
    }

    function renderBenchmarkSvg() {
      const pairs = [
        { label: "Validation (1,000)", cnn: 93.40, eff: 99.70 },
        { label: "Official Test (1,000)", cnn: 86.90, eff: 99.50 },
        { label: "Test Clean (674)", cnn: 88.43, eff: 99.41 },
      ];
      const W = 560, H = 225, padL = 46, padB = 38, padT = 24, maxH = H - padB - padT;
      const groupW = (W - padL - 20) / pairs.length;
      let bars = "";
      [75, 85, 95, 100].forEach(tick => {
        const y = padT + maxH * (1 - (tick - 70) / 30);
        bars += `<line x1="${padL}" y1="${y}" x2="${W-10}" y2="${y}" stroke="#24324f" stroke-dasharray="3,3" />`;
        bars += `<text x="${padL-6}" y="${y+4}" text-anchor="end" fill="#6f81a6" font-size="10" font-family="monospace">${tick}%</text>`;
      });
      pairs.forEach((p, i) => {
        const gx = padL + i * groupW + 22;
        const hCnn = maxH * Math.max(0, (p.cnn - 70) / 30);
        const hEff = maxH * Math.max(0, (p.eff - 70) / 30);
        const yCnn = padT + maxH - hCnn;
        const yEff = padT + maxH - hEff;
        bars += `
          <rect x="${gx}" y="${yCnn}" width="42" height="${hCnn}" rx="6" fill="#38bdf8" opacity="0.88" />
          <text x="${gx+21}" y="${yCnn-5}" text-anchor="middle" fill="#38bdf8" font-size="11" font-weight="bold" font-family="monospace">${p.cnn.toFixed(2)}%</text>
          <rect x="${gx+48}" y="${yEff}" width="42" height="${hEff}" rx="6" fill="#10b981" opacity="0.92" />
          <text x="${gx+69}" y="${yEff-5}" text-anchor="middle" fill="#10b981" font-size="11" font-weight="bold" font-family="monospace">${p.eff.toFixed(2)}%</text>
          <text x="${gx+45}" y="${H-14}" text-anchor="middle" fill="#cbd5e1" font-size="11.5" font-weight="600">${p.label}</text>
        `;
      });
      return `
        <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;background:#0b101b;border-radius:10px;border:1px solid var(--border)">
          ${bars}
          <rect x="${W-220}" y="6" width="10" height="10" rx="2" fill="#38bdf8" />
          <text x="${W-206}" y="15" fill="#cbd5e1" font-size="11">Custom CNN (cnn_v2)</text>
          <rect x="${W-100}" y="6" width="10" height="10" rx="2" fill="#10b981" />
          <text x="${W-86}" y="15" fill="#cbd5e1" font-size="11">EfficientNet-B0</text>
        </svg>
      `;
    }

    /* ================= RENDER: LABS 1-8 ================= */
    function renderLabs() {
      const el = document.getElementById("tab-labs");
      const pills = [
        `<button class="filter-pill ${state.activeLab==='all'?'active':''}" onclick="setLabFilter('all')">All 8 Labs</button>`,
        ...PORTAL_DATA.labs.map(l => {
          const done = state.labsReviewed[l.id] ? " ✓" : "";
          return `<button class="filter-pill ${state.activeLab===l.id?'active':''}" onclick="setLabFilter('${l.id}')">${escHtml(l.num)}${done}</button>`;
        })
      ].join("");

      const visibleLabs = state.activeLab === "all"
        ? PORTAL_DATA.labs
        : PORTAL_DATA.labs.filter(l => l.id === state.activeLab);

      el.innerHTML = `
        <div class="section-title">All-Labs Summarizer (Labs 1–8 + Notebooks)</div>
        <p class="section-desc">Concise English + simple Arabic (with English terms), exact slide formulas, direct code bridges to BRISC 2025, and quick-revision MCQs.</p>
        <div class="pill-row">${pills}</div>
        <div style="display:grid;gap:18px">
          ${visibleLabs.map(lab => renderLabCard(lab)).join("")}
        </div>
      `;
    }

    function renderLabCard(lab) {
      const checked = !!state.labsReviewed[lab.id];
      return `
        <article class="card" id="card-${lab.id}">
          <div class="q-header">
            <div>
              <span class="badge badge-cyan">${escHtml(lab.num)}</span>
              <span class="badge">${escHtml(lab.source)}</span>
              <h2 class="en-title" style="margin:8px 0 2px;font-size:18px">${escHtml(lab.title_en)}</h2>
              <h2 class="ar-title">${escHtml(lab.title_ar)}</h2>
            </div>
            <button class="btn ${checked?'btn-emerald':''}" onclick="toggleLabReviewed('${lab.id}')">
              ${checked ? "✓ Lab Reviewed" : "Mark Lab Reviewed"}
            </button>
          </div>

          <div class="bilingual-box">
            <div class="en-block"><span class="lang-tag lang-tag-en">ENGLISH SUMMARY</span><div>${escHtml(lab.summary_en)}</div></div>
            <div class="ar-block"><span class="lang-tag lang-tag-ar">الشرح بالعربي البسيط</span><div>${escHtml(lab.summary_ar)}</div></div>
          </div>

          <div class="formula-grid">
            ${lab.formulas.map(f => `
              <div class="formula-card">
                <div class="formula-label">${escHtml(f.label)}</div>
                <div class="formula-expr">${escHtml(f.expr)}</div>
              </div>
            `).join("")}
          </div>

          <div style="margin-top:10px">
            <strong style="font-size:12.5px;color:var(--text-dim);text-transform:uppercase;letter-spacing:0.04em">Key Slide &amp; Notebook Takeaways</strong>
            <ul class="clean-list">
              ${lab.slides.map(s => `<li>${escHtml(s)}</li>`).join("")}
            </ul>
          </div>

          <div class="bridge-card">
            <div class="bridge-title">🔗 How This Lab Appears in My BRISC 2025 Project</div>
            <div class="bilingual-box" style="margin:6px 0 0">
              <div class="en-block">${escHtml(lab.project_bridge_en)}</div>
              <div class="ar-block">${escHtml(lab.project_bridge_ar)}</div>
            </div>
          </div>

          <div style="margin-top:14px">
            <strong style="font-size:12.5px;color:var(--violet);text-transform:uppercase;letter-spacing:0.04em">Quick Revision MCQs (${lab.mcqs.length})</strong>
            ${lab.mcqs.map((m, idx) => renderMcq(lab.id, idx, m)).join("")}
          </div>
        </article>
      `;
    }

    function renderMcq(labId, idx, m) {
      const key = `${labId}_${idx}`;
      const chosen = state.mcqAnswers[key];
      const answered = chosen !== undefined;
      return `
        <div class="mcq-item">
          <div class="mcq-q">Q${idx+1}. ${escHtml(m.q)}</div>
          <div class="mcq-opts">
            ${m.options.map((opt, oi) => {
              let cls = "mcq-opt";
              if (answered) {
                if (oi === m.ans) cls += " correct";
                else if (oi === chosen) cls += " wrong";
              }
              return `<button class="${cls}" onclick="answerMcq('${key}', ${oi})">${String.fromCharCode(65+oi)}. ${escHtml(opt)}</button>`;
            }).join("")}
          </div>
          <div class="mcq-exp ${answered ? 'show' : ''}">
            <div class="en-block" style="margin:0;padding:0;background:none;border:none;font-size:13px"><strong>${chosen === m.ans ? "✅ Correct!" : "❌ Check Explanation:"}</strong> ${escHtml(m.exp_en)}</div>
            <div class="ar-block" style="margin-top:6px;padding:6px 10px;font-size:13.5px"><strong>${chosen === m.ans ? "✅ صح!" : "❌ راجع التفسير:"}</strong> ${escHtml(m.exp_ar)}</div>
          </div>
        </div>
      `;
    }

    /* ================= RENDER: PROJECT DEEP DIVE ================= */
    function renderProject() {
      const el = document.getElementById("tab-project");
      el.innerHTML = `
        <div class="section-title">Full Project Deep-Dive (File-by-File &amp; Tensor Tracing)</div>
        <p class="section-desc">Complete walkthrough of every script and module in <code>D:\\Tech\\DataScience</code>, exact tensor shapes, embedded EDA figures, and verified benchmark results.</p>

        <div style="display:grid;gap:18px;margin-bottom:22px">
          ${PORTAL_DATA.projectParts.map(p => {
            const done = !!state.partsMastered[p.id];
            return `
              <article class="card" id="card-${p.id}">
                <div class="q-header">
                  <div>
                    <span class="badge badge-violet">${escHtml(p.step)}</span>
                    ${p.files.map(f => `<span class="badge"><code>${escHtml(f)}</code></span>`).join(" ")}
                    <h2 class="en-title" style="margin:8px 0 2px;font-size:18px">${escHtml(p.title_en)}</h2>
                    <h2 class="ar-title">${escHtml(p.title_ar)}</h2>
                  </div>
                  <button class="btn ${done?'btn-emerald':''}" onclick="togglePartMastered('${p.id}')">
                    ${done ? "✓ Part Mastered" : "Mark Mastered"}
                  </button>
                </div>
                <div class="bilingual-box">
                  <div class="en-block">${escHtml(p.summary_en)}</div>
                  <div class="ar-block">${escHtml(p.summary_ar)}</div>
                </div>
                <ul class="clean-list">
                  ${p.details.map(d => `<li><code>${escHtml(d)}</code></li>`).join("")}
                </ul>
              </article>
            `;
          }).join("")}
        </div>

        <div class="card" style="margin-bottom:22px">
          <h2 style="font-size:18px">Exact Model Architecture &amp; Tensor Shape Traces (Verified in PyTorch)</h2>
          <div class="grid-3" style="margin-top:12px">
            ${Object.values(PORTAL_DATA.modelTraces).map(mt => `
              <div class="card card-elev" style="padding:14px">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
                  <strong style="color:var(--cyan)">${escHtml(mt.name)}</strong>
                  <span class="badge badge-emerald">${mt.total_params.toLocaleString()} params</span>
                </div>
                <div class="table-wrap">
                  <table>
                    <thead><tr><th>Stage</th><th>Output Shape</th><th class="num">Params</th></tr></thead>
                    <tbody>
                      ${mt.layers.map(ly => `
                        <tr>
                          <td><strong>${escHtml(ly.layer)}</strong><div style="font-size:11.5px;color:var(--text-dim)">${escHtml(ly.op)}</div></td>
                          <td><code>${escHtml(ly.out)}</code></td>
                          <td class="num">${ly.params.toLocaleString()}</td>
                        </tr>
                      `).join("")}
                    </tbody>
                  </table>
                </div>
              </div>
            `).join("")}
          </div>
        </div>

        <div class="card" style="margin-bottom:22px">
          <h2 style="font-size:18px">Experimental Results Table (<code>README.md</code>)</h2>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model</th><th>Evaluation Split</th><th class="num">Accuracy</th>
                  <th class="num">Macro P</th><th class="num">Macro R</th><th class="num">Macro F1</th>
                  <th class="num">Weighted F1</th><th class="num">Test Loss</th>
                </tr>
              </thead>
              <tbody>
                ${PORTAL_DATA.results.splits.map(r => `
                  <tr>
                    <td><strong>${escHtml(r.model)}</strong></td>
                    <td>${escHtml(r.split)}</td>
                    <td class="num"><strong>${r.acc.toFixed(2)}%</strong></td>
                    <td class="num">${r.p_macro.toFixed(4)}</td>
                    <td class="num">${r.r_macro.toFixed(4)}</td>
                    <td class="num"><strong>${r.f1_macro.toFixed(4)}</strong></td>
                    <td class="num">${r.f1_weighted.toFixed(4)}</td>
                    <td class="num">${r.loss !== null ? r.loss.toFixed(4) : "—"}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
          <div style="margin-top:12px;display:flex;flex-wrap:wrap;gap:8px;align-items:center">
            <span style="font-size:12.5px;color:var(--text-dim);font-weight:600">EfficientNet-B0 Official Test Per-Class F1:</span>
            ${PORTAL_DATA.results.eff_per_class_f1.map(c => `<span class="badge badge-emerald">${c.class}: ${c.f1.toFixed(4)}</span>`).join("")}
            <span class="badge badge-amber">Custom CNN weakest class: ${PORTAL_DATA.results.cnn_weakest_f1.class} (${PORTAL_DATA.results.cnn_weakest_f1.f1.toFixed(4)})</span>
          </div>
        </div>

        <div class="card">
          <h2 style="font-size:18px">Embedded EDA &amp; Augmentation Gallery (<code>figures/</code>)</h2>
          <p class="section-desc" style="margin-bottom:12px">Click any figure to zoom in. All 7 plots are embedded directly inside this offline HTML file.</p>
          <div class="grid-3">
            ${PORTAL_DATA.figures.map((fig, fi) => `
              <div class="card card-elev fig-card" style="padding:12px">
                <img src="${fig.data_uri}" alt="${escHtml(fig.title)}" onclick="openFigModal(${fi})" />
                <div style="margin-top:8px">
                  <span class="badge">${escHtml(fig.filename)}</span>
                  <div style="font-weight:700;font-size:13.5px;margin:5px 0 3px">${escHtml(fig.title)}</div>
                  <div class="en-block" style="padding:8px 10px;font-size:12.5px">${escHtml(fig.caption_en)}</div>
                  <div class="ar-block" style="padding:8px 10px;font-size:13px;margin-top:6px">${escHtml(fig.caption_ar)}</div>
                </div>
              </div>
            `).join("")}
          </div>
        </div>
      `;
    }

    /* ================= RENDER: ORAL DEFENSE SIMULATOR ================= */
    function renderDefense() {
      const el = document.getElementById("tab-defense");
      const cats = ["All", ...new Set(PORTAL_DATA.defenseQuestions.map(q => q.category))];
      const filtered = PORTAL_DATA.defenseQuestions.filter(q => {
        const catOk = state.defenseCat === "All" || q.category === state.defenseCat;
        const st = state.defenseRatings[q.id] || "unseen";
        const stOk = state.defenseStatus === "All" || st === state.defenseStatus;
        return catOk && stOk;
      });

      el.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px;margin-bottom:12px">
          <div>
            <div class="section-title">Professor Oral-Defense Simulator (${PORTAL_DATA.defenseQuestions.length} Targeted Questions)</div>
            <p class="section-desc" style="margin:0">Unified EN + Arabic-with-English-terms questions, exact Lab &amp; Slide hints, senior-level answers, and verified code evidence.</p>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap">
            <button class="btn ${state.blindMode ? 'btn-amber' : ''}" onclick="toggleBlindMode()">
              ${state.blindMode ? "🙈 Blind Practice ON (Answers Hidden)" : "👁 Show All Answers"}
            </button>
            <button class="btn btn-primary" onclick="switchTab('drills')">⚡ Open Live Flashcard Mode</button>
          </div>
        </div>

        <div class="pill-row">
          ${cats.map(c => `<button class="filter-pill ${state.defenseCat===c?'active':''}" onclick="setDefCat('${escHtml(c)}')">${escHtml(c)}</button>`).join("")}
        </div>
        <div class="pill-row" style="margin-top:-8px">
          ${[["All","All Status"],["unseen","Unseen"],["review","Needs Review"],["confident","Confident ✓"]].map(([k,lbl]) =>
            `<button class="filter-pill ${state.defenseStatus===k?'active':''}" onclick="setDefStatus('${k}')">${lbl}</button>`
          ).join("")}
        </div>

        <div>
          ${filtered.length ? filtered.map(q => renderDefenseCard(q)).join("") : `<div class="card">No questions match the selected filter.</div>`}
        </div>
      `;
    }

    function renderDefenseCard(q) {
      const rating = state.defenseRatings[q.id];
      const parts = q.prompt_bilingual.split("\n");
      const enQ = (parts[0] || "").replace(/^EN:\s*/, "");
      const arQ = (parts[1] || "").replace(/^AR[^:]*:\s*/, "");
      const diffCls = q.difficulty === "Trick" ? "badge-rose" : q.difficulty === "Deep" ? "badge-violet" : "badge-cyan";
      return `
        <article class="card q-card" id="def-${q.id}">
          <div class="q-header">
            <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">
              <span class="badge badge-cyan">${q.id}</span>
              <span class="badge">${escHtml(q.category)}</span>
              <span class="badge ${diffCls}">${escHtml(q.difficulty)}</span>
              ${rating === "confident" ? `<span class="badge badge-emerald">✓ Confident</span>` : rating === "review" ? `<span class="badge badge-amber">↺ Needs Review</span>` : ""}
            </div>
            <div style="display:flex;gap:6px;flex-wrap:wrap">
              <button class="btn ${rating==='confident'?'btn-emerald':''}" onclick="rateDefense('${q.id}','confident')">✓ Confident</button>
              <button class="btn ${rating==='review'?'btn-amber':''}" onclick="rateDefense('${q.id}','review')">↺ Needs Review</button>
            </div>
          </div>

          <div class="q-prompt-unified">
            <div class="q-prompt-en">🎓 ${escHtml(enQ)}</div>
            <div class="q-prompt-ar">🗣️ ${escHtml(arQ)}</div>
          </div>

          <div class="lab-hint-box">
            <strong>💡 Lab Hint:</strong> ${escHtml(q.lab_hint)}
          </div>

          ${state.blindMode ? `
            <button class="btn btn-primary" onclick="this.nextElementSibling.classList.toggle('hidden')">Reveal Answer &amp; Code Evidence</button>
          ` : ""}
          <div class="answer-drawer ${state.blindMode ? 'hidden' : ''}">
            <div class="bilingual-box">
              <div class="en-block"><span class="lang-tag lang-tag-en">SENIOR ANSWER (EN)</span><div>${escHtml(q.answer_en)}</div></div>
              <div class="ar-block"><span class="lang-tag lang-tag-ar">الإجابة الواثقة بالعربي (مع المصطلحات)</span><div>${escHtml(q.answer_ar)}</div></div>
            </div>
            <div style="margin-top:8px;font-size:12.5px;color:var(--text-dim)">
              <strong>📌 Exact Project Evidence:</strong> <code>${escHtml(q.evidence)}</code>
            </div>
            <pre class="code-box">${escHtml(q.code)}</pre>
          </div>
        </article>
      `;
    }

    /* ================= RENDER: INTERACTIVE DRILLS ================= */
    let timerInterval = null;
    let timerSec = 45;
    let timerRunning = false;
    let flashFlipped = false;

    function getFlashDeck() {
      const qs = PORTAL_DATA.defenseQuestions;
      if (state.flashOnlyWeak) {
        const weak = qs.filter(q => state.defenseRatings[q.id] !== "confident");
        return weak.length ? weak : qs;
      }
      return qs;
    }

    function renderDrills() {
      const el = document.getElementById("tab-drills");
      const deck = getFlashDeck();
      const idx = Math.min(state.flashIndex, deck.length - 1);
      const card = deck[idx];
      const parts = card.prompt_bilingual.split("\n");
      const enQ = (parts[0] || "").replace(/^EN:\s*/, "");
      const arQ = (parts[1] || "").replace(/^AR[^:]*:\s*/, "");

      el.innerHTML = `
        <div class="section-title">Interactive Readiness Drills &amp; Calculators</div>
        <p class="section-desc">Practice live timed oral defense with flashcards, trace every tensor shape dynamically, and calculate Conv2d/Pooling/LSTM parameters.</p>

        <!-- FLASHCARD SIMULATOR -->
        <div id="flashcardContainer" class="card flashcard-stage" style="margin-bottom:18px"></div>

        <div class="grid-2" style="margin-bottom:18px">
          <!-- CONV2D SHAPE & PARAM CALCULATOR -->
          <div class="card">
            <h3 style="margin-bottom:4px">Conv2D &amp; MaxPool Shape + Params Calculator (Lab 4/5)</h3>
            <p style="font-size:12.5px;color:var(--text-dim);margin-top:0">Computes <code>n_out = ⌊(n_in - k + 2p)/s⌋ + 1</code> and exact Conv + BatchNorm parameters.</p>
            <div class="pill-row">
              <button class="filter-pill" onclick="presetConv(224,3,32,3,1,1,0,1,1)">Project Block0 (3→32)</button>
              <button class="filter-pill" onclick="presetConv(28,128,256,3,1,1,0,1,1)">Project Block3 (128→256)</button>
              <button class="filter-pill" onclick="presetConv(28,1,32,5,2,1,1,0,1)">Lab 4 MNIST Conv1</button>
              <button class="filter-pill" onclick="presetConv(32,1,6,5,0,1,1,0,1)">Lab 5 LeNet C1</button>
              <button class="filter-pill" onclick="presetConv(14,6,16,5,0,1,1,0,1)">Lab 5 LeNet C3</button>
            </div>
            <div class="calc-inputs">
              <div class="field"><label>n_in (H=W)</label><input id="c_nin" type="number" value="224" min="1" oninput="calcConv()"></div>
              <div class="field"><label>C_in</label><input id="c_cin" type="number" value="3" min="1" oninput="calcConv()"></div>
              <div class="field"><label>C_out</label><input id="c_cout" type="number" value="32" min="1" oninput="calcConv()"></div>
              <div class="field"><label>Kernel k</label><input id="c_k" type="number" value="3" min="1" oninput="calcConv()"></div>
              <div class="field"><label>Padding p</label><input id="c_p" type="number" value="1" min="0" oninput="calcConv()"></div>
              <div class="field"><label>Stride s</label><input id="c_s" type="number" value="1" min="1" oninput="calcConv()"></div>
              <div class="field"><label>Conv Bias</label><select id="c_bias" onchange="calcConv()"><option value="0" selected>False (with BN)</option><option value="1">True</option></select></div>
              <div class="field"><label>BatchNorm2d</label><select id="c_bn" onchange="calcConv()"><option value="1" selected>Yes</option><option value="0">No</option></select></div>
              <div class="field"><label>2×2 MaxPool</label><select id="c_pool" onchange="calcConv()"><option value="1" selected>Yes (s=2)</option><option value="0">No</option></select></div>
            </div>
            <div id="convResult" class="bridge-card" style="margin-top:8px"></div>
          </div>

          <!-- LSTM PARAM CALCULATOR -->
          <div class="card">
            <h3 style="margin-bottom:4px">LSTM Gate &amp; Parameter Calculator (Lab 8)</h3>
            <p style="font-size:12.5px;color:var(--text-dim);margin-top:0">Exact PyTorch <code>nn.LSTM</code> formula across 4 gates (f, i, g/C', o) × directions.</p>
            <div class="pill-row">
              <button class="filter-pill" onclick="presetLstm(256,128,1,1)">Project CNNLSTM (BiLSTM)</button>
              <button class="filter-pill" onclick="presetLstm(256,128,1,0)">Unidirectional LSTM</button>
              <button class="filter-pill" onclick="presetLstm(128,64,2,1)">2-Layer BiLSTM</button>
            </div>
            <div class="calc-inputs">
              <div class="field"><label>input_size</label><input id="l_in" type="number" value="256" min="1" oninput="calcLstm()"></div>
              <div class="field"><label>hidden_size</label><input id="l_hid" type="number" value="128" min="1" oninput="calcLstm()"></div>
              <div class="field"><label>num_layers</label><input id="l_lay" type="number" value="1" min="1" max="6" oninput="calcLstm()"></div>
              <div class="field"><label>bidirectional</label><select id="l_bi" onchange="calcLstm()"><option value="1" selected>True (×2)</option><option value="0">False (×1)</option></select></div>
            </div>
            <div id="lstmResult" class="bridge-card" style="margin-top:8px"></div>
          </div>
        </div>

        <!-- LIVE PROJECT ARCHITECTURE TRACER -->
        <div class="card">
          <h3 style="margin-bottom:4px">Live Project Tensor-Shape Tracer</h3>
          <p style="font-size:12.5px;color:var(--text-dim);margin-top:0">Change Batch Size <code>B</code> and input spatial size <code>H=W</code> to trace shapes through your exact models.</p>
          <div class="calc-inputs" style="max-width:650px">
            <div class="field">
              <label>Model Variant</label>
              <select id="t_model" onchange="calcTrace()">
                <option value="cnn_v2" selected>CustomCNN (cnn_v2)</option>
                <option value="cnn_v1">CustomCNN (cnn_v1)</option>
                <option value="cnn_lstm">CNNLSTM (cnn_lstm)</option>
                <option value="efficientnet_b0">EfficientNet-B0</option>
              </select>
            </div>
            <div class="field"><label>Batch Size B</label><input id="t_batch" type="number" value="32" min="1" max="256" oninput="calcTrace()"></div>
            <div class="field"><label>Input Image Size (px)</label><input id="t_size" type="number" value="224" min="32" step="16" oninput="calcTrace()"></div>
          </div>
          <div id="traceResult"></div>
        </div>
      `;
      renderFlashcardOnly();
      calcConv();
      calcLstm();
      calcTrace();
    }

    function renderFlashcardOnly() {
      const box = document.getElementById("flashcardContainer");
      if (!box) return;
      const deck = getFlashDeck();
      const idx = Math.min(state.flashIndex, deck.length - 1);
      const card = deck[idx];
      const parts = card.prompt_bilingual.split("\n");
      const enQ = (parts[0] || "").replace(/^EN:\s*/, "");
      const arQ = (parts[1] || "").replace(/^AR[^:]*:\s*/, "");
      box.innerHTML = `
          <div>
            <div class="q-header">
              <div>
                <span class="badge badge-violet">⚡ Live Oral-Defense Flashcard</span>
                <span class="badge badge-cyan">Card ${idx + 1} / ${deck.length}</span>
                <span class="badge">${escHtml(card.category)}</span>
              </div>
              <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
                <button class="btn ${state.flashOnlyWeak ? 'btn-amber' : ''}" onclick="toggleFlashWeak()">
                  ${state.flashOnlyWeak ? "Filter: Weak/Unseen Only" : "Filter: All 24"}
                </button>
                <span id="timerLabel" class="badge badge-cyan" style="font-size:13px">⏱ ${timerSec}s</span>
                <button class="btn" onclick="toggleTimer()">${timerRunning ? "Pause" : "Start 45s"}</button>
                <button class="btn" onclick="resetTimer()">Reset</button>
              </div>
            </div>
            <div class="timer-bar"><span id="timerFill" style="width:${(timerSec/45)*100}%"></span></div>

            <div class="q-prompt-unified" style="margin-top:12px">
              <div class="q-prompt-en">${card.id}: ${escHtml(enQ)}</div>
              <div class="q-prompt-ar">${escHtml(arQ)}</div>
            </div>

            <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px">
              <button class="btn btn-amber" onclick="document.getElementById('flashHint').classList.toggle('hidden')">💡 Toggle Lab Hint</button>
              <button class="btn btn-primary" onclick="flipFlashcard()">${flashFlipped ? "Hide Answer" : "Flip to Reveal Senior Answer & Code"}</button>
            </div>
            <div id="flashHint" class="lab-hint-box hidden">${escHtml(card.lab_hint)}</div>

            <div id="flashAnswer" class="${flashFlipped ? '' : 'hidden'}">
              <div class="bilingual-box">
                <div class="en-block">${escHtml(card.answer_en)}</div>
                <div class="ar-block">${escHtml(card.answer_ar)}</div>
              </div>
              <div style="font-size:12.5px;color:var(--text-dim);margin-top:6px"><strong>Evidence:</strong> <code>${escHtml(card.evidence)}</code></div>
              <pre class="code-box">${escHtml(card.code)}</pre>
            </div>
          </div>

          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;border-top:1px solid var(--border);padding-top:12px;margin-top:14px">
            <div style="display:flex;gap:8px">
              <button class="btn" onclick="stepFlash(-1)">← Prev</button>
              <button class="btn" onclick="stepFlash(1)">Next →</button>
              <button class="btn" onclick="randomFlash()">🎲 Random</button>
            </div>
            <div style="display:flex;gap:8px">
              <button class="btn btn-rose" onclick="gradeFlash('review')">Needs Review ↺</button>
              <button class="btn btn-emerald" onclick="gradeFlash('confident')">Nailed It ✓</button>
            </div>
          </div>
      `;
    }

    /* ================= INTERACTIVE HANDLERS ================= */
    window.setLabFilter = (id) => { state.activeLab = id; saveState(); renderLabs(); };
    window.toggleLabReviewed = (id) => { state.labsReviewed[id] = !state.labsReviewed[id]; saveState(); renderLabs(); renderOverview(); };
    window.togglePartMastered = (id) => { state.partsMastered[id] = !state.partsMastered[id]; saveState(); renderProject(); renderOverview(); };
    window.answerMcq = (key, optIdx) => { state.mcqAnswers[key] = optIdx; saveState(); renderLabs(); renderOverview(); };
    window.setDefCat = (c) => { state.defenseCat = c; saveState(); renderDefense(); };
    window.setDefStatus = (s) => { state.defenseStatus = s; saveState(); renderDefense(); };
    window.toggleBlindMode = () => { state.blindMode = !state.blindMode; saveState(); renderDefense(); };
    window.rateDefense = (qid, val) => {
      state.defenseRatings[qid] = state.defenseRatings[qid] === val ? undefined : val;
      if (!state.defenseRatings[qid]) delete state.defenseRatings[qid];
      saveState(); renderDefense(); renderOverview();
    };
    window.jumpToQuestion = (qid) => {
      state.defenseCat = "All"; state.defenseStatus = "All";
      switchTab("defense"); renderDefense();
      setTimeout(() => document.getElementById(`def-${qid}`)?.scrollIntoView({ behavior: "smooth", block: "center" }), 60);
    };

    // Flashcards
    window.toggleFlashWeak = () => { state.flashOnlyWeak = !state.flashOnlyWeak; state.flashIndex = 0; flashFlipped = false; saveState(); renderFlashcardOnly(); };
    window.flipFlashcard = () => { flashFlipped = !flashFlipped; renderFlashcardOnly(); };
    window.stepFlash = (d) => {
      const len = getFlashDeck().length;
      state.flashIndex = (state.flashIndex + d + len) % len;
      flashFlipped = false;
      resetTimer();
      saveState(); renderFlashcardOnly();
    };
    window.randomFlash = () => {
      const len = getFlashDeck().length;
      state.flashIndex = Math.floor(Math.random() * len);
      flashFlipped = false;
      resetTimer();
      saveState(); renderFlashcardOnly();
    };
    window.gradeFlash = (val) => {
      const deck = getFlashDeck();
      const q = deck[Math.min(state.flashIndex, deck.length - 1)];
      state.defenseRatings[q.id] = val;
      saveState(); renderDefense(); renderOverview();
      stepFlash(1);
    };
    window.toggleTimer = () => {
      if (timerRunning) {
        clearInterval(timerInterval); timerRunning = false; renderFlashcardOnly();
      } else {
        timerRunning = true;
        timerInterval = setInterval(() => {
          timerSec = Math.max(0, timerSec - 1);
          const lbl = document.getElementById("timerLabel");
          const fill = document.getElementById("timerFill");
          if (lbl) lbl.textContent = `⏱ ${timerSec}s`;
          if (fill) fill.style.width = `${(timerSec/45)*100}%`;
          if (timerSec === 0) { clearInterval(timerInterval); timerRunning = false; renderFlashcardOnly(); }
        }, 1000);
        renderFlashcardOnly();
      }
    };
    window.resetTimer = () => { clearInterval(timerInterval); timerRunning = false; timerSec = 45; renderFlashcardOnly(); };

    // Calculators
    window.presetConv = (nin,cin,cout,k,p,s,bias,bn,pool) => {
      document.getElementById("c_nin").value = nin;
      document.getElementById("c_cin").value = cin;
      document.getElementById("c_cout").value = cout;
      document.getElementById("c_k").value = k;
      document.getElementById("c_p").value = p;
      document.getElementById("c_s").value = s;
      document.getElementById("c_bias").value = String(bias);
      document.getElementById("c_bn").value = String(bn);
      document.getElementById("c_pool").value = String(pool);
      calcConv();
    };
    window.calcConv = () => {
      const nin = +document.getElementById("c_nin").value || 1;
      const cin = +document.getElementById("c_cin").value || 1;
      const cout = +document.getElementById("c_cout").value || 1;
      const k = +document.getElementById("c_k").value || 1;
      const p = +document.getElementById("c_p").value || 0;
      const s = Math.max(1, +document.getElementById("c_s").value || 1);
      const bias = +document.getElementById("c_bias").value;
      const bn = +document.getElementById("c_bn").value;
      const pool = +document.getElementById("c_pool").value;

      const convOut = Math.floor((nin - k + 2 * p) / s) + 1;
      const poolOut = pool ? Math.floor((convOut - 2) / 2) + 1 : convOut;
      const convParams = cout * (k * k * cin + bias);
      const bnParams = bn ? 2 * cout : 0;
      const total = convParams + bnParams;

      document.getElementById("convResult").innerHTML = `
        <div class="bridge-title">Live Calculation</div>
        <div style="font-family:var(--mono);font-size:13px;line-height:1.8">
          Conv n_out = ⌊(${nin} - ${k} + 2·${p}) / ${s}⌋ + 1 = <strong>${convOut} × ${convOut} × ${cout}</strong><br/>
          ${pool ? `After 2×2 MaxPool (s=2, 0 params) → <strong>${poolOut} × ${poolOut} × ${cout}</strong><br/>` : ""}
          Conv2d params = ${cout} × (${k}×${k}×${cin}${bias ? " + 1" : ""}) = <strong>${convParams.toLocaleString()}</strong><br/>
          BatchNorm2d params = ${bn ? `2 × ${cout} (γ, β) = <strong>${bnParams.toLocaleString()}</strong>` : "0"}<br/>
          Total single-layer params = <strong style="color:var(--emerald)">${total.toLocaleString()}</strong>
        </div>
      `;
    };

    window.presetLstm = (inp, hid, lay, bi) => {
      document.getElementById("l_in").value = inp;
      document.getElementById("l_hid").value = hid;
      document.getElementById("l_lay").value = lay;
      document.getElementById("l_bi").value = String(bi);
      calcLstm();
    };
    window.calcLstm = () => {
      const inp = +document.getElementById("l_in").value || 1;
      const hid = +document.getElementById("l_hid").value || 1;
      const lay = Math.max(1, +document.getElementById("l_lay").value || 1);
      const dirs = +document.getElementById("l_bi").value ? 2 : 1;
      let total = 0;
      let breakdown = [];
      for (let i = 0; i < lay; i++) {
        const dIn = i === 0 ? inp : hid * dirs;
        const perDir = 4 * (dIn * hid + hid * hid + 2 * hid);
        const layerP = perDir * dirs;
        total += layerP;
        breakdown.push(`Layer ${i}: ${dirs} × 4 × (${dIn}×${hid} + ${hid}² + 2×${hid}) = <strong>${layerP.toLocaleString()}</strong>`);
      }
      document.getElementById("lstmResult").innerHTML = `
        <div class="bridge-title">Live LSTM Calculation</div>
        <div style="font-family:var(--mono);font-size:13px;line-height:1.8">
          ${breakdown.join("<br/>")}<br/>
          Output feature width = ${hid} × ${dirs} = <strong>${hid * dirs}</strong><br/>
          Total PyTorch LSTM params = <strong style="color:var(--emerald)">${total.toLocaleString()}</strong>
        </div>
      `;
    };

    window.calcTrace = () => {
      const m = document.getElementById("t_model").value;
      const B = Math.max(1, +document.getElementById("t_batch").value || 32);
      const S = Math.max(32, +document.getElementById("t_size").value || 224);
      let rows = [];
      if (m === "cnn_v1" || m === "cnn_v2") {
        const drop2d = m === "cnn_v2" ? " + Dropout2d(0.1)" : "";
        const drop1d = m === "cnn_v2" ? "0.4" : "0.0";
        const s1 = Math.floor(S/2), s2 = Math.floor(s1/2), s3 = Math.floor(s2/2), s4 = Math.floor(s3/2);
        rows = [
          ["Input", `(${B}, 3, ${S}, ${S})`, "0"],
          [`ConvBlock 0 (3→32${drop2d})`, `(${B}, 32, ${s1}, ${s1})`, "10,208"],
          [`ConvBlock 1 (32→64${drop2d})`, `(${B}, 64, ${s2}, ${s2})`, "55,552"],
          [`ConvBlock 2 (64→128${drop2d})`, `(${B}, 128, ${s3}, ${s3})`, "221,696"],
          [`ConvBlock 3 (128→256${drop2d})`, `(${B}, 256, ${s4}, ${s4})`, "885,760"],
          ["AdaptiveAvgPool2d(1) + Flatten", `(${B}, 256)`, "0"],
          [`Dropout(${drop1d}) + Linear(256→4)`, `(${B}, 4)`, "1,028"],
        ];
      } else if (m === "cnn_lstm") {
        const s4 = Math.floor(Math.floor(Math.floor(Math.floor(S/2)/2)/2)/2);
        rows = [
          ["Input", `(${B}, 3, ${S}, ${S})`, "0"],
          ["features[0..3] (Drop2d=0.1)", `(${B}, 256, ${s4}, ${s4})`, "1,173,216"],
          ["AdaptiveAvgPool2d((1,None)) + squeeze", `(${B}, 256, ${s4})`, "0"],
          ["permute(0, 2, 1)", `(${B}, ${s4}, 256)  [${s4} timesteps]`, "0"],
          ["BiLSTM(256→128) final states cat", `(${B}, 256)`, "395,264"],
          ["Dropout(0.4) + Linear(256→4)", `(${B}, 4)`, "1,028"],
        ];
      } else {
        const s2 = Math.floor(S/2), s4 = Math.floor(S/4), s8 = Math.floor(S/8), s16 = Math.floor(S/16), s32 = Math.floor(S/32);
        rows = [
          ["Input", `(${B}, 3, ${S}, ${S})`, "0"],
          ["features[0..1] (Stem + MBConv1)", `(${B}, 16, ${s2}, ${s2})`, "2,376"],
          ["features[2..3] (MBConv6)", `(${B}, 40, ${s8}, ${s8})`, "63,354"],
          ["features[4..5] (MBConv6)", `(${B}, 112, ${s16}, ${s16})`, "786,078"],
          ["features[6..7] (MBConv6)", `(${B}, 320, ${s32}, ${s32})`, "2,743,580"],
          ["features[8] (1×1 ConvNormAct)", `(${B}, 1280, ${s32}, ${s32})`, "412,160"],
          ["avgpool + flatten", `(${B}, 1280)`, "0"],
          ["Dropout(0.3) + Linear(1280→4)", `(${B}, 4)`, "5,124"],
        ];
      }
      document.getElementById("traceResult").innerHTML = `
        <div class="table-wrap">
          <table>
            <thead><tr><th>Layer / Stage</th><th>Live Tensor Shape</th><th class="num">Trainable Params</th></tr></thead>
            <tbody>${rows.map(r => `<tr><td><strong>${r[0]}</strong></td><td><code>${r[1]}</code></td><td class="num">${r[2]}</td></tr>`).join("")}</tbody>
          </table>
        </div>
      `;
    };

    // Modal & Export/Reset
    window.openFigModal = (fi) => {
      const fig = PORTAL_DATA.figures[fi];
      document.getElementById("modalImg").src = fig.data_uri;
      const cap = state.langMode === "ar" ? fig.caption_ar : state.langMode === "en" ? fig.caption_en : `${fig.caption_en} | ${fig.caption_ar}`;
      document.getElementById("modalCap").textContent = `${fig.filename} — ${cap}`;
      document.getElementById("imgModal").classList.add("open");
    };
    window.exportProgress = () => {
      const blob = new Blob([JSON.stringify(state, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = "brisc2025_readiness_progress.json"; a.click();
      URL.revokeObjectURL(url);
    };
    window.resetProgress = () => {
      if (!confirm("Reset all Labs, Project, MCQ, and Oral-Defense progress?")) return;
      localStorage.removeItem(STORAGE_KEY);
      state = { ...defaultState };
      applyLangMode(state.langMode);
      renderAll();
    };

    /* ================= INSTANT SEARCH ================= */
    function buildSearchIndex() {
      const items = [];
      PORTAL_DATA.labs.forEach(l => {
        items.push({
          type: l.num,
          title: l.title_en,
          sub: l.summary_en + " " + l.summary_ar + " " + l.project_bridge_en + " " + l.formulas.map(f => f.expr).join(" "),
          action: () => { state.activeLab = l.id; switchTab("labs"); renderLabs(); setTimeout(() => document.getElementById(`card-${l.id}`)?.scrollIntoView({behavior:"smooth"}), 50); }
        });
      });
      PORTAL_DATA.projectParts.forEach(p => {
        items.push({
          type: p.step,
          title: `${p.title_en} (${p.files.join(", ")})`,
          sub: p.summary_en + " " + p.summary_ar + " " + p.details.join(" "),
          action: () => { switchTab("project"); setTimeout(() => document.getElementById(`card-${p.id}`)?.scrollIntoView({behavior:"smooth"}), 50); }
        });
      });
      PORTAL_DATA.defenseQuestions.forEach(q => {
        items.push({
          type: `Defense ${q.id} · ${q.category}`,
          title: q.prompt_bilingual.replace(/\n/g, " · "),
          sub: q.lab_hint + " " + q.answer_en + " " + q.answer_ar + " " + q.evidence + " " + q.code,
          action: () => jumpToQuestion(q.id)
        });
      });
      return items;
    }

    const SEARCH_INDEX = buildSearchIndex();
    const searchInput = document.getElementById("globalSearch");
    const searchDrop = document.getElementById("searchDropdown");

    searchInput.addEventListener("input", () => {
      const q = searchInput.value.trim().toLowerCase();
      if (!q) { searchDrop.classList.remove("open"); searchDrop.innerHTML = ""; return; }
      const terms = q.split(/\s+/);
      const matches = SEARCH_INDEX.filter(it => {
        const hay = (it.type + " " + it.title + " " + it.sub).toLowerCase();
        return terms.every(t => hay.includes(t));
      }).slice(0, 12);

      if (!matches.length) {
        searchDrop.innerHTML = `<div class="search-item"><div class="search-item-title">No matches for "${escHtml(q)}"</div></div>`;
      } else {
        searchDrop.innerHTML = matches.map((m, i) => `
          <div class="search-item" data-sidx="${i}">
            <div class="search-item-type">${escHtml(m.type)}</div>
            <div class="search-item-title">${escHtml(m.title)}</div>
            <div class="search-item-sub">${escHtml(m.sub)}</div>
          </div>
        `).join("");
        searchDrop.querySelectorAll(".search-item[data-sidx]").forEach(el => {
          el.addEventListener("click", () => {
            const idx = +el.dataset.sidx;
            matches[idx].action();
            searchDrop.classList.remove("open");
          });
        });
      }
      searchDrop.classList.add("open");
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest(".search-wrap")) searchDrop.classList.remove("open");
    });
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault(); searchInput.focus(); searchInput.select();
      } else if (e.key === "Escape") {
        searchDrop.classList.remove("open");
        document.getElementById("imgModal").classList.remove("open");
      }
    });

    document.getElementById("closeModalBtn").addEventListener("click", () => document.getElementById("imgModal").classList.remove("open"));
    document.getElementById("imgModal").addEventListener("click", (e) => {
      if (e.target.id === "imgModal") document.getElementById("imgModal").classList.remove("open");
    });

    document.querySelectorAll(".nav-tab").forEach(btn => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
    document.querySelectorAll("[data-lang-mode]").forEach(btn => btn.addEventListener("click", () => applyLangMode(btn.dataset.langMode)));
    document.getElementById("jumpReadiness").addEventListener("click", () => switchTab("overview"));

    function renderAll() {
      renderOverview();
      renderLabs();
      renderProject();
      renderDefense();
      renderDrills();
      updateReadinessHud();
    }

    applyLangMode(state.langMode);
    switchTab(state.activeTab);
    renderAll();
  </script>
</body>
</html>
"""


def build_portal() -> Path:
    payload = {
        "audit": load_audit_summary(),
        "taskSpec": TASK_SPEC,
        "labs": LABS_DATA,
        "projectParts": PROJECT_PARTS,
        "modelTraces": MODEL_TRACES,
        "results": RESULTS_DATA,
        "defenseQuestions": DEFENSE_QUESTIONS,
        "figures": encode_figures(),
    }
    json_blob = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html_out = HTML_TEMPLATE.replace("__PORTAL_DATA_JSON__", json_blob)
    PORTAL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(html_out, encoding="utf-8")
    return OUTPUT_HTML


if __name__ == "__main__":
    out_path = build_portal()
    size_kb = out_path.stat().st_size / 1024
    print(f"Generated offline portal -> {out_path} ({size_kb:.1f} KB)")
