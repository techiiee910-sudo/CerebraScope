from flask import Flask, render_template, request, send_file
import torch
from torchvision import transforms
from PIL import Image, ImageDraw
from collections import deque
import timm
import os
import numpy as np
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import io
import ast
import base64
from reportlab.lib.utils import ImageReader
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IS_VERCEL = bool(os.environ.get('VERCEL'))

app = Flask(__name__)
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
if not IS_VERCEL:
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Model and classes
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class_names = ['glioma', 'meningioma', 'no_tumor', 'pituitary']

def load_model():
    print("🔄 Loading EfficientNet model for inference...")
    model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=len(class_names))
    model_path = os.path.join(BASE_DIR, 'models', 'best_efficientnet.pt')
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("✅ Model loaded and ready.")
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def _extract_peak_bbox(cam_norm, orig_size, threshold=0.55):
    """Locate the primary contiguous Grad-CAM activation region around the peak."""
    grid = 56
    cam_uint8 = (np.clip(cam_norm, 0.0, 1.0) * 255).astype(np.uint8)
    cam_grid = np.asarray(
        Image.fromarray(cam_uint8).resize((grid, grid), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0

    peak_y, peak_x = np.unravel_index(np.argmax(cam_grid), cam_grid.shape)
    if cam_grid[peak_y, peak_x] <= 0.0:
        return None

    mask = cam_grid >= threshold
    if not mask[peak_y, peak_x]:
        mask[peak_y, peak_x] = True

    visited = np.zeros_like(mask, dtype=bool)
    queue = deque([(int(peak_y), int(peak_x))])
    visited[peak_y, peak_x] = True
    xs, ys = [], []

    while queue:
        cy, cx = queue.popleft()
        ys.append(cy)
        xs.append(cx)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < grid and 0 <= nx < grid and not visited[ny, nx] and mask[ny, nx]:
                visited[ny, nx] = True
                queue.append((ny, nx))

    orig_w, orig_h = orig_size
    x1 = max(0, int(min(xs) / grid * orig_w))
    y1 = max(0, int(min(ys) / grid * orig_h))
    x2 = min(orig_w - 1, int((max(xs) + 1) / grid * orig_w))
    y2 = min(orig_h - 1, int((max(ys) + 1) / grid * orig_h))
    return (x1, y1, x2, y2)


def draw_tumor_box(orig_img, bbox):
    """Draw a clean cyan bounding box around the localized tumor region."""
    annotated = orig_img.copy()
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    x1, y1, x2, y2 = bbox
    color = (34, 211, 238)
    stroke = max(3, min(w, h) // 120)

    for offset in range(stroke):
        draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline=color)

    return annotated


def _pil_to_data_uri(pil_img, max_dim=900):
    """Encode a PIL image as a compact JPEG data URI for stateless rendering."""
    copy_img = pil_img.copy()
    if max(copy_img.size) > max_dim:
        copy_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    copy_img.convert('RGB').save(buf, format='JPEG', quality=90, optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode('ascii')
    return f"data:image/jpeg;base64,{encoded}"


def _resolve_image_reader(path_or_uri):
    """Load an ImageReader from either a local file path or a base64 data URI."""
    if not path_or_uri:
        return None
    if path_or_uri.startswith('data:image/') and ',' in path_or_uri:
        raw = base64.b64decode(path_or_uri.split(',', 1)[1])
        return ImageReader(io.BytesIO(raw))
    if os.path.exists(path_or_uri):
        return ImageReader(path_or_uri)
    return None


def predict_and_localize(img, filename):
    """Run EfficientNet-B0 classification and Grad-CAM tumor box localization."""
    img_tensor = transform(img).unsqueeze(0).to(device)  # type: ignore

    feats = model.forward_features(img_tensor)
    logits = model.forward_head(feats)
    probs_tensor = torch.softmax(logits, dim=1)[0]
    probs = probs_tensor.detach().cpu().numpy()
    pred_idx = int(np.argmax(probs))
    pred_class = class_names[pred_idx]
    confidence = float(np.max(probs)) * 100
    predictions = {c: float(p) * 100 for c, p in zip(class_names, probs)}

    boxed_image_ref = None
    bbox = None
    if pred_class != 'no_tumor':
        grads = torch.autograd.grad(logits[0, pred_idx], feats)[0]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * feats).sum(dim=1)).squeeze(0).detach().cpu().numpy()
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max > cam_min:
            cam_norm = (cam - cam_min) / (cam_max - cam_min)
            bbox = _extract_peak_bbox(cam_norm, img.size)
            if bbox is not None:
                annotated = draw_tumor_box(img, bbox)
                if IS_VERCEL:
                    boxed_image_ref = _pil_to_data_uri(annotated)
                else:
                    base_name = os.path.splitext(os.path.basename(filename))[0]
                    boxed_rel = os.path.join('static', 'uploads', f"boxed_{base_name}.png")
                    annotated.save(os.path.join(BASE_DIR, boxed_rel))
                    boxed_image_ref = boxed_rel

    return pred_class, confidence, predictions, boxed_image_ref, bbox

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        print("📥 Received POST request for prediction.")
        if 'file' not in request.files:
            print("❌ No file part in request.")
            return render_template('index.html', error="No file uploaded.")
        
        file = request.files['file']
        if not file or not file.filename:
            print("❌ No file selected.")
            return render_template('index.html', error="No file selected.")
        
        filename = os.path.basename(str(file.filename))

        try:
            raw_bytes = file.read()
            img = Image.open(io.BytesIO(raw_bytes)).convert('RGB')

            if IS_VERCEL:
                image_ref = _pil_to_data_uri(img)
            else:
                rel_path = os.path.join('static', 'uploads', filename)
                with open(os.path.join(BASE_DIR, rel_path), 'wb') as out_f:
                    out_f.write(raw_bytes)
                image_ref = rel_path
                print(f"💾 Saved uploaded file to {image_ref}")

            pred_class, confidence, predictions, boxed_image_path, bbox = predict_and_localize(img, filename)
            print(f"🧠 Prediction: {pred_class} ({confidence:.2f}%)")
            print(f"📊 Probabilities: {[f'{c}: {p:.2f}%' for c, p in predictions.items()]}")
            if bbox:
                print(f"📦 Tumor bounding box: {bbox}")

            return render_template(
                'result.html',
                image_path=image_ref,
                boxed_image_path=boxed_image_path,
                bbox=bbox,
                pred_class=pred_class,
                confidence=confidence,
                predictions=predictions
            )
        except Exception as e:
            print(f"❌ Error during prediction: {e}")
            return render_template('index.html', error=f"Error processing image: {e}")
    print("🌐 Serving index page.")
    return render_template('index.html')

PDF_CLASS_STYLES = {
    'no_tumor': {
        'accent': '#059669',
        'bg': '#ecfdf5',
        'status': 'NO TUMOR DETECTED',
        'interpretation': (
            "The EfficientNet-B0 classifier evaluated the normalized 224x224 RGB MRI scan and found no imaging "
            "features associated with glioma, meningioma, or pituitary adenoma. No focal tumor bounding box was "
            "localized on the scan. Clinical correlation with patient symptoms and radiology review remains recommended."
        ),
        'guidance': [
            "Routine Physician Review: Share this screening report with your primary care physician or neurologist alongside your clinical history.",
            "Symptom Monitoring: If headaches, dizziness, seizures, or visual disturbances persist, seek a formal neuroradiologist evaluation.",
            "Original DICOM Review: Keep original multi-sequence MRI files (T1, T2, FLAIR) available for any specialist follow-up.",
            "Periodic Follow-Up: Follow standard clinical follow-up intervals advised by your treating doctor."
        ],
    },
    'glioma': {
        'accent': '#e11d48',
        'bg': '#fff1f2',
        'status': 'FINDING DETECTED',
        'interpretation': (
            "The EfficientNet-B0 model identified imaging characteristics most consistent with the Glioma class. "
            "The cyan bounding box highlights the primary Grad-CAM activation zone where the model focused during "
            "classification; this localization aids visual review and does not represent a clinical surgical margin."
        ),
        'guidance': [
            "Prompt Specialist Consultation: Schedule an appointment with a Neurologist, Neurosurgeon, or Neuro-Oncologist for formal evaluation.",
            "Confirmatory Multi-Sequence Imaging: Bring full DICOM series (T1, T1+contrast, T2, FLAIR, DWI) for board-certified neuroradiology reporting.",
            "Diagnostic Workup: Discuss contrast-enhanced MRI, functional mapping, or biopsy/histopathology planning as advised by your specialist.",
            "Symptom Assessment: Report any new or worsening headaches, seizures, weakness, speech changes, or vision issues immediately."
        ],
    },
    'meningioma': {
        'accent': '#d97706',
        'bg': '#fffbeb',
        'status': 'FINDING DETECTED',
        'interpretation': (
            "The EfficientNet-B0 model identified imaging characteristics most consistent with the Meningioma class "
            "(extra-axial dural-based features). The cyan bounding box indicates the primary Grad-CAM activation region "
            "supporting this classification and serves as an AI visual aid rather than a clinical measurement."
        ),
        'guidance': [
            "Specialist Consultation: Consult a Neurologist or Neurosurgeon promptly to review the MRI findings and clinical presentation.",
            "Contrast & Volumetric Review: Present complete original DICOM sequences (including T1 post-contrast) for accurate size and dural-tail assessment.",
            "Management Discussion: Depending on size, location, and symptoms, a specialist will advise observation vs. targeted intervention.",
            "Neurological Monitoring: Track any focal symptoms such as persistent headaches, visual field changes, hearing loss, or balance issues."
        ],
    },
    'pituitary': {
        'accent': '#2563eb',
        'bg': '#eff6ff',
        'status': 'FINDING DETECTED',
        'interpretation': (
            "The EfficientNet-B0 model identified imaging characteristics most consistent with the Pituitary adenoma class "
            "(sellar / parasellar region). The cyan bounding box marks the primary Grad-CAM activation area used by the "
            "classifier and should be verified on high-resolution thin-slice pituitary MRI sequences."
        ),
        'guidance': [
            "Endocrinology & Neurosurgery Review: Consult a Neurologist/Neurosurgeon and an Endocrinologist for coordinated sellar evaluation.",
            "Hormonal & Lab Panel: Discuss pituitary hormone testing (prolactin, GH/IGF-1, ACTH/cortisol, TSH/free T4) with your doctor.",
            "Ophthalmic Visual Field Test: Because of proximity to the optic chiasm, ask your doctor whether formal visual field testing is appropriate.",
            "Dedicated Pituitary MRI: Share original thin-slice coronal and sagittal post-contrast DICOM scans during consultation."
        ],
    },
}


def _draw_wrapped_lines(c, text, x, y, max_width, font_name, font_size, line_height, color):
    """Draw wrapped text lines and return the ending y-coordinate."""
    from reportlab.lib.utils import simpleSplit
    c.setFont(font_name, font_size)
    c.setFillColor(color)
    lines = simpleSplit(text, font_name, font_size, max_width)
    for line in lines:
        c.drawString(x, y, line)
        y -= line_height
    return y


@app.route('/download_report', methods=['POST'])
def download_report():
    from datetime import datetime
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    from reportlab.lib.colors import HexColor
    from reportlab.lib.utils import ImageReader
    import io, ast

    pred_class = request.form.get('pred_class', '').strip()
    confidence_val = float(request.form.get('confidence', '0') or 0)
    predictions_str = request.form.get('predictions', '{}')
    image_path = request.form.get('image_path', '')
    boxed_image_path = request.form.get('boxed_image_path', '')
    bbox_str = request.form.get('bbox', '').strip()

    def _is_valid_image_ref(ref):
        return bool(ref and (ref.startswith('data:image/') or os.path.exists(ref)))

    report_image_path = boxed_image_path if _is_valid_image_ref(boxed_image_path) else image_path
    has_box = _is_valid_image_ref(boxed_image_path)

    try:
        predictions = ast.literal_eval(predictions_str)
    except Exception:
        predictions = {}

    now = datetime.now()
    report_id = f"CS-{now.strftime('%Y%m%d-%H%M%S')}"
    display_class = pred_class.replace('_', ' ').title() if pred_class else 'Unknown'
    style = PDF_CLASS_STYLES.get(pred_class, PDF_CLASS_STYLES['no_tumor'])

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter  # 612 x 792 pt
    margin = 40
    content_w = width - 2 * margin  # 532 pt

    ink_dark = HexColor('#0f172a')
    ink_mid = HexColor('#475569')
    ink_muted = HexColor('#64748b')
    border_col = HexColor('#cbd5e1')
    border_soft = HexColor('#e2e8f0')
    surface_soft = HexColor('#f8fafc')
    surface_tint = HexColor('#f1f5f9')
    brand_sky = HexColor('#0284c7')
    brand_teal = HexColor('#0d9488')
    diag_accent = HexColor(style['accent'])
    diag_bg = HexColor(style['bg'])

    # --- TOP ACCENT BAR ---
    c.setFillColor(brand_sky)
    c.rect(0, height - 8, width * 0.6, 8, stroke=0, fill=1)
    c.setFillColor(brand_teal)
    c.rect(width * 0.6, height - 8, width * 0.4, 8, stroke=0, fill=1)

    # --- HEADER ---
    logo_path = os.path.join(BASE_DIR, 'static', 'logo.png')
    if os.path.exists(logo_path):
        c.drawImage(logo_path, margin, height - 74, width=155, height=55, mask='auto', preserveAspectRatio=True, anchor='w')

    c.setFont("Helvetica-Bold", 15.5)
    c.setFillColor(ink_dark)
    c.drawRightString(width - margin, height - 38, "BRAIN MRI DIAGNOSTIC REPORT")

    c.setFont("Helvetica", 8.5)
    c.setFillColor(ink_muted)
    c.drawRightString(width - margin, height - 53, f"Report ID: {report_id}")
    c.drawRightString(width - margin, height - 66, f"Generated: {now.strftime('%Y-%m-%d %H:%M:%S')}")

    c.setStrokeColor(border_col)
    c.setLineWidth(1)
    c.line(margin, height - 84, width - margin, height - 84)

    # --- STUDY METADATA STRIP ---
    strip_y = height - 126
    strip_h = 34
    c.setFillColor(surface_tint)
    c.setStrokeColor(border_soft)
    c.roundRect(margin, strip_y, content_w, strip_h, 6, stroke=1, fill=1)

    meta_items = [
        ("MODALITY", "Cranial MRI"),
        ("AI BACKBONE", "EfficientNet-B0"),
        ("INPUT TENSOR", "224 x 224 RGB"),
        ("LOCALIZATION", "Grad-CAM ROI Box" if has_box else "No Tumor ROI"),
    ]
    col_w = content_w / len(meta_items)
    for idx, (lbl, val) in enumerate(meta_items):
        cx = margin + idx * col_w + 12
        if idx > 0:
            c.setStrokeColor(border_col)
            c.line(margin + idx * col_w, strip_y + 6, margin + idx * col_w, strip_y + strip_h - 6)
        c.setFont("Helvetica-Bold", 6.8)
        c.setFillColor(ink_muted)
        c.drawString(cx, strip_y + 21, lbl)
        c.setFont("Helvetica-Bold", 8.8)
        c.setFillColor(ink_dark)
        c.drawString(cx, strip_y + 8, val)

    # --- MAIN SECTION: MRI VIEWPORT (LEFT) & CLASSIFICATION (RIGHT) ---
    sec1_top = strip_y - 14  # 652
    img_box_size = 208
    img_y = sec1_top - img_box_size  # 444

    # Dark PACS image frame
    c.setFillColor(HexColor('#0b111d'))
    c.setStrokeColor(border_col)
    c.roundRect(margin, img_y, img_box_size, img_box_size, 8, stroke=1, fill=1)

    mri_img = _resolve_image_reader(report_image_path)
    if mri_img is not None:
        try:
            c.drawImage(
                mri_img,
                margin + 4,
                img_y + 4,
                width=img_box_size - 8,
                height=img_box_size - 8,
                mask='auto',
                preserveAspectRatio=True,
                anchor='c',
            )
        except Exception as e:
            print(f"Could not add MRI image to PDF: {e}")

    # Caption under MRI frame
    cap_y = img_y - 34
    c.setFillColor(surface_soft)
    c.setStrokeColor(border_soft)
    c.roundRect(margin, cap_y, img_box_size, 28, 5, stroke=1, fill=1)
    c.setFont("Helvetica-Bold", 7.5)
    c.setFillColor(ink_dark)
    c.drawCentredString(
        margin + img_box_size / 2,
        cap_y + 17,
        "Annotated Scan (Cyan Box = Tumor ROI)" if has_box else "Evaluated Cranial MRI Scan",
    )
    c.setFont("Helvetica", 7.2)
    c.setFillColor(ink_muted)
    if has_box and bbox_str:
        parts = bbox_str.split(',')
        if len(parts) == 4:
            roi_text = f"ROI Coordinates: ({parts[0]}, {parts[1]}) to ({parts[2]}, {parts[3]}) px"
        else:
            roi_text = "Grad-CAM region localized"
    else:
        roi_text = "No focal lesion box localized"
    c.drawCentredString(margin + img_box_size / 2, cap_y + 6, roi_text)

    # Right column: Diagnosis Hero Callout + Class Probability Bars
    right_x = margin + img_box_size + 16
    right_w = width - margin - right_x  # 308 pt

    diag_h = 84
    diag_y = sec1_top - diag_h
    c.setFillColor(diag_bg)
    c.setStrokeColor(diag_accent)
    c.setLineWidth(1)
    c.roundRect(right_x, diag_y, right_w, diag_h, 8, stroke=1, fill=1)
    # Left accent stripe
    c.setFillColor(diag_accent)
    c.rect(right_x, diag_y + 6, 4, diag_h - 12, stroke=0, fill=1)

    c.setFont("Helvetica-Bold", 7.2)
    c.setFillColor(diag_accent)
    c.drawString(right_x + 14, diag_y + diag_h - 18, f"PRIMARY CLASSIFICATION  |  {style['status']}")

    c.setFont("Helvetica-Bold", 21)
    c.setFillColor(ink_dark)
    c.drawString(right_x + 14, diag_y + 34, display_class)

    c.setFont("Helvetica", 8)
    c.setFillColor(ink_mid)
    c.drawString(right_x + 14, diag_y + 14, "Model: EfficientNet-B0 (4-Class Softmax)")

    c.setFont("Helvetica-Bold", 7)
    c.setFillColor(ink_muted)
    c.drawRightString(right_x + right_w - 14, diag_y + diag_h - 18, "CONFIDENCE")
    c.setFont("Helvetica-Bold", 19)
    c.setFillColor(diag_accent)
    c.drawRightString(right_x + right_w - 14, diag_y + 34, f"{confidence_val:.2f}%")

    # Class Probabilities Card
    prob_top = diag_y - 12
    prob_y = cap_y
    prob_h = prob_top - prob_y
    c.setFillColor(HexColor('#ffffff'))
    c.setStrokeColor(border_soft)
    c.roundRect(right_x, prob_y, right_w, prob_h, 8, stroke=1, fill=1)

    c.setFont("Helvetica-Bold", 8.2)
    c.setFillColor(ink_mid)
    c.drawString(right_x + 14, prob_top - 18, "CLASS PROBABILITY DISTRIBUTION")

    bar_colors = {
        'glioma': '#e11d48',
        'meningioma': '#d97706',
        'pituitary': '#2563eb',
        'no_tumor': '#059669',
    }
    sorted_preds = sorted(predictions.items(), key=lambda kv: float(kv[1]), reverse=True)
    row_y = prob_top - 42
    track_x = right_x + 96
    track_w = right_w - 166
    for label, prob in sorted_preds:
        pct = max(0.0, min(100.0, float(prob)))
        is_top = label == pred_class
        c.setFont("Helvetica-Bold" if is_top else "Helvetica", 9.2)
        c.setFillColor(ink_dark if is_top else ink_mid)
        c.drawString(right_x + 14, row_y, label.replace('_', ' ').title())

        # Bar track
        c.setFillColor(HexColor('#e2e8f0'))
        c.roundRect(track_x, row_y + 0.5, track_w, 7, 3.5, stroke=0, fill=1)
        if pct > 0.2:
            fill_w = max(5.0, track_w * (pct / 100.0))
            c.setFillColor(HexColor(bar_colors.get(label, '#0284c7')))
            c.roundRect(track_x, row_y + 0.5, fill_w, 7, 3.5, stroke=0, fill=1)

        c.setFont("Helvetica-Bold" if is_top else "Helvetica", 9)
        c.setFillColor(ink_dark if is_top else ink_mid)
        c.drawRightString(right_x + right_w - 14, row_y, f"{pct:.2f}%")
        row_y -= 28

    # --- SECTION 2: IMAGING INTERPRETATION ---
    sec2_top = cap_y - 14  # 396
    sec2_h = 84
    sec2_y = sec2_top - sec2_h  # 312
    c.setFillColor(surface_soft)
    c.setStrokeColor(border_soft)
    c.roundRect(margin, sec2_y, content_w, sec2_h, 8, stroke=1, fill=1)

    c.setFont("Helvetica-Bold", 8.8)
    c.setFillColor(ink_dark)
    c.drawString(margin + 14, sec2_top - 18, "IMAGING INTERPRETATION & LOCALIZATION SUMMARY")
    _draw_wrapped_lines(
        c,
        style['interpretation'],
        margin + 14,
        sec2_top - 35,
        content_w - 28,
        "Helvetica",
        8.8,
        12.5,
        ink_mid,
    )

    # --- SECTION 3: DOCTOR CONSULTATION & RECOMMENDED NEXT STEPS ---
    sec3_top = sec2_y - 12  # 300
    sec3_h = 178
    sec3_y = sec3_top - sec3_h  # 122
    c.setFillColor(HexColor('#ffffff'))
    c.setStrokeColor(border_col)
    c.roundRect(margin, sec3_y, content_w, sec3_h, 8, stroke=1, fill=1)
    c.setFillColor(brand_sky)
    c.rect(margin, sec3_y + 8, 4, sec3_h - 16, stroke=0, fill=1)

    c.setFont("Helvetica-Bold", 9.2)
    c.setFillColor(brand_sky)
    c.drawString(margin + 16, sec3_top - 19, "DOCTOR CONSULTATION & RECOMMENDED NEXT STEPS")

    cur_y = sec3_top - 38
    for item in style['guidance']:
        c.setFillColor(brand_teal)
        c.circle(margin + 21, cur_y + 3, 2.5, stroke=0, fill=1)
        cur_y = _draw_wrapped_lines(
            c,
            item,
            margin + 30,
            cur_y,
            content_w - 46,
            "Helvetica",
            8.7,
            12,
            ink_dark,
        )
        cur_y -= 6

    # --- SECTION 4: PHYSICIAN REVIEW, DISCLAIMER & FOOTER ---
    sign_y = 86
    c.setFont("Helvetica", 8.5)
    c.setFillColor(ink_mid)
    c.drawString(margin, sign_y, "Reviewing Radiologist / Physician:")
    c.setStrokeColor(border_col)
    c.line(margin + 142, sign_y - 2, margin + 350, sign_y - 2)
    c.drawString(margin + 368, sign_y, "Date / Sign:")
    c.line(margin + 418, sign_y - 2, width - margin, sign_y - 2)

    disc_y = 44
    disc_h = 30
    c.setFillColor(surface_tint)
    c.setStrokeColor(border_soft)
    c.roundRect(margin, disc_y, content_w, disc_h, 5, stroke=1, fill=1)
    _draw_wrapped_lines(
        c,
        "Medical Disclaimer: This report is generated by an AI decision-support model for informational and research assistance only. It is NOT a standalone medical diagnosis and must be reviewed alongside full DICOM imaging and clinical findings by a qualified physician.",
        margin + 10,
        disc_y + 20,
        content_w - 20,
        "Helvetica-Oblique",
        7.3,
        9.5,
        ink_muted,
    )

    c.setStrokeColor(border_soft)
    c.line(margin, 35, width - margin, 35)
    c.setFont("Helvetica", 8)
    c.setFillColor(ink_muted)
    c.drawString(margin, 21, "Generated by CerebraScope  |  Created by VENKATA SUNIL TEAMMATES")
    c.drawRightString(width - margin, 21, "AI Model: EfficientNet-B0  |  Page 1 of 1")

    c.save()
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name="MRI_Prediction_Report.pdf", mimetype='application/pdf')

if __name__ == '__main__':
    print("🚀 Starting Flask server for Hugging Face Spaces...")
    app.run(host='0.0.0.0', port=7860)