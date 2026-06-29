from flask import Flask, render_template, request, send_file
import torch
from torchvision import transforms
from PIL import Image
import timm
import os
import numpy as np
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import io
import ast
from reportlab.lib.utils import ImageReader
from datetime import datetime

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Model and classes
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class_names = ['glioma', 'meningioma', 'no_tumor', 'pituitary']

def load_model():
    print("🔄 Loading EfficientNet model for inference...")
    model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=len(class_names))
    model.load_state_dict(torch.load('models/best_efficientnet.pt', map_location=device))
    model.eval()
    print("✅ Model loaded and ready.")
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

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
        
        filename = str(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        print(f"💾 Saved uploaded file to {filepath}")
        
        try:
            img = Image.open(filepath).convert('RGB')
            img_tensor = transform(img)
            img_tensor = img_tensor.unsqueeze(0).to(device) # type: ignore
            
            with torch.no_grad():
                outputs = model(img_tensor)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
                pred_idx = np.argmax(probs)
                pred_class = class_names[pred_idx]
                confidence = float(np.max(probs)) * 100
                predictions = {c: float(p)*100 for c, p in zip(class_names, probs)}
                print(f"🧠 Prediction: {pred_class} ({confidence:.2f}%)")
                print(f"📊 Probabilities: {[f'{c}: {p:.2f}%' for c, p in predictions.items()]}")
            
            return render_template(
                'result.html',
                image_path=filepath,
                pred_class=pred_class,
                confidence=confidence,
                predictions=predictions
            )
        except Exception as e:
            print(f"❌ Error during prediction: {e}")
            return render_template('index.html', error=f"Error processing image: {e}")
    print("🌐 Serving index page.")
    return render_template('index.html')

@app.route('/download_report', methods=['POST'])
def download_report():
    from datetime import datetime
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    from reportlab.lib.colors import HexColor, black
    from reportlab.lib.utils import ImageReader
    import io, ast, os

    pred_class = request.form.get('pred_class', '')
    confidence = request.form.get('confidence', '0')
    predictions_str = request.form.get('predictions', '{}')
    image_path = request.form.get('image_path', '')
    
    predictions = ast.literal_eval(predictions_str)

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    # --- HEADER (BLACK, CENTERED, TIMES NEW ROMAN) ---
    c.setFont("Times-Bold", 28)
    c.setFillColor(black)
    title = "MRI Prediction Report"
    title_width = c.stringWidth(title, "Times-Bold", 28)
    c.drawString((width-title_width)/2, height-55, title)

    # --- DATE/TIME ---
    c.setFont("Times-Roman", 12)
    c.setFillColor(HexColor("#636e72"))
    c.drawString(70, height-90, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # --- DIVIDER ---
    c.setStrokeColor(HexColor("#00b894"))
    c.setLineWidth(2)
    c.line(60, height-105, width-60, height-105)

    # --- SEMI-TRANSPARENT LOGO OVERLAY IN CENTER ---
    logo_path = os.path.join('static', 'logo.png')
    if os.path.exists(logo_path):
        c.saveState()
        c.translate(width/2-170, height/2-60)
        c.setFillAlpha(0.18)
        c.drawImage(logo_path, 0, 0, width=340, height=120, mask='auto')
        c.setFillAlpha(1)
        c.restoreState()

    # --- MRI IMAGE (LEFT) AND TEXT (RIGHT) ---
    mri_x = 70
    mri_y = height-350
    mri_w = 200
    mri_h = 200
    text_x = mri_x + mri_w + 40
    text_y = height-170

    if image_path and os.path.exists(image_path):
        try:
            mri_img = ImageReader(image_path)
            c.drawImage(mri_img, mri_x, mri_y, width=mri_w, height=mri_h, mask='auto')
        except Exception as e:
            print(f"Could not add MRI image to PDF: {e}")

    # --- PREDICTION SUMMARY (RIGHT) ---
    c.setFont("Times-Bold", 18)
    c.setFillColor(HexColor("#00b894"))
    c.drawString(text_x, text_y, "Prediction:")
    c.setFont("Times-Roman", 18)
    c.setFillColor(black)
    c.drawString(text_x + 120, text_y, f"{pred_class.capitalize()}")

    c.setFont("Times-Bold", 16)
    c.setFillColor(HexColor("#00b894"))
    c.drawString(text_x, text_y-30, "Confidence:")
    c.setFont("Times-Roman", 16)
    c.setFillColor(black)
    c.drawString(text_x + 120, text_y-30, f"{float(confidence):.2f}%")

    # --- CLASS PROBABILITIES (BLACK) ---
    c.setFont("Times-Bold", 15)
    c.setFillColor(black)
    c.drawString(text_x, text_y-70, "Class Probabilities:")
    c.setFont("Times-Roman", 13)
    y = text_y-95
    for label, prob in predictions.items():
        c.drawString(text_x+20, y, f"{label.capitalize():<15}  {float(prob):.2f}%")
        y -= 20

    # --- FOOTER ---
    c.setFont("Times-Italic", 11)
    c.setFillColor(HexColor("#636e72"))
    c.drawString(60, 40, "Generated by Tumour Vision | AI Model: EfficientNet | For informational use only.")

    c.save()
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name="MRI_Prediction_Report.pdf", mimetype='application/pdf')

if __name__ == '__main__':
    print("🚀 Starting Flask server for Hugging Face Spaces...")
    app.run(host='0.0.0.0', port=7860)