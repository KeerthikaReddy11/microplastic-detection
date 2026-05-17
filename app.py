
import gradio as gr
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

model = YOLO('Minor_project.pt')

CUSTOM_CSS = """
* { box-sizing: border-box; }
body, .gradio-container { background: #0a0e1a !important; color: #e8f4fd !important; font-family: 'Segoe UI', sans-serif !important; }
.gradio-container { max-width: 1100px !important; margin: 0 auto !important; }
.block, .panel, .form { background: #0d1224 !important; border: 1px solid #1e2d4a !important; border-radius: 10px !important; }
button.primary { background: #0f3d2e !important; border: 1px solid #1D9E75 !important; color: #1D9E75 !important; font-weight: 500 !important; border-radius: 8px !important; }
button.primary:hover { background: #1D9E75 !important; color: #fff !important; }
input[type=range] { accent-color: #1D9E75; }
"""

HEADER_HTML = """
<div style="background:#0d1224;border:1px solid #1e2d4a;border-radius:12px;padding:20px 28px;margin-bottom:16px;display:flex;align-items:center;gap:14px;">
  <div style="width:10px;height:10px;border-radius:50%;background:#1D9E75;flex-shrink:0"></div>
  <div>
    <div style="font-size:20px;font-weight:500;color:#e8f4fd;">Microplastic Detection System</div>
    <div style="font-size:12px;color:#4a7fa5;margin-top:3px;">AI-Based Microscopic Image Analysis · YOLOv8s · Minor Project</div>
  </div>
  <div style="margin-left:auto;background:#0f3d2e;color:#1D9E75;font-size:11px;padding:4px 12px;border-radius:20px;border:1px solid #1D9E75;">LIVE</div>
</div>
<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:16px;">
  <div style="background:#0d1224;border:1px solid #1e2d4a;border-radius:10px;padding:14px;text-align:center;">
    <div style="font-size:11px;color:#4a7fa5;text-transform:uppercase;letter-spacing:0.8px;">mAP50</div>
    <div style="font-size:24px;font-weight:500;color:#1D9E75;margin-top:4px;">78.6%</div>
  </div>
  <div style="background:#0d1224;border:1px solid #1e2d4a;border-radius:10px;padding:14px;text-align:center;">
    <div style="font-size:11px;color:#4a7fa5;text-transform:uppercase;letter-spacing:0.8px;">Precision</div>
    <div style="font-size:24px;font-weight:500;color:#378ADD;margin-top:4px;">76.8%</div>
  </div>
  <div style="background:#0d1224;border:1px solid #1e2d4a;border-radius:10px;padding:14px;text-align:center;">
    <div style="font-size:11px;color:#4a7fa5;text-transform:uppercase;letter-spacing:0.8px;">Recall</div>
    <div style="font-size:24px;font-weight:500;color:#EF9F27;margin-top:4px;">75.1%</div>
  </div>
  <div style="background:#0d1224;border:1px solid #1e2d4a;border-radius:10px;padding:14px;text-align:center;">
    <div style="font-size:11px;color:#4a7fa5;text-transform:uppercase;letter-spacing:0.8px;">Classes</div>
    <div style="font-size:24px;font-weight:500;color:#D85A30;margin-top:4px;">4</div>
  </div>
</div>
"""

def analyze_microplastics(image, confidence_threshold):
    if image is None:
        return None, "<p style='color:#4a7fa5;padding:12px;'>Upload an image to begin analysis.</p>"
    img_array = np.array(image)
    results = model.predict(img_array, conf=confidence_threshold / 100, verbose=False)
    result = results[0]
    annotated = result.plot()
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    boxes = result.boxes
    n_detected = len(boxes)
    if n_detected == 0:
        report = "<div style='background:#0d1224;border:1px solid #1e2d4a;border-radius:10px;padding:18px;'><div style='font-size:15px;color:#1D9E75;font-weight:500;'>No microplastics detected</div><div style='font-size:12px;color:#4a7fa5;margin-top:6px;'>Water sample appears clean.</div><div style='display:inline-block;margin-top:12px;padding:5px 14px;border-radius:20px;font-size:12px;background:#0f3d2e;color:#1D9E75;border:1px solid #1D9E75;'>LOW RISK</div></div>"
    else:
        class_counts = {}
        confidences = []
        for box in boxes:
            cls_name = model.names[int(box.cls)]
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
            confidences.append(float(box.conf))
        avg_conf = sum(confidences) / len(confidences)
        risk = "HIGH RISK" if len(class_counts) > 1 else "MODERATE RISK"
        risk_color = "#D85A30" if len(class_counts) > 1 else "#EF9F27"
        risk_bg = "#3d1a0f" if len(class_counts) > 1 else "#3d2a0f"
        class_map = {"Film": "#1D9E75", "Fibre": "#378ADD", "Fragment": "#EF9F27", "microbeads": "#D85A30"}
        bars_html = ""
        for cls, count in class_counts.items():
            color = class_map.get(cls, "#4a7fa5")
            bars_html += f"<div style='display:flex;align-items:center;gap:10px;margin:8px 0;'><span style='font-size:12px;color:#8ab4cc;width:90px;'>{cls}</span><div style='flex:1;height:6px;background:#1e2d4a;border-radius:3px;overflow:hidden;'><div style='width:{min(count*20,100)}%;height:100%;background:{color};border-radius:3px;'></div></div><span style='font-size:12px;color:{color};min-width:50px;text-align:right;'>{count} found</span></div>"
        report = f"<div style='background:#0d1224;border:1px solid #1e2d4a;border-radius:10px;padding:18px;'><div style='font-size:15px;color:#e8f4fd;font-weight:500;'>⚠ {n_detected} Microplastic(s) Detected</div><div style='margin-top:14px;padding-top:14px;border-top:1px solid #1e2d4a;'>{bars_html}</div><div style='margin-top:14px;padding-top:14px;border-top:1px solid #1e2d4a;'><div style='font-size:11px;color:#4a7fa5;'>Avg confidence: <span style='color:#e8f4fd;'>{avg_conf:.1%}</span></div><div style='display:inline-block;margin-top:8px;padding:5px 14px;border-radius:20px;font-size:12px;background:{risk_bg};color:{risk_color};border:1px solid {risk_color};'>{risk} — Filtration Required</div></div></div>"
    return Image.fromarray(annotated_rgb), report

with gr.Blocks(title="Microplastic Detection System") as demo:
    gr.HTML(HEADER_HTML)
    with gr.Tabs():
        with gr.TabItem("Detection"):
            with gr.Row():
                with gr.Column():
                    input_image = gr.Image(type="pil", label="Upload Microscopic Image")
                    confidence = gr.Slider(minimum=10, maximum=90, value=25, step=5, label="Confidence Threshold (%)")
                    analyze_btn = gr.Button("Analyze Sample", variant="primary")
                with gr.Column():
                    output_image = gr.Image(label="Detection Result")
                    output_report = gr.HTML(label="Report")
            analyze_btn.click(fn=analyze_microplastics, inputs=[input_image, confidence], outputs=[output_image, output_report])
        with gr.TabItem("About"):
            gr.HTML("<div style='background:#0d1224;border:1px solid #1e2d4a;border-radius:10px;padding:24px;color:#e8f4fd;'><div style='font-size:16px;font-weight:500;margin-bottom:16px;'>About This System</div><div style='font-size:13px;color:#8ab4cc;line-height:1.9;'><b style='color:#e8f4fd;'>Problem:</b> AI-Based Microscopic Image Analysis for Automated Microplastic Detection in Drinking Water<br><br><b style='color:#e8f4fd;'>Model:</b> YOLOv8s · 50 epochs · Tesla T4 GPU · 897 training images<br><br><b style='color:#e8f4fd;'>Classes:</b> <span style='color:#1D9E75;'>Film</span> · <span style='color:#378ADD;'>Fibre</span> · <span style='color:#EF9F27;'>Fragment</span> · <span style='color:#D85A30;'>Microbeads</span><br><br><b style='color:#e8f4fd;'>Performance:</b> mAP50 = 78.6% · Precision = 76.8% · Recall = 75.1%</div></div>")

demo.launch()
