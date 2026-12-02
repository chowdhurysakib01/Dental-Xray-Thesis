import customtkinter as ctk
from tkinter import filedialog, messagebox
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import cv2
import threading
import shutil
import subprocess
import sys
import os


# =========================
# App Paths
# =========================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.pt"
XAI_SCRIPT_PATH = BASE_DIR / "xai.py"
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# =========================
# Disease Explanation
# =========================
DISEASE_INFO = {
    "bdr": {
        "title": "BDR",
        "why": "BDR-related findings may appear due to dental structural changes, restoration history, or abnormal radiographic patterns.",
        "next": "A dentist should review this region with clinical examination and patient history."
    },
    "bridge": {
        "title": "Bridge",
        "why": "A dental bridge is usually placed to replace missing teeth using support from neighboring teeth.",
        "next": "Check bridge stability, gum condition, and possible decay near the supporting teeth."
    },
    "cap": {
        "title": "Cap / Crown",
        "why": "A cap or crown is commonly used after tooth fracture, large filling, or root canal treatment.",
        "next": "Check crown margins, sensitivity, and surrounding gum health."
    },
    "caries": {
        "title": "Dental Caries",
        "why": "Caries may happen due to plaque buildup, bacteria, frequent sugar intake, poor brushing, and enamel breakdown.",
        "next": "Visit a dentist. Treatment may include fluoride care, filling, root canal, or crown depending on severity."
    },
    "distoangular impaction": {
        "title": "Distoangular Impaction",
        "why": "This may happen when a wisdom tooth erupts at a backward angle because of limited jaw space.",
        "next": "An oral surgeon or dentist should check whether observation or removal is needed."
    },
    "filling": {
        "title": "Dental Filling",
        "why": "A filling is usually present after removal of decay or repair of damaged tooth structure.",
        "next": "Check whether the filling is intact. Pain or sensitivity may require replacement."
    },
    "horizontal impaction": {
        "title": "Horizontal Impaction",
        "why": "Horizontal impaction often happens when a wisdom tooth grows sideways due to insufficient space.",
        "next": "Dental evaluation is needed. Surgical extraction may be recommended if it causes pain or infection."
    },
    "missing teeth": {
        "title": "Missing Teeth",
        "why": "Missing teeth may result from extraction, trauma, periodontal disease, congenital absence, or severe decay.",
        "next": "Discuss replacement options such as implant, bridge, or denture with a dentist."
    },
    "mixed dentition": {
        "title": "Mixed Dentition",
        "why": "Mixed dentition is common in children when both baby teeth and permanent teeth are present.",
        "next": "Usually normal, but regular monitoring is needed to check eruption and alignment."
    },
    "normal teeth": {
        "title": "Normal Teeth",
        "why": "The detected region appears normal according to the trained AI model.",
        "next": "Continue regular oral hygiene and routine dental checkups."
    },
    "periodontities": {
        "title": "Periodontitis",
        "why": "Periodontitis may occur due to long-term gum infection, plaque buildup, smoking, diabetes, or poor oral hygiene.",
        "next": "Consult a dentist or periodontist. Scaling, root planing, medication, or periodontal therapy may be needed."
    },
    "periodontitis": {
        "title": "Periodontitis",
        "why": "Periodontitis may occur due to long-term gum infection, plaque buildup, smoking, diabetes, or poor oral hygiene.",
        "next": "Consult a dentist or periodontist. Scaling, root planing, medication, or periodontal therapy may be needed."
    },
    "rootcanel": {
        "title": "Root Canal Treated Tooth",
        "why": "Root canal treatment is usually done when the tooth pulp becomes infected or damaged.",
        "next": "Check whether the root canal filling is proper and whether pain or swelling is present."
    },
    "root canal": {
        "title": "Root Canal Treated Tooth",
        "why": "Root canal treatment is usually done when the tooth pulp becomes infected or damaged.",
        "next": "Check whether the root canal filling is proper and whether pain or swelling is present."
    },
    "unerupted wisdom teeth": {
        "title": "Unerupted Wisdom Teeth",
        "why": "Wisdom teeth may remain unerupted due to lack of jaw space, abnormal direction, or obstruction.",
        "next": "Regular monitoring is needed. Removal may be needed if pain, infection, cyst, or pressure occurs."
    },
    "apical abscss": {
        "title": "Apical Abscess",
        "why": "An apical abscess may happen when bacterial infection spreads to the root tip, often from untreated caries or pulp infection.",
        "next": "Visit a dentist quickly. Treatment may include antibiotics, drainage, root canal, or extraction."
    },
    "apical abscess": {
        "title": "Apical Abscess",
        "why": "An apical abscess may happen when bacterial infection spreads to the root tip, often from untreated caries or pulp infection.",
        "next": "Visit a dentist quickly. Treatment may include antibiotics, drainage, root canal, or extraction."
    }
}


# =========================
# Helper Functions
# =========================
def normalize_name(name):
    return str(name).strip().lower()


def get_class_names(model):
    try:
        names = model.names
        if isinstance(names, dict):
            return names
        return {i: name for i, name in enumerate(names)}
    except Exception:
        return {
            0: "BDR",
            1: "Bridge",
            2: "Cap",
            3: "Caries",
            4: "Distoangular impaction",
            5: "Filling",
            6: "Horizontal Impaction",
            7: "Missing Teeth",
            8: "Mixed Dentition",
            9: "Normal Teeth",
            10: "Periodontities",
            11: "Rootcanel",
            12: "Unerupted Wisdom Teeth",
            13: "apical abscss"
        }


# =========================
# Main Desktop App
# =========================
class DentalApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Dental Disease Detection App")
        self.geometry("430x860")
        self.resizable(False, False)

        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("green")

        self.selected_image_path = None
        self.detected_output_path = None
        self.xai_output_path = None
        self.preview_ctk_img = None

        if not MODEL_PATH.exists():
            messagebox.showerror(
                "Model Missing",
                f"best.pt not found at:\n{MODEL_PATH}"
            )
            self.destroy()
            return

        if not XAI_SCRIPT_PATH.exists():
            messagebox.showwarning(
                "XAI Script Missing",
                f"xai.py not found at:\n{XAI_SCRIPT_PATH}\n\nXAI feature will not work until you add xai.py."
            )

        self.model = YOLO(str(MODEL_PATH))
        self.class_names = get_class_names(self.model)

        self.build_ui()

    # =========================
    # UI Design
    # =========================
    def build_ui(self):
        self.configure(fg_color="#eafff2")

        self.phone_frame = ctk.CTkFrame(
            self,
            width=390,
            height=820,
            corner_radius=35,
            fg_color="#ffffff",
            border_width=2,
            border_color="#d8f5e3"
        )
        self.phone_frame.pack(padx=20, pady=14)
        self.phone_frame.pack_propagate(False)

        # Phone notch
        self.notch = ctk.CTkFrame(
            self.phone_frame,
            width=115,
            height=18,
            corner_radius=15,
            fg_color="#111827"
        )
        self.notch.pack(pady=(8, 3))

        # Smaller title
        self.header = ctk.CTkLabel(
            self.phone_frame,
            text="🦷 Dental AI",
            font=("Arial", 24, "bold"),
            text_color="#065f36"
        )
        self.header.pack(pady=(4, 0))

        self.sub_header = ctk.CTkLabel(
            self.phone_frame,
            text="Dental Disease Detection from X-ray",
            font=("Arial", 12),
            text_color="#374151"
        )
        self.sub_header.pack(pady=(0, 6))

        # Smaller upload section
        self.upload_card = ctk.CTkFrame(
            self.phone_frame,
            corner_radius=18,
            fg_color="#f3fff7",
            height=95
        )
        self.upload_card.pack(padx=18, pady=(4, 6), fill="x")
        self.upload_card.pack_propagate(False)

        self.upload_text = ctk.CTkLabel(
            self.upload_card,
            text="Upload panoramic dental X-ray",
            font=("Arial", 13, "bold"),
            text_color="#111827"
        )
        self.upload_text.pack(pady=(10, 5))

        self.upload_btn = ctk.CTkButton(
            self.upload_card,
            text="Upload Image",
            height=36,
            width=150,
            corner_radius=12,
            fg_color="#05a857",
            hover_color="#047a40",
            command=self.choose_image
        )
        self.upload_btn.pack(pady=(0, 8))

        # Image preview
        self.image_label = ctk.CTkLabel(
            self.phone_frame,
            text="No image selected",
            width=330,
            height=200,
            corner_radius=18,
            fg_color="#f9fafb",
            text_color="#6b7280"
        )
        self.image_label.pack(padx=18, pady=(6, 6))

        # Detection / XAI switch buttons
        self.preview_btn_frame = ctk.CTkFrame(
            self.phone_frame,
            fg_color="transparent"
        )
        self.preview_btn_frame.pack(pady=(0, 6))

        self.show_det_btn = ctk.CTkButton(
            self.preview_btn_frame,
            text="Show Detection",
            width=145,
            height=32,
            corner_radius=12,
            fg_color="#111827",
            hover_color="#374151",
            state="disabled",
            command=self.show_detection_preview
        )
        self.show_det_btn.grid(row=0, column=0, padx=6)

        self.show_xai_btn = ctk.CTkButton(
            self.preview_btn_frame,
            text="Show XAI",
            width=145,
            height=32,
            corner_radius=12,
            fg_color="#6b7280",
            hover_color="#4b5563",
            state="disabled",
            command=self.show_xai_preview
        )
        self.show_xai_btn.grid(row=0, column=1, padx=6)

        # Confidence
        self.conf_label = ctk.CTkLabel(
            self.phone_frame,
            text="Confidence Threshold: 0.25",
            font=("Arial", 12, "bold"),
            text_color="#111827"
        )
        self.conf_label.pack(pady=(0, 0))

        self.conf_slider = ctk.CTkSlider(
            self.phone_frame,
            from_=0.10,
            to=1.00,
            number_of_steps=18,
            command=self.update_conf_label,
            progress_color="#05a857",
            button_color="#05a857",
            button_hover_color="#047a40"
        )
        self.conf_slider.set(0.25)
        self.conf_slider.pack(padx=40, pady=(2, 6), fill="x")

        # XAI checkbox
        self.xai_checkbox = ctk.CTkCheckBox(
            self.phone_frame,
            text="Generate XAI output",
            font=("Arial", 12, "bold"),
            text_color="#111827"
        )
        self.xai_checkbox.select()
        self.xai_checkbox.pack(pady=(0, 8))

        # Analyze button
        self.detect_btn = ctk.CTkButton(
            self.phone_frame,
            text="Analyze X-ray",
            height=44,
            corner_radius=16,
            fg_color="#05a857",
            hover_color="#047a40",
            font=("Arial", 15, "bold"),
            command=self.start_detection
        )
        self.detect_btn.pack(padx=24, pady=(0, 8), fill="x")

        # Bigger result/description box
        self.result_box = ctk.CTkTextbox(
            self.phone_frame,
            width=350,
            height=235,
            corner_radius=18,
            fg_color="#f3fff7",
            text_color="#111827",
            font=("Arial", 13),
            wrap="word"
        )
        self.result_box.pack(padx=18, pady=(4, 6))
        self.result_box.insert(
            "1.0",
            "Result will appear here after detection.\n\n"
            "If XAI is enabled, the app will also generate an explanation heatmap.\n\n"
            "This app is for research/demo only. Final diagnosis should be confirmed by a dentist."
        )
        self.result_box.configure(state="disabled")

        self.footer = ctk.CTkLabel(
            self.phone_frame,
            text="YOLOv26L + Explainable Dental AI",
            font=("Arial", 10),
            text_color="#6b7280"
        )
        self.footer.pack(pady=(0, 4))

    # =========================
    # UI Actions
    # =========================
    def update_conf_label(self, value):
        self.conf_label.configure(
            text=f"Confidence Threshold: {float(value):.2f}"
        )

    def choose_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Dental X-ray Image",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp"),
                ("All Files", "*.*")
            ]
        )

        if file_path:
            self.selected_image_path = Path(file_path)
            self.detected_output_path = None
            self.xai_output_path = None

            self.show_det_btn.configure(state="disabled")
            self.show_xai_btn.configure(state="disabled")

            self.show_preview_image(self.selected_image_path)

            self.set_result_text(
                "Image uploaded successfully.\n\n"
                "Click 'Analyze X-ray' to detect dental disease.\n\n"
                "If 'Generate XAI output' is checked, the app will also create an XAI heatmap."
            )

    def show_preview_image(self, image_path):
        img = Image.open(image_path).convert("RGB")
        img.thumbnail((330, 200))

        self.preview_ctk_img = ctk.CTkImage(
            light_image=img,
            dark_image=img,
            size=img.size
        )

        self.image_label.configure(
            image=self.preview_ctk_img,
            text=""
        )

    def start_detection(self):
        if self.selected_image_path is None:
            messagebox.showwarning(
                "No Image",
                "Please upload a dental X-ray image first."
            )
            return

        self.detect_btn.configure(text="Analyzing...", state="disabled")
        self.upload_btn.configure(state="disabled")
        self.show_det_btn.configure(state="disabled")
        self.show_xai_btn.configure(state="disabled")

        self.set_result_text("AI is analyzing the X-ray. Please wait...")

        thread = threading.Thread(target=self.run_detection)
        thread.daemon = True
        thread.start()

    # =========================
    # YOLO + XAI Detection
    # =========================
    def run_detection(self):
        try:
            safe_name = self.selected_image_path.name.replace(" ", "_")
            uploaded_path = UPLOAD_DIR / safe_name
            shutil.copy(self.selected_image_path, uploaded_path)

            conf_value = float(self.conf_slider.get())

            results = self.model.predict(
                source=str(uploaded_path),
                imgsz=640,
                conf=conf_value,
                save=False
            )

            result = results[0]

            plotted = result.plot()
            plotted_rgb = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)

            detection_output_path = OUTPUT_DIR / f"detection_{safe_name}"
            cv2.imwrite(
                str(detection_output_path),
                cv2.cvtColor(plotted_rgb, cv2.COLOR_RGB2BGR)
            )

            detections = []

            if result.boxes is not None and len(result.boxes) > 0:
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    class_name = self.class_names.get(cls_id, str(cls_id))

                    detections.append({
                        "class": class_name,
                        "confidence": confidence
                    })

            xai_output_path = None
            xai_error = None

            if self.xai_checkbox.get() == 1:
                if XAI_SCRIPT_PATH.exists():
                    xai_output_path = OUTPUT_DIR / f"xai_{safe_name}"

                    command = [
                        sys.executable,
                        str(XAI_SCRIPT_PATH),
                        "--model", str(MODEL_PATH),
                        "--image", str(uploaded_path),
                        "--output", str(xai_output_path)
                    ]

                    process = subprocess.run(
                        command,
                        capture_output=True,
                        text=True
                    )

                    if process.returncode != 0:
                        xai_error = process.stderr.strip() if process.stderr else "xai.py failed."
                        xai_output_path = None

                    elif not xai_output_path.exists():
                        xai_error = "xai.py completed but did not save output image."
                        xai_output_path = None

                else:
                    xai_error = "xai.py not found."

            self.after(
                0,
                lambda: self.show_detection_result(
                    detection_output_path,
                    detections,
                    xai_output_path,
                    xai_error
                )
            )

        except Exception as e:
            self.after(0, lambda: self.handle_error(str(e)))

    # =========================
    # Result Display
    # =========================
    def show_detection_result(
        self,
        detection_output_path,
        detections,
        xai_output_path=None,
        xai_error=None
    ):
        self.detected_output_path = detection_output_path
        self.xai_output_path = xai_output_path

        self.show_preview_image(detection_output_path)

        self.show_det_btn.configure(state="normal")

        if xai_output_path is not None:
            self.show_xai_btn.configure(state="normal")
        else:
            self.show_xai_btn.configure(state="disabled")

        if len(detections) == 0:
            result_text = (
                "No disease/object detected.\n\n"
                "Try lowering the confidence threshold or use a clearer panoramic X-ray image.\n\n"
            )

        else:
            result_text = "Detection Result:\n\n"

            unique_classes = []

            for det in detections:
                result_text += f"• {det['class']} - Confidence: {det['confidence']:.2f}\n"

                if det["class"] not in unique_classes:
                    unique_classes.append(det["class"])

            result_text += "\nDisease Explanation:\n"

            for cls_name in unique_classes:
                key = normalize_name(cls_name)

                info = DISEASE_INFO.get(
                    key,
                    {
                        "title": cls_name,
                        "why": "This finding may be related to dental structural change, infection, restoration, eruption pattern, or radiographic abnormality.",
                        "next": "Please consult a qualified dentist for clinical confirmation and proper treatment planning."
                    }
                )

                result_text += f"\n{info['title']}\n"
                result_text += f"Why: {info['why']}\n"
                result_text += f"Next: {info['next']}\n"

        if self.xai_checkbox.get() == 1:
            result_text += "\nXAI Status:\n"

            if xai_output_path is not None:
                result_text += "• XAI heatmap generated successfully.\n"
                result_text += "• Click 'Show XAI' to preview it inside the app.\n"
            else:
                result_text += "• XAI could not be generated.\n"

                if xai_error:
                    result_text += f"• Reason: {xai_error}\n"

        result_text += "\nNote: This is an AI-assisted research result, not a final clinical diagnosis."

        self.set_result_text(result_text)

        self.detect_btn.configure(text="Analyze Again", state="normal")
        self.upload_btn.configure(state="normal")

    def show_detection_preview(self):
        if self.detected_output_path and self.detected_output_path.exists():
            self.show_preview_image(self.detected_output_path)

    def show_xai_preview(self):
        if self.xai_output_path and self.xai_output_path.exists():
            self.show_preview_image(self.xai_output_path)
        else:
            messagebox.showinfo(
                "No XAI Output",
                "XAI output is not available."
            )

    def handle_error(self, error_msg):
        self.set_result_text(f"Error occurred:\n\n{error_msg}")
        self.detect_btn.configure(text="Analyze X-ray", state="normal")
        self.upload_btn.configure(state="normal")

    def set_result_text(self, text):
        self.result_box.configure(state="normal")
        self.result_box.delete("1.0", "end")
        self.result_box.insert("1.0", text)
        self.result_box.configure(state="disabled")


# =========================
# Run App
# =========================
if __name__ == "__main__":
    app = DentalApp()
    app.mainloop()