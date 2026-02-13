Hybrid CNN–Transformer with Hybrid Explainable AI
Dataset: NIH ChestX-ray14

Steps:
1. Place images_*.tar in data/raw_tars
2. python scripts/extract_nih_tars.py
3. python scripts/create_csv_split.py
4. python src/train.py
5. Use gradcam_xai.py / lime_xai.py / shap_xai.py for explanations
