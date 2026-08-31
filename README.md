Hybrid CNN–Transformer with Hybrid Explainable AI
Dataset: NIH ChestX-ray14

Overview
 - Training pipeline that uses a hybrid CNN–Transformer model and includes
	explainability tools (Grad-CAM, LIME, SHAP).

Getting started
1. Create and activate a Python virtual environment:

	python -m venv .venv
	.venv\Scripts\activate    # on Windows

2. Install dependencies:

	pip install -r requirements.txt

3. Prepare data:
 - Place `images_*.tar` files in `data/raw_tars/` (create the folder if needed)
 - Run the extractor and CSV split scripts:

	python scripts/extract_nih_tars.py
	python scripts/create_csv_split.py

Training
 - Start training with:

	python src/train.py

Evaluation and explainability
 - Evaluate a trained model: `python src/evaluate.py`
 - Explain predictions with Grad-CAM: `python src/gradcam_xai.py`
 - LIME/SHAP scripts may be available under `src/` (optional).

Notes
 - Large model weights, dataset archives, agent skill folders and frontend builds
	should not be committed to Git. The repository now ignores `webapp/`,
	`.agents/`, `.claude/`, `.kilocode/`, and `.kiro/`.
 - If large files were previously committed, consider removing them from history
	using `git filter-repo` or the BFG Repo-Cleaner.

Contact
 - For questions or help running the project, open an issue or contact the maintainer.
