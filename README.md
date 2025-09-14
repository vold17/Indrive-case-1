# Car Condition Classifier (Prototype)

This repository contains a PyTorch prototype for classifying car photos by:
- Cleanliness: clean / dirty (binary; can be extended to multiclass)
- Integrity: intact / damaged (binary)

Contents:
- dataset/ (example images + labels.csv)
- dataset.py
- model.py
- train.py
- infer.py
- app_streamlit.py
- requirements.txt

Quickstart:
1. Create virtualenv and install requirements:
   ```
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Train:
   ```
   python train.py
   ```
   (The included sample dataset is tiny — this is just for structure. Replace `dataset/` with your Roboflow-exported data.)
3. Infer:
   ```
   python infer.py dataset/images/car_clean_intact.jpg
   ```
4. Run demo:
   ```
   streamlit run app_streamlit.py
   ```

Notes:
- The `dataset/labels.csv` file should contain columns: filename, clean, intact, split
- Adapt hyperparameters, backbone, and augmentations in the scripts as needed.
