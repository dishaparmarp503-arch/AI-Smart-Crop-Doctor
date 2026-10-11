AI SMART CROP DOCTOR - QUICK SETUP

FILES NEEDED IN THE SAME PROJECT FOLDER:
- app.py (included)
- potato_disease_model.keras (your trained model)
- class_names.json (your trained class labels)

OPTIONAL FOR RETRAINING:
- train_model.py
- dataset/potato_unlabeled/Potato___healthy/
- dataset/potato_unlabeled/Potato___Early_blight/
- dataset/potato_unlabeled/Potato___Late_blight/

SETUP (Mac Terminal, from project folder):
1. python3 -m pip install -r requirements.txt
2. streamlit run app.py

FEATURES:
- Home page
- Upload image prediction
- Live camera scan
- Dashboard and prediction distribution
- SQLite scan history
- CSV export
- Disease library
- About project

IMPORTANT:
The app requires your own trained model file and class_names.json. They are not included in this code bundle.
Confidence is the model's score, not a guarantee of diagnostic accuracy. If every image receives 100%, evaluate the model on separate, correctly labelled test images and review the training data and training/validation results.
