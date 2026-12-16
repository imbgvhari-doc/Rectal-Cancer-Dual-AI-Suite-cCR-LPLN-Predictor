🎯 Rectal Cancer Dual AI Suite: cCR & LPLN Predictor

[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-blue.svg)](https://polyformproject.org/licenses/noncommercial/1.0.0)

Overview

This repository contains a dual-model Machine Learning pipeline and Clinical Decision Support Application designed to predict two critical outcomes following neoadjuvant chemoradiotherapy (nCRT) in locally advanced rectal cancer:

Complete Clinical Response (cCR): Predicting primary tumor resolution to safely select candidates for the organ-preserving "Watch-and-Wait" pathway.

Lateral Pelvic Lymph Node (LPLN) Sterilization: Predicting regional nodal resolution to safely determine the necessity of a highly morbid Lateral Pelvic Node Dissection (LPND).

Developed by Dr. Harishankar BGV (Department of Surgical Oncology, Panimalar Medical College Hospital and Research Institute, Chennai).

💡 Clinical Discovery: AI Feature Pruning

During the training of the LPLN Sterilization Predictor on the institutional registry, the XGBoost algorithm performed aggressive mathematical feature pruning that revealed a profound clinical insight.

Despite conventional surgical focus on baseline nodal size and PET avidity, the AI mathematically zero-weighted these features.

PET Avidity: Nearly 100% of pathological nodes in the cohort were PET-avid, making it a "zero-variance" feature incapable of separating responders from non-responders.

Anatomical Sizing: Baseline MRI node measurements were highly variable and frequently missing, prompting the algorithm to reject them to prevent overfitting.

The Biological Conclusion: The AI successfully predicts regional nodal sterilization using only the primary tumor's baseline anatomical markers (Age, Wall Thickness, and Tumor Height). This mathematically demonstrates that the underlying biological radiosensitivity of the primary tumor dictates the radiosensitivity of its regional lymph nodes, rendering the pre-treatment size of the node largely irrelevant to its final sterilization probability.

⚠️ Data Privacy & Reproducibility

Strict Institutional Data Protection: The original training datasets contain sensitive patient health information (PHI). To comply with patient privacy and ethical guidelines, the real clinical datasets are strictly excluded from this repository.

For open-source reproducibility, a dummy_dataset.csv is provided. This file contains randomly generated data mimicking the statistical distribution of the original institutional cohort, allowing researchers to test the application framework locally.

Repository Structure

train_models_unified.py: Unified Machine Learning pipeline using XGBoost to train both the cCR and LPLN predictors.

app.py: Streamlit-based web application for real-time Clinical Decision Support with integrated SHAP explainability.

requirements.txt: Python library dependencies.

validate_models.py: Internal validation (repeated cross-validation and bootstrap) of both models, with a logistic regression comparison.

dummy_dataset.csv: Synthesized mock data for testing. It contains no real patient data.

Installation & Usage

Clone the repository:

git clone [https://github.com/imbgvhari-doc/Rectal-Cancer-Dual-AI-Suite.git](https://github.com/iambgvhari-doc/Rectal-Cancer-Dual-AI-Suite.git)
cd Rectal-Cancer-Dual-AI-Suite


Install dependencies:

pip3 install -r requirements.txt


Train the models (Generates the .pkl files):

python3 train_models_unified.py


Launch the Clinical Support Web App:

streamlit run app.py

To try the pipeline without the institutional data, pass the synthetic file:

python3 train_models_unified.py dummy_dataset.csv


Internal Validation

validate_models.py measures how well the models are likely to perform on new patients, using only data on your own computer:

python3 validate_models.py              # institutional data file
python3 validate_models.py dummy_dataset.csv

For each outcome it compares the XGBoost model as trained with a logistic regression on the same inputs, and reports apparent, bootstrap optimism-corrected and repeated 5-fold cross-validated AUC, calibration slope and intercept, Brier score, sensitivity, specificity, PPV and NPV at the app's cut-offs, and decision-curve net benefit. Imputation is fitted inside each training fold. Results are saved to validation_output/ (summary statistics only, ignored by git). The figures from dummy_dataset.csv are meaningless and are only a check that the script runs.


Academic Citation

If utilizing this framework or discussing the feature-pruning biological insights for clinical research, please cite:

Harishankar BGV, et al. Machine Learning-Driven Prediction of Complete Clinical Response and Lateral Pelvic Lymph Node Sterilization in Rectal Cancer: Augmenting Organ Preservation.

License

This project is licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE). You may use, modify and share it for research, teaching, personal study and other noncommercial purposes. Commercial use, including use in a paid product or service, needs a separate licence from the author.

Versions of this repository published before this change (up to and including commit f0852df) were released under the MIT License, and copies obtained under those versions remain under MIT.
