# Heart Attack Analysis and Prediction: DMV Final Project 2026

Academic classification of the approved Kaggle dataset. This dataset is a retrospective benchmark, not a validated prediction of a future myocardial infarction. The demo only uses existing held-out records.

## Run locally
Install Python 3.11 or 3.12, open a terminal in this project directory, and run:

    python -m pip install -r requirements.txt
    python analysis.py
    streamlit run app.py

Open the local URL Streamlit prints. The model uses the exact provided data/heart.csv file, downloaded from https://www.kaggle.com/datasets/sonialikhan/heart-attack-analysis-and-prediction-dataset (CC0 on the data card). The accompanying o2Saturation.csv is not used; the heart.csv contains the paired target and features. No clinical inference from the oxygen saturation file is claimed.

## Run in Google Colab
Upload the project ZIP to Colab, unzip it, enter the extracted project folder, install the requirements if needed, and run analysis.py (or open the notebook after extracting the project). The notebook loads the local approved CSV and reproduces the results.

## Deploy on Streamlit Community Cloud
1. Sign in to GitHub and create a repository. Upload the project files with app.py at the root, including analysis.py, requirements.txt, and data/heart.csv.
2. Sign in to https://share.streamlit.io/ with GitHub and choose Create app / Deploy a public app from GitHub.
3. Select your repository, branch (usually main), and app.py. Choose a supported Python version and deploy.
4. Open the deployed URL and verify Overview, EDA, Model Evaluation and Classification Demo.
5. Paste the actual working URL in Deployment_Link.txt and the final presentation's deployment slide. Do not submit an unverified URL.

## Reproducibility
Random seed 42; exact duplicates removed before stratified split; 241 training, 61 holdout. Numeric scaling, one-hot coding, ANOVA selection of 10 encoded features are fitted within each training fold; no holdout labels are used to select features. Both models share the same split. See outputs/results.json, model_metrics.csv, holdout_predictions.csv, selected_features.csv and figures.

## Before submission
Replace editable author placeholders with actual group members and NRP IDs. Check the article and code together, verify references and the declaration of AI use, deploy using the team's own account, and rehearse the PPT in ten minutes. The original brief requires an actual deployed app URL.
