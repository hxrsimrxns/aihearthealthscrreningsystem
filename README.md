# Heart Disease Risk Screening (Streamlit + scikit-learn + SQLite)

    pip install -r requirements.txt
    python train_model.py      # optional - app trains automatically on first run
    streamlit run app.py

## What was fixed
1. Model was trained on 200 random numbers -> now trained on the real Cleveland data (data/heart.csv).
2. Dataset label `target` is inverted (1 = NO disease). Now `disease = 1 - target`.
3. App sent 12 features (dropped `slope`, wrong order, hard-coded means). Now one sklearn Pipeline
   (StandardScaler + OneHotEncoder) takes all 13 named columns, so training and prediction always match.
4. Invalid parameter ranges: `ca` limited to 0-3, `thal` 1-3, labels corrected, out-of-range warning added.
5. Honest evaluation: train/test split + repeated 5-fold CV, 5 models compared, metrics saved to model_report.json.
6. SQLite: connection per operation (thread-safe), schema migration, model_version column, no double inserts.
7. UI: live results, presets, plain-language labels, risk bands, per-patient explanation, records search/CSV/delete.
