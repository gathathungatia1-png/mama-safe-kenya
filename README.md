# MAMA-SAFE Kenya

An AI-assisted antenatal risk assessment and referral follow-up prototype, built for the MSc AI Applications course.

> **Educational research prototype.** Not a clinical decision tool. The model is trained on public data from Bangladesh and is not validated for use in Kenya. Never enter real patient information.

## What it does

| Page | What you can do |
|---|---|
| **Assessment** | Enter six measurements. The app checks them for likely entry errors, predicts the dataset risk category, raises a high-risk alert when needed, and explains which measurements moved the result. You can then record a referral. |
| **Referrals** | Track referrals: change status, follow-up date and outcome notes, and see what is overdue. The clinician sets each referral's priority, not the model. |
| **Dashboard** | Assessments over time, predicted-category share, alert-to-referral coverage, referral status, and follow-ups needing action. |
| **About the model** | A model card: data, cleaning, evaluation results, feature importance, intended use and limitations. Also holds the demo-data reset. |

## Project folder

```
MAMA-SAFE Kenya/
├── streamlit_app.py            # App entry point (navigation, shared header)
├── app_pages/                  # One file per page
├── mama_safe/                  # Shared logic
│   ├── model.py                # Load model + config, check inputs, predict, explain
│   ├── db.py                   # SQLite storage for assessments and referrals
│   ├── demo_data.py            # Synthetic demonstration records
│   └── ui.py                   # Badges, charts and the referral dialog
├── Raw_data/                   # UCI Maternal Health Risk dataset (CC BY 4.0)
├── Outputs/                    # Saved by the notebooks; the app needs two of these files:
│   ├── mama_safe_tuned_pipeline.joblib
│   └── mama_safe_model_config.json
├── data/                       # Created at run time: mama_safe_demo.db (not committed)
├── MAMA_SAFE_Kenya_Data_Preparation.ipynb
├── MAMA_SAFE_Kenya_Model_Development.ipynb
├── MAMA_SAFE_Kenya_Error_Analysis_and_Tuning.ipynb
└── requirements.txt
```

## Run it locally

1. `Outputs/` already contains the trained model (scikit-learn 1.10.0). If you re-run notebook 03 with a different scikit-learn version, update the pin in `requirements.txt` to match.
2. Open the `MAMA-SAFE Kenya` folder in a terminal (VS Code: *Terminal → New Terminal*).
3. Install the packages and start the app:

   ```
   python -m pip install -r requirements.txt
   streamlit run streamlit_app.py
   ```

4. The app opens in your browser at http://localhost:8501. On first start it creates `data/mama_safe_demo.db` with 120 synthetic assessments and 35 referrals.

## Deploy to Streamlit Community Cloud

1. **Keep scikit-learn pinned.** `requirements.txt` pins the version under `"versions"` in `Outputs/mama_safe_model_config.json`. A model saved with one version may not load correctly in another.
2. Push the folder to a GitHub repository (the notebooks, `Raw_data/` and `Outputs/` can all be included; `data/*.db` is ignored).
3. At https://share.streamlit.io choose **Create app**, pick the repository and branch, set the main file to `streamlit_app.py`, and under *Advanced settings* choose Python 3.13.
4. Share the link. The demo database is temporary on Community Cloud: it is rebuilt with fresh synthetic records whenever the app restarts.

## A five-minute class demonstration

1. **About the model** → *Reset demo data*, so everyone starts from the same records.
2. **Assessment**: enter a typical record (for example 25 years, 110/70 mmHg, 7.0 mmol/L, 98.0 °F, 72 bpm) and show the result and the *What moved* chart.
3. Enter a concerning record (for example 35 years, 150/98 mmHg, 15 mmol/L, 98.0 °F, 86 bpm). Show the high-risk alert, then **Record referral**: the clinician picks the priority and confirms review.
4. Enter a teenager with a fever (17 years, 110/70 mmHg, 7.0 mmol/L, 102.0 °F, 88 bpm). The top label is *mid risk*, but P(high risk) is above the threshold, so the alert still fires, and the chart shows the temperature drove it. This is the threshold rule from notebook 03 at work.
5. Enter an impossible value (heart rate 7 bpm) to show input checking.
6. **Referrals**: find the new referral, mark another one *Arrived at facility*, and save.
7. **Dashboard**: walk through alerts, referral coverage and overdue follow-ups.
8. Finish on **About the model**: the honest numbers and the limitations.

## Design decisions worth explaining

- **The model never sets clinical priority.** It suggests a category and may raise an alert; a clinician confirms review and chooses whether and how urgently to refer.
- **Alert rule:** alert if the prediction is high risk *or* P(high risk) ≥ the threshold chosen in notebook 03. This catches more high-risk-labelled records at the cost of some false alerts.
- **Input checks** use limits that catch entry errors (for example a heart rate of 7 bpm); they are not clinical thresholds.
- **Explanations** compare the record with a typical (median) training record one measurement at a time, in percentage points. When the alert fires they explain the *high-risk* probability, since that is what the clinician acts on; otherwise they explain the predicted category. They describe the model's behaviour, not clinical cause.
- **Colour is never the only signal:** every badge and alert also carries text.

## Data and licence

Training data: *Maternal Health Risk* dataset, UCI Machine Learning Repository, CC BY 4.0 (cite it as the repository page asks). All patient records in the app are synthetic.
