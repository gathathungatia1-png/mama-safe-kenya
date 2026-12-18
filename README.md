# MAMA-SAFE Kenya

An AI-assisted antenatal risk assessment and referral follow-up prototype, built for the MSc AI Applications course.

> **Educational research prototype.** Not a clinical decision tool. The model is trained on public data from Bangladesh and is not validated for use in Kenya. Never enter real patient information.

## The project from problem to model

| Stage | What we decided, and why | Where to see it |
|---|---|---|
| **1. Problem** | Kenya's maternal mortality ratio was 379 per 100,000 live births in 2023 (UN inter-agency estimate), far from the SDG target of under 70. Using the *three delays* model (Thaddeus & Maine, 1994), we target the two delays software can help with: reaching the right facility (tracking referrals) and getting timely care (flagging risky pregnancies for prompt review). | This README, the presentation |
| **2. Question** | Can six routine antenatal measurements flag pregnancies that need prompt review, and can a simple tool track the referrals that follow? | |
| **3. Data** | UCI *Maternal Health Risk* dataset: public, licensed CC BY 4.0, six routine vital signs, three risk labels. Its limits are stated up front: collected in Bangladesh, and the labels are assigned risk categories, not birth outcomes. | `Raw_data/`, notebook 01 |
| **4. Cleaning** | 1,014 rows → **452** after removing exact duplicates (they would leak between training and test sets). **35** sets of identical measurements carry different labels (71 rows); they caused 41% of the first model's errors. We **keep the higher label** (safety first), leaving **416** rows. A heart rate of 7 bpm is set to missing; unusual ages are flagged, not deleted. | notebook 03 §2–5, `train_models.py` steps 1–4 |
| **5. First model** | Dummy, Logistic Regression, Decision Tree and Random Forest. Random Forest led (cross-validation macro-F1 0.60) but found only 19% of mid-risk records on the test set, which led to the error analysis above. | notebook 02 |
| **6. Tuning and choice** | 80/20 stratified split (332/84). Every model tuned with 5-fold cross-validation repeated 3 times, scored by **macro-F1** (all three classes count equally) and **high-risk recall** (the costliest miss). Rule: among models within 0.01 macro-F1 of the best, take the highest high-risk recall. **Random Forest wins**: 0.688 macro-F1, 0.88 high-risk recall (Decision Tree 0.654, Logistic Regression 0.572, dummy 0.220). | notebook 03 §8, **`train_models.py`** |
| **7. Honest test** | Test set used once: macro-F1 0.58, accuracy 0.62. Over 100 random splits the typical score is 0.66 ± 0.05; our split is in the bottom 7%, so we report both rather than pick a kinder split. | notebook 03 §11 |
| **8. Safety alert** | Alert when the model predicts high risk **or** P(high risk) ≥ 0.32, the highest threshold that catches at least 90% of high-risk training records. Test high-risk recall rises from 0.70 to 0.74. | notebook 03 §9 |
| **9. Could it do better?** | Eight alternatives (gradient boosting, Extra Trees, engineered features, an ordinal model, an ensemble) tested with nested cross-validation: none beats the Random Forest by more than the noise. The ceiling is the data. | notebook 03 §14, `Outputs/improvement_check.csv` |
| **10. Solution** | A Streamlit app: assessment with explanation and alert, referrals the clinician prioritises, a follow-up dashboard, and a model card. Synthetic records only. | `streamlit_app.py`, [live app](https://mama-safe-kenya.streamlit.app) |
| **11. Limits and next steps** | Not validated in Kenya; labels are not outcomes; mid risk is weak (low and mid overlap). Next: Kenyan data with real outcomes, co-design with clinicians, ethics approval, KHIS (DHIS2) integration. | About page in the app |

## Train the models yourself

```
python -m pip install -r requirements.txt
python train_models.py
```

`train_models.py` walks through cleaning, the split, cross-validated training of every model, the selection rule that picks Random Forest, and the one-time test-set check. The quick run takes under a minute and uses the settings found by notebook 03's search; `python train_models.py --search` re-runs the full search live (about 3 minutes) and arrives at the same settings. It prints the same numbers as notebook 03 and does not overwrite the app's model.

To run the notebooks, also install Jupyter and matplotlib (`python -m pip install jupyter matplotlib`) and open them from this folder.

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
├── MAMA_SAFE_Kenya_Data_Preparation.ipynb       # 01: first look at the data
├── MAMA_SAFE_Kenya_Model_Development.ipynb      # 02: first models (round one)
├── MAMA_SAFE_Kenya_Error_Analysis_and_Tuning.ipynb  # 03: errors, conflicts, tuning, alert, final model
├── train_models.py             # Live, script version of notebook 03's model comparison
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
