# 🏦 Loan Approval Prediction

A machine learning project that predicts the probability of loan approval using Logistic Regression, with a Streamlit web app.

**Live demo:** [PASTE STREAMLIT LINK]

## Problem
Banks must decide whether to approve or reject loan applications. This project predicts the **probability of approval** and a final **Approved/Rejected** decision from applicant details.

## Dataset
Synthetic dataset of 500 applicants generated in `train.py` (saved as `data/loan_data.csv`).

| Feature | Description |
|---|---|
| income | Annual income ($20,000 to $120,000) |
| credit_score | Credit score (300 to 850) |
| loan_amount | Requested loan ($5,000 to $60,000) |
| employment_years | Years employed (0 to 24) |
| approved | Target: 1 = approved, 0 = rejected |

## Preprocessing
- No missing values
- Features scaled with `StandardScaler`
- 80/20 train/test split, stratified, `random_state=42`

## Exploratory Analysis
![EDA](images/eda.png)

Approved applicants tend to have higher credit scores, higher income, and more years of employment, and lower loan amounts.

## Model
Logistic Regression (scikit-learn) in a Pipeline with StandardScaler. It outputs an approval probability; a threshold (default 0.5) converts it to a decision.

## Results (test set)
| Metric | Score |
|---|---|
| Accuracy | [0.9] |
| Precision | [0.897] |
| Recall | [0.972] |
| F1-score | [0.933] |
| ROC-AUC | [0.963] |

![Confusion Matrix](images/confusion_matrix.png)
![ROC Curve](images/roc_curve.png)

- **False positives** = risky loans approved (costly for the bank)
- **False negatives** = good customers rejected (lost business)
- Raising the threshold increases precision and lowers recall.

## Application
Enter income, credit score, loan amount, and employment years to get the approval probability and decision.

![App](images/app_screenshot.png)

## How to Run
```bash
git clone https://github.com/MahamHayatDev/loan-approval-prediction.git
cd loan-approval-prediction
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Project Structure
```
├── app.py            # Streamlit app
├── train.py          # data, training, evaluation
├── data/loan_data.csv
├── model/            # saved model + metrics
├── images/           # plots and screenshots
└── requirements.txt
```

## Limitations
- The dataset is **synthetic**, and the approval rule was written by me, so results do not reflect real banking decisions.
- Only 4 features; real lending uses many more (debt, history, collateral).
- Logistic Regression assumes a linear relationship.
- No fairness or bias analysis. Not for real lending decisions.

## Future Improvements
Use a real dataset, compare Random Forest and XGBoost, add cross-validation and fairness checks.

## Author
Maham Shaukat · [LinkedIn](https://www.linkedin.com/in/maham-shaukat-) · [GitHub](https://github.com/MahamHayatDev)