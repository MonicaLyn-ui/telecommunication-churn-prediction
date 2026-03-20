# 📊 Telco Customer Churn Prediction & Analysis

A machine learning project that predicts customer churn for a telecommunications company, combined with a Power BI dashboard for business decision-making and revenue impact analysis.

---

## 📁 Project Structure

```
Machine_Learning_Project/
│
├── test.ipynb                        # Main ML notebook (Churn prediction pipeline)
├── scenario simulation.ipynb         # Discount scenario simulation 
├── lgb_model_smote_weight.pkl        # Trained LightGBM model
├── Datasets/
│   └── Telco_customer_churn.xlsx     # Raw dataset
└── PowerBI_Dashboard/                # Power BI dashboard files (.pbix)
```

---

## 🎯 Project Overview

This project aims to:
1. **Predict** which telecom customers are likely to churn using machine learning
2. **Identify** the most important features driving churn behavior
3. **Simulate** the revenue impact of offering monthly charge discounts to at-risk customers
4. **Visualize** insights via an interactive Power BI dashboard

---

## 🔄 Machine Learning Pipeline (Jupyter Notebook)

### 1. Data Preprocessing

- **Dataset**: `Telco_customer_churn.xlsx`
- Removed irrelevant columns: `CustomerID`, `Count`, `Country`, `State`, `Churn Reason`, `Churn Score`, `Churn Label`, geographic columns, etc.
- Converted `Total Charges` to numeric type
- Removed rows with missing values (`NaN`)
- **Encoding**:
  - Categorical features: `LabelEncoder` + `OneHotEncoder`
  - Numerical features: joined directly

### 2. Model Development

- **Target variable**: `Churn Value` (binary: 0 = Not Churn, 1 = Churn)
- **Train/Test Split**: 80% / 20% (`random_state=996`)

#### Handling Imbalanced Data

Three strategies were explored:

| Strategy | Description |
|---|---|
| **SMOTE** | Synthetic Minority Over-sampling Technique |
| **Random Oversampling** | Randomly duplicate minority class samples |
| **Class Weights** | Inverse-frequency weighting applied to the model |

The **champion model** combines SMOTE with class weighting.

#### Champion Model: LightGBM with SMOTE + Class Weights

```python
lgb_model_smote_weight = lgb.LGBMClassifier(
    random_state=996,
    class_weight={0: weight_for_0, 1: weight_for_1}
)
```

- Evaluated using: **Accuracy, Precision, Recall, F1 Score, Classification Report**
- Confusion matrix visualized with seaborn heatmap
- Model saved as `lgb_model_smote_weight.pkl`

### 3. Feature Importance

- Extracted `feature_importances_` from the trained LightGBM model
- Ranked and visualized features using a horizontal bar chart (seaborn)

### 4. Business Decision Simulation

Simulated the effect of offering **monthly charge discounts** (ranging from -30% to 0%) on:
- **Predicted Churn Rate** among existing churners
- **Revenue** recovered from customers who no longer churn
- **Loss** from applying the discount
- **Net Gain/Loss** per discount level

Results saved  for Power BI consumption.

---

## 📈 Power BI Dashboard

**Dashboard File**: `chure_analysis.pbix`

The dashboard consists of **3 pages**, each targeting a different aspect of the churn analysis.

---

### Page 1 — Churn Overview

High-level KPI cards and exploratory visuals for business stakeholders.

**KPI Cards:**
- Total Customers
- Churned Customers
- Churn Rate
- Revenue Loss
- Total CLTV (Customer Lifetime Value)

**Charts & Visuals:**
| Visual | Description |
|---|---|
| Clustered Bar Chart | Churn Rate by **Contract Type** |
| Pivot Table | Churn Rate by **Internet Service × Online Security** |
| Pivot Table | Churn Rate by **Internet Service × Tech Support** |
| Scatter Chart | Monthly Charges vs. Tenure Months, coloured by Churn Value |
| Donut Chart | Churned Customers by **Payment Method** |
| Area Chart | Churn Rate trend over **Tenure Months** |
| Bar Chart | Churn Rate by **Tenure Years** |

---

### Page 2 — Customer Detail & Key Drivers

Deep-dive into individual customers and AI-powered churn driver analysis.

**Visuals:**
| Visual | Description |
|---|---|
| Table | Customer-level view: CustomerID, Contract, Monthly Charges, CLTV, Churn Score |
| Key Influencers (AI Visual) | Automatically identifies factors that drive `Churn Value`, including: Contract type, Monthly Charges, Tenure Months, Payment Method, Tech Support, CLTV, Online Backup |
| Action Button | Navigation or drill-through button |

---

### Page 3 — Discount Simulation (ML Prediction Results)

Visualises the output of the ML model's discount scenario analysis (`results_df.csv`).

| Chart | Metric |
|---|---|
| Bar Chart | First Month Revenue by Monthly Discount level |
| Bar Chart | One-Time Loss by Monthly Discount level |
| Bar Chart | Total New Monthly Charge by Monthly Discount level |
| Bar Chart | Predicted Churn Rate by Monthly Discount level |

**Data Source**: `prediction outcome` table (from `results_df.csv`) — linked to the LightGBM model simulation output.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3 | Core programming language |
| Google Colab | Notebook execution environment |
| pandas / numpy | Data manipulation |
| scikit-learn | Preprocessing, train/test split, metrics |
| imbalanced-learn | SMOTE & Random Oversampling |
| LightGBM | Gradient boosting classifier |
| matplotlib / seaborn | Data visualization |
| pickle | Model serialization |
| Power BI | Business intelligence dashboard |

---

## ⚙️ Setup & Usage

### Prerequisites

```bash
pip install pandas numpy scikit-learn imbalanced-learn lightgbm matplotlib seaborn openpyxl
```

### Running the Notebook

1. Mount Google Drive in Colab:
   ```python
   from google import colab
   colab.drive.mount('/content/drive')
   ```
2. Set `data_path` to your dataset location
3. Run all cells sequentially

### Loading the Trained Model

```python
import pickle

with open('lgb_model_smote_weight.pkl', 'rb') as f:
    model = pickle.load(f)

predictions = model.predict(X_new)
```

---

## 📊 Model Performance

> *(Update with actual metric values from your notebook output)*

| Metric | Score |
|---|---|
| Accuracy | 0.7818 |
| Precision | 0.5506 |
| Recall | 0.7883 |
| F1 Score | 0.6483 |

---

## 💡 Key Findings

> *(Update with insights from your analysis)*

- The most important features influencing churn are CLTV , Total Charges and Monthly Charge etc.
- Offering a about **10% monthly discount** to at-risk customers yields positive net revenue gain by reducing churn rate
- Customers on month-to-month contracts show significantly higher churn rates

---

## 🤝 Contributing

Feel free to open issues or pull requests if you'd like to improve the model, add features, or extend the dashboard.

---

## 📄 License

*(Add your license here, e.g., MIT)*
