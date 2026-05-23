# Data Science Internship — Month 1
**Arch Technologies** | Sharpening your hidden skills for a brighter future

---

## Projects

### Task 1 — Titanic Survival Classification
Predict whether a Titanic passenger survived based on age, gender, class, and fare.

**File:** `task1_titanic_classification.py`

**Steps:** Load data → EDA → Preprocessing → Train RF & LR → Evaluate

**Results:**
| Model | Accuracy |
|---|---|
| Random Forest | ~62% |
| Logistic Regression | ~61% |

---

### Task 2 — Stock Price Prediction
Predict next-day closing stock price from historical OHLCV data.

**File:** `task2_stock_prediction.py`

**Steps:** Load data → Feature engineering (MA5, MA20, returns) → Linear Regression → Evaluate

**Results:**
| Metric | Value |
|---|---|
| R² Score | 0.8935 |
| MAPE | ~1.76% |

---

## Setup

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python task1_titanic_classification.py
python task2_stock_prediction.py
```

To use **real data**:
- Task 1: Download `train.csv` from [Kaggle Titanic](https://www.kaggle.com/c/titanic/data) and replace the data block
- Task 2: Install `yfinance` and uncomment the yfinance block at the top of the script
