# ============================================================
# Task 1: Titanic Survival Classification
# Arch Technologies - Data Science Internship (Month 1)
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATA ─────────────────────────────────────────────
# To use the real Kaggle dataset:
#   1. Download from https://www.kaggle.com/c/titanic/data
#   2. Replace the block below with: df = pd.read_csv('train.csv')

np.random.seed(42)
n = 891
pclass = np.random.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
sex    = np.random.choice(['male', 'female'], n, p=[0.647, 0.353])
age    = np.random.normal(29.7, 14.5, n).clip(1, 80)
age[np.random.random(n) < 0.20] = np.nan          # ~20% missing
sibsp  = np.random.choice([0,1,2,3,4], n, p=[0.68,0.23,0.05,0.02,0.02])
parch  = np.random.choice([0,1,2,3],   n, p=[0.76,0.13,0.09,0.02])
fare   = np.abs(np.random.normal(32, 49, n))
embarked = np.random.choice(['S','C','Q'], n, p=[0.722,0.188,0.090])

survived = np.zeros(n, dtype=int)
for i in range(n):
    p = 0.38
    p += 0.35 if sex[i] == 'female' else 0
    p += 0.20 if pclass[i] == 1 else (0.05 if pclass[i] == 2 else 0)
    survived[i] = np.random.choice([0, 1], p=[1 - min(p, 0.95), min(p, 0.95)])

df = pd.DataFrame({
    'Survived': survived, 'Pclass': pclass, 'Sex': sex, 'Age': age,
    'SibSp': sibsp, 'Parch': parch, 'Fare': fare, 'Embarked': embarked
})

print("=" * 50)
print("TITANIC DATASET OVERVIEW")
print("=" * 50)
print(f"Shape       : {df.shape}")
print(f"Survival Rate: {df['Survived'].mean():.3f} ({df['Survived'].sum()} survived)")
print(f"\nMissing Values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
print(f"\nData Types:\n{df.dtypes}")

# ── 2. EXPLORATORY DATA ANALYSIS ─────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle('Titanic EDA', fontsize=14, fontweight='bold')

df.groupby('Sex')['Survived'].mean().plot(
    kind='bar', ax=axes[0], color=['tomato','steelblue'], rot=0)
axes[0].set_title('Survival Rate by Gender')
axes[0].set_ylabel('Survival Rate')
axes[0].set_ylim(0, 1)

df.groupby('Pclass')['Survived'].mean().plot(
    kind='bar', ax=axes[1], color=['gold','orange','red'], rot=0)
axes[1].set_title('Survival Rate by Class')
axes[1].set_ylim(0, 1)

axes[2].hist(df[df['Survived']==1]['Age'].dropna(), bins=20, alpha=0.6, label='Survived',     color='green')
axes[2].hist(df[df['Survived']==0]['Age'].dropna(), bins=20, alpha=0.6, label='Not Survived', color='red')
axes[2].set_title('Age Distribution by Survival')
axes[2].set_xlabel('Age')
axes[2].legend()

plt.tight_layout()
plt.savefig('titanic_eda.png', dpi=120, bbox_inches='tight')
plt.show()
print("\n[Saved] titanic_eda.png")

# ── 3. PREPROCESSING ─────────────────────────────────────────
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna('S', inplace=True)

df['Sex_enc'] = (df['Sex'] == 'female').astype(int)
df['Emb_C']   = (df['Embarked'] == 'C').astype(int)
df['Emb_Q']   = (df['Embarked'] == 'Q').astype(int)

FEATURES      = ['Pclass','Sex_enc','Age','SibSp','Parch','Fare','Emb_C','Emb_Q']
FEAT_LABELS   = ['Pclass','Sex','Age','SibSp','Parch','Fare','Embarked_C','Embarked_Q']

X = df[FEATURES].values
y = df['Survived'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print(f"\nTrain samples : {len(X_train)}")
print(f"Test  samples : {len(X_test)}")

# ── 4. TRAIN MODELS ──────────────────────────────────────────
# --- Random Forest ---
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc  = accuracy_score(y_test, rf_pred)

# --- Logistic Regression ---
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_acc  = accuracy_score(y_test, lr_pred)

# ── 5. EVALUATION ────────────────────────────────────────────
print("\n" + "=" * 50)
print("MODEL RESULTS")
print("=" * 50)
print(f"Random Forest Accuracy    : {rf_acc:.4f} ({rf_acc*100:.2f}%)")
print(f"Logistic Regression Accuracy: {lr_acc:.4f} ({lr_acc*100:.2f}%)")
print("\nRandom Forest — Classification Report:")
print(classification_report(y_test, rf_pred, target_names=['Not Survived','Survived']))

# ── 6. PLOTS ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Titanic Survival Classification — Results', fontsize=13, fontweight='bold')

# Confusion Matrix
cm = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Not Survived','Survived'],
            yticklabels=['Not Survived','Survived'])
axes[0].set_title('Confusion Matrix (Random Forest)')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

# Feature Importance
fi = pd.Series(rf.feature_importances_, index=FEAT_LABELS).sort_values()
fi.plot(kind='barh', ax=axes[1], color='steelblue')
axes[1].set_title('Feature Importance — Random Forest')
axes[1].set_xlabel('Importance Score')

plt.tight_layout()
plt.savefig('titanic_results.png', dpi=120, bbox_inches='tight')
plt.show()
print("[Saved] titanic_results.png")
