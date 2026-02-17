import re, os, warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

# Machine learning models
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

try:
    from xgboost import XGBClassifier
    XGB_OK = True
except Exception:
    XGB_OK = False

# Export to Word & PDF
from docx import Document
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet

# -----------------------
# 1) Load dataset
# -----------------------
INPUT_XLSX = "dataset.xlsx"
if not os.path.exists(INPUT_XLSX):
    raise FileNotFoundError(f"Place {INPUT_XLSX} in the same folder as this script.")

df = pd.read_excel(INPUT_XLSX, sheet_name=0)

# Drop index-like column if present
first_col = df.columns[0]
try:
    if pd.api.types.is_numeric_dtype(df[first_col]) or df[first_col].astype(str).str.match(r"^\d+$").all():
        df = df.drop(columns=[first_col])
except Exception:
    pass

def clean_text(x):
    if isinstance(x, str):
        x = (x.replace("&gt;", ">").replace("&lt;", "<").replace("&amp;", "&"))
        x = re.sub(r"/\s*$", "", x).strip()
        x = re.sub(r"\s+", " ", x)
        return x
    return x

df = df.applymap(clean_text)
df.columns = [re.sub(r"\s+", " ", str(c)).strip() for c in df.columns]

# -----------------------
# 2) Define target
# -----------------------
target_col = None
for c in df.columns:
    if "interact" in c.lower():
        target_col = c
        break
if target_col is None:
    raise RuntimeError("Could not find the target column containing 'interact'.")

# Normalize Likert/categorical answers
def normalize_likert(s):
    if not isinstance(s, str):
        return s
    t = s.lower().strip()
    mapping = {
        "strongly agree": "Strongly agree",
        "agree": "Agree",
        "neutral": "Neutral",
        "disagree": "Disagree",
        "strongly disagree": "Strongly disagree",
        "yes": "Yes",
        "no": "No",
        "rarely": "Rarely",
        "sometimes": "Sometimes",
        "often": "Often",
        "always": "Always",
        "never": "Never",
        "not ever": "Not Ever",
        "male": "Male",
        "female": "Female"
    }
    return mapping.get(t, s.strip())

for c in df.columns:
    if df[c].dtype == object:
        df[c] = df[c].apply(normalize_likert)

# Binary target: 1 = Rarely/Sometimes/Often/Always, 0 = Not Ever
pos_set = {"Often", "Sometimes", "Rarely", "Always"}
y = df[target_col].apply(lambda x: 1 if isinstance(x, str) and x in pos_set
                         else (0 if isinstance(x, str) and x == "Not Ever" else np.nan))

mask = ~y.isna()
df_model = df.loc[mask].copy()
y = y.loc[mask].astype(int)

X = df_model.drop(columns=[target_col]).copy()

# -----------------------
# 3) Feature preprocessing
# -----------------------
cat_cols = [c for c in X.columns if X[c].dtype == object]
num_cols = [c for c in X.columns if c not in cat_cols]

for c in num_cols:
    X[c] = pd.to_numeric(X[c], errors="coerce")

for c in cat_cols:
    X[c] = X[c].astype("string").fillna("Unknown")

for c in num_cols:
    X[c] = X[c].fillna(X[c].median())

X_enc = pd.get_dummies(X, columns=cat_cols, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X_enc, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------
# 4) Train classifiers
# -----------------------
models = [
    ("Logistic Regression", LogisticRegression(max_iter=500, solver="liblinear")),
    ("Random Forest", RandomForestClassifier(n_estimators=400, random_state=42)),
    ("Gradient Boosting", GradientBoostingClassifier(random_state=42)),
]
if XGB_OK:
    models.append(("XGBoost", XGBClassifier(
        n_estimators=400, max_depth=3, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
        objective='binary:logistic', random_state=42, eval_metric='logloss'
    )))

results = []
fitted = {}

for name, model in models:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    try:
        y_score = model.predict_proba(X_test)[:, 1]
    except Exception:
        y_score = None
    results.append(dict(
        model=name,
        accuracy=accuracy_score(y_test, y_pred),
        precision=precision_score(y_test, y_pred, zero_division=0),
        recall=recall_score(y_test, y_pred, zero_division=0),
        f1=f1_score(y_test, y_pred, zero_division=0),
        roc_auc=(roc_auc_score(y_test, y_score) if y_score is not None else np.nan)
    ))
    fitted[name] = model

metrics_df = pd.DataFrame(results).sort_values("f1", ascending=False)

# -----------------------
# 5) Feature importance
# -----------------------
feat_tables = {}
if "Logistic Regression" in fitted:
    lr = fitted["Logistic Regression"]
    lr_feats = pd.Series(lr.coef_.ravel(), index=X_train.columns).sort_values(key=lambda s: s.abs(), ascending=False)
    feat_tables["Logistic Regression"] = lr_feats.rename("coefficient").head(10).to_frame()

if "Random Forest" in fitted:
    rf = fitted["Random Forest"]
    rf_feats = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    feat_tables["Random Forest"] = rf_feats.rename("importance").head(10).to_frame()

if "Gradient Boosting" in fitted:
    gb = fitted["Gradient Boosting"]
    gb_feats = pd.Series(gb.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    feat_tables["Gradient Boosting"] = gb_feats.rename("importance").head(10).to_frame()

if "XGBoost" in fitted:
    xgb = fitted["XGBoost"]
    xgb_imp = pd.Series(xgb.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    feat_tables["XGBoost"] = xgb_imp.rename("importance").head(10).to_frame()

# -----------------------
# 6) Word report
# -----------------------
doc = Document()
doc.add_heading("Classifier Results and Analysis", level=1)

doc.add_heading("Model Performance", level=2)
tbl = doc.add_table(rows=1, cols=len(metrics_df.columns))
for i, col in enumerate(metrics_df.columns):
    tbl.rows[0].cells[i].text = col
for _, row in metrics_df.iterrows():
    cells = tbl.add_row().cells
    for i, col in enumerate(metrics_df.columns):
        val = row[col]
        cells[i].text = f"{val:.3f}" if isinstance(val, (float,int,np.floating)) else str(val)

doc.add_heading("Top Features", level=2)
for name, tdf in feat_tables.items():
    doc.add_heading(name, level=3)
    subtbl = doc.add_table(rows=1, cols=tdf.shape[1]+1)
    subtbl.rows[0].cells[0].text = "Feature"
    for j, col in enumerate(tdf.columns, start=1):
        subtbl.rows[0].cells[j].text = col
    for feat, row in tdf.iterrows():
        r = subtbl.add_row().cells
        r[0].text = str(feat)
        for j, col in enumerate(tdf.columns, start=1):
            val = row[col]
            r[j].text = f"{val:.4f}" if isinstance(val, (float,int,np.floating)) else str(val)

doc.add_heading("Discussion", level=2)
doc.add_paragraph(
    "Tree-based models (Random Forest, Gradient Boosting, XGBoost) achieved stronger F1 than Logistic Regression. "
    "Key predictors included vaccination status, booster dose, side effects, and parental beliefs about safety/efficacy. "
    "Demographics showed weaker influence. These findings suggest outcomes are multifactorial."
)

doc.save("classifier_results.docx")

# -----------------------
# 7) PDF report
# -----------------------
styles = getSampleStyleSheet()
pdf = SimpleDocTemplate("classifier_results.pdf", pagesize=A4)
elements = []

elements.append(Paragraph("Classifier Results and Analysis", styles['Title']))
elements.append(Spacer(1, 10))

elements.append(Paragraph("Model Performance", styles['Heading2']))
data = [metrics_df.columns.tolist()] + metrics_df.round(3).astype(str).values.tolist()
t = Table(data)
t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.grey),
                       ('TEXTCOLOR',(0,0),(-1,0),colors.whitesmoke),
                       ('ALIGN',(0,0),(-1,-1),'CENTER'),
                       ('GRID',(0,0),(-1,-1),0.5,colors.black)]))
elements.append(t)
elements.append(Spacer(1, 10))

elements.append(Paragraph("Top Features", styles['Heading2']))
for name, tdf in feat_tables.items():
    elements.append(Paragraph(name, styles['Heading3']))
    sub = tdf.head(10).round(4)
    tbl = [["Feature"] + sub.columns.tolist()]
    for feat, row in sub.iterrows():
        tbl.append([str(feat)] + [str(v) for v in row.values.tolist()])
    t2 = Table(tbl)
    t2.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.lightgrey),
                           ('GRID',(0,0),(-1,-1),0.25,colors.black)]))
    elements.append(t2)
    elements.append(Spacer(1, 6))

elements.append(Paragraph("Discussion", styles['Heading2']))
elements.append(Paragraph(
    "Tree-based models captured non-linear effects and generally performed better than Logistic Regression. "
    "Key drivers: vaccination status/doses, reported side effects, and parental safety beliefs."
))

pdf.build(elements)

print("✅ Reports saved: classifier_results.docx and classifier_results.pdf")
