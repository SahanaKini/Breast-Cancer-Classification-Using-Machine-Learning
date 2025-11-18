# train_model.py
import numpy as np
import pandas as pd
import sklearn.datasets
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
)
import joblib

# load dataset (based on your original script)
breast = sklearn.datasets.load_breast_cancer()
X = pd.DataFrame(breast.data, columns=breast.feature_names)
y = pd.Series(breast.target, name='label')

# train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Shapes:", X.shape, X_train.shape, X_test.shape)

# pipeline: scaler + logistic regression
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(max_iter=10000, solver='liblinear'))  # liblinear works well for small datasets
])

# simple cross-validation
cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring='accuracy')
print("CV accuracy (5-fold):", np.round(cv_scores, 4), "mean:", cv_scores.mean())

# optional: grid search for C (regularization)
param_grid = {'clf__C': [0.01, 0.1, 1, 10, 100], 'clf__penalty': ['l1', 'l2']}
gs = GridSearchCV(pipe, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
gs.fit(X_train, y_train)
print("Best params:", gs.best_params_)
best_model = gs.best_estimator_

# evaluate on test set
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1:", f1_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_proba))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=breast.target_names))

# Save the trained pipeline
joblib.dump(best_model, 'breast_pipeline.joblib')
print("Saved pipeline to breast_pipeline.joblib")
