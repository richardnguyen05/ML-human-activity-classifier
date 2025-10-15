from sklearn.model_selection import learning_curve
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
from sklearn.metrics import RocCurveDisplay
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# function to plot learning curve
def plot_learning_curve(model, X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 5)):
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=cv, train_sizes=train_sizes, scoring="accuracy", n_jobs=-1
    )

    # Compute mean and standard deviation
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    # Plot learning curves
    plt.figure(figsize=(8, 6))
    plt.plot(train_sizes, train_mean, "o-", color="r", label="Training Accuracy")
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2, label='Training Variance', color="r")
    plt.plot(train_sizes, test_mean, "o-", color="b", label="Validation Accuracy")
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.2, label='Validation Variance', color="b")

    # Labels and title
    plt.xlabel("Training Set Size")
    plt.ylabel("Accuracy")
    plt.title("Learning Curve")
    plt.legend()
    plt.grid()
    plt.show()

# train and test csv file names
train_file = 'data storage/normalized_train_extracted_features.csv'
test_file = 'data storage/normalized_test_extracted_features.csv'

# loading train and test datasets
train_df = pd.read_csv(train_file)
test_df = pd.read_csv(test_file)

# separating features (X) and labels (y)
X_train = train_df.drop(columns=['timestamp', 'action']).values  # Feature matrix
y_train = train_df['action'].values  # Labels

X_test = test_df.drop(columns=['timestamp', 'action']).values
y_test = test_df['action'].values

# defining classifier (logistic regression model)
clf = LogisticRegression(C=0.1, max_iter=10000, penalty='l2')

# training
clf.fit(X_train, y_train)

# obtaining predictions and probabilities
y_pred = clf.predict(X_test)
y_clf_prob = clf.predict_proba(X_test)
print(f"y_pred is: {y_pred}")
print(f"y_clf_prob is: {y_clf_prob}")

# obtaining classification accuracy, recall, and precision
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy is: {acc:.2%}")

recall = recall_score(y_test, y_pred)
print(f"Recall is: {recall:.2%}")

precision = precision_score(y_test, y_pred)
print(f"Precision is: {precision:.2%}")

f1 = f1_score(y_test, y_pred)
print(f"F1 score is: {f1:.2%}")

# scores for training performance (to see if model is overfitted)
y_train_pred = clf.predict(X_train)
train_accuracy = accuracy_score(y_train, y_train_pred)
print(f"Training accuracy: {train_accuracy:.2%}")
train_recall = recall_score(y_train, y_train_pred)
print(f"Training recall: {train_recall:.2%}")
train_precision = precision_score(y_train, y_train_pred)
print(f"Training precision: {train_precision:.2%}")
train_f1 = f1_score(y_train, y_train_pred)
print(f"Training f1 score: {train_f1:.2%}")

# confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
cm_display = ConfusionMatrixDisplay(confusion_matrix=cm).plot()
plt.show()

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_clf_prob[:,1], pos_label=clf.classes_[1])
roc_display = RocCurveDisplay(fpr=fpr, tpr=tpr).plot()

# diagonal line for comparison (random classifier AUC = 0.5)
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random Classifier (AUC = 0.5)')
plt.legend(loc="lower right")
plt.show()

# calculating AUC (area under curve)
auc = roc_auc_score(y_test, y_clf_prob[:,1])
print(f"AUC is: {auc:.2f}. a perfect AUC score is 1")

# Plot the learning curve
plot_learning_curve(clf, X_train, y_train, cv=5)

# save trained model
joblib.dump(clf, f"logistic_regression_model.pkl")
print("Training model saved as \'logistic_regression_model.pkl\'")