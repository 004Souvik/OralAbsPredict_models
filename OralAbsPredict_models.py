#required libraries 
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, f1_score, cohen_kappa_score, matthews_corrcoef
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
import numpy as np
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import RepeatedStratifiedKFold,  StratifiedShuffleSplit, cross_validate

#data import
train_data = pd.read_excel("train.xlsx", index_col=0)
xtr = train_data.iloc[:, :-1]
ytr = train_data.iloc[:, -1]
avg = xtr.mean()
stdev = xtr.std()
stdxtr = (xtr - avg) / stdev
test_data = pd.read_excel("test.xlsx", index_col=0)
xte = test_data.iloc[:, :-1]
yte = test_data.iloc[:, -1]
stdxte = (xte - avg) / stdev

#classification metrics calculation function
def class_met(obs, pred, set):
    acc = accuracy_score(obs, pred)
    preci = precision_score(obs, pred)
    fmeasure = f1_score(obs, pred)
    cohenk = cohen_kappa_score(obs, pred)
    mcc = matthews_corrcoef(obs, pred)
    sensi = recall_score(obs, pred)
    ba = balanced_accuracy_score(obs, pred)
    spec = (2*ba)-sensi
    gmean = np.sqrt(sensi*spec)

    met_list = {
        f"Accuracy ({set})": acc,
        f"Precision ({set})": preci,
        f"f-measure ({set})": fmeasure,
        f"Cohen's K ({set})": cohenk,
        f"MCC ({set})": mcc,
        f"Recall/Sensitivity ({set})": sensi,
        f"Balanced Accuracy ({set})": ba,
        f"Specificity ({set})": spec,
        f"G-means ({set})": gmean
        }
    return met_list

#Model training based on the dataset (HIA: SVC, HOB_50%: RF, and HOB_20%: SVC)
inp = input("Enter the model you want to use (SVM/RF): ")
if inp == "SVM":
    model = SVC(kernel="rbf", C=int(input("Enter the value of C: ")), 
                gamma=input("Enter the value of gamma: "), 
                random_state=0, class_weight="balanced", probability=True)
elif inp == "RF":
    model = RandomForestClassifier(n_estimators=100, random_state=0, 
                                   class_weight="balanced", max_depth=None, 
                                   min_samples_split=2, min_samples_leaf=1, 
                                   criterion="gini")
model.fit(stdxtr, ytr)


#metrics calculation
trp = model.predict(stdxtr)
tr_met = class_met(ytr, trp, "Train")
print(tr_met)
tep = model.predict(stdxte)
te_met = class_met(yte, tep, "Test")
print(te_met)
tr_prob = model.predict_proba(stdxtr)[:, 1]
te_prob = model.predict_proba(stdxte)[:, 1]
tr_auc = roc_auc_score(ytr, tr_prob)
te_auc = roc_auc_score(yte, te_prob)
print(f"AUC-ROC (Train): {tr_auc}")
print(f"AUC-ROC (Test): {te_auc}")

#metrics export
tr_met_df = pd.DataFrame(tr_met, index=[0])
te_met_df = pd.DataFrame(te_met, index=[0])
with pd.ExcelWriter("metrics.xlsx") as writer:
    tr_met_df.to_excel(writer, sheet_name="Train Metrics")
    te_met_df.to_excel(writer, sheet_name="Test Metrics")
# confusion metrics
tr_cm = confusion_matrix(ytr, trp, labels=model.classes_)
te_cm = confusion_matrix(yte, tep, labels=model.classes_)
tr_disp = ConfusionMatrixDisplay(tr_cm, display_labels=model.classes_)
te_disp = ConfusionMatrixDisplay(te_cm, display_labels=model.classes_)
tr_disp.plot(cmap="Blues", values_format='d')
plt.title("Confusion Matrix - Train Set", fontsize=16, fontweight="bold")
te_disp.plot(cmap="Greens", values_format='d')
plt.title("Confusion Matrix - Test Set", fontsize=16, fontweight="bold")

#Cross-Validation
rsk = RepeatedStratifiedKFold(n_splits=5, n_repeats=1000, random_state=0)
sss = StratifiedShuffleSplit(n_splits=1000, test_size=0.2, random_state=0)
cv_list = [rsk, sss]
cv_name = ["RepeatedStratifiedKFold", "StratifiedShuffleSplit"]

with pd.ExcelWriter("cv_results.xlsx") as writer:
        for j in range(len(cv_list)):
            cv_results = cross_validate(model, stdxtr, ytr, cv=cv_list[j], scoring=["accuracy", "balanced_accuracy", 
                                                                                   "matthews_corrcoef", "precision",
                                                                                   "recall", "roc_auc", "f1"], return_train_score=True)
            cv_results_df = pd.DataFrame(cv_results)
            cv_results_df.to_excel(writer, sheet_name=cv_name[j])


