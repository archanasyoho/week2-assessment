#Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

tickets = [
    ("My invoice amount is incorrect", "Billing"),
    ("I was charged twice", "billing"),
    ("I need my payment receipt", "Billing"),
    ("My refund has not arrived", "Billing"),
    ("Please update my billing address", "BILLING"),
    ("My subscription fee is high", "Billing"),
    ("Payment failed but money was deducted", "Billing"),
    ("I need last month's invoice", "Billing"),
    ("Extra charges on my bill", "Billing"),
    ("When is my payment due", "Billing"),
    ("My card payment is pending", "Billing"),
    ("I need a tax invoice", "Billing"),
    ("Please check my payment status", "Billing"),
    ("Application is crashing", "Technical"),
    ("Website is loading slowly", "Technical"),
    ("Unable to upload documents", "technical"),
    ("VPN connection is not working", "Technical"),
    ("Mobile app is freezing", "Technical"),
    ("I am getting a server error", "TECHNICAL"),
    ("Unable to download reports", "Technical"),
    ("Software installation failed", "Technical"),
    ("Database connection error", "Technical"),
    ("Notifications are not working", "Technical"),
    ("Application shows a blank screen", "Technical"),
    ("Unable to sync files", "Technical"),
    ("System is not responding", "Technical"),
    ("I forgot my password", "Account"),
    ("My account is locked", "account"),
    ("I need to change my email address", "Account"),
    ("Username is not recognized", "Account"),
    ("I want to update my profile", "ACCOUNT"),
    ("Please activate my account", "Account"),
    ("I need to change my phone number", "Account"),
    ("Help me recover my username", "Account"),
    ("I need a new employee login", "Account"),
    ("Please update my account permissions", "Account"),
    ("I want to deactivate my account", "Account"),
    ("I cannot access my profile", "Account")
]

df = pd.DataFrame(tickets, columns=["text", "category"])
duplicate_rows = df.iloc[:5].copy()
missing_rows = pd.DataFrame([
    [np.nan, np.nan],
    [np.nan, "Billing"],
    [np.nan, np.nan]
], columns=["text", "category"])

df = pd.concat([df, duplicate_rows, missing_rows], ignore_index=True)

df.to_csv("data/task1_ticket_raw.csv", index=False)

print("Raw dataset created")
print("Total rows:", len(df))

missing_count = df.isnull().sum().sum()
total_cells = df.shape[0] * df.shape[1]
missing_percentage = (missing_count / total_cells) * 100

print("\nData audit")
print("Missing values by column:")
print(df.isnull().sum())
print("Total missing values:", missing_count)
print("Overall missing percentage:", round(missing_percentage, 2), "%")
print("Duplicate rows:", df.duplicated().sum())

print("\nCategory balance before cleaning")
print(df["category"].value_counts(dropna=False))

rows_before = len(df)
duplicates_before = df.duplicated().sum()
missing_before = df.isnull().sum().sum()

df = df.drop_duplicates()
df["category"] = df["category"].str.strip().str.title()
df["text"] = df["text"].str.strip()
df = df.dropna(subset=["text", "category"])
df = df.reset_index(drop=True)

rows_after = len(df)
duplicates_after = df.duplicated().sum()
missing_after = df.isnull().sum().sum()

df.to_csv("data/task1_ticket_clean.csv", index=False)

print("\nBefore and after cleaning summary")
print("Rows before cleaning:", rows_before)
print("Rows after cleaning:", rows_after)
print("Duplicate rows before cleaning:", duplicates_before)
print("Duplicate rows after cleaning:", duplicates_after)
print("Missing values before cleaning:", missing_before)
print("Missing values after cleaning:", missing_after)

print("\nCategory balance after cleaning")
print(df["category"].value_counts())

X_train, X_test, y_train, y_test = train_test_split(df["text"],df["category"],test_size=0.20,random_state=12,stratify=df["category"])

labels = ["Account", "Billing", "Technical"]

majority_category = y_train.value_counts().idxmax()
baseline_predictions = [majority_category] * len(y_test)

baseline_accuracy = accuracy_score(y_test, baseline_predictions)
baseline_f1 = f1_score(y_test, baseline_predictions, average="macro", zero_division=0)
baseline_cm = confusion_matrix(y_test, baseline_predictions, labels=labels)

print("\nBaseline model")
print("Most common training category:", majority_category)
print("Accuracy:", round(baseline_accuracy, 2))
print("Macro F1:", round(baseline_f1, 2))
print("Confusion matrix:")
print(baseline_cm)
print(classification_report(y_test, baseline_predictions, labels=labels, zero_division=0))

sns.heatmap(baseline_cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted category")
plt.ylabel("Actual category")
plt.title("Baseline Confusion Matrix")
plt.tight_layout()
plt.savefig("reports/task1/task1_confusion_matrix_baseline.png")
plt.close()

vectorizer = TfidfVectorizer(stop_words="english")
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_tfidf, y_train)
model_predictions = model.predict(X_test_tfidf)

model_accuracy = accuracy_score(y_test, model_predictions)
model_f1 = f1_score(y_test, model_predictions, average="macro", zero_division=0)
model_cm = confusion_matrix(y_test, model_predictions, labels=labels)

print("\nTF-IDF and Logistic Regression")
print("Accuracy:", round(model_accuracy, 2))
print("Macro F1:", round(model_f1, 2))
print("Confusion matrix:")
print(model_cm)
print(classification_report(y_test, model_predictions, labels=labels, zero_division=0))

sns.heatmap(model_cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted category")
plt.ylabel("Actual category")
plt.title("Logistic Regression Confusion Matrix")
plt.tight_layout()
plt.savefig("reports/task1/task1_confusion_matrix_model.png")
plt.close()

results = pd.DataFrame({
    "text": X_test.values,
    "actual_category": y_test.values,
    "predicted_category": model_predictions
})

misclassified = results[results["actual_category"] != results["predicted_category"]]
misclassified.to_csv("reports/task1/task1_misclassified_tickets.csv", index=False)

print("\nMisclassified tickets")
misclassification_reasons = []

if len(misclassified) >= 3:
    selected_misclassified = misclassified.head(3)
elif len(misclassified) > 0:
    selected_misclassified = misclassified
else:
    selected_misclassified = misclassified

for number, (_, row) in enumerate(selected_misclassified.iterrows(), start=1):
    reason = "The ticket wording may contain terms that overlap with another support category."
    print(number, "Ticket:", row["text"])
    print("Actual category:", row["actual_category"])
    print("Predicted category:", row["predicted_category"])
    print("Reason:", reason)
    misclassification_reasons.append(
        str(number) + ". " + row["text"] +
        " | Actual: " + row["actual_category"] +
        " | Predicted: " + row["predicted_category"] +
        " | Reason: " + reason
    )

if len(misclassified) < 3:
    print("The test set produced fewer than three misclassified tickets.")

cluster_vectorizer = TfidfVectorizer(stop_words="english")
all_tfidf = cluster_vectorizer.fit_transform(df["text"])

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(all_tfidf)

cluster_table = pd.crosstab(df["cluster"], df["category"])
print("\nKMeans cluster comparison")
print(cluster_table)

df[["text", "category", "cluster"]].to_csv(
    "reports/task1/task1_cluster_analysis.csv",
    index=False
)

cluster_observations = []
print("\nCluster observations")
for cluster_number in sorted(df["cluster"].unique()):
    cluster_data = df[df["cluster"] == cluster_number]
    main_category = cluster_data["category"].value_counts().idxmax()
    observation = (
        "Cluster " + str(cluster_number) + " contains " +
        str(len(cluster_data)) + " tickets; its largest category is " +
        main_category + "."
    )
    print(observation)
    cluster_observations.append(observation)

report = [
    "Task 1 - Data Audit and Model Evaluation",
    "",
    "DATA AUDIT",
    "Raw rows: " + str(rows_before),
    "Clean rows: " + str(rows_after),
    "Missing values before cleaning: " + str(missing_before),
    "Missing percentage: " + str(round(missing_percentage, 2)) + "%",
    "Duplicate rows before cleaning: " + str(duplicates_before),
    "Duplicate rows after cleaning: " + str(duplicates_after),
    "Missing values after cleaning: " + str(missing_after),
    "",
    "BASELINE MODEL",
    "Most common training category: " + str(majority_category),
    "Baseline accuracy: " + str(round(baseline_accuracy, 2)),
    "Baseline macro F1: " + str(round(baseline_f1, 2)),
    "Baseline confusion matrix:",
    str(baseline_cm),
    "",
    "TF-IDF + LOGISTIC REGRESSION",
    "Model accuracy: " + str(round(model_accuracy, 2)),
    "Model macro F1: " + str(round(model_f1, 2)),
    "Model confusion matrix:",
    str(model_cm),
    "",
    "MISCLASSIFIED TICKETS",
    "Number of misclassified tickets: " + str(len(misclassified))
] + misclassification_reasons + [
    "",
    "KMEANS CLUSTER COMPARISON",
    str(cluster_table),
    ""
] + cluster_observations

with open("reports/task1/task1_results.txt", "w", encoding="utf-8") as file:
    file.write("\n".join(report))
