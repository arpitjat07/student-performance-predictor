import json

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Student Performance Prediction ML Pipeline\n",
                "This notebook builds an end-to-end ML pipeline for predicting student performance."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "import os\n",
                "import json\n",
                "import joblib\n",
                "from datetime import datetime\n",
                "\n",
                "from sklearn.model_selection import train_test_split\n",
                "from sklearn.preprocessing import StandardScaler, LabelEncoder\n",
                "from sklearn.linear_model import LogisticRegression, Perceptron\n",
                "from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier\n",
                "from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay\n",
                "\n",
                "# Create plots directory if it doesn't exist\n",
                "os.makedirs('plots', exist_ok=True)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. DATA LOADING & INSPECTION"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Load CSV with pandas\n",
                "dataset_path = 'ultimate_student_productivity_dataset_5000.csv'\n",
                "df = pd.read_csv(dataset_path)\n",
                "\n",
                "print(\"Shape of the dataset:\", df.shape)\n",
                "print(\"\\nData Types:\\n\", df.dtypes)\n",
                "print(\"\\nFirst 5 rows:\")\n",
                "display(df.head())\n",
                "print(\"\\nDataset Description:\")\n",
                "display(df.describe())\n",
                "print(\"\\nMissing Values:\\n\", df.isnull().sum())\n",
                "print(\"\\nDuplicates:\", df.duplicated().sum())"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. EDA"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Exam score distribution (histogram + KDE)\n",
                "plt.figure(figsize=(8, 5))\n",
                "sns.histplot(df['exam_score'], kde=True, color='blue')\n",
                "plt.title('Exam Score Distribution')\n",
                "plt.xlabel('Exam Score')\n",
                "plt.ylabel('Frequency')\n",
                "plt.savefig('plots/exam_score_distribution.png')\n",
                "plt.show()\n",
                "\n",
                "# Correlation heatmap of all numeric features\n",
                "numeric_cols = df.select_dtypes(include=[np.number]).columns\n",
                "plt.figure(figsize=(12, 10))\n",
                "sns.heatmap(df[numeric_cols].corr(), annot=False, cmap='coolwarm', fmt=\".2f\")\n",
                "plt.title('Correlation Heatmap')\n",
                "plt.tight_layout()\n",
                "plt.savefig('plots/correlation_heatmap.png')\n",
                "plt.show()\n",
                "\n",
                "# Boxplots of exam_score by gender, academic_level, internet_quality\n",
                "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
                "sns.boxplot(x='gender', y='exam_score', data=df, ax=axes[0])\n",
                "axes[0].set_title('Exam Score by Gender')\n",
                "\n",
                "sns.boxplot(x='academic_level', y='exam_score', data=df, ax=axes[1])\n",
                "axes[1].set_title('Exam Score by Academic Level')\n",
                "\n",
                "sns.boxplot(x='internet_quality', y='exam_score', data=df, ax=axes[2])\n",
                "axes[2].set_title('Exam Score by Internet Quality')\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.savefig('plots/exam_score_boxplots.png')\n",
                "plt.show()\n",
                "\n",
                "# Pairplot of top 5 correlated features with exam_score\n",
                "corr_with_exam = df[numeric_cols].corr()['exam_score'].abs().sort_values(ascending=False)\n",
                "top_5_features = corr_with_exam.index[1:6].tolist() # Excluding exam_score itself\n",
                "print(\"Top 5 correlated features with exam_score:\", top_5_features)\n",
                "\n",
                "sns.pairplot(df[top_5_features + ['exam_score']])\n",
                "plt.savefig('plots/pairplot_top5.png')\n",
                "plt.show()\n",
                "\n",
                "# Bar chart of Pass/Fail distribution after binning (red=Fail, green=Pass)\n",
                "pass_fail_counts = df['exam_score'].apply(lambda x: 'Pass' if x >= 33 else 'Fail').value_counts()\n",
                "plt.figure(figsize=(6, 4))\n",
                "sns.barplot(x=pass_fail_counts.index, y=pass_fail_counts.values, palette={'Pass': 'green', 'Fail': 'red'}, hue=pass_fail_counts.index, legend=False)\n",
                "plt.title('Pass/Fail Distribution')\n",
                "plt.xlabel('Result')\n",
                "plt.ylabel('Count')\n",
                "plt.savefig('plots/pass_fail_distribution.png')\n",
                "plt.show()\n",
                "\n",
                "# Print key insights\n",
                "print(\"Key Insights:\")\n",
                "print(\"- We visualized the distribution of exam scores, which helps identify the spread and central tendency.\")\n",
                "print(\"- The correlation heatmap highlights which numerical features have stronger linear relationships with each other and the target.\")\n",
                "print(\"- Boxplots reveal how exam scores vary across different categorical groups.\")\n",
                "print(\"- The pairplot shows the relationships between the top 5 correlated features and the exam score.\")\n",
                "print(\"- The Pass/Fail distribution gives us a clear view of class balance/imbalance in our target variable.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. PREPROCESSING"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Drop student_id\n",
                "df_processed = df.drop(columns=['student_id'])\n",
                "\n",
                "# Create binary target\n",
                "df_processed['target'] = df_processed['exam_score'].apply(lambda x: \"Pass\" if x >= 33 else \"Fail\")\n",
                "\n",
                "# Note: exam score feature should be in target not in input\n",
                "df_processed = df_processed.drop(columns=['exam_score'])\n",
                "\n",
                "# Label encode categoricals: gender, academic_level, internet_quality\n",
                "categorical_cols = ['gender', 'academic_level', 'internet_quality']\n",
                "label_encoders = {}\n",
                "\n",
                "for col in categorical_cols:\n",
                "    le = LabelEncoder()\n",
                "    df_processed[col] = le.fit_transform(df_processed[col].astype(str))\n",
                "    label_encoders[col] = le\n",
                "\n",
                "# Separate features and target\n",
                "X = df_processed.drop(columns=['target'])\n",
                "y = df_processed['target']\n",
                "\n",
                "feature_columns = X.columns.tolist()\n",
                "\n",
                "# Train/test split 80/20, stratified, random_state=42\n",
                "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)\n",
                "\n",
                "# StandardScale all numeric features\n",
                "scaler = StandardScaler()\n",
                "X_train_scaled = scaler.fit_transform(X_train)\n",
                "X_test_scaled = scaler.transform(X_test)\n",
                "\n",
                "# Save artifacts\n",
                "joblib.dump(scaler, 'scaler.pkl')\n",
                "joblib.dump(label_encoders, 'label_encoders.pkl')\n",
                "joblib.dump(feature_columns, 'feature_columns.pkl')\n",
                "\n",
                "print(\"Preprocessing complete. Artifacts saved.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. MODEL TRAINING & EVALUATION"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "models = {\n",
                "    \"Logistic Regression\": LogisticRegression(random_state=42, max_iter=1000),\n",
                "    \"Random Forest Classifier\": RandomForestClassifier(n_estimators=200, random_state=42),\n",
                "    \"Gradient Boosting Classifier\": GradientBoostingClassifier(n_estimators=200, random_state=42),\n",
                "    \"Perceptron\": Perceptron(random_state=42)\n",
                "}\n",
                "\n",
                "results = {}\n",
                "best_model = None\n",
                "best_f1 = -1\n",
                "best_model_name = \"\"\n",
                "\n",
                "labels = [\"Fail\", \"Pass\"]\n",
                "\n",
                "for name, model in models.items():\n",
                "    print(f\"--- Training {name} ---\")\n",
                "    model.fit(X_train_scaled, y_train)\n",
                "    y_pred = model.predict(X_test_scaled)\n",
                "    \n",
                "    acc = accuracy_score(y_test, y_pred)\n",
                "    f1 = f1_score(y_test, y_pred, average='weighted', pos_label=None) # pos_label=None for multiclass/weighted\n",
                "    results[name] = {'accuracy': acc, 'f1_score': f1}\n",
                "    \n",
                "    print(f\"Accuracy: {acc:.4f}\")\n",
                "    print(f\"Weighted F1: {f1:.4f}\")\n",
                "    print(\"Classification Report:\")\n",
                "    print(classification_report(y_test, y_pred, target_names=labels))\n",
                "    \n",
                "    # Confusion Matrix\n",
                "    cm = confusion_matrix(y_test, y_pred, labels=labels)\n",
                "    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)\n",
                "    disp.plot(cmap='Blues')\n",
                "    plt.title(f'{name} Confusion Matrix')\n",
                "    plt.savefig(f'plots/{name.replace(\" \", \"_\")}_confusion_matrix.png')\n",
                "    plt.show()\n",
                "    \n",
                "    if f1 > best_f1:\n",
                "        best_f1 = f1\n",
                "        best_model = model\n",
                "        best_model_name = name\n",
                "\n",
                "print(f\"\\nBest Model selected: {best_model_name} with Weighted F1: {best_f1:.4f}\")\n",
                "\n",
                "# Save the best model\n",
                "joblib.dump(best_model, 'model.pkl')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 5. FEATURE IMPORTANCE"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "plt.figure(figsize=(10, 8))\n",
                "\n",
                "if hasattr(best_model, 'feature_importances_'):\n",
                "    # Tree-based models\n",
                "    importances = best_model.feature_importances_\n",
                "    indices = np.argsort(importances)\n",
                "    plt.barh(range(len(indices)), importances[indices], align='center')\n",
                "    plt.yticks(range(len(indices)), [feature_columns[i] for i in indices])\n",
                "    plt.title(f'Feature Importances ({best_model_name})')\n",
                "elif hasattr(best_model, 'coef_'):\n",
                "    # Linear models\n",
                "    importances = np.abs(best_model.coef_[0])\n",
                "    indices = np.argsort(importances)\n",
                "    plt.barh(range(len(indices)), importances[indices], align='center')\n",
                "    plt.yticks(range(len(indices)), [feature_columns[i] for i in indices])\n",
                "    plt.title(f'Absolute Feature Importances ({best_model_name})')\n",
                "else:\n",
                "    # Fallback to permutation importance\n",
                "    from sklearn.inspection import permutation_importance\n",
                "    result = permutation_importance(best_model, X_test_scaled, y_test, n_repeats=10, random_state=42)\n",
                "    importances = result.importances_mean\n",
                "    indices = np.argsort(importances)\n",
                "    plt.barh(range(len(indices)), importances[indices], align='center')\n",
                "    plt.yticks(range(len(indices)), [feature_columns[i] for i in indices])\n",
                "    plt.title(f'Permutation Feature Importances ({best_model_name})')\n",
                "\n",
                "plt.xlabel('Importance')\n",
                "plt.ylabel('Feature')\n",
                "plt.tight_layout()\n",
                "plt.savefig('plots/feature_importance.png')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 6. METADATA"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "metadata = {\n",
                "    \"model_name\": best_model_name,\n",
                "    \"accuracy\": results[best_model_name]['accuracy'],\n",
                "    \"f1_score\": results[best_model_name]['f1_score'],\n",
                "    \"feature_columns\": feature_columns,\n",
                "    \"performance_classes\": [\"Fail\", \"Pass\"],\n",
                "    \"training_date\": datetime.now().isoformat(),\n",
                "    \"dataset_rows\": df.shape[0],\n",
                "    \"dataset_cols\": df.shape[1],\n",
                "    \"all_model_results\": results\n",
                "}\n",
                "\n",
                "with open('model_metadata.json', 'w') as f:\n",
                "    json.dump(metadata, f, indent=4)\n",
                "\n",
                "print(\"Metadata saved to model_metadata.json:\")\n",
                "print(json.dumps(metadata, indent=4))"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.8.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open("pipeline.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)

print("Created pipeline.ipynb")
