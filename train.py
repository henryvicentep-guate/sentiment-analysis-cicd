import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import pandas as pd
import joblib
import os

# Dataset simulado de sentimientos financieros
data = {
    'tweets': [
        'The company results are excellent this quarter',
        'Stock prices dropped dramatically today',
        'Record profits announced by the bank',
        'Investors are concerned about the losses',
        'Strong growth in the financial sector',
        'Market crash fears growing among analysts',
        'Outstanding performance from the investment fund',
        'Bankruptcy risk increasing for the firm',
        'Revenue surpassed all expectations this year',
        'Debt levels are dangerously high',
        'Great returns on investment reported',
        'Economic crisis affecting all sectors',
        'Positive outlook for next fiscal year',
        'Shares plummeted after poor earnings report',
        'Customers satisfied with banking services',
        'Fraud scandal rocks the financial institution',
        'Dividend increase announced for shareholders',
        'Regulatory fines hurt quarterly results',
        'Merger creates value for both companies',
        'CEO resignation causes market uncertainty',
    ],
    'labels': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

# Preprocesamiento
vectorizer = TfidfVectorizer(max_features=1000)
X = vectorizer.fit_transform(df['tweets'])
y = df['labels']

# Division train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Configurar MLflow
mlflow.set_experiment("sentiment_classification")

with mlflow.start_run(run_name="RandomForest_v1"):
    # Hiperparámetros
    n_estimators = 100
    max_depth = 10

    # Entrenamiento
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Métricas
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)

    # Registrar en MLflow
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("auc_roc", auc)
    mlflow.log_metric("f1_score", f1)

    # Guardar modelo
    mlflow.sklearn.log_model(
        model, "sentiment_model",
        registered_model_name="SentimentClassifier"
    )

    # Guardar vectorizador
    joblib.dump(vectorizer, "vectorizer.joblib")
    mlflow.log_artifact("vectorizer.joblib")

    print(f"=== RESULTADOS DEL ENTRENAMIENTO ===")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"AUC-ROC  : {auc:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print(f"Modelo registrado como: SentimentClassifier v1")
