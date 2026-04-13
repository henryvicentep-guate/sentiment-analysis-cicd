import mlflow
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

ACCURACY_THRESHOLD = 0.75

def monitor_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)

    with mlflow.start_run(run_name="monitoring_check"):
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("auc_roc", auc)
        mlflow.log_metric("f1_score", f1)

    print(f"=== MONITORIZACIÓN DEL MODELO ===")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"AUC-ROC  : {auc:.4f}")
    print(f"F1-Score : {f1:.4f}")

    if accuracy < ACCURACY_THRESHOLD:
        print(f"ALERTA: Accuracy {accuracy:.4f} por debajo del umbral {ACCURACY_THRESHOLD}")
    else:
        print(f"OK: El modelo rinde por encima del umbral ({ACCURACY_THRESHOLD})")

    return {"accuracy": accuracy, "auc_roc": auc, "f1_score": f1}
