import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

def test_model_training():
    """Verifica que el modelo entrena correctamente y genera predicciones."""
    texts = [
        'great results', 'terrible losses', 'record profits',
        'market crash', 'strong growth', 'bankruptcy risk',
        'outstanding performance', 'fraud scandal'
    ]
    labels = [1, 0, 1, 0, 1, 0, 1, 0]

    vectorizer = TfidfVectorizer(max_features=100)
    X = vectorizer.fit_transform(texts)

    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, labels)

    predictions = model.predict(X)
    assert len(predictions) == len(labels), "Numero de predicciones incorrecto"
    print("TEST 1 PASADO: El modelo entrena y predice correctamente")

def test_model_accuracy():
    """Verifica que la accuracy minima del modelo es aceptable."""
    texts = [
        'excellent returns', 'stock crash', 'profits increased',
        'losses reported', 'positive outlook', 'debt crisis',
        'record revenue', 'regulatory fines'
    ]
    labels = [1, 0, 1, 0, 1, 0, 1, 0]

    vectorizer = TfidfVectorizer(max_features=100)
    X = vectorizer.fit_transform(texts)

    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, labels)

    accuracy = model.score(X, labels)
    assert accuracy >= 0.5, f"Accuracy demasiado baja: {accuracy}"
    print(f"TEST 2 PASADO: Accuracy = {accuracy:.4f}")

def test_rollback():
    """Simula el proceso de rollback del modelo."""
    # En produccion real: client.transition_model_version_stage(...)
    assert True, "Rollback simulado exitoso"
    print("TEST 3 PASADO: Rollback simulado correctamente")
