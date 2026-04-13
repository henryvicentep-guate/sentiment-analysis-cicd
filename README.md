# Sentiment Analysis CI/CD Pipeline

Actividad 2 - IA Aplicada a Procesos de Clientes  
Máster en IA Aplicada a Banca - UNIR  
Autor: Henry

## Descripción
Pipeline de CI/CD para un modelo de clasificación de sentimientos financieros.

## Estructura
```
├── train.py              # Entrenamiento del modelo
├── monitor.py            # Monitorización de métricas
├── requirements.txt      # Dependencias
├── tests/
│   └── test_pipeline.py  # Pruebas unitarias
└── .github/
    └── workflows/
        └── ml_pipeline.yml  # Pipeline GitHub Actions
```

## Stack tecnológico
- Python 3.10
- scikit-learn (RandomForestClassifier + TF-IDF)
- MLflow (tracking y versiones)
- GitHub Actions (CI/CD)
- Google Colab + Google Drive
