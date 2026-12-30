import pandas as pd
import mlflow
import mlflow.sklearn

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Menentukan lokasi dataset
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "namadataset_preprocessing"

# 2. Membaca dataset hasil preprocessing
train_df = pd.read_csv(DATA_DIR / "iris_train.csv")
test_df = pd.read_csv(DATA_DIR / "iris_test.csv")

# 3. Memisahkan fitur dan target
X_train = train_df.drop(columns=["species"])
y_train = train_df["species"]

X_test = test_df.drop(columns=["species"])
y_test = test_df["species"]

# 4. Mengatur MLflow Tracking lokal
mlflow.set_tracking_uri(
    f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
)

mlflow.set_experiment("Iris_Classification")

# Mengaktifkan MLflow Autolog
mlflow.sklearn.autolog()


# 5. Melatih model dan mencatat eksperimen
with mlflow.start_run(run_name="RandomForest_Basic"):

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Prediksi
    y_pred = model.predict(X_test)

    # Evaluasi
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)


    print("Training berhasil!")
    print("Accuracy :", accuracy)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1 Score :", f1)