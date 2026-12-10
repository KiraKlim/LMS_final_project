"""Блок 3: Обучение моделей, эксперименты и выбор финальной модели."""
import time
import joblib
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, roc_auc_score, f1_score
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

DB_URL = "postgresql+psycopg2://drone_user:drone_password@localhost:5433/drone_db"
engine = create_engine(DB_URL, connect_args={'client_encoding': 'utf8'})


def load_data():
    logger.info("Загрузка данных из Enriched Layer...")
    df = pd.read_sql("SELECT * FROM enriched_layer.training_data", engine)

    # PostgreSQL возвращает массивы как списки, превращаем их в numpy массивы
    X_mean = np.vstack(df['mfcc_mean'].apply(np.array))
    X_std = np.vstack(df['mfcc_std'].apply(np.array))
    X_other = df[['spectral_centroid', 'spectral_rolloff', 'zcr', 'rms']].values

    # Итоговая матрица признаков (20+20+4 = 44 признака)
    X = np.hstack([X_mean, X_std, X_other])
    y = df['is_drone'].astype(int).values

    return X, y


def evaluate_model(model_name, model, X_test, y_test):
    """Оценка модели и вывод метрик."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

    report = classification_report(y_test, y_pred, target_names=["no_drone", "drone"], output_dict=True)
    f1 = report['macro avg']['f1-score']
    auc = roc_auc_score(y_test, y_prob)

    logger.info(f"\n--- {model_name} ---")
    logger.info(f"Macro F1: {f1:.4f} | ROC-AUC: {auc:.4f} | Recall (drone): {report['drone']['recall']:.4f}")
    return f1, auc


def main():
    X, y = load_data()
    logger.info(f"Данные загружены: X={X.shape}, y={y.shape} (Дронов: {sum(y)}, Фонов: {len(y) - sum(y)})")

    # Разделение на Train/Test (стратифицированно)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Масштабирование (критично для LogReg и MLP)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # ==========================================
    # 3.1 BASELINE MODEL (Логистическая регрессия)
    # ==========================================
    logger.info("\nОбучение Baseline (LogisticRegression)...")
    t0 = time.time()
    baseline = LogisticRegression(class_weight='balanced', max_iter=1000, n_jobs=-1)
    baseline.fit(X_train_sc, y_train)
    evaluate_model("Baseline (LogReg)", baseline, X_test_sc, y_test)
    logger.info(f"Время: {time.time() - t0:.1f} сек")

    # ==========================================
    # 3.2 ЭКСПЕРИМЕНТЫ С АЛГОРИТМАМИ
    # ==========================================

    # 1. Random Forest
    logger.info("\nОбучение Random Forest (на подвыборке для скорости)...")
    # Берем 30% трейна, чтобы RF не учился 2 часа
    idx = np.random.choice(len(X_train), int(len(X_train) * 0.3), replace=False)
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, class_weight='balanced', n_jobs=-1, random_state=42)
    rf.fit(X_train[idx], y_train[idx])  # RF не требует масштабирования
    evaluate_model("Random Forest", rf, X_test, y_test)
    logger.info(f"Время: {time.time() - t0:.1f} сек")

    # 2. HistGradientBoosting (Аналог LightGBM от scikit-learn, очень быстрый)
    logger.info("\nОбучение HistGradientBoosting...")
    t0 = time.time()
    hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=42)
    hgb.fit(X_train, y_train)
    evaluate_model("HistGradientBoosting", hgb, X_test, y_test)
    logger.info(f"Время: {time.time() - t0:.1f} сек")

    # 3. MLP (Нейросеть)
    logger.info("\nОбучение MLP (Neural Network)...")
    t0 = time.time()
    # Два скрытых слоя
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=50, early_stopping=True, random_state=42)
    mlp.fit(X_train_sc, y_train)
    evaluate_model("MLP (Neural Net)", mlp, X_test_sc, y_test)
    logger.info(f"Время: {time.time() - t0:.1f} сек")

    # ==========================================
    # 3.2 ПОДБОР ГИПЕРПАРАМЕТРОВ (на примере HGB)
    # ==========================================
    logger.info("\nПодбор гиперпараметров для HistGradientBoosting (RandomizedSearchCV)...")
    # Ищем по сетке параметров, 3-fold CV, 5 итераций (чтобы быстро)
    param_dist = {
        'learning_rate': [0.01, 0.1, 0.2],
        'max_iter': [100, 200, 300],
        'max_depth': [None, 10, 20]
    }
    # Берем кусочек данных для CV, чтобы не ждать вечность
    search_idx = np.random.choice(len(X_train), 20000, replace=False)

    search = RandomizedSearchCV(
        HistGradientBoostingClassifier(random_state=42),
        param_distributions=param_dist,
        n_iter=5, cv=3, scoring='f1', n_jobs=-1, random_state=42
    )
    search.fit(X_train[search_idx], y_train[search_idx])

    best_hgb = search.best_estimator_
    logger.info(f"Лучшие параметры: {search.best_params_}")
    logger.info("Переобучение лучшей модели на всех данных...")
    best_hgb.fit(X_train, y_train)
    evaluate_model("Best HistGradientBoosting", best_hgb, X_test, y_test)

    # ==========================================
    # 3.3 СОХРАНЕНИЕ ФИНАЛЬНОЙ МОДЕЛИ
    # ==========================================
    logger.info("\nСохранение артефактов...")
    # Предположим, лучшей оказалась HGB или LogReg.
    # (Если LogReg лучше по F1, сохраняйте её, тут для примера сохраняем HGB, так как она обычно быстрее и точнее на аудио)
    final_model = best_hgb

    from src.config import PROJECT_ROOT

    joblib.dump(final_model, PROJECT_ROOT / "best_model.joblib")
    joblib.dump(scaler, PROJECT_ROOT / "scaler.joblib")
    logger.info("Модели сохранены в корень проекта (best_model.joblib)")


if __name__ == "__main__":
    main()