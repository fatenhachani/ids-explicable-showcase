"""Étape 2 : entraîner et comparer trois modèles de détection.

Lancement :  python src/train_models.py
Produit    :  models/best_model.joblib (+ métadonnées)
              reports/model_comparison.json
              reports/figures/03_comparaison_f1.png
              reports/figures/04_confusion_<modele>.png

Règle d'or : on CHOISIT le modèle sur le jeu de validation, puis on mesure
le score final UNE seule fois sur le jeu de test (jamais vu pendant le choix).
"""
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, f1_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from config import FIGURES_DIR, PROCESSED_DIR, RANDOM_STATE, ROOT

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
CLASSES = ["Normal", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot"]


def load_split(name):
    df = pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")
    X = df.drop(columns=["Label", "Family"])
    return X, df["Family"]


def signed_log(x):
    """Écrase les très grandes valeurs (ex. 120 000 000 µs) pour le réseau de
    neurones, qui apprend mal quand les nombres ont des échelles très différentes.
    Fonction nommée (pas de lambda) pour que le modèle puisse être sauvegardé."""
    return np.sign(x) * np.log1p(np.abs(x))


def build_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(
            n_estimators=400, learning_rate=0.1, max_depth=8, tree_method="hist",
            n_jobs=-1, random_state=RANDOM_STATE, early_stopping_rounds=20,
            eval_metric="mlogloss"),
        "ReseauNeurones": make_pipeline(
            FunctionTransformer(signed_log),
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), batch_size=512,
                          max_iter=60, early_stopping=True, n_iter_no_change=5,
                          random_state=RANDOM_STATE)),
    }


def fit(name, model, X, y, w, X_val, y_val):
    if name == "XGBoost":
        model.fit(X, y, sample_weight=w, eval_set=[(X_val, y_val)], verbose=False)
    elif name == "ReseauNeurones":
        model.fit(X, y, mlpclassifier__sample_weight=w)
    else:
        model.fit(X, y, sample_weight=w)
    return model


def evaluate(model, X, y_true):
    t = time.perf_counter()
    y_pred = model.predict(X)
    secs = time.perf_counter() - t
    rep = classification_report(y_true, y_pred, labels=range(len(CLASSES)),
                                target_names=CLASSES, output_dict=True, zero_division=0)
    return y_pred, {
        "macro_f1": rep["macro avg"]["f1-score"],
        "accuracy": rep["accuracy"],
        # Rappel « attaque vs normal » : part des attaques détectées, toutes familles
        "attack_recall": float(np.mean(y_pred[y_true != 0] != 0)),
        # Fausses alertes : part du trafic normal pris pour une attaque
        "false_alarm_rate": float(np.mean(y_pred[y_true == 0] != 0)),
        "per_class": {c: {k: round(rep[c][k], 4) for k in ("precision", "recall", "f1-score")}
                      for c in CLASSES},
        "predict_us_per_flow": round(secs / len(X) * 1e6, 2),
    }


def plot_confusion(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)), normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(
        ax=ax, cmap="Blues", values_format=".3f", colorbar=False)
    ax.set_title(title + "\n(chaque ligne = 100 % des flux de la vraie classe)")
    ax.set_xlabel("Classe prédite"); ax.set_ylabel("Vraie classe")
    plt.xticks(rotation=45, ha="right"); fig.tight_layout()
    fig.savefig(path, dpi=120); plt.close(fig)


def plot_f1(results, path):
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.27
    x = np.arange(len(CLASSES))
    for i, (name, r) in enumerate(results.items()):
        ax.bar(x + (i - 1) * width, [r["val"]["per_class"][c]["f1-score"] for c in CLASSES],
               width, label=f'{name} (F1 macro {r["val"]["macro_f1"]:.3f})')
    ax.set_xticks(x, CLASSES); ax.set_ylim(0, 1.05); ax.set_ylabel("F1 (validation)")
    ax.set_title("F1 par famille d'attaque, jeu de validation"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    to_id = {c: i for i, c in enumerate(CLASSES)}   # ordre fixe : 0 = Normal
    X_tr, y_tr = load_split("train"); X_val, y_val = load_split("val")
    X_te, y_te = load_split("test")
    y_tr, y_val, y_te = (y.map(to_id).to_numpy() for y in (y_tr, y_val, y_te))
    features = list(X_tr.columns)

    # Poids de classes : une erreur sur un Bot (1 364 exemples) coûte autant
    # qu'une erreur sur 147 flux normaux (200 000 exemples).
    w = compute_sample_weight("balanced", y_tr)

    results, fitted = {}, {}
    for name, model in build_models().items():
        print(f"\n=== {name} ===")
        t = time.perf_counter()
        fitted[name] = fit(name, model, X_tr, y_tr, w, X_val, y_val)
        train_s = time.perf_counter() - t
        y_pred, metrics = evaluate(model, X_val, y_val)
        results[name] = {"train_seconds": round(train_s, 1), "val": metrics}
        print(f"  entraînement {train_s:.0f} s | F1 macro val = {metrics['macro_f1']:.4f}"
              f" | attaques détectées {metrics['attack_recall']:.4%}"
              f" | fausses alertes {metrics['false_alarm_rate']:.4%}")
        plot_confusion(y_val, y_pred, f"{name}, validation",
                       FIGURES_DIR / f"04_confusion_{name}.png")

    # Choix sur la VALIDATION uniquement, critère : F1 macro
    # (moyenne des F1 de chaque famille : les petites classes comptent autant que les grandes)
    best = max(results, key=lambda n: results[n]["val"]["macro_f1"])
    print(f"\nMeilleur modèle (validation) : {best}")

    # Évaluation finale, une seule fois, sur le test, pour TOUS les modèles
    # (pour le rapport) ; le choix est déjà fait, le test ne le change pas.
    for name, model in fitted.items():
        y_pred, metrics = evaluate(model, X_te, y_te)
        results[name]["test"] = metrics
        if name == best:
            plot_confusion(y_te, y_pred, f"{name} (retenu), TEST",
                           FIGURES_DIR / "05_confusion_test_meilleur.png")

    plot_f1(results, FIGURES_DIR / "03_comparaison_f1.png")
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": fitted[best], "name": best, "classes": CLASSES,
                 "features": features}, MODELS_DIR / "best_model.joblib", compress=3)
    out = {"selection_metric": "macro_f1 (validation)", "best_model": best,
           "results": results}
    (REPORTS_DIR / "model_comparison.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({n: {s: round(r[s]["macro_f1"], 4) for s in ("val", "test")}
                      for n, r in results.items()}, indent=2))


if __name__ == "__main__":
    main()
