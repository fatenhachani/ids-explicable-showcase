"""Étape 3 : expliquer les décisions du détecteur avec SHAP.

Lancement :  python src/explain.py
Produit    :  models/explainer_reference.joblib   (repères du trafic normal, pour les phrases)
              reports/explications_exemples.json   (une alerte expliquée par famille)
              reports/analyse_bot.json             (pourquoi des flux normaux sont pris pour Bot)
              reports/figures/06_importance_globale.png
              reports/figures/07_beeswarm_<famille>.png
              reports/figures/08_alerte_<famille>.png
              reports/figures/09_bot_fausses_alertes.png

Idée de SHAP : pour UN flux, on part de la « réponse moyenne » du modèle, puis
chaque caractéristique ajoute ou retire des points pour chaque famille.
La somme des points donne exactement la décision du modèle.

À réutiliser dans l'application (étape 4) :
    from explain import IDSExplainer
    exp = IDSExplainer.load()
    resultat = exp.explain(un_dataframe_de_flux)[0]
    print(resultat["phrase"])
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from config import FIGURES_DIR, PROCESSED_DIR, RANDOM_STATE, ROOT
from features import PORT_CATEGORY_NAMES, add_derived

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
REFERENCE_PATH = MODELS_DIR / "explainer_reference.joblib"

# Noms lisibles des caractéristiques (les plus utiles ; les autres gardent leur nom d'origine).
# IAT = « Inter-Arrival Time » : temps entre deux paquets. Fwd = client → serveur, Bwd = retour.
FEATURE_FR = {
    "Destination Port": "le port de destination",
    "Flow Duration": "la durée du flux",
    "Total Fwd Packets": "le nombre de paquets envoyés",
    "Total Backward Packets": "le nombre de paquets reçus en réponse",
    "Total Length of Fwd Packets": "le volume envoyé",
    "Total Length of Bwd Packets": "le volume reçu en réponse",
    "Fwd Packet Length Max": "la taille du plus gros paquet envoyé",
    "Fwd Packet Length Min": "la taille du plus petit paquet envoyé",
    "Fwd Packet Length Mean": "la taille moyenne des paquets envoyés",
    "Fwd Packet Length Std": "la variation de taille des paquets envoyés",
    "Bwd Packet Length Max": "la taille du plus gros paquet reçu",
    "Bwd Packet Length Min": "la taille du plus petit paquet reçu",
    "Bwd Packet Length Mean": "la taille moyenne des paquets reçus",
    "Bwd Packet Length Std": "la variation de taille des paquets reçus",
    "Flow Bytes/s": "le débit (octets par seconde)",
    "Flow Packets/s": "le nombre de paquets par seconde",
    "Flow IAT Mean": "le temps moyen entre deux paquets",
    "Flow IAT Std": "la régularité du temps entre deux paquets",
    "Flow IAT Max": "la plus longue pause entre deux paquets",
    "Flow IAT Min": "la plus courte pause entre deux paquets",
    "Fwd IAT Total": "le temps total entre les paquets envoyés",
    "Fwd IAT Mean": "le temps moyen entre deux paquets envoyés",
    "Fwd IAT Std": "la régularité des envois",
    "Fwd IAT Max": "la plus longue pause entre deux envois",
    "Fwd IAT Min": "la plus courte pause entre deux envois",
    "Bwd IAT Total": "le temps total entre les paquets reçus",
    "Bwd IAT Mean": "le temps moyen entre deux réponses",
    "Bwd IAT Std": "la régularité des réponses",
    "Bwd IAT Max": "la plus longue pause entre deux réponses",
    "Bwd IAT Min": "la plus courte pause entre deux réponses",
    "Fwd PSH Flags": "le drapeau PSH du 1er paquet",
    "Fwd Header Length": "la taille totale des en-têtes envoyés",
    "Bwd Header Length": "la taille totale des en-têtes reçus",
    "Fwd Packets/s": "le nombre de paquets envoyés par seconde",
    "Bwd Packets/s": "le nombre de paquets reçus par seconde",
    "Min Packet Length": "la taille du plus petit paquet",
    "Max Packet Length": "la taille du plus gros paquet",
    "Packet Length Mean": "la taille moyenne des paquets",
    "Packet Length Std": "la variation de taille des paquets",
    "Packet Length Variance": "la variance de taille des paquets",
    # Attention : dans CIC-IDS2017, ces colonnes ne regardent que le 1er paquet du flux
    # et sont mal nommées (défaut de CICFlowMeter, voir docs/pcap_explication.md).
    # On donne ici ce qu'elles mesurent VRAIMENT.
    "FIN Flag Count": "le drapeau RST du 1er paquet (connexion coupée)",
    "SYN Flag Count": "le drapeau PSH du 1er paquet",
    "RST Flag Count": "le drapeau ECE du 1er paquet",
    "PSH Flag Count": "le drapeau SYN du 1er paquet (ouverture de connexion)",
    "ACK Flag Count": "le drapeau ACK du 1er paquet (accusé de réception)",
    "URG Flag Count": "le drapeau FIN du 1er paquet (fin de connexion)",
    "Down/Up Ratio": "le rapport reçu / envoyé",
    "Average Packet Size": "la taille moyenne d'un paquet",
    "Avg Fwd Segment Size": "la taille moyenne des segments envoyés",
    "Avg Bwd Segment Size": "la taille moyenne des segments reçus",
    "Subflow Fwd Bytes": "le volume envoyé par sous-flux",
    "Subflow Bwd Bytes": "le volume reçu par sous-flux",
    "Init_Win_bytes_forward": "la fenêtre TCP initiale du client",
    "Init_Win_bytes_backward": "la fenêtre TCP initiale du serveur",
    "act_data_pkt_fwd": "le nombre de paquets envoyés contenant des données",
    "min_seg_size_forward": "la taille minimale d'en-tête envoyé",
    "Active Mean": "la durée moyenne d'activité",
    "Active Std": "la variation des durées d'activité",
    "Active Max": "la plus longue période d'activité",
    "Active Min": "la plus courte période d'activité",
    "Idle Std": "la variation des durées d'inactivité",
    "Idle Mean": "la durée moyenne d'inactivité",
    "Idle Max": "la plus longue inactivité",
    "Idle Min": "la plus courte inactivité",
}

KNOWN_PORTS = {21: "FTP", 22: "SSH", 53: "DNS", 80: "web HTTP", 139: "partage Windows",
               443: "web HTTPS", 445: "partage Windows", 8080: "web alternatif"}

LEVEL_FR = {"très élevé": "très élevée", "élevé": "élevée", "bas": "basse",
            "très bas": "très basse", "inhabituel": "inhabituelle"}

QUANTILES = [0.05, 0.25, 0.50, 0.75, 0.95]


FEATURE_FR["Port Category"] = "le type de port de destination"


def fr_name(feature):
    return FEATURE_FR.get(feature, f"« {feature} »")


def format_value(feature, v):
    """Rend une valeur lisible : µs → ms/s, octets, port avec son service."""
    if feature == "Port Category":
        return PORT_CATEGORY_NAMES.get(int(v), str(v))
    if feature == "Destination Port":
        p = int(v)
        return f"{p} ({KNOWN_PORTS[p]})" if p in KNOWN_PORTS else str(p)
    if "IAT" in feature or feature == "Flow Duration" or feature.startswith(("Active", "Idle")):
        if abs(v) >= 1e6:
            return f"{v / 1e6:.2f} s".replace(".", ",")
        if abs(v) >= 1e3:
            return f"{v / 1e3:.1f} ms".replace(".", ",")
        return f"{v:.0f} µs"
    if float(v).is_integer():
        return f"{int(v):,}".replace(",", " ")
    return f"{v:,.1f}".replace(",", " ").replace(".", ",")


def describe_level(value, q):
    """Situe une valeur par rapport au trafic NORMAL (quantiles 5/25/50/75/95 %)."""
    q05, q25, q50, q75, q95 = q
    if q05 == q95:                     # caractéristique presque toujours identique
        return "habituel" if value == q50 else "inhabituel"
    if value > q95:
        return "très élevé"
    if value > q75:
        return "élevé"
    if value < q05:
        return "très bas"
    if value < q25:
        return "bas"
    return "habituel"


def build_reference(X_normal):
    """Repères du trafic normal (calculés sur l'ENTRAÎNEMENT) pour dire « plus que d'habitude »."""
    ref = {"quantiles": X_normal.quantile(QUANTILES).to_dict(), "common_ports": set()}
    if "Destination Port" in X_normal:
        ref["common_ports"] = set(X_normal["Destination Port"].value_counts().head(20).index)
    return ref


class IDSExplainer:
    """Le détecteur + son explicateur SHAP + les repères du trafic normal."""

    def __init__(self, bundle, reference):
        self.model = bundle["model"]
        self.classes = bundle["classes"]
        self.features = bundle["features"]
        self.reference = reference
        # Étape 6 : détecteur d'anomalies facultatif (Isolation Forest), pour l'inconnu
        self.anomaly = bundle.get("anomaly")
        self.name = bundle.get("name", "")
        self.explainer = shap.TreeExplainer(self.model)

    @classmethod
    def load(cls, path=None):
        bundle = joblib.load(path or MODELS_DIR / "best_model.joblib")
        reference = joblib.load(REFERENCE_PATH) if REFERENCE_PATH.exists() else None
        # Repères à recalculer si le modèle utilise de nouvelles caractéristiques (étape 6)
        if reference is None or not set(bundle["features"]) <= set(reference["quantiles"]):
            # Repères pour TOUTES les caractéristiques (port exact et catégorie compris) :
            # ils servent alors aussi bien à l'ancien modèle qu'au nouveau.
            train = add_derived(pd.read_parquet(PROCESSED_DIR / "train.parquet"), ["Port Category"])
            normal = train.loc[train["Family"] == "Normal"].drop(columns=["Label", "Family"])
            reference = build_reference(normal)
            joblib.dump(reference, REFERENCE_PATH)
        return cls(bundle, reference)

    def shap_values(self, X):
        """Tableau (flux, caractéristiques, familles) + valeur de départ par famille."""
        sv = self.explainer(X[self.features])
        values, base = sv.values, np.asarray(sv.base_values)
        if values.ndim == 2:      # modèle à 2 classes : SHAP ne donne que la classe 1
            values = np.stack([-values, values], axis=2)
            base = np.stack([-base, base], axis=1)
        return values, base

    def reasons(self, x_row, contrib, top=3):
        """Les `top` caractéristiques qui poussent le plus VERS la famille prédite."""
        order = np.argsort(-contrib)[:top]
        out = []
        for i in order:
            if contrib[i] <= 0:
                break
            f = self.features[i]
            v = float(x_row[f])
            q = [self.reference["quantiles"][f][k] for k in QUANTILES]
            level = describe_level(v, q)
            if f == "Destination Port":
                level = "habituel" if v in self.reference["common_ports"] else "inhabituel"
            if f == "Port Category":
                level = "catégorie"
            out.append({"feature": f, "nom": fr_name(f), "valeur": v,
                        "valeur_lisible": format_value(f, v), "niveau": level,
                        "valeur_normale_typique": format_value(f, q[2]),
                        "points_shap": round(float(contrib[i]), 3)})
        return out

    def sentence(self, family, confidence, reasons):
        conf = f"{confidence:.0%}".replace("%", " %")
        if family == "Normal":
            head = f"Rien à signaler : ce flux ressemble à du trafic normal (confiance {conf})."
        else:
            head = f"Alerte {family} (confiance {conf})."
        if not reasons:
            return head
        parts = []
        for r in reasons:
            if r["feature"] in ("Destination Port", "Port Category"):
                parts.append(f"{r['nom']} est {r['valeur_lisible']}")
            elif r["niveau"] == "habituel":
                parts.append(f"{r['nom']} vaut {r['valeur_lisible']}")
            else:
                # « valeur élevée » s'accorde toujours (féminin), quel que soit le nom
                parts.append(f"{r['nom']} a une valeur {LEVEL_FR[r['niveau']]} "
                             f"({r['valeur_lisible']}, contre {r['valeur_normale_typique']} "
                             f"pour un flux normal typique)")
        why = "Ce qui a le plus compté : " if family == "Normal" else "Pourquoi : "
        return head + " " + why + " ; ".join(parts) + "."

    def explain(self, X, top=3):
        """Une explication complète (famille, confiance, raisons, phrase) par flux."""
        X = X[self.features]
        proba = self.model.predict_proba(X)
        values, base = self.shap_values(X)
        results = []
        for n in range(len(X)):
            k = int(np.argmax(proba[n]))
            reasons = self.reasons(X.iloc[n], values[n, :, k], top)
            results.append({
                "famille_predite": self.classes[k],
                "confiance": round(float(proba[n, k]), 4),
                "raisons": reasons,
                "phrase": self.sentence(self.classes[k], float(proba[n, k]), reasons),
                "shap": values[n, :, k], "base": float(base[n, k]),
            })
        return results


# ----------------------------------------------------------------------------- figures

def plot_global_importance(exp, values, path, top=15):
    """Barres empilées : importance moyenne |SHAP| de chaque caractéristique, par famille."""
    imp = np.abs(values).mean(axis=0)                # (caractéristiques, familles)
    order = np.argsort(-imp.sum(1))[:top][::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    left = np.zeros(len(order))
    colors = plt.get_cmap("tab10").colors
    for k, c in enumerate(exp.classes):
        ax.barh(range(len(order)), imp[order, k], left=left, label=c, color=colors[k])
        left += imp[order, k]
    ax.set_yticks(range(len(order)), [exp.features[i] for i in order])
    ax.set_xlabel("Importance moyenne |SHAP| (points en moyenne, toutes familles)")
    ax.set_title(f"Les {top} caractéristiques qui comptent le plus pour le détecteur")
    ax.legend(title="Famille", loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return [(exp.features[i], round(float(imp[i].sum()), 3)) for i in order[::-1]]


def plot_beeswarm(exp, values, base, X, k, path):
    e = shap.Explanation(values[:, :, k], base[:, k], data=X.to_numpy(),
                         feature_names=exp.features)
    plt.figure()
    shap.plots.beeswarm(e, max_display=12, show=False)
    plt.title(f"Ce qui pousse vers « {exp.classes[k]} » (chaque point = un flux)")
    plt.gcf().set_size_inches(10, 6.5); plt.tight_layout()
    plt.savefig(path, dpi=120); plt.close("all")


def plot_waterfall(exp, result, x_row, path):
    k = exp.classes.index(result["famille_predite"])
    e = shap.Explanation(result["shap"], result["base"], data=x_row.to_numpy(),
                         feature_names=exp.features)
    plt.figure()
    shap.plots.waterfall(e, max_display=10, show=False)
    plt.title(f"Un flux expliqué : {exp.classes[k]} (confiance {result['confiance']:.1%})")
    plt.gcf().set_size_inches(10, 6); plt.tight_layout()
    plt.savefig(path, dpi=120); plt.close("all")


def plot_bot_comparison(exp, mean_fa, mean_true, path, top=8):
    order = np.argsort(-(mean_fa + mean_true))[:top][::-1]
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(y + 0.2, mean_true[order], 0.4, label="vrais Bot détectés", color="tab:pink")
    ax.barh(y - 0.2, mean_fa[order], 0.4, label="flux normaux pris pour Bot", color="tab:gray")
    ax.set_yticks(y, [exp.features[i] for i in order])
    ax.set_xlabel("Points SHAP moyens vers « Bot »")
    ax.set_title("Pourquoi des flux normaux sont pris pour des Bots ?\n"
                 "Mêmes raisons que pour les vrais Bots, surtout le port de destination")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def jsonable(result):
    return {k: v for k, v in result.items() if k not in ("shap", "base")}


# ----------------------------------------------------------------------------- main

def main():
    exp = IDSExplainer.load()
    F, bot = exp.features, exp.classes.index("Bot")

    # 1) Vue GLOBALE : sur un échantillon équilibré de la validation (500 flux par famille)
    val = add_derived(pd.read_parquet(PROCESSED_DIR / "val.parquet"), F)
    sample = val.groupby("Family", group_keys=False).apply(
        lambda d: d.sample(min(len(d), 500), random_state=RANDOM_STATE))
    Xs = sample[F]
    values, base = exp.shap_values(Xs)
    ranking = plot_global_importance(exp, values, FIGURES_DIR / "06_importance_globale.png")
    print("Top 10 global :", ranking[:10])
    for fam in ("Bot", "PortScan"):
        plot_beeswarm(exp, values, base, Xs, exp.classes.index(fam),
                      FIGURES_DIR / f"07_beeswarm_{fam}.png")

    # 2) Explications LOCALES : une vraie alerte bien détectée par famille, prise dans le test
    test = add_derived(pd.read_parquet(PROCESSED_DIR / "test.parquet"), F)
    pred = exp.model.predict(test[F])
    examples = {}
    for k, fam in enumerate(exp.classes):
        idx = np.flatnonzero((test["Family"].to_numpy() == fam) & (pred == k))
        row = test.iloc[[np.random.default_rng(RANDOM_STATE).choice(idx)]]
        res = exp.explain(row)[0]
        examples[fam] = jsonable(res)
        print(f"\n[{fam}] {res['phrase']}")
        if fam in ("PortScan", "Bot"):
            plot_waterfall(exp, res, row[F].iloc[0], FIGURES_DIR / f"08_alerte_{fam}.png")

    # 3) Le point faible : flux NORMAUX pris pour des Bots (fausses alertes)
    y = test["Family"].to_numpy()
    fa = test[(y == "Normal") & (pred == bot)]
    tb = test[(y == "Bot") & (pred == bot)]
    sv_fa = exp.shap_values(fa)[0][:, :, bot]
    sv_tb = exp.shap_values(tb)[0][:, :, bot]
    plot_bot_comparison(exp, sv_fa.mean(0), sv_tb.mean(0),
                        FIGURES_DIR / "09_bot_fausses_alertes.png")
    normal = test[y == "Normal"]
    on_8080 = normal["Destination Port"] == 8080
    bot_analysis = {
        "fausses_alertes_bot": int(len(fa)),
        "vrais_bot_detectes": int(len(tb)),
        "top_raisons_fausses_alertes": [(F[i], round(float(sv_fa.mean(0)[i]), 3))
                                        for i in np.argsort(-sv_fa.mean(0))[:5]],
        "top_raisons_vrais_bot": [(F[i], round(float(sv_tb.mean(0)[i]), 3))
                                  for i in np.argsort(-sv_tb.mean(0))[:5]],
        "part_port_8080_fausses_alertes": round(float((fa["Destination Port"] == 8080).mean()), 3),
        "part_port_8080_vrais_bot": round(float((tb["Destination Port"] == 8080).mean()), 3),
        "flux_normaux_vers_8080_dans_test": int(on_8080.sum()),
        "part_de_ces_flux_alertes_bot": round(float((pred[y == "Normal"][on_8080.to_numpy()] == bot).mean()), 3),
        "exemples_phrases": [r["phrase"] for r in exp.explain(fa.head(3))],
    }
    print("\nAnalyse Bot :", json.dumps(bot_analysis, indent=2, ensure_ascii=False))

    (REPORTS_DIR / "explications_exemples.json").write_text(
        json.dumps({"importance_globale_top15": ranking, "exemples": examples},
                   indent=2, ensure_ascii=False))
    (REPORTS_DIR / "analyse_bot.json").write_text(
        json.dumps(bot_analysis, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
