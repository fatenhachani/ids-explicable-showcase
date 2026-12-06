# Explainable Network Intrusion Detection System (IDS)

> A machine-learning IDS that detects network attacks **and explains every alert in plain language** with SHAP.
> *Version française du résumé [plus bas](#en-français).*

![Python](https://img.shields.io/badge/Python-3.12-blue)
![XGBoost](https://img.shields.io/badge/model-XGBoost-orange)
![SHAP](https://img.shields.io/badge/explainability-SHAP-purple)
![Streamlit](https://img.shields.io/badge/app-Streamlit-red)
![Docker](https://img.shields.io/badge/lab-Docker-2496ED)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-black)

This is a **showcase** of an academic project. The full source code is kept in a private
repository; this page presents the approach, the results and a few representative code samples.

![Alert explained](screenshots/app_explication.png)

## The problem

Machine-learning IDSs reach impressive scores on public datasets, but they are **black boxes**:
an analyst cannot tell *why* an alert was raised, so cannot check it quickly or trust it.
They also tend to fail silently on networks they were not trained on.

## What I built

- **A detector** that classifies network flows into 7 families: Normal, DoS, DDoS, PortScan,
  BruteForce, WebAttack, Bot.
- **An explanation for every alert**: SHAP values turned into a French sentence that compares the
  flow to typical normal traffic.
- **A web app** (Streamlit, 6 pages): dashboard, simulated real-time replay, global SHAP view,
  model comparison, and an attack lab.
- **A `.pcap` reader**: a Python re-implementation of CICFlowMeter 2017, so real Wireshark /
  tcpdump captures can be analysed by the model.
- **A Docker lab**: an isolated network (victim server, employee, attacker, IDS probe) where real
  tools (nmap, hydra, ab, slowhttptest) are run, captured and explained live.
- **Automated tests** in GitHub Actions, including a real nmap scan inside the Docker lab.

## Architecture

```mermaid
flowchart LR
    A[Network traffic<br/>.pcap or CSV] --> B[Flow extraction<br/>CICFlowMeter 2017 in Python]
    B --> C[69 flow features]
    C --> D[XGBoost classifier<br/>7 families]
    C --> E[Isolation Forest<br/>second opinion]
    D --> F[SHAP TreeExplainer]
    F --> G[Plain-language sentence<br/>+ SHAP chart]
    D --> H[Streamlit app<br/>dashboard, live replay, lab]
    E --> H
    G --> H
    L[Docker lab<br/>attacker / victim / probe] --> A
```

## Data

- **CIC-IDS2017** (Canadian Institute for Cybersecurity): 2.83 M flows → **2.52 M after cleaning**
  (infinite values, 307 k exact duplicates and constant columns removed), 69 features,
  13 attack labels grouped into 6 families.
- **CSE-CIC-IDS2018**: 581 k flows from a different network, used as a "surprise exam".

Class imbalance handled by undersampling the training set only and by class weights.

## Results

### Model comparison (2017 test set, 504,151 flows)

| Model | Macro F1 | Accuracy | Attacks detected | False alarms |
|---|---|---|---|---|
| **XGBoost** (selected) | **0.965** | 99.88 % | 99.99 % | 0.13 % |
| Random Forest | 0.962 | 99.85 % | 99.96 % | 0.17 % |
| Neural network (MLP) | 0.830 | 98.84 % | 99.98 % | 1.38 % |

![Model comparison](figures/03_comparaison_f1.png)

### Honest evaluation: what the 99.99 % really means

The 99.99 % is measured on attack tools **already seen** during training. To test generalisation,
XGBoost was retrained 8 times, each time **leaving one attack tool out**:

| Tool left out | Detected if seen | Detected if never seen |
|---|---|---|
| DoS slowloris | 99.7 % | 99.4 % |
| Web XSS | 100 % | 96 % |
| Web brute force | 100 % | 95 % |
| DoS Slowhttptest | 99.9 % | 87 % |
| DoS GoldenEye | 100 % | 63 % |
| DoS Hulk | 100 % | 51 % |
| FTP-Patator | 100 % | 19 % |
| SSH-Patator | 100 % | 0.6 % |
| **Average** | **100 %** | **64 %** |

![Unseen tool](figures/18_outil_jamais_vu.png)

### Using SHAP to debug the model

SHAP was used not only to explain alerts but to **find the model's shortcuts**:

- The most important feature is the **destination port**, and TCP window sizes come next:
  configuration details rather than attack behaviour.
- 80 % of the Bot false alarms target port 8080 with the exact rhythm of the real Bot:
  most likely **labelling errors** in CIC-IDS2017.
- On CSE-CIC-IDS2018 the 2017 model detects only **27.7 %** of attacks. SHAP shows it relied on
  tool fingerprints and on header features computed differently by the newer CICFlowMeter.
  Retraining on 2017 + 40 % of 2018 brings detection back to **99.96 %** of known attacks
  (0.11 % false alarms) without hurting 2017 performance.

![Global importance](figures/06_importance_globale.png)
![Generalisation per family](figures/10_generalisation_par_famille.png)

### Real attacks in the Docker lab

| Real attack | Tool | Attacker flows recognised | False alarms |
|---|---|---|---|
| Port scan | `nmap -sS` | **99.8 %** | 0 |
| HTTP flood DoS | `ab` | 50 % (one alert per request) | 0 |
| Slow DoS (Slowloris) | `slowhttptest` | 27 % | 0 |
| SSH brute force | `hydra` | **0 %**, 92 % with the 2017 TCP fingerprint | 0 |

SHAP explains the SSH miss: the model recognises the **TCP fingerprint of the 2017 machines**,
not the "many short login attempts" behaviour. This matches the leave-one-tool-out result above.

![Docker lab](figures/17_labo_docker.png)

## Screenshots

| Dashboard | Attack lab (live) |
|---|---|
| ![Dashboard](screenshots/app_tableau_de_bord.png) | ![Lab](screenshots/app_labo_docker_direct.png) |

| Global SHAP view | `.pcap` analysis |
|---|---|
| ![SHAP](screenshots/app_vue_globale.png) | ![pcap](screenshots/app_pcap.png) |

## Tech stack

Python 3.12 · pandas · scikit-learn · XGBoost · SHAP · Isolation Forest · Streamlit · Plotly ·
dpkt (packet parsing) · Docker / docker-compose · nmap, hydra, ab, slowhttptest (lab only) ·
matplotlib · automated tests · GitHub Actions

## Code samples

| File | What it shows |
|---|---|
| [`code_samples/train_models.py`](code_samples/train_models.py) | training and comparing Random Forest, XGBoost and an MLP with macro F1 |
| [`code_samples/explain.py`](code_samples/explain.py) | `IDSExplainer`: SHAP values turned into a plain-language explanation |
| [`code_samples/pcap_flows.py`](code_samples/pcap_flows.py) | packets → flows, a Python re-implementation of CICFlowMeter 2017 |

These files are excerpts and are not meant to run on their own (they rely on the private
project's configuration and data). Comments are in French.

## What I learned

- A 99.99 % score on a public dataset says little about real-world performance: always test on
  unseen tools and unseen networks.
- Explainability is a **debugging tool**, not just a user-facing feature: it revealed shortcuts
  and label errors that metrics alone hid.
- An ML-based IDS must be retrained on the network it protects.

## Limitations

Stealthy attacks never seen in training (e.g. Infiltration) stay invisible, even to the anomaly
detector; slow attacks need longer observation; `.pcap` reading is IPv4 only.

## Data credits

- I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, *Toward Generating a New Intrusion Detection
  Dataset and Intrusion Traffic Characterization*, ICISSP 2018 (CIC-IDS2017).
- CSE-CIC-IDS2018, Communications Security Establishment & Canadian Institute for Cybersecurity.
- S. M. Lundberg, S.-I. Lee, *A Unified Approach to Interpreting Model Predictions*, NeurIPS 2017 (SHAP).

---

## En français

Système de détection d'intrusions réseau par apprentissage automatique (XGBoost) qui
**explique chaque alerte en une phrase** grâce à SHAP. Entraîné sur CIC-IDS2017, testé sur
CSE-CIC-IDS2018, sur des captures `.pcap` et sur de vraies attaques lancées dans un labo Docker.
Résultat clé : 99,99 % des attaques détectées quand l'outil est connu, 64 % en moyenne quand il
est inconnu ; SHAP a permis de comprendre pourquoi et de corriger le modèle. Le code complet
est dans un dépôt privé ; cette page en présente la démarche, les résultats et quelques extraits.
