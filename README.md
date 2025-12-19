
# 🛡️ Cyber Threat Analyzer

> **Système de Détection d'Intrusion Réseau Nouvelle Génération**
> *Propulsé par le Data Mining & le Machine Learning*

---

## 📌 Description du Projet

Le **Cyber Threat Analyzer** est une application web de cybersécurité avancée conçue pour détecter, analyser et classifier les attaques réseaux en temps réel. En exploitant des algorithmes puissants de **Data Mining**, ce projet permet de distinguer le trafic normal des comportements malveillants, offrant une visualisation claire et des insights exploitables pour les analystes de sécurité.

Ce projet utilise le dataset de référence **NSL-KDD** pour entraîner des modèles capables d'identifier des menaces complexes telles que :
*   **DoS (Denial of Service)** : Attaques par déni de service.
*   **Probe** : Surveillance et scan de ports.
*   **U2R (User to Root)** : Élévation de privilèges illégale.
*   **R2L (Remote to Local)** : Accès distant non autorisé.

---

## 🚀 Fonctionnalités Clés

### 🎨 Interface Premium (UI/UX)
*   **Design Glassmorphism** : Une interface moderne, sombre et épurée avec des effets néons.
*   **Visualisation Interactive** : Graphiques dynamiques avec Plotly (Zoom, Survol, Filtres).
*   **Dashboard Temps Réel** : Simulation de monitoring réseau.

### 🧠 Algorithmes de Data Mining

#### 1. Apprentissage Non-Supervisé (Détection d'Anomalies)
*   **Isolation Forest** : Détecte les attaques "Zero-day" (inconnues) en isolant les outliers.
*   **K-Means Clustering** : Regroupe le trafic similaire pour identifier des modèles comportementaux.
*   **Association Rule Mining (Apriori)** : Découvre des règles cachées (ex: *"Si le protocole est TCP et le flag est SF, alors..."*).

#### 2. Apprentissage Supervisé (Classification)
*   **Random Forest** : Modèle d'ensemble robuste pour une classification précise des attaques (+98% d'exactitude).
*   **Decision Tree** : Arbre de décision pour des règles de classification interprétables.
*   **Feature Importance** : Analyse quelles caractéristiques (bytes, flags, duration) sont les plus critiques.

#### 3. Visualisation Avancée
*   **t-SNE & PCA** : Réduction de dimensionnalité pour visualiser des données complexes en 2D.

---

## 🛠️ Installation

### Prérequis
*   **Python 3.8+**
*   **pip** (Gestionnaire de paquets Python)

### 1. Cloner le Projet
```bash
git clone https://github.com/votre-username/Cyber-Threat-Analyzer.git
cd Cyber-Threat-Analyzer
```

### 2. Installer les Dépendances
Installez toutes les librairies nécessaires via le fichier `requirements.txt` :
```bash
pip install -r requirements.txt
```

### 3. Lancer l'Application
Démarrez le serveur Streamlit :
```bash
streamlit run app/dashboard.py
```

L'application s'ouvrira automatiquement dans votre navigateur à l'adresse : `http://localhost:8501`.

---

## 📂 Structure du Projet

```mermaid
graph TD;
    root[Cyber-Threat-Analyzer]
    app[app/]
    data[data/]
    src[src/]
    
    root --> app
    root --> data
    root --> src
    root --> req[requirements.txt]
    root --> readme[README.md]
    
    app --> dash[dashboard.py : Interface Principale]
    
    data --> train[KDDTrain+.txt : Dataset]
    
    src --> pre[preprocess.py : Nettoyage Données]
    src --> iso[isolation_forest.py : Anomalies]
    src --> km[kmeans.py : Clustering]
    src --> dt[decision_tree.py : Classification]
    src --> rf[random_forest.py : Classification Avancée]
    src --> min[mining.py : Règles d'Association]
    src --> viz[tsne.py / pca.py : Visualisation]
```

---

## 📖 Guide d'Utilisation

1.  **🏠 Home** : Vue d'ensemble et état du système.
2.  **🔍 Deep Data Exploration** : 
    *   *Dataset Overview* : Explorez les données brutes et les statistiques.
    *   *Visualization Lab* : Projetez les données en 2D avec t-SNE ou PCA.
    *   *Mining* : Générez des règles d'association avec l'algorithme Apriori.
3.  **🧠 Unsupervised Learning** : Lancez la détection d'anomalies (Isolation Forest) ou le clustering (K-Means) sans utiliser les étiquettes.
4.  **🤖 Supervised Learning** : Entraînez et testez les modèles de classification. Visualisez la Matrice de Confusion et l'Importance des Features.

---

## 🧪 Démo & Scénario de Test

### 🎥 Vidéo de Démonstration
[![Demo Video](assets/Screenshot%20from%202025-12-19%2023-42-52.png)](https://drive.google.com/file/d/1PNKQVYEJkZ7IlrQRe7zTGOrfVA7HWzHV/view?usp=sharing)
> *Cliquez sur l'image ci-dessus pour voir la vidéo de démonstration (Simulation).*

### 1. Dashboard Interactif (Streamlit)
Pour tester les capacités de **Data Mining** :
1.  Allez dans l'onglet **"🔍 Deep Data Exploration"**.
2.  Sous-onglet **"🔗 Association Rules"**.
3.  Réglez *Min Support* sur `0.05` et *Min Confidence* sur `0.8`.
4.  Cliquez sur **"Mine Rules"**.
    *   👉 *Résultat* : Le système affichera des règles logiques découvertes (ex: *Si Flag=SF et Service=HTTP → Trafic Normal*).

### 2. Visualisation (t-SNE)
1.  Sous-onglet **"📉 Dimensionality Reduction"**.
2.  Choisissez **"t-SNE (Detailed)"**.
3.  Cliquez sur **"Project Data"**.
    *   👉 *Résultat* : Une projection 2D montrant la séparation nette entre le trafic Normal (Cyan) et les Attaques (Rose/Violet).

---

## ♾️ MLOps Pipeline (MLflow)
Ce projet intègre un pipeline automatisé pour le suivi des expériences.

![MLflow UI](assets/Screenshot%20from%202025-12-19%2023-11-36.png)
![MLflow UI](assets/Screenshot%20from%202025-12-19%2023-11-43.png)
![MLflow UI](assets/Screenshot%20from%202025-12-19%2023-12-21.png)



### 1. Lancer le Pipeline
Exécutez le script suivant pour entraîner le modèle et logger les métriques :
```bash
python3 src/pipeline.py
```

**Exemple de sortie console :**
```text
🚀 Starting Run: 8ab2...
📂 Loading Data...
⚙️  Preprocessing...
🧠 Training Random Forest (n_est=50)...
📉 Evaluating...
   Accuracy: 0.9945
   F1-Score: 0.9942
📝 Logging to MLflow...
✅ Pipeline Completed Successfully.
```

### 2. Dashboard MLflow
Pour une analyse approfondie des modèles :
```bash
mlflow ui
```
Accédez à `http://localhost:5000`.

---

## 🌐 Déploiement

L'application est déployée sur render.com
**URL de Production** : `https://cyber-threat-analyzer.onrender.com/` 

---

---

## 📦 Dépendances Principales


*   `streamlit` : Framework Web
*   `pandas` : Manipulation de données
*   `scikit-learn` : Algorithmes ML (Isolation Forest, PCA, etc.)
*   `plotly` : Graphiques interactifs
*   `mlxtend` : Data Mining (Apriori)
*   `streamlit-lottie` : Animations

---

## 👨‍💻 Auteur

Développé par Chaden ben ammar.

---
*Stay Safe, Stay Secure.* 🔐
