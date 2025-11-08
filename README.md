# Mini-Projet : Moteur de Recherche d'Images (CBIR)


Ce projet est une application web construite avec Streamlit qui permet d'indexer une base de 1000 images et d'effectuer des recherches par le contenu. L'application permet de tester dynamiquement l'impact de 3 espaces de couleur (RGB, HSV, Lab), 3 tailles d'histogramme (8, 16, 32 bins) et 4 mesures de distance (Intersection, Chi², Euclidienne, Corrélation).


### Test de Recherche "Interne" (Succès)
Le système est très performant pour retrouver des images de sa propre base.

![alt text](screen/image1.png)


![alt text](screen/image2.png)

### Test de Recherche "Externe" (Échec)
Le système échoue à "généraliser". Lorsqu'on lui donne une image "étrangère" (d'Internet), il ne peut pas la faire correspondre à la base, même avec des paramètres avancés (`HSV`, `Chi²`).

C'est la preuve du "fossé sémantique" et du "fossé de style" : le système ne comprend pas le *concept* de "dinosaure" et est perdu par la différence de lumière et d'appareil photo.
![alt text](screen/image3.png)

![alt text](screen/image.png)
---

## 🚀 Comment l'utiliser

Ce projet est séparé en deux parties :

1.  `index.py` : Le script qui analyse le dataset et crée les 9 fichiers d'index JSON.
2.  `app.py` : L'application Streamlit qui utilise ces index pour la recherche.

### Instructions

1.  **Cloner le dépôt :**
    ```bash
    git clone [https://github.com/TON_NOM/Projet-CBIR-Streamlit.git](https://github.com/TON_NOM/Projet-CBIR-Streamlit.git)
    cd Projet-CBIR-Streamlit
    ```

2.  **Installer les dépendances :**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Télécharger le Dataset :**
    Le dataset Corel-1000 (140Mo) n'est pas inclus. Vous pouvez le télécharger ici : [Lien vers le dataset Kaggle](https://www.kaggle.com/datasets/amirhosseinroodaki/corel-1k-corel-5k-and-corel-10k-datasets)

    Décompressez-le et placez le dossier `Corel-1K` (ou renommez-le `dataset`) à la racine du projet.

4.  **Lancer l'indexation (Une seule fois) :**
    Ce script va créer les 9 fichiers `.json` (cela peut prendre quelques minutes).
    ```bash
    python index.py
    ```

5.  **Lancer l'application :**
    ```bash
    streamlit run cbir.py
    ```

---

## 🔬 Fichiers du Projet

* `app.py`: L'application Streamlit principale (Tâches 9-12).
* `index.py`: Le script d'indexation (Phase 1).
* `requirements.txt`: Les bibliothèques Python nécessaires.
* `DouaeBenachour_MiniProjet_CBIR.pdf`: Le rapport d'analyse complet.
* `.gitignore`: Fichier pour ignorer le dataset et les `.json` générés.