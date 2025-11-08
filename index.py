# Fichier: index.py
# (C'est le script qu'on lance une seule fois pour créer les 9 fichiers JSON)

import cv2
import numpy as np
import os
import json
from tqdm import tqdm # Pour avoir une belle barre de progression

# --- Mes Constantes ---

# On met toutes les images à la même taille (carré 256)
RESIZE_DIM = (256, 256) 
# Le dossier où se trouve mon dataset (avec les 10 sous-dossiers)
DATASET_PATH = "dataset" 
# Les 3 tailles de bins qu'on doit tester
BINS_TO_PROCESS = [8, 16, 32] 
# Les 3 espaces de couleur à tester 
COLOR_SPACES_TO_PROCESS = ['RGB', 'HSV', 'Lab'] 

# --- Fonction de Prétraitement ---

def load_and_preprocess_image(image_path, target_space):
    """
    Cette fonction charge une image, la redimensionne, et la convertit
    dans le bon espace de couleur (RGB, HSV, ou Lab).
    """
    # On lit l'image depuis son chemin
    image = cv2.imread(image_path)
    
    # Petite vérification au cas où l'image est corrompue
    if image is None:
        print(f"Erreur : impossible de charger l'image {image_path}.")
        return None
    else:
         # 1. On la redimensionne (taille fixe)
         image_resized = cv2.resize(image, RESIZE_DIM)
         
         # 2. On la convertit dans l'espace couleur demandé
         if target_space == 'RGB':
             image_converted = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
         elif target_space == 'HSV':
             image_converted = cv2.cvtColor(image_resized, cv2.COLOR_BGR2HSV)
         elif target_space == 'Lab':
             image_converted = cv2.cvtColor(image_resized, cv2.COLOR_BGR2Lab)
             
         return image_converted
    
# --- Fonction de Calcul d'Histobine ---

def calculate_histobine(image, bins):
    """
    La fonction la plus importante. Elle calcule le descripteur (l'histobine)
    pour une image donnée et avec un nombre de bins donné.
    """
    # Notre vecteur final (ex: 8*3=24, 16*3=48, ou 32*3=96 valeurs)
    histobine = []
    
    # On sépare les 3 canaux (R,G,B ou H,S,V ou L,a,b)
    channels = cv2.split(image)
    
    # On boucle sur les 3 canaux
    for channel in channels:
        # On calcule l'histogramme 1D pour ce canal, avec le bon nombre de bins
        hist = cv2.calcHist([channel], [0], None, [bins], [0, 256])
        # On ajoute les valeurs (ex: 16) au vecteur final
        histobine.extend(hist.flatten())
        
    # On convertit notre liste en array NumPy pour la normalisation
    histobine_np = np.array(histobine, dtype=np.float32)
    

    # On normalise le VECTEUR ENTIER (ex: 48) pour que la somme = 1 (L1)
    # C'est pour que nos scores de similarité soient corrects (entre 0 et 1).
    cv2.normalize(histobine_np, histobine_np, norm_type=cv2.NORM_L1)
    
    # On retourne une liste Python normale, c'est mieux pour le JSON
    return histobine_np.tolist()


# --- SCRIPT PRINCIPAL : L'INDEXATION ---

print("Début de l'indexation pour toutes les 9 combinaisons...")

# D'abord, on liste TOUTES les images (on le fait une seule fois)
image_paths = []
for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        # On vérifie que c'est bien une image
        if file.endswith(('.jpg', '.jpeg', '.png')):
            # On ajoute le chemin complet (ex: "dataset/dinosaures/img.jpg")
            image_paths.append(os.path.join(root, file))
            
print(f"{len(image_paths)} images trouvées. On commence le travail.")

# Boucle principale 1 : pour chaque espace couleur
for space in COLOR_SPACES_TO_PROCESS:
    # Boucle principale 2 : pour chaque taille de bin
    for bin_count in BINS_TO_PROCESS:
        
        # On crée le nom de fichier dynamique (ex: "descriptors_HSV_16.json")
        DESCRIPTORS_FILE = f"descriptors_{space}_{bin_count}.json"
        # On crée un dictionnaire vide pour CETTE combinaison
        descriptors = {} 
        
        print(f"\n--- Traitement pour {space} avec {bin_count} bins ---")

        # On boucle sur les 1000 images (avec la barre de progression tqdm)
        for image_path in tqdm(image_paths, desc=f"Indexation ({space}/{bin_count})"):
            
            # 1. On charge et on convertit l'image 
            image = load_and_preprocess_image(image_path, space)
            
            if image is not None:
                # 2. On calcule l'histobine
                histobine = calculate_histobine(image, bin_count)
                # 3. On crée la clé "propre" (ex: "dinosaures/img.jpg")
                key = os.path.relpath(image_path, DATASET_PATH)
                # 4. On stocke le descripteur dans le dictionnaire
                descriptors[key] = histobine
    
        # 5. Quand la boucle des 1000 images est finie, on sauvegarde
        print(f"Indexation {space}/{bin_count} terminée. {len(descriptors)} images traitées.")
        print(f"Sauvegarde dans {DESCRIPTORS_FILE}...")
        with open(DESCRIPTORS_FILE, 'w') as f:
            json.dump(descriptors, f, indent=2)

print("\n--- C'est bon, toutes les indexations (9) sont terminées ! ---")