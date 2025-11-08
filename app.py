import streamlit as st
import cv2
import numpy as np
import json
import os
from PIL import Image

# --- Configuration de la page (DOIT être en premier) ---
st.set_page_config(
    page_title="Recherche d'Images CBIR",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Style CSS personnalisé ---
st.markdown("""
    <style>
    /* Fond dégradé */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Carte pour l'image requête */
    .query-card {
        background: rgba(255, 255, 255, 0.95);
        padding: 25px;
        border-radius: 20px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(10px);
        margin: 20px 0;
    }
    
    /* Titre principal */
    .main-title {
        font-size: 3.5rem;
        font-weight: 800;
        text-align: center;
        background: linear-gradient(120deg, #ffffff, #e0e7ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 10px;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .subtitle {
        text-align: center;
        color: #e0e7ff;
        font-size: 1.2rem;
        margin-bottom: 30px;
    }
    
    /* Sidebar personnalisée */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2d3748 0%, #1a202c 100%);
    }
    
    .css-1d391kg h2, [data-testid="stSidebar"] h2 {
        color: #fff;
        font-weight: 700;
    }
    
    /* Boutons et widgets */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 12px 24px;
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 16px rgba(102, 126, 234, 0.4);
    }
    
    /* Cartes de résultats */
    .result-card {
        background: white;
        border-radius: 15px;
        padding: 15px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
        transition: all 0.3s;
        margin: 10px 0;
    }
    
    .result-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.15);
    }
    
    /* Badge de score */
    .score-badge {
        display: inline-block;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
        margin-top: 8px;
    }
    
    /* Upload zone */
    .uploadedFile {
        background: rgba(255, 255, 255, 0.1);
        border: 2px dashed #667eea;
        border-radius: 15px;
        padding: 20px;
    }
    
    /* Statistiques */
    .stat-box {
        background: rgba(255, 255, 255, 0.95);
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
    }
    
    .stat-number {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .stat-label {
        color: #666;
        font-size: 0.9rem;
        margin-top: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# --- Constantes ---
RESIZE_DIM = (256, 256)
DATASET_PATH = "dataset"

# --- Fonctions (identiques à votre code) ---
def load_and_preprocess_image(image_input, target_space):
    image_cv = None
    
    if isinstance(image_input, str): 
        image_cv = cv2.imread(image_input)
    else: 
        image_pil = Image.open(image_input)
        image_cv = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

    if image_cv is None:
        return None
    
    image_resized = cv2.resize(image_cv, RESIZE_DIM)
    
    if target_space == 'RGB':
        image_converted = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
    elif target_space == 'HSV':
        image_converted = cv2.cvtColor(image_resized, cv2.COLOR_BGR2HSV)
    elif target_space == 'Lab':
        image_converted = cv2.cvtColor(image_resized, cv2.COLOR_BGR2Lab)
    
    return image_converted

def calculate_histobine(image, bins):
    histobine = []
    channels = cv2.split(image)
    
    for channel in channels:
        hist = cv2.calcHist([channel], [0], None, [bins], [0, 256])
        histobine.extend(hist.flatten())
    
    histobine_np = np.array(histobine, dtype=np.float32)
    cv2.normalize(histobine_np, histobine_np, norm_type=cv2.NORM_L1)
    
    return histobine_np.tolist()

def comparer_histobine(hist_requete, hist_base):
    score = 0.0
    for i in range(len(hist_requete)): 
        score += min(hist_requete[i], hist_base[i])
    return score

def compare_Euclidean(hist_requete, hist_base):
    score = 0.0
    for i in range(len(hist_requete)):
        score += (hist_requete[i] - hist_base[i])**2
    return np.sqrt(score)

def compare_Chi2(hist_requete, hist_base):
    score = 0.0
    epsilon = 1e-10 
    
    for i in range(len(hist_requete)):
        numerator = (hist_requete[i] - hist_base[i]) ** 2
        denominator = hist_requete[i] + hist_base[i] + epsilon
        score += numerator / denominator
    return score

def compare_correlation(hist_requete, hist_base):
    h1 = np.array(hist_requete, dtype=np.float32)
    h2 = np.array(hist_base, dtype=np.float32)
    
    score = cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)
    return score

@st.cache_data 
def load_database(space, bins):
    filename = f"descriptors_{space}_{bins}.json"
    
    if not os.path.exists(filename):
        st.error(f"❌ Le fichier '{filename}' n'existe pas.")
        st.error("Veuillez (re)lancer le script 'index.py' d'abord.")
        return None
        
    with open(filename, 'r') as f:
        base_de_donnee = json.load(f)
    return base_de_donnee

# --- Interface principale ---

# Titre avec style
st.markdown('<h1 class="main-title">🔍 Recherche d\'Images par Contenu</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Moteur CBIR - Content-Based Image Retrieval</p>', unsafe_allow_html=True)

# Sidebar avec icônes
st.sidebar.markdown("## ⚙️ Paramètres de Recherche")
st.sidebar.markdown("---")

bin_count = st.sidebar.select_slider(
    "🎯 Nombre de Bins",
    options=[8, 16, 32],
    value=16
)

color_space = st.sidebar.selectbox(
    "🎨 Espace Couleur",
    ["RGB", "HSV", "Lab"],
    help="RGB: Standard | HSV: Perceptuel | Lab: Uniforme"
)

distance_metric = st.sidebar.selectbox(
    "📏 Mesure de Similarité",
    ["Intersection (Swain)", "Euclidienne", "Chi²", "Corrélation"],
    help="Choisissez la méthode de comparaison"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Informations")
st.sidebar.info(f"🗂️ Base de données: descriptors_{color_space}_{bin_count}.json")

# Chargement de la base
base_de_donnee = load_database(color_space, bin_count)

# Zone d'upload
st.markdown("### 📤 Charger votre image")
uploaded_file = st.file_uploader(
    "Glissez-déposez ou cliquez pour sélectionner",
    type=["jpg", "jpeg", "png"],
    help="Formats acceptés: JPG, JPEG, PNG"
)

# Traitement si upload existe
if uploaded_file is not None and base_de_donnee is not None:
    
    image_requete = load_and_preprocess_image(uploaded_file, color_space)
    
    if image_requete is not None:
        
        # Affichage de l'image requête avec statistiques
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col1:
            st.markdown('<div class="stat-box">', unsafe_allow_html=True)
            st.markdown(f'<div class="stat-number">{bin_count}</div>', unsafe_allow_html=True)
            st.markdown('<div class="stat-label">Bins</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown("### 🖼️ Image Requête")
            st.image(image_requete, caption=f"Image en espace {color_space}", use_container_width=True)
        
        with col3:
            st.markdown('<div class="stat-box">', unsafe_allow_html=True)
            st.markdown(f'<div class="stat-number">{len(base_de_donnee)}</div>', unsafe_allow_html=True)
            st.markdown('<div class="stat-label">Images BD</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Calcul et recherche
        with st.spinner('🔄 Recherche en cours...'):
            new_histobine = calculate_histobine(image_requete, bin_count)
            
            result = []
            is_distance = False

            for nom_image, hist_base in base_de_donnee.items():
                
                if distance_metric == "Intersection (Swain)":
                    score = comparer_histobine(new_histobine, hist_base)
                    is_distance = False
                
                elif distance_metric == "Euclidienne":
                    score = compare_Euclidean(new_histobine, hist_base)
                    is_distance = True
                    
                elif distance_metric == "Chi²":
                    score = compare_Chi2(new_histobine, hist_base)
                    is_distance = True
                    
                elif distance_metric == "Corrélation":
                    score = compare_correlation(new_histobine, hist_base)
                    is_distance = False
                    
                result.append((nom_image, score))
            
            if is_distance:
                result.sort(key=lambda x: x[1], reverse=False) 
            else:
                result.sort(key=lambda x: x[1], reverse=True)
        
        # Affichage des résultats
        st.markdown("---")
        st.markdown(f"### 🏆 Top 10 des résultats - {distance_metric}")
        
        # Première ligne (5 images)
        cols = st.columns(5)
        for i in range(5):
            nom, score = result[i]
            col = cols[i]
            
            image_resultat_path = os.path.join(DATASET_PATH, nom)
            
            if os.path.exists(image_resultat_path):
                image_resultat = Image.open(image_resultat_path)
                col.image(image_resultat, use_container_width=True)
                col.markdown(f'<div class="score-badge">#{i+1} - Score: {score:.4f}</div>', unsafe_allow_html=True)
            else:
                col.error(f"❌ {nom}")
        
        # Deuxième ligne (5 images)
        cols = st.columns(5)
        for i in range(5, 10):
            nom, score = result[i]
            col = cols[i-5]
            
            image_resultat_path = os.path.join(DATASET_PATH, nom)
            
            if os.path.exists(image_resultat_path):
                image_resultat = Image.open(image_resultat_path)
                col.image(image_resultat, use_container_width=True)
                col.markdown(f'<div class="score-badge">#{i+1} - Score: {score:.4f}</div>', unsafe_allow_html=True)
            else:
                col.error(f"❌ {nom}")

else:
    # Message d'accueil
    st.markdown("""
    <div class="query-card">
        <h3 style="text-align: center; color: #667eea;">👋 Bienvenue!</h3>
        <p style="text-align: center; color: #666;">
            Chargez une image pour commencer la recherche par similarité visuelle.<br>
            Configurez les paramètres dans le menu latéral pour affiner vos résultats.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Exemples d'utilisation
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 🎨 Espace Couleur")
        st.markdown("""
        - **RGB**: Standard (Rouge, Vert, Bleu)
        - **HSV**: Perceptuel (Teinte, Saturation, Valeur)
        - **Lab**: Uniforme perceptuellement
        """)
    
    with col2:
        st.markdown("### 🎯 Bins")
        st.markdown("""
        - **8 bins**: Rapide, moins précis
        - **16 bins**: Équilibré
        - **32 bins**: Lent, très précis
        """)
    
    with col3:
        st.markdown("### 📏 Métriques")
        st.markdown("""
        - **Intersection**: Similarité directe
        - **Euclidienne**: Distance classique
        - **Chi²**: Statistique
        - **Corrélation**: Relation linéaire
        """)

