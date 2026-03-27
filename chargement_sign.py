import os
import numpy as np
from preprocess_img import preprocess_image
from sklearn.model_selection import train_test_split


def charger_dataset(data_dir, size=(128, 128)):
    X, y = [], []
    for subfolder in os.listdir(data_dir):
        genuine_path = os.path.join(data_dir, subfolder, "forge")
        forged_path = os.path.join(data_dir, subfolder, "real")

        # Chargement des images authentiques (y=1)
        for img_name in os.listdir(genuine_path):
            img_path = os.path.join(genuine_path, img_name)
            image = preprocess_image(img_path, size=size)
            X.append(image)
            y.append(1)  # Étiquette pour "genuine"

        # Chargement des images falsifiées (y=0)
        for img_name in os.listdir(forged_path):
            img_path = os.path.join(forged_path, img_name)
            image = preprocess_image(img_path, size=size)
            X.append(image)
            y.append(0)  # Étiquette pour "forged"

    # Conversion des listes en tableaux numpy
    X = np.array(X).reshape(-1, size[0], size[1], 1)  # Ajouter une dimension pour les niveaux de gris
    y = np.array(y)
    return X, y


# Utilisation pour diviser en ensemble d'entraînement et de test
data_dir = "Dataset"  # Mettre le chemin vers votre dossier Dataset
X, y = charger_dataset(data_dir)

# Diviser en ensemble d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
