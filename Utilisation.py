import numpy as np

from tensorflow.keras.models import load_model
from preprocess_img import preprocess_image

# Charger le modèle
model = load_model("signature_verification_cnn_model.h5")


# Fonction prédiction
def predict_signature(image_path):
    # Charger et prétraiter l'image
    image = preprocess_image(image_path)
    image = np.expand_dims(image, axis=0)  # Ajouter une dimension pour correspondre aux lots de données (batch)

    # Faire la prédiction
    prediction = model.predict(image)[0][0]

    # Afficher le résultat
    if prediction > 0.5:
        print(f"L'image {image_path} est probablement une signature authentique avec une confiance de {prediction:.2f}")
    else:
        print(f"L'image {image_path} est probablement une fausse signature avec une confiance de {1 - prediction:.2f}")


# Exemples d'utilisation
predict_signature("050/03_050.png")



