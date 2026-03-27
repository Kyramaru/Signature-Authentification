# Importations nécessaires
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from chargement_sign import charger_dataset  # Import du script de chargement des données
from sklearn.model_selection import train_test_split

# Chargement et préparation des données
data_dir = "Dataset"  # Mettre le chemin vers votre dossier Dataset
X, y = charger_dataset(data_dir)

# Division des données en ensemble d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Définition du modèle CNN
def create_cnn_model(input_shape):
    model = Sequential()
    model.add(Conv2D(32, (3, 3), activation='relu', input_shape=input_shape))
    model.add(MaxPooling2D((2, 2)))

    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D((2, 2)))

    model.add(Conv2D(128, (3, 3), activation='relu'))
    model.add(MaxPooling2D((2, 2)))

    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))  # Pour éviter le surapprentissage

    model.add(Dense(1, activation='sigmoid'))  # Couche de sortie pour classification binaire
    return model


# Création du modèle
input_shape = (128, 128, 1)  # Dimensions des images (taille et 1 pour niveaux de gris)
model = create_cnn_model(input_shape)

# Compilation du modèle
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Entraînement du modèle
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2
)

# Évaluation du modèle
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f"Précision sur l'ensemble de test : {test_accuracy:.2f}")

# Sauvegarde du modèle
model.save("signature_verification_cnn_model.keras")
print("Modèle sauvegardé sous 'signature_verification_cnn_model.keras'")
