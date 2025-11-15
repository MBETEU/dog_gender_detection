
# 1. Importations

from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np

#Vérification de mes imports

print(VGG16)
print(preprocess_input)
print(decode_predictions)
print(load_img)
print(img_to_array)
print(np.__version__)


# 2. Charger le modèle 

model = VGG16(weights="imagenet")


# 3. Charger une image de chien ayant pour nom border-collie-26489451920.jpg

img_path = "C:/Users/MBETEU TCHINDE/OneDrive/Bureau/CNN/DataTP1/Dogs/train/male/border-collie-2648945_1920.jpg"
img = load_img(img_path, target_size=(224, 224))
x = img_to_array(img)
x = np.expand_dims(x, axis=0)
x = preprocess_input(x)


#4. Prédiction

preds = model.predict(x)
print(decode_predictions(preds, top=3)[0])


# PARTIE II — Reconnaître le sexe d’un chien (Male / Femelle) par Transfer Learning


# Importations
import os
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.models import load_model  # si tu as enregistré ton modèle

# Chemins vers le dossier test
test_dir = "C:/Users/MBETEU TCHINDE/OneDrive/Bureau/CNN/DataTP1/Dogs/test"

# Classes
classes = ["male", "female"]

# Boucle sur toutes les images du dossier test
for classe in classes:
    class_dir = os.path.join(test_dir, classe)
    for filename in os.listdir(class_dir):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            img_path = os.path.join(class_dir, filename)
            
            # Chargement et prétraitement
            img = load_img(img_path, target_size=(224,224))
            x = img_to_array(img)
            x = np.expand_dims(x, axis=0)
            x = preprocess_input(x)  # important pour VGG16
            
            # Prédiction
            prediction = model.predict(x)[0][0]
            
            # Décision binaire
            predicted_class = "male" if prediction > 0.5 else "female"
            
            print(f"Image : {filename}")
            print(f"Prediction score : {prediction:.4f}")
            print(f"Classe prédite : {predicted_class}, Classe réelle : {classe}")
            print("-" * 40)

