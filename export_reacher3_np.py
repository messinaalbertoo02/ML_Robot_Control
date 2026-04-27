import numpy as np
from tensorflow.keras.models import load_model

# Carica il modello Keras che hai già addestrato
model = load_model("/home/alberto/machine_learning/ML_HW1/models/reacher3_v1/reacher3_v1_ann.h5")

weights = []
activations = []

# Prendiamo tutti i layer con pesi (Dense)
for layer in model.layers:
    if hasattr(layer, "get_weights"):
        Wb = layer.get_weights()
        if len(Wb) == 2:
            W, b = Wb
            weights.append((W, b))
            # salviamo il tipo di attivazione
            act_name = layer.activation.__name__
            # ci basta distinguere relu / linear
            if act_name == "relu":
                activations.append("relu")
            else:
                activations.append("linear")

# Salva in un file .npz (con pickling, così possiamo salvare la lista di tuple)
np.savez(
    "reacher3_v1_ann_np.npz",
    weights=np.array(weights, dtype=object),
    
    activations=np.array(activations, dtype=object),
)

print("Esportato in reacher3_v1_ann_np.npz")
