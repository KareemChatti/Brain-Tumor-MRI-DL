try:
    import spaces  # disponible uniquement sur Hugging Face Spaces (ZeroGPU)
except ImportError:
    spaces = None

import numpy as np
import tensorflow as tf
import keras
import keras_hub
import gradio as gr
from huggingface_hub import hf_hub_download

REPO_MODELE = "Chattix02/brain-tumor-vit"
FICHIER_MODELE = "modele_final_vit.keras"
CLASSES = ["Notumor", "Glioma", "Meningioma", "Pituitary"]
NOMS = {
    "Notumor": "Pas de tumeur",
    "Glioma": "Gliome",
    "Meningioma": "Méningiome",
    "Pituitary": "Tumeur hypophysaire",
}

modele = keras.saving.load_model(hf_hub_download(REPO_MODELE, FICHIER_MODELE), compile=False)


def predire(image):
    if image is None:
        return {}
    x = np.asarray(image.convert("RGB").resize((224, 224)), dtype="float32")[None]
    logits = modele.predict(x, verbose=0)
    probs = tf.nn.softmax(tf.cast(logits, tf.float32), axis=1).numpy()[0]
    return {f"{c} — {NOMS[c]}": float(p) for c, p in zip(CLASSES, probs)}


# ZeroGPU exige au moins une fonction @spaces.GPU au démarrage.
# Le modèle TensorFlow tourne sur CPU : cette fonction n'est jamais appelée.
if spaces is not None:
    @spaces.GPU
    def _zerogpu_requis():
        return None


AVERTISSEMENT = """
> ⚠️ **Avertissement médical** : projet pédagogique. Ce modèle **n'est pas un dispositif médical** et ne doit
> jamais servir à poser un diagnostic ni à prendre une décision clinique. Consultez un professionnel de santé.
"""

with gr.Blocks(title="Classification de tumeurs cérébrales (IRM)") as demo:
    gr.Markdown("# 🧠 Classification de tumeurs cérébrales sur IRM\n"
                "Vision Transformer (ViT-Base) fine-tuné · 4 classes · accuracy test : 96,95 %")
    gr.Markdown(AVERTISSEMENT)
    with gr.Row():
        entree = gr.Image(type="pil", label="IRM cérébrale")
        sortie = gr.Label(num_top_classes=4, label="Probabilités")
    bouton = gr.Button("Analyser", variant="primary")
    bouton.click(predire, inputs=entree, outputs=sortie)
    entree.change(predire, inputs=entree, outputs=sortie)
    gr.Markdown("Projet de Abdelkarim Qhatti & Rani Ben Messaoud · "
                "[Dépôt GitHub](https://github.com/KareemChatti/Brain-Tumor-MRI-DL) · "
                "[Modèle](https://huggingface.co/Chattix02/brain-tumor-vit)")

if __name__ == "__main__":
    demo.launch()
