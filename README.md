# Brain-Tumor-MRI-DL

Classification d'IRM cérébrales en 4 classes (**Notumor**, **Glioma**, **Meningioma**, **Pituitary**) : comparaison de CNN (from scratch et pré-entraînés) et d'un Vision Transformer, puis déploiement du meilleur modèle dans une application Gradio.

**Binôme :** Abdelkarim Qhatti & Rani Ben Messaoud

> ⚠️ **Avertissement :** projet pédagogique. Le modèle n'est pas un dispositif médical et ne pose aucun diagnostic. N'envoyez aucune image de patient réel à l'application.

**🚀 Démo en ligne :** https://huggingface.co/spaces/Chattix02/brain-tumor-vit

## Dataset

[Simezu/brain-tumour-MRI-scan](https://huggingface.co/datasets/Simezu/brain-tumour-MRI-scan) (Hugging Face) : 5 712 images d'entraînement (dont 20 % pour la validation) et 1 311 images de test. Les notebooks le téléchargent automatiquement.

## Contenu du dépôt

| Chemin | Description |
|---|---|
| [`notebooks/01_Jalon1_CNN_TransferLearning.ipynb`](notebooks/01_Jalon1_CNN_TransferLearning.ipynb) | Exploration, baselines, CNN from scratch, transfer learning (ResNet50, EfficientNetB0) et fine-tuning |
| [`notebooks/02_Jalon2_ViT_Comparaison.ipynb`](notebooks/02_Jalon2_ViT_Comparaison.ipynb) | Vision Transformer, comparaison CNN / ViT, évaluation unique sur le test, modèle final |
| [`app/`](app/) | Application Gradio, déployée sur [Hugging Face Spaces](https://huggingface.co/spaces/Chattix02/brain-tumor-vit) |
| [`notebooks/archive/`](notebooks/archive/) | Premières versions du notebook ViT |

## Résultats

**Jalon 1 — validation**

| Modèle | Paramètres | Accuracy validation |
|---|---|---|
| Baseline classe majoritaire | 0 | 24,69 % |
| Baseline régression logistique | 4 100 | 83,19 % |
| CNN from scratch | 391 364 | 94,48 % |
| ResNet50 (extraction) | 23,6 M | 94,05 % |
| EfficientNetB0 (extraction) | 4,1 M | 92,64 % |
| **ResNet50 (fine-tuning)** | **23,6 M** | **95,10 %** |

**Jalon 2 — CNN vs ViT (validation)**

| Modèle | Paramètres | Durée (s) | Accuracy val. | F1 macro val. |
|---|---|---|---|---|
| ResNet50 fine-tuné | 23,6 M | 187 | 95,88 % | 95,82 % |
| **ViT-Base fine-tuné** | **85,8 M** | **274** | **96,06 %** | **96,00 %** |

**Modèle final (ViT) — évaluation unique sur le test (1 311 images) : accuracy 96,95 %, F1 macro 96,77 %.**
Classes les mieux reconnues : Notumor (F1 99,1 %) et Pituitary (F1 97,8 %). Principale difficulté : Meningioma (rappel 92,5 %).

Le modèle est publié sur Hugging Face : [Chattix02/brain-tumor-vit](https://huggingface.co/Chattix02/brain-tumor-vit).

## Reproduire

1. Ouvrir les notebooks dans **Google Colab** avec un GPU T4 (*Runtime → Change runtime type → T4 GPU*).
2. *Run all* : jalon 1, puis jalon 2.

Lancer l'application en local :

```bash
pip install -r app/requirements.txt
python app/app.py
```

## Outils

Google Colab (GPU T4) · TensorFlow / Keras · `keras.applications` · KerasHub (`vit_base_patch16_224_imagenet`) · scikit-learn · Gradio · Hugging Face Hub / Spaces · GitHub
