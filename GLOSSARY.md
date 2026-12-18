# Prédiction de tags Stack Overflow

Suggérer automatiquement les tags d'une question Stack Overflow à partir de son titre, avec deux modèles comparés (TF-IDF + régression logistique, DistilBERT).

## Entraînement et sauvegarde

**Checkpoint** :
Sauvegarde du modèle de deep learning faite pendant l'entraînement. Il y en a deux : le checkpoint de la meilleure époque (`best.pt`, les poids seuls, c'est lui qu'on exporte) et le checkpoint de reprise (`last.pt`, l'état complet de la dernière époque, pour reprendre un entraînement interrompu, par exemple une session Colab coupée). Ce sont des fichiers de travail, qu'on peut supprimer une fois le modèle exporté.
_À éviter_ : sauvegarde, snapshot

**Meilleure époque** :
L'époque d'entraînement où le micro-F1 sur la validation est le plus élevé. C'est elle que l'on conserve, pas la dernière.
_À éviter_ : dernière époque, époque finale

**Modèle exporté** :
Le modèle final, prêt à être chargé par l'API pour prédire, sans réentraînement. Il en existe un par modèle (TF-IDF, DistilBERT).
_À éviter_ : checkpoint, modèle sauvegardé
