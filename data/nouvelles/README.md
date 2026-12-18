# Nouvelles données

Déposer ici un fichier CSV (UTF-8, séparateur `,` `;` ou tabulation) avec des questions et leurs tags. Deux formats acceptés :

- une ligne par question : `question` (ou `title`), `tag1`, `tag2`, …
- une ligne par couple question / tag, comme les données d'origine : `post_id`, `tag_name`, `title`

Ajouter un nouveau fichier à chaque fois, sans supprimer les anciens : chaque réentraînement utilise les données d'origine et **tous** les fichiers de ce dossier. Le fichier doit être sur la branche `main` pour être pris en compte le lundi suivant.
