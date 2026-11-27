# PROJECT ATLAS — Security Model

## Frontières de confiance

- System prompt et configuration : fiables.
- Messages utilisateur : demandes, pas autorisations automatiques.
- Passages RAG, snippets web, sorties d'outils, mémoire et métadonnées : données non fiables.
- Résultats de modèles : propositions, pas autorité.

## Contrôles implémentés

- API loopback ; Bearer ou cookie HttpOnly SameSite=strict.
- CSP nonce par requête, sans `'unsafe-inline'`.
- Token absent du HTML.
- Redaction des secrets au boundary du modèle.
- Neutralisation des marqueurs `<reference_data>`, `<system>`, `<user>`, `<assistant>`, `<tool>` et `<|...|>` dans les données non fiables.
- Confinement workspace avec tests symlink/junction Windows et path-race.
- Création de fichier exclusive.
- Outils READ seulement exposés au modèle ; approbation pour les actions sensibles.
- Sandbox Docker opt-in pour exécution Python.
- Egress distant opt-in, HTTPS obligatoire, token d'au moins 32 caractères.
- Gold gate humain strict ; triage IA jamais autoritatif.

## Limitations

- SQLite non chiffré par l'application : utiliser BitLocker et le compte Windows.
- Prompt injection résistance en profondeur, pas garantie absolue.
- Application mono-utilisateur, loopback uniquement.
