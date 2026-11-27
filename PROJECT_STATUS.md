# PROJECT ATLAS — Project Status

**Build :** 0.1.1
**Date :** 2026-11-27
**Note officielle :** 15/20
**Gates :** 170 passed, mypy vert, Ruff vert.

## Résumé

Le socle fonctionnel, l'intégration RAG réelle, la sécurité API/UI, la gouvernance Gold et le backend distant opt-in sont implémentés. Les trois gates techniques sont verts. La release ne peut pas être certifiée à 18/20 tant que la revue humaine Gold et un entraînement QLoRA mesuré n'existent pas.

## Composants

| Composant | État | Preuve / condition |
|---|---|---|
| API FastAPI | Vert | Health, chat, sessions, projets, mémoire |
| UI loopback | Vert | Cookie HttpOnly, nonce CSP, token absent du HTML |
| RAG réel | Validé live | 24 215 passages, FAISS/BM25/RRF, Ollama, BGE CUDA |
| Citation boundary | Vert | Sources limitées aux extraits réellement envoyés |
| Redaction secrets | Vert | RAG, web, mémoire, outils, egress distant |
| Injection defenses | Vert en tests | Délimiteurs neutralisés, symlink/junction/path-race testés |
| Backend distant | Implémenté, off | HTTPS, flag egress, token >= 32, embeddings locaux |
| Gold V3 | Prêt, non adjudiqué | 25 questions, 2 777 candidats, PENDING_HUMAN_REVIEW |
| Outil métriques Gold | Implémenté | Hit@7/MRR@7/nDCG@7 après gate humain |
| QLoRA | Préparé, non entraîné | RAM insuffisante, dépendances finetuning absentes |
| Git / lockfile | Générés par do_everything.py | Certification reproductibilité |

## Reste à faire

1. Faire examiner les 2 777 candidats par de vrais humains.
2. Exécuter `compute_frozen_gold_metrics.py` après revue.
3. Lancer le holdout seulement après calibration signée.
4. Résoudre les prérequis QLoRA puis obtenir une promotion humaine.
5. Relancer `certify_18.py`.

## Environnement vérifié

- GPU : RTX 4060 Laptop 8 GiB.
- CUDA : True.
- Torch : 2.15.0+cu134.
- RAM disponible avant QLoRA : environ 1,73 GiB.
