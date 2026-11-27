# PROJECT ATLAS — Personal AI Brain

PROJECT ATLAS est un poste de travail IA local qui répond à partir de ton corpus, garde le contexte de tes projets, propose des mémoires à approuver et exécute des outils encadrés — sans rien promouvoir automatiquement.

**Statut vérifié : 0.1.1 — 27 novembre 2026.** Trois gates verts : **170 tests réussis**, mypy sans erreur, Ruff sans erreur. La revue humaine Gold et un entraînement QLoRA mesuré restent nécessaires avant toute revendication de performance.

## Ce que l'assistant permet

- Conversation locale via Qwen/Ollama, API FastAPI et UI web loopback.
- RAG hybride réel : FAISS + BM25 + fusion RRF + reranker BGE optionnel.
- Citations `[S1]…[Sn]` limitées aux extraits réellement envoyés au modèle.
- Projets, sessions, plans séquentiels, dépendances et statuts de tâches.
- Mémoire durable proposée puis activée seulement après approbation humaine.
- Outils de lecture workspace, création sans écrasement, recherche web optionnelle.
- Exécution Python uniquement via sandbox Docker opt-in avec approbation.
- Logs JSON, runs, événements, diagnostics retrieval/reranker.
- Backend distant optionnel, désactivé par défaut ; embeddings toujours locaux.

## Prérequis

- Windows 11 recommandé, ou environnement Python 3.11/3.12 compatible.
- Python 3.11.x préféré pour la matrice Windows/PyTorch.
- Ollama avec `qwen3-rag:8b` pour le chat et `nomic-embed-text:latest` pour les embeddings.
- GPU NVIDIA non obligatoire mais recommandé pour le reranker BGE.
- Docker uniquement si tu veux activer l'exécution Python sandboxée.

Matériel vérifié : NVIDIA GeForce RTX 4060 Laptop GPU, 8 GiB VRAM, CUDA `True`, PyTorch `2.15.0+cu134`.

## Installation

Depuis la racine du projet :

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[api,rag,rerank,dev,research,monitor]'
Copy-Item .env.example .env
```

Vérifie Ollama :

```powershell
ollama list
ollama show qwen3-rag:8b
ollama show nomic-embed-text:latest
```

Si `qwen3-rag:8b` est absent :

```powershell
ollama pull qwen3:8b
ollama create qwen3-rag:8b -f vendor/hybrid_rag_source_normalized/Modelfile
```

Vérifie CUDA :

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Valide l'intégration RAG réelle :

```powershell
.\.venv\Scripts\python.exe scripts/validate_hybrid_rag.py
```

Démarre l'API :

```powershell
.\.venv\Scripts\python.exe -m uvicorn atlas.api.app:app --host 127.0.0.1 --port 8765
```

Ouvre `http://127.0.0.1:8765`.

Le navigateur reçoit un cookie HttpOnly `atlas_session`. Les clients scriptés peuvent utiliser un header `Authorization: Bearer <token>`.

## Sécurité par défaut

- API liée à `127.0.0.1` uniquement.
- Auth par Bearer ou cookie HttpOnly SameSite=strict.
- CSP avec nonce par requête, sans `'unsafe-inline'`.
- Token absent du HTML.
- Passages RAG, snippets web, mémoires et sorties d'outils traités comme données non fiables.
- Délimiteurs `</reference_data>`, `<system>`, `<assistant>` neutralisés.
- Confinement workspace, exclusivité de création de fichiers, tests symlink/junction et path-race.
- Redaction des secrets au boundary du modèle.
- Outils sensibles et code Python soumis à approbation.
- Backend distant opt-in avec HTTPS obligatoire et redaction avant egress.

## Vérification

```powershell
.\.venv\Scripts\python.exe make_green.py
.\.venv\Scripts\python.exe certify_18.py
```

`make_green.py` doit afficher `TOUT EST VERT`. `certify_18.py` doit encore refuser `gold_human` et `qlora_promoted` tant que les preuves réelles n'existent pas.

## Gold Benchmark

Le Gold V3 contient 25 questions et 2 777 candidats. Aucune métrique n'est valide tant que la revue humaine est incomplète.

```powershell
.\.venv\Scripts\python.exe tools/freeze_gold_worklist.py
.\.venv\Scripts\python.exe tools/triage_gold_with_ai.py --mode heuristic
.\.venv\Scripts\python.exe tools/review_gold_worklist.py --reviewer-id "<humain>" --review-order reports/<freeze>/review_order.jsonl
.\.venv\Scripts\python.exe tools/compute_frozen_gold_metrics.py --worklist reports/gold_adjudication_worklist_v3_reviewed.jsonl
```

Le triage IA est `AI_ADVISORY_NOT_HUMAN` et ne remplace jamais la décision humaine.

## Limites importantes

- Le corpus RAG est global : `project_filter.applied=false`.
- SQLite n'est pas chiffré par l'application ; utilise BitLocker et le compte Windows.
- Pas de production multi-utilisateur.
- Les citations sont vérifiées syntaxiquement, pas par entailment sémantique.
- Aucun fine-tuning n'a été entraîné ni promu.
- La note officielle reste 15/20 ; 18/20 exige revue Gold, Git/lockfile, docs à jour et QLoRA mesuré.

## Documents clés

- `ARCHITECTURE.md`
- `PROJECT_STATUS.md`
- `TEST_REPORT.md`
- `BENCHMARK_REPORT.md`
- `docs/SECURITY_MODEL.md`
- `docs/GOLD_BENCHMARK_V3.md`
- `AUDIT_GENERAL.txt`
