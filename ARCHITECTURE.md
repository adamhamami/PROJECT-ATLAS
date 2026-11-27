# PROJECT ATLAS — Architecture

## 1. Flux principal

```text
Utilisateur
  -> API FastAPI loopback
  -> AtlasEngine
      -> LLMClient (Ollama local OU backend distant opt-in)
      -> KnowledgeEngine / HybridRAGAdapter
      -> MemoryStore
      -> ToolRegistry
      -> ExecutionStore / logs JSON
```

Le contrat `LLMClient` est défini dans `src/atlas/llm/interface.py`. `create_llm(settings)` construit soit `OllamaClient`, soit `RemoteLLMClient`. Le provider par défaut est `ollama`.

## 2. Retrieval

L'adaptateur s'exécute contre `rag_pro.ProEngine` :

- FAISS CPU sur Windows ;
- BM25 en mémoire ;
- fusion RRF configurée ;
- reranker BGE avec tentative CUDA puis fallback CPU ;
- 24 215 passages, 768 dimensions ;
- citations `[Sx]` attachées aux extraits réellement inclus dans le prompt ;
- empreinte des extraits dans les métadonnées de source.

Les embeddings restent toujours locaux via Ollama, même quand le chat est envoyé à un backend distant.

## 3. Frontière de confiance

Passages RAG, snippets web, sorties d'outils, mémoires et métadonnées sont des données non fiables. Ils sont redactés puis encapsulés dans `<reference_data>`. Les marqueurs susceptibles de fermer ce bloc ou d'imiter un rôle chat sont neutralisés par `neutralize_reference_delimiters()`.

## 4. Sécurité API/UI

- Cookie `atlas_session` HttpOnly, SameSite=strict.
- Bearer accepté pour les clients scriptés.
- CSP nonce par requête, sans `'unsafe-inline'`.
- Aucun token dans le HTML.

## 5. Outils

- Registre avec niveaux READ, REVERSIBLE, SENSITIVE.
- Outils READ seulement exposés au modèle.
- Création de fichier avec `open("x")` pour fermer la race exists/write.
- `confined_path()` rejette les sorties de workspace, y compris symlinks/jonctions Windows résolus hors workspace.
- Code Python désactivé par défaut ; sandbox Docker opt-in avec approbation.

## 6. Gold

- `freeze_gold_worklist.py` fige la worklist et le split calibration/holdout.
- `triage_gold_with_ai.py` produit un sidecar `ai_triage` non autoritatif.
- `review_gold_worklist.py` est aveugle par défaut.
- `evaluate_human_gold.py` refuse tout label non humain.
- `compute_frozen_gold_metrics.py` calcule Hit@7, MRR@7 et nDCG@7 depuis les rangs figés, uniquement après validation humaine.

## 7. Limites

- Le corpus global n'est pas filtré par `project_id`.
- `ATLAS_PROJECT_SCOPED_KB_ENABLED` est désactivé par défaut.
- Aucune métrique Gold n'est publiée avant revue humaine.
- QLoRA n'est pas entraîné.

## 8. Validation

```powershell
.\.venv\Scripts\python.exe make_green.py
.\.venv\Scripts\python.exe certify_18.py
```
