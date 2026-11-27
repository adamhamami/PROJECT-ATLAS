# Gold Benchmark V3

## Autorité

`human_adjudication.*` est la seule autorité pour les qrels et les métriques. `ai_triage.*` est uniquement un conseil avec statut `AI_ADVISORY_NOT_HUMAN`.

## Procédure

```powershell
.\.venv\Scripts\python.exe tools/freeze_gold_worklist.py
.\.venv\Scripts\python.exe tools/triage_gold_with_ai.py --mode heuristic
.\.venv\Scripts\python.exe tools/review_gold_worklist.py --reviewer-id "<humain>" --review-order reports/<freeze>/review_order.jsonl
.\.venv\Scripts\python.exe tools/evaluate_human_gold.py --worklist reports/gold_adjudication_worklist_v3_reviewed.jsonl
.\.venv\Scripts\python.exe tools/compute_frozen_gold_metrics.py --worklist reports/gold_adjudication_worklist_v3_reviewed.jsonl
```

La revue primaire est aveugle par défaut. `--show-ai-triage` sert seulement à une contre-vérification après la décision humaine.

## Règles

- Split calibration/holdout figé avant revue via HMAC-SHA256.
- Aucune métrique tant qu'un passage reste `PENDING`.
- Un passage non jugé dans le top évalué fait échouer le benchmark.
- nDCG@7 : RELEVANT=2, PARTIAL=1, IRRELEVANT=0.
- Hit@7 et MRR@7 calculés depuis les qrels humains.
- Le triage IA ne peut jamais satisfaire le gate.
