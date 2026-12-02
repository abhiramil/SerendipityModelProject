# GNN Business Recommendation with Serendipity Matching under Data Scarcity

## Goal
 
Each user gets 4 recommendations of businesses they have not visited. A list is good when the items
are relevant (accuracy) and when their unexpectedness matches that user's own typical level
(users who like novel places get novel items; users who stay familiar get familiar items).
Accuracy and serendipity are averaged over the 4-item list. The primary metric is `sa_ndcg`,
a serendipity-aware NDCG: a hit counts in proportion to how well the item's novelty matches the
user's profile. Serendipity is learned in the model and training, not added by pooling or re-ranking.
 
## Repository layout
 
| File | Purpose |
|---|---|
| `stage1_data.py` | Raw JSON to Parquet, cleaning, id maps, business-business edges, regions, sanity report |
| `stage2_pipeline.py` | Splits, scarcity simulation, novelty scoring, user profiles, candidate filter, metrics, baselines, leakage checks |
| `stage3_models.py` | Graph model, training loop, negative samplers, evaluation, ablation runner |
| `run_grid_worker.py` | Kaggle worker that runs a share of the ablation grid on one GPU (`--extra` adds the 5 extra runs) |
| `paired_compare.py` | Paired bootstrap CIs between finished runs (callable from a notebook cell) |
 
Pipeline: `run_stage1(cfg)` returns a dict, `build_stage2(s1, cfg)` returns splits, scorers and
profiles, and `ExperimentRunner` trains and evaluates models and writes one JSON per run.
 
## Stage 1 (`stage1_data.py`)
 
- `DataConfig`: paths, cache dir, debug sampling, region method (`kmeans`, k=9).
- `iter_json_objects`, `JsonToParquetConverter`: streaming conversion of large JSON files to Parquet with atomic writes.
- `ReviewsPreprocessor`: builds the interaction table and user/business id maps (cached by tag).
- `MetadataLoader`: loads business metadata and marks coordinates valid inside a North Carolina bounding box (drops sentinel values).
- `RelativeResultsParser`: parses `relative_results` into business-business edges, keeps in-set targets, symmetrizes.
- `RegionAssigner`: assigns each business to a KMeans region from valid coordinates (region -1 if invalid).
- `Stage1SanityReport`: counts, degree stats, edge retention, region sizes (warns on a dominant region).
- `run_stage1`: runs everything and returns `inter`, `meta`, `edge_index`, `regions`, `report`.
 
## Stage 2 (`stage2_pipeline.py`)
 
- `Stage2Config`: split, scarcity, novelty weights, candidate filter and evaluation settings.
- `WarmSplitter` (per-user temporal), `ColdSplitter` (cold item / cold user), `EdgeRoleSplitter` (message-passing vs supervision edges).
- `ScarcitySimulator`: reduces train data (`per_user_k`, `edge_fraction`, `cold_items`); train only.
- `NoveltyComponent` and `CategoryNovelty`, `PopularityNovelty`, `GeoNovelty`: novelty parts. `NoveltyScorer` combines them (weights 0.5 / 0.4 / 0.1) into u(i | user) in [0, 1].
- `UserNoveltyProfiler`: each user's target novelty tau (shrunk mean of their history).
- `CandidateFilter`: limits ranking to businesses in regions the user visited. It is fit on the full pre-scarcity train history so all scarcity levels share one candidate set.
- `Evaluator`: full ranking, top-4, seen items excluded. Reports precision, NDCG, `sa_precision`, `sa_ndcg` and `*_oracle` versions that score against full-history profiles. `bootstrap_ci`, `summarize`, `add_slices` give CIs and per-slice tables.
- Baselines: `RandomRecommender`, `PopularityRecommender`, `OracleRecommender`.
- `LeakageChecker`: asserts val/test edges never enter the graph.
- `build_stage2`, `eval_inputs`, `make_evaluator`, `premise_check` (checks that user novelty preference predicts held-out item novelty; Pearson 0.35).
 
## Stage 3 (`stage3_models.py`)
 
- `ModelConfig`: embedding dim, layers, `use_id`, `use_content`, `use_relative` (on in the base model), `edge_source` (`content` = business-business edges from shared category within a region, the base; `google` = Google's relative_results; `relative=off` is the bipartite ablation), learnable relative-edge weight, `novelty_conditioning` (`none`, `pair_bias`, `shift`), `cond_signal`.
- `build_graph` / `Graph` / `Stage3Data`: sparse normalized adjacency (bipartite, plus optional business-business relation).
- `RecModel`: LightGCN-style propagation in PyTorch with BPR loss and layer-mean readout; optional novelty conditioning.
  `ModelConfig.propagation="gat"` swaps the fixed degree weights for learned single-head attention (GAT-style) over the same edges; `propagation=gat` is one ablation run.
- `NegativeSampler`: `uniform`, `popularity`, `region` negatives. `TrainConfig.pos_weight` is `none`, `inv_pop` or `match`; `match` is the match-weighted loss: each training edge is weighted by how close the item's novelty at review time was to the user's tau (`match_floor`=0.2, weights normalized to mean 1, computed by `Stage3Data.match_weights`).
- `ModelConfig.cond_signal`: signal for novelty conditioning; `tau` uses the user's tau (extra runs `tau_signal=*`).
- `ItemKNN`: cosine item-item collaborative filtering baseline (k=100, shrinkage 10).
- `Trainer`: resumable training with validation-based early stopping on `sa_ndcg`.
- `ModelScorer`, `evaluate_split`, `summarize_full`, `paired_ci`.
- `UserBalancedPopularity`: extra baseline.
- `ContentEdgeBuilder`: builds the base model's business-business edges from category overlap (Jaccard) within a region, random tie-breaking so links do not depend on popularity.
- `ResultsLogger`, `ExperimentRunner`, `one_factor_at_a_time(DEFAULT_AXES)`: ablation grid (17 runs), one JSON per run. `EXTRA_AXES` adds 5 runs (`tau_signal=pair_bias|shift`, `match_loss=on`, and two combinations: `combo=region+bipartite`, `combo=region+bipartite+match`). The combinations were chosen after seeing the main ablation results, so treat them as exploratory.
 
## `paired_compare.py`
 
`PAIRS` lists (run a, run b, metric); `run_paired()` rebuilds per-user test scores from saved `*_best.pt` checkpoints (baselines are refit), joins on user id and bootstraps the mean difference a - b. Output: `/kaggle/working/paired_cis.csv`. Intervals cover sampling of test users only (one seed) and are not corrected for multiple comparisons.
 
## Running
 
Environment: Python 3.10+, `torch`, `polars`, `numpy`, `scipy`, `scikit-learn`, `psutil`.
 
```bash
# 1) Stage 1 (once; writes the Parquet cache)
python -c "from stage1_data import *; cfg=DataConfig(reviews_path='reviews.json', meta_path='meta.json', cache_dir='cache', debug_user_frac=None, region_method='kmeans', region_kmeans_k=9); run_stage1(cfg)"
 
# 2) Ablation grid on two GPUs (each worker takes a share; finished runs are skipped on restart)
CUDA_VISIBLE_DEVICES=0 python -u run_grid_worker.py --worker 0 --n-workers 2
CUDA_VISIBLE_DEVICES=1 python -u run_grid_worker.py --worker 1 --n-workers 2
```
 
Extra runs: add `--extra` to both worker commands. Paired CIs (after the workers finish, in a notebook cell):
 
```python
import sys; sys.path.insert(0, "/kaggle/working/code")
import paired_compare as pc
table = pc.run_paired()
```
 
One GPU: use `--n-workers 1`. Settings in the grid: lr 1e-2, 30 epochs, eval every 2, patience 5.
Results are JSON files in `/kaggle/working/results`; `ResultsLogger(...).table()` prints them sorted by `sa_ndcg`.
The `*_oracle` metrics are the ones to compare across scarcity levels.
 
## Main results (50,000 test users, top-4, single seed)
 
| Method | NDCG@4 | SA-NDCG@4 | Match err. |
|---|---|---|---|
| Popularity (user-balanced) | 0.0068 | 0.0015 | 0.163 |
| ItemKNN | 0.0419 | 0.0086 | 0.188 |
| GNN base (category-region edges) | 0.0258 | 0.0060 | 0.167 |
| GNN, bipartite + region negatives + match loss | 0.0313 | 0.0080 | 0.151 |
 
With only 2 or 5 training reviews per user the GNN beats ItemKNN; with 10 or more ItemKNN is better. Full tables and paired CIs are in the report.
 
## What I wrote vs. what I used
 
- **Designed by me:** the research question, the serendipity-matching definition (tau, match tolerance, `sa_*` metrics), the choice of primary metric, the no-reranking constraint, the ablation grid design.
- **Implemented with AI assistance (Claude)**
- **Libraries / external code:** PyTorch, polars, scikit-learn; LightGCN and BPR are published methods re-implemented here, not copied from a repo.
- **Dataset:** Google Local Reviews (Li et al.), NC 10-core subset.
 
