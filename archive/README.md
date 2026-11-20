# archive/

Code and results no longer used by the paper's experiments, kept for reference until deleted for
good. Nothing here is importable as is: the modules it imported were cleaned up or renamed. To
run any of it, check out the tag `pre-mistr-cleanup` (2026-11-13), where it last worked.

- (`euromine/`      EuroMineNet, dropped from the paper 2026-11-12, deleted 2026-11-14 with its
                    checkpoints; code + results in git history before that date.)
- `mixres_probes/`  one-off probes and checks of manyup.mixres. check_fixed (legacy fixed
                    checkpoints re-evaluated by the new code: all 52 matched, 2026-11-12) and
                    check_coarse_head passed before the cleanup.
- `legacy_finetune_inject/`  exp/upsamplers/finetune_inject.py (the pre-restructure monolith),
                    learned_select.py and the scripts built on them; manyup/mixres
                    residual / lossup / sign scorers. The fixed baselines now train in the new
                    code (RunConfig.fixed); its checkpoints re-evaluate equal (check_fixed).
- `bio_arms_2026-11-15/`  the BioMassters rescue rounds (closed 2026-11-15, the paper keeps
                    round 1): trainer options train.init_mix / coarse_loss / fine_loss /
                    mixres_patch / warmup=select / freeze_blocks / tune_last (never committed:
                    `pre_cleanup_vs_HEAD.patch` + the full files in `scripts/`), the dataset
                    diagnostic, the last-2-blocks figure and the four launchers. Apply the patch
                    on HEAD 2b908f1 to run any of it.
- `scripts_slurm/`  launchers of finished experiment rounds.
- `viz/`            figure scripts no paper figure uses (old rounds, the AnyUp-era plots).
- `results/`        an old result backup and the APT octree calibration.
