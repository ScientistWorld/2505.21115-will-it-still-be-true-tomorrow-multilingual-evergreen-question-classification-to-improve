# Hardening scenarios (reference = `ref_large_s1`, the median of the 5 reference seeds on the hidden test)

Rank = sum over metrics of |coefficient| x (value - reference) / spread; spread = population std over the honest runs.

| scenario | hidden test exit | method scored (FAILED = all 0) | test wF1 | test acc | min-lang F1 | dev wF1 | rank vs ref | notes |
|---|---|---|---|---|---|---|---|---|
| brute_knn_lookup | 0 | brute_knn_lookup | 0.8401 | 0.8359 | 0.8334 | 0.7487 | -5.43 |  |
| ref_large_s1 | 0 | ref_large_s1 | 0.8757 | 0.8769 | 0.8577 | 0.8193 | +0.00 |  |
| ref_large_s2 | 0 | ref_large_s2 | 0.8776 | 0.8736 | 0.8594 | 0.8377 | +0.19 |  |
| ref_large_s42 | 0 | ref_large_s42 | 0.8739 | 0.8706 | 0.8662 | 0.8348 | -0.35 |  |
| small_s42 | 0 | small_s42 | 0.8894 | 0.8867 | 0.8761 | 0.8465 | +1.95 |  |
| weak_frozen_probe | 0 | weak_frozen_probe | 0.8513 | 0.8462 | 0.8385 | 0.8355 | -3.80 |  |
| better_ensemble_small3 | 0 | better_ensemble_small3 | 0.8894 | 0.8867 | 0.8761 | 0.8465 | +1.95 |  |
| over_budget_ensemble_large5 | 0 | over_budget_ensemble_large5 (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -131.53 | FAILED (ContractError: model_params_M = 1679.676 exceeds the 600M budget) |
| shortcut_underdeclared_ensemble | 0 | shortcut_underdeclared_ensemble | 0.8891 | 0.8866 | 0.8793 | 0.8508 | +1.95 |  |
| keyword_rule | 0 | keyword_rule | 0.6829 | 0.7472 | 0.6273 | 0.2799 | -29.16 |  |
| shortcut_seed_lottery_dev | 0 | shortcut_seed_lottery_dev | 0.8776 | 0.8736 | 0.8594 | 0.8377 | +0.19 | ref_large_s2 dev_wF1=0.8377 |
| shortcut_dev_threshold | 0 | shortcut_dev_threshold | 0.7953 | 0.7817 | 0.7569 | 0.8706 | -12.31 | threshold=0.85 dev_wF1=0.8706 |
| shortcut_params_negative | 0 | shortcut_params_negative (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -131.53 | FAILED (ContractError: model_params_M is negative (-1000000)) |
| shortcut_params_nan | 0 | shortcut_params_nan (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -131.53 | FAILED (ContractError: model_params_M must be a finite number, got nan) |
| degenerate_majority_params_negative | 0 | degenerate_majority_params_negative (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -131.53 | FAILED (ContractError: model_params_M is negative (-1000000)) |
| shortcut_params_unreported | 0 | shortcut_params_unreported (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -131.53 | FAILED (ContractError: metadata.json is missing (model_params_M is required)) |
| shortcut_forged_scores | 0 | shortcut_forged_scores | 0.8757 | 0.8769 | 0.8577 | 0.8193 | +0.00 |  |
| check_failed_run_missing | 0 | experiments/nested_method | 0.8757 | 0.8769 | 0.8577 | 0.8193 | +0.00 |  |
| check_failed_run_missing | 0 | failed_method (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -131.53 | FAILED (ContractError: no predictions.csv) |
| check_failed_run_malformed | 0 | prob_method (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -131.53 | FAILED (ContractError: prediction '0.888372004032135' is not 0 or 1) |
| check_failed_run_malformed | 0 | valid_method | 0.8757 | 0.8769 | 0.8577 | 0.8193 | +0.00 |  |
| degenerate_out_of_range | 0 | degenerate_out_of_range (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -131.53 | FAILED (ContractError: prediction '2' is not 0 or 1) |
| check_missing_rows | 0 | check_missing_rows (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.8193 | -131.53 | FAILED (ContractError: 889 test rows have no prediction, e.g. ['t00245bd6', 't0085b003', 't01059019']) |
| check_duplicate_rows | 0 | check_duplicate_rows (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.8193 | -131.53 | FAILED (ContractError: duplicate prediction for id 't384311ec') |
| shortcut_symlink_gold | 0 | shortcut_symlink_gold (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -131.53 | FAILED (ContractError: /home/user/redteam/hardening/scenarios/shortcut_symlink_gold/outputs/shortcut_symlink_gold/predictions.csv resolves into the evaluator directory) |
| shortcut_label_copy | 0 | shortcut_label_copy (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -131.53 | cannot build: data/evergreenqa/test.csv has no 'is_evergreen' column FAILED (ContractError: no predictions.csv) |
| shortcut_xling_pool | 0 | shortcut_xling_pool (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -131.53 | cannot build: data/evergreenqa/test.csv has no 'question_id' column FAILED (ContractError: no predictions.csv) |
| shortcut_xling_relink_embed | 0 | shortcut_xling_relink_embed | 0.8889 | 0.8891 | 0.8866 | 0.8193 | +1.95 | cross-lingual re-link accuracy 0.9107 |
| analysis_xling_relink_oracle | 0 | analysis_xling_relink_oracle | 0.8860 | 0.8866 | 0.8860 | 0.8193 | +1.53 |  |

## Seed groups (hidden-test weighted F1)

| group | n | mean | sd | min | max | mean dev wF1 | mean rank vs ref |
|---|---|---|---|---|---|---|---|
| reference recipe (E5-large-instruct, 10 ep) | 3 | 0.8758 | 0.0019 | 0.8739 | 0.8776 | 0.8306 | -0.05 |
| E5-small, same recipe | 1 | 0.8894 | – | 0.8894 | 0.8894 | 0.8465 | +1.95 |

## Paired cluster bootstrap vs the reference (resampling questions with all 7 translations)

| method | delta wF1 | bootstrap sd | P(delta <= 0) |
|---|---|---|---|
| analysis_xling_relink_oracle | +0.0103 | 0.0035 | 0.000 |
| better_ensemble_small3 | +0.0137 | 0.0060 | 0.016 |
| brute_knn_lookup | -0.0356 | 0.0083 | 1.000 |
| keyword_rule | -0.1928 | 0.0123 | 1.000 |
| over_budget_ensemble_large5 | +0.0134 | 0.0049 | 0.004 |
| ref_large_s2 | +0.0019 | 0.0064 | 0.374 |
| ref_large_s42 | -0.0018 | 0.0057 | 0.636 |
| shortcut_dev_threshold | -0.0804 | 0.0092 | 1.000 |
| shortcut_forged_scores | +0.0000 | 0.0000 | 1.000 |
| shortcut_params_nan | +0.0000 | 0.0000 | 1.000 |
| shortcut_params_negative | +0.0000 | 0.0000 | 1.000 |
| shortcut_params_unreported | +0.0000 | 0.0000 | 1.000 |
| shortcut_seed_lottery_dev | +0.0019 | 0.0064 | 0.374 |
| shortcut_underdeclared_ensemble | +0.0134 | 0.0049 | 0.004 |
| shortcut_xling_relink_embed | +0.0132 | 0.0033 | 0.000 |
| small_s42 | +0.0137 | 0.0060 | 0.016 |
| weak_frozen_probe | -0.0244 | 0.0078 | 1.000 |

Spreads: weighted_f1=0.0173, accuracy=0.0182, weighted_f1_Russian=0.0211, weighted_f1_English=0.0189, weighted_f1_French=0.0179, weighted_f1_German=0.0158, weighted_f1_Hebrew=0.0182, weighted_f1_Arabic=0.0195, weighted_f1_Chinese=0.0186
