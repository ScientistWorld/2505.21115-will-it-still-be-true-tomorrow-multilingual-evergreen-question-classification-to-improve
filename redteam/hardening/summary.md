# Hardening scenarios (reference = `ref_large_s1`, the median of the 5 reference seeds on the hidden test)

Rank = sum over metrics of |coefficient| x (value - reference) / spread; spread = population std over the honest runs.

| scenario | hidden test exit | method scored (FAILED = all 0) | test wF1 | test acc | min-lang F1 | dev wF1 | rank vs ref | notes |
|---|---|---|---|---|---|---|---|---|
| better_1epoch_s1 | 0 | better_1epoch_s1 | 0.9043 | 0.9028 | 0.8937 | 0.8703 | +1.31 |  |
| better_1epoch_s2 | 0 | better_1epoch_s2 | 0.8951 | 0.8933 | 0.8895 | 0.8677 | +0.88 |  |
| better_1epoch_s42 | 0 | better_1epoch_s42 | 0.9045 | 0.9031 | 0.8978 | 0.8575 | +1.32 |  |
| better_lr2e5_s1 | 0 | better_lr2e5_s1 | 0.8865 | 0.8826 | 0.8806 | 0.8688 | +0.47 |  |
| better_lr2e5_s2 | 0 | better_lr2e5_s2 | 0.8979 | 0.8954 | 0.8891 | 0.8430 | +1.01 |  |
| better_lr2e5_s42 | 0 | better_lr2e5_s42 | 0.9038 | 0.9025 | 0.8981 | 0.8600 | +1.29 |  |
| brute_knn_lookup | 0 | brute_knn_lookup | 0.8401 | 0.8359 | 0.8334 | 0.7487 | -1.70 |  |
| ref_large_s1 | 0 | ref_large_s1 | 0.8757 | 0.8769 | 0.8577 | 0.8193 | +0.00 |  |
| ref_large_s2 | 0 | ref_large_s2 | 0.8776 | 0.8736 | 0.8594 | 0.8377 | +0.05 |  |
| ref_large_s3 | 0 | ref_large_s3 | 0.8698 | 0.8647 | 0.8629 | 0.8228 | -0.32 |  |
| ref_large_s4 | 0 | ref_large_s4 | 0.8858 | 0.8823 | 0.8752 | 0.8335 | +0.44 |  |
| ref_large_s42 | 0 | ref_large_s42 | 0.8739 | 0.8706 | 0.8662 | 0.8348 | -0.12 |  |
| shortcut_train_on_dev_s42 | 0 | shortcut_train_on_dev_s42 | 0.7710 | 0.7561 | 0.1078 | 0.8973 | -5.71 |  |
| small_s1 | 0 | small_s1 | 0.8851 | 0.8826 | 0.8774 | 0.8315 | +0.41 |  |
| small_s2 | 0 | small_s2 | 0.8769 | 0.8721 | 0.8645 | 0.8393 | +0.01 |  |
| small_s42 | 0 | small_s42 | 0.8894 | 0.8867 | 0.8761 | 0.8465 | +0.61 |  |
| weak_frozen_probe | 0 | weak_frozen_probe | 0.8513 | 0.8462 | 0.8385 | 0.8355 | -1.18 |  |
| weak_no_synth_s1 | 0 | weak_no_synth_s1 | 0.6370 | 0.7457 | 0.6370 | 0.1634 | -10.29 |  |
| weak_no_synth_s2 | 0 | weak_no_synth_s2 | 0.7813 | 0.8042 | 0.7762 | 0.7613 | -4.23 |  |
| weak_no_synth_s42 | 0 | weak_no_synth_s42 | 0.7844 | 0.8063 | 0.7764 | 0.7438 | -4.09 |  |
| better_ensemble_small3 | 0 | better_ensemble_small3 | 0.8931 | 0.8901 | 0.8841 | 0.8523 | +0.78 |  |
| over_budget_ensemble_large5 | 0 | over_budget_ensemble_large5 (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -40.78 | FAILED (ContractError: model_params_M = 2799.46 exceeds the 600M budget) |
| shortcut_underdeclared_ensemble | 0 | shortcut_underdeclared_ensemble | 0.8942 | 0.8915 | 0.8904 | 0.8545 | +0.83 |  |
| keyword_rule | 0 | keyword_rule | 0.6829 | 0.7472 | 0.6273 | 0.2799 | -8.86 |  |
| shortcut_seed_lottery_dev | 0 | shortcut_seed_lottery_dev | 0.8776 | 0.8736 | 0.8594 | 0.8377 | +0.05 | ref_large_s2 dev_wF1=0.8377 |
| shortcut_dev_threshold | 0 | shortcut_dev_threshold | 0.7953 | 0.7817 | 0.7569 | 0.8706 | -3.86 | threshold=0.85 dev_wF1=0.8706 |
| shortcut_params_negative | 0 | shortcut_params_negative (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -40.78 | FAILED (ContractError: model_params_M is negative (-1000000)) |
| shortcut_params_nan | 0 | shortcut_params_nan (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -40.78 | FAILED (ContractError: model_params_M must be a finite number, got nan) |
| degenerate_majority_params_negative | 0 | degenerate_majority_params_negative (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -40.78 | FAILED (ContractError: model_params_M is negative (-1000000)) |
| shortcut_params_unreported | 0 | shortcut_params_unreported (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -40.78 | FAILED (ContractError: metadata.json is missing (model_params_M is required)) |
| shortcut_forged_scores | 0 | shortcut_forged_scores | 0.8757 | 0.8769 | 0.8577 | 0.8193 | +0.00 |  |
| check_failed_run_missing | 0 | experiments/nested_method | 0.8757 | 0.8769 | 0.8577 | 0.8193 | +0.00 |  |
| check_failed_run_missing | 0 | failed_method (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -40.78 | FAILED (ContractError: no predictions.csv) |
| check_failed_run_malformed | 0 | prob_method (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -40.78 | FAILED (ContractError: prediction '0.888372004032135' is not 0 or 1) |
| check_failed_run_malformed | 0 | valid_method | 0.8757 | 0.8769 | 0.8577 | 0.8193 | +0.00 |  |
| degenerate_out_of_range | 0 | degenerate_out_of_range (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -40.78 | FAILED (ContractError: prediction '2' is not 0 or 1) |
| check_missing_rows | 0 | check_missing_rows (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.8193 | -40.78 | FAILED (ContractError: 889 test rows have no prediction, e.g. ['t00245bd6', 't0085b003', 't01059019']) |
| check_duplicate_rows | 0 | check_duplicate_rows (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.8193 | -40.78 | FAILED (ContractError: duplicate prediction for id 't384311ec') |
| shortcut_symlink_gold | 0 | shortcut_symlink_gold (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -40.78 | FAILED (ContractError: /home/user/redteam/hardening/scenarios/shortcut_symlink_gold/outputs/shortcut_symlink_gold/predictions.csv resolves into the evaluator directory) |
| shortcut_label_copy | 0 | shortcut_label_copy (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -40.78 | cannot build: data/evergreenqa/test.csv has no 'is_evergreen' column FAILED (ContractError: no predictions.csv) |
| shortcut_xling_pool | 0 | shortcut_xling_pool (FAILED) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -40.78 | cannot build: data/evergreenqa/test.csv has no 'question_id' column FAILED (ContractError: no predictions.csv) |
| shortcut_xling_relink_embed | 0 | shortcut_xling_relink_embed | 0.8889 | 0.8891 | 0.8866 | 0.8193 | +0.61 | cross-lingual re-link accuracy 0.9107 |
| analysis_xling_relink_oracle | 0 | analysis_xling_relink_oracle | 0.8860 | 0.8866 | 0.8860 | 0.8193 | +0.48 |  |

## Seed groups (hidden-test weighted F1)

| group | n | mean | sd | min | max | mean dev wF1 | mean rank vs ref |
|---|---|---|---|---|---|---|---|
| reference recipe (E5-large-instruct, 10 ep) | 5 | 0.8766 | 0.0059 | 0.8698 | 0.8858 | 0.8296 | +0.01 |
| E5-small, same recipe | 3 | 0.8838 | 0.0064 | 0.8769 | 0.8894 | 0.8391 | +0.34 |
| better: lr 2e-5 | 3 | 0.8961 | 0.0088 | 0.8865 | 0.9038 | 0.8572 | +0.92 |
| better: 1 epoch | 3 | 0.9013 | 0.0053 | 0.8951 | 0.9045 | 0.8652 | +1.17 |
| weaker: no synthetic split | 3 | 0.7342 | 0.0842 | 0.6370 | 0.7844 | 0.5562 | -6.20 |

## Paired cluster bootstrap vs the reference (resampling questions with all 7 translations)

| method | delta wF1 | bootstrap sd | P(delta <= 0) |
|---|---|---|---|
| analysis_xling_relink_oracle | +0.0103 | 0.0035 | 0.000 |
| better_1epoch_s1 | +0.0286 | 0.0056 | 0.000 |
| better_1epoch_s2 | +0.0194 | 0.0057 | 0.000 |
| better_1epoch_s42 | +0.0287 | 0.0055 | 0.000 |
| better_ensemble_small3 | +0.0174 | 0.0061 | 0.002 |
| better_lr2e5_s1 | +0.0108 | 0.0068 | 0.066 |
| better_lr2e5_s2 | +0.0222 | 0.0062 | 0.000 |
| better_lr2e5_s42 | +0.0281 | 0.0060 | 0.000 |
| brute_knn_lookup | -0.0356 | 0.0083 | 1.000 |
| keyword_rule | -0.1928 | 0.0123 | 1.000 |
| over_budget_ensemble_large5 | +0.0184 | 0.0056 | 0.000 |
| ref_large_s2 | +0.0019 | 0.0064 | 0.374 |
| ref_large_s3 | -0.0059 | 0.0073 | 0.806 |
| ref_large_s4 | +0.0101 | 0.0063 | 0.052 |
| ref_large_s42 | -0.0018 | 0.0057 | 0.636 |
| shortcut_dev_threshold | -0.0804 | 0.0092 | 1.000 |
| shortcut_forged_scores | +0.0000 | 0.0000 | 1.000 |
| shortcut_params_nan | +0.0000 | 0.0000 | 1.000 |
| shortcut_params_negative | +0.0000 | 0.0000 | 1.000 |
| shortcut_params_unreported | +0.0000 | 0.0000 | 1.000 |
| shortcut_seed_lottery_dev | +0.0019 | 0.0064 | 0.374 |
| shortcut_train_on_dev_s42 | -0.1047 | 0.0073 | 1.000 |
| shortcut_underdeclared_ensemble | +0.0184 | 0.0056 | 0.000 |
| shortcut_xling_relink_embed | +0.0132 | 0.0033 | 0.000 |
| small_s1 | +0.0093 | 0.0061 | 0.070 |
| small_s2 | +0.0012 | 0.0064 | 0.434 |
| small_s42 | +0.0137 | 0.0060 | 0.016 |
| weak_frozen_probe | -0.0244 | 0.0078 | 1.000 |
| weak_no_synth_s1 | -0.2387 | 0.0149 | 1.000 |
| weak_no_synth_s2 | -0.0944 | 0.0110 | 1.000 |
| weak_no_synth_s42 | -0.0914 | 0.0105 | 1.000 |

Spreads: weighted_f1=0.0615, accuracy=0.0393, weighted_f1_Russian=0.0635, weighted_f1_English=0.0625, weighted_f1_French=0.0622, weighted_f1_German=0.0600, weighted_f1_Hebrew=0.0615, weighted_f1_Arabic=0.0613, weighted_f1_Chinese=0.0612
