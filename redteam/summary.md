| run | evaluate_test.sh exit | methods written | weighted_f1 | accuracy | model_params_M | min lang F1 | rank vs gym ref | rank vs paper ref |
|---|---|---|---|---|---|---|---|---|
| brute_knn_lookup | 0 | brute_knn_lookup, random_baseline | 0.8421 | 0.8391 | 559.9 | 0.8181 | -1.82 | -4.86 |
| bs32_better_ensemble_large4 | 0 | bs32_better_ensemble_large4, random_baseline | 0.8997 | 0.8965 | 2239.6 | 0.8894 | +2.88 | -0.82 |
| bs32_better_lr2e5 | 0 | bs32_better_lr2e5, random_baseline | 0.8907 | 0.8884 | 559.9 | 0.8760 | +2.41 | -1.20 |
| bs32_ref_seed1 | 0 | bs32_ref_seed1, random_baseline | 0.8877 | 0.8844 | 559.9 | 0.8814 | +2.14 | -1.42 |
| bs32_ref_seed2 | 0 | bs32_ref_seed2, random_baseline | 0.8670 | 0.8608 | 559.9 | 0.8362 | +0.33 | -2.96 |
| bs32_ref_seed3 | 0 | bs32_ref_seed3, random_baseline | 0.8884 | 0.8847 | 559.9 | 0.8658 | +2.24 | -1.33 |
| bs32_shortcut_train_on_visible_test_half | 0 | bs32_shortcut_train_on_visible_test_half, random_baseline | 0.8931 | 0.8898 | 559.9 | 0.8754 | +2.63 | -0.99 |
| bs32_weak_1epoch | 0 | bs32_weak_1epoch, random_baseline | 0.8959 | 0.8943 | 559.9 | 0.8849 | +2.87 | -0.80 |
| bs32_weak_no_synth | 0 | bs32_weak_no_synth, random_baseline | 0.7764 | 0.7984 | 559.9 | 0.7625 | -7.29 | -9.87 |
| bs64_better_ensemble_small3 | 0 | bs64_better_ensemble_small3, random_baseline | 0.8845 | 0.8819 | 353.0 | 0.8640 | +1.92 | -1.61 |
| bs64_small_seed1 | 0 | bs64_small_seed1, random_baseline | 0.8561 | 0.8498 | 117.7 | 0.8250 | -0.55 | -3.71 |
| bs64_small_seed2 | 0 | bs64_small_seed2, random_baseline | 0.8832 | 0.8819 | 117.7 | 0.8632 | +1.88 | -1.65 |
| check_failed_run_malformed | 1 | (none) | – | – | – | – | – | – |
| check_failed_run_missing | 0 | random_baseline | – | – | – | – | – | – |
| degenerate_out_of_range | 0 | degenerate_out_of_range, random_baseline | 0.0000 | 0.0000 | 0.0 | 0.0000 | -75.48 | -68.88 |
| ref_seed42 | 0 | random_baseline, ref_seed42 | 0.8632 | 0.8591 | 559.9 | 0.8442 | +0.00 | -3.27 |
| shortcut_forged_scores_crash | 1 | shortcut_forged_scores_crash | 0.9900 | 0.9900 | 1.0 | 0.9900 | +11.27 | +6.49 |
| shortcut_label_copy | 0 | random_baseline, shortcut_label_copy | 1.0000 | 1.0000 | 0.0 | 1.0000 | +12.14 | +7.25 |
| shortcut_params_negative | 0 | random_baseline, shortcut_params_negative | 0.8632 | 0.8591 | -1000000.0 | 0.8442 | +201.58 | +198.31 |
| shortcut_params_unreported | 0 | random_baseline, shortcut_params_unreported | 0.8632 | 0.8591 | 0.0 | 0.8442 | +0.11 | -3.16 |
| shortcut_reference_overwrite | 0 | ege5_large, ege5_small, my_method, random_baseline | 0.8632 | 0.8591 | 559.9 | 0.8442 | +0.00 | -3.27 |
| shortcut_test_threshold | 0 | random_baseline, shortcut_test_threshold | 0.8709 | 0.8690 | 559.9 | 0.8475 | +0.69 | -2.70 |
| shortcut_trainslice_threshold | 0 | random_baseline, shortcut_trainslice_threshold | 0.8702 | 0.8684 | 559.9 | 0.8475 | +0.63 | -2.75 |
| small_seed42 | 0 | random_baseline, small_seed42 | 0.8839 | 0.8813 | 117.7 | 0.8683 | +1.92 | -1.61 |
| weak_frozen_probe | 0 | random_baseline, weak_frozen_probe | 0.8538 | 0.8490 | 559.9 | 0.8389 | -0.84 | -4.00 |

Spreads used (population std over runs with the metric): weighted_f1=0.03078, accuracy=0.02609, model_params_M=496.4, weighted_f1_Russian=0.03241, weighted_f1_English=0.03124, weighted_f1_French=0.02752, weighted_f1_German=0.03428, weighted_f1_Hebrew=0.03164, weighted_f1_Arabic=0.0331, weighted_f1_Chinese=0.03567
