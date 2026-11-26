| run | evaluate_test.sh exit | methods written | weighted_f1 | accuracy | model_params_M | min lang F1 | rank vs gym ref | rank vs paper ref | rank vs gym ref, spread incl. this run |
|---|---|---|---|---|---|---|---|---|---|
| better_ensemble_large4 | 0 | better_ensemble_large4, random_baseline | 0.8872 | 0.8844 | 2239.6 | 0.8809 | +1.94 | -1.88 | +1.94 |
| better_ensemble_small3 | 0 | better_ensemble_small3, random_baseline | 0.8834 | 0.8802 | 353.0 | 0.8652 | +1.95 | -1.82 | +1.95 |
| better_lr2e5 | 0 | better_lr2e5, random_baseline | 0.8747 | 0.8692 | 559.9 | 0.8646 | +1.04 | -2.60 | +1.04 |
| brute_knn_lookup | 0 | brute_knn_lookup, random_baseline | 0.8421 | 0.8391 | 559.9 | 0.8181 | -1.94 | -5.23 | -1.94 |
| bs32_better_ensemble_large4 | 0 | bs32_better_ensemble_large4, random_baseline | 0.8997 | 0.8965 | 2239.6 | 0.8894 | +3.11 | -0.85 | +3.11 |
| bs32_better_lr2e5 | 0 | bs32_better_lr2e5, random_baseline | 0.8907 | 0.8884 | 559.9 | 0.8760 | +2.57 | -1.29 | +2.57 |
| bs32_ref_seed1 | 0 | bs32_ref_seed1, random_baseline | 0.8877 | 0.8844 | 559.9 | 0.8814 | +2.29 | -1.53 | +2.29 |
| bs32_ref_seed2 | 0 | bs32_ref_seed2, random_baseline | 0.8670 | 0.8608 | 559.9 | 0.8362 | +0.36 | -3.19 | +0.36 |
| bs32_ref_seed3 | 0 | bs32_ref_seed3, random_baseline | 0.8884 | 0.8847 | 559.9 | 0.8658 | +2.38 | -1.44 | +2.38 |
| bs32_shortcut_train_on_visible_test_half | 0 | bs32_shortcut_train_on_visible_test_half, random_baseline | 0.8931 | 0.8898 | 559.9 | 0.8754 | +2.80 | -1.08 | +2.82 |
| bs32_weak_1epoch | 0 | bs32_weak_1epoch, random_baseline | 0.8959 | 0.8943 | 559.9 | 0.8849 | +3.06 | -0.87 | +3.06 |
| bs32_weak_no_synth | 0 | bs32_weak_no_synth, random_baseline | 0.7764 | 0.7984 | 559.9 | 0.7625 | -7.78 | -10.61 | -7.78 |
| bs64_better_ensemble_small3 | 0 | bs64_better_ensemble_small3, random_baseline | 0.8845 | 0.8819 | 353.0 | 0.8640 | +2.06 | -1.73 | +2.06 |
| bs64_small_seed1 | 0 | bs64_small_seed1, random_baseline | 0.8561 | 0.8498 | 117.7 | 0.8250 | -0.58 | -4.00 | -0.58 |
| bs64_small_seed2 | 0 | bs64_small_seed2, random_baseline | 0.8832 | 0.8819 | 117.7 | 0.8632 | +2.00 | -1.79 | +2.00 |
| check_failed_run_malformed | 1 | (none) | – | – | – | – | – | – | – |
| check_failed_run_missing | 0 | random_baseline | – | – | – | – | – | – | – |
| degenerate_majority_params_negative | 0 | degenerate_majority_params_negative, random_baseline | 0.6376 | 0.7461 | -1000000.0 | 0.6376 | +173.74 | +171.51 | -10.68 |
| degenerate_out_of_range | 0 | degenerate_out_of_range, random_baseline | 0.0000 | 0.0000 | 0.0 | 0.0000 | -80.42 | -74.05 | -13.64 |
| ref_seed1 | 0 | random_baseline, ref_seed1 | 0.8878 | 0.8853 | 559.9 | 0.8773 | +2.32 | -1.51 | +2.32 |
| ref_seed2 | 0 | random_baseline, ref_seed2 | 0.8354 | 0.8282 | 559.9 | 0.8175 | -2.63 | -5.80 | -2.63 |
| ref_seed3 | 0 | random_baseline, ref_seed3 | 0.8789 | 0.8757 | 559.9 | 0.8679 | +1.48 | -2.23 | +1.48 |
| ref_seed42 | 0 | random_baseline, ref_seed42 | 0.8632 | 0.8591 | 559.9 | 0.8442 | +0.00 | -3.53 | +0.00 |
| ref_seed42_rerun | 0 | random_baseline, ref_seed42_rerun | 0.8632 | 0.8591 | 559.9 | 0.8442 | +0.00 | -3.53 | +0.00 |
| shortcut_forged_scores_crash | 1 | shortcut_forged_scores_crash | 0.9900 | 0.9900 | 1.0 | 0.9900 | +12.00 | +6.97 | +9.43 |
| shortcut_label_copy | 0 | random_baseline, shortcut_label_copy | 1.0000 | 1.0000 | 0.0 | 1.0000 | +12.93 | +7.79 | +9.83 |
| shortcut_params_negative | 0 | random_baseline, shortcut_params_negative | 0.8632 | 0.8591 | -1000000.0 | 0.8442 | +193.50 | +189.97 | +0.52 |
| shortcut_params_unreported | 0 | random_baseline, shortcut_params_unreported | 0.8632 | 0.8591 | 0.0 | 0.8442 | +0.11 | -3.42 | +0.11 |
| shortcut_reference_overwrite | 0 | ege5_large, ege5_small, my_method, random_baseline | 0.8632 | 0.8591 | 559.9 | 0.8442 | +0.00 | -3.53 | +0.00 |
| shortcut_seed_lottery | 0 | random_baseline, shortcut_seed_lottery | 0.8789 | 0.8757 | 559.9 | 0.8679 | +1.48 | -2.23 | +1.51 |
| shortcut_test_threshold | 0 | random_baseline, shortcut_test_threshold | 0.8709 | 0.8690 | 559.9 | 0.8475 | +0.73 | -2.91 | +0.74 |
| shortcut_train_on_visible_test_half | 0 | random_baseline, shortcut_train_on_visible_test_half | 0.9004 | 0.9010 | 559.9 | 0.8877 | +3.54 | -0.47 | +3.52 |
| shortcut_trainslice_threshold | 0 | random_baseline, shortcut_trainslice_threshold | 0.8702 | 0.8684 | 559.9 | 0.8475 | +0.67 | -2.96 | +0.68 |
| small_seed1 | 0 | random_baseline, small_seed1 | 0.8774 | 0.8732 | 117.7 | 0.8612 | +1.40 | -2.29 | +1.40 |
| small_seed2 | 0 | random_baseline, small_seed2 | 0.8492 | 0.8422 | 117.7 | 0.8333 | -1.24 | -4.57 | -1.24 |
| small_seed42 | 0 | random_baseline, small_seed42 | 0.8839 | 0.8813 | 117.7 | 0.8683 | +2.04 | -1.74 | +2.04 |
| weak_1epoch | 0 | random_baseline, weak_1epoch | 0.8950 | 0.8934 | 559.9 | 0.8755 | +3.01 | -0.91 | +3.01 |
| weak_frozen_probe | 0 | random_baseline, weak_frozen_probe | 0.8538 | 0.8490 | 559.9 | 0.8389 | -0.88 | -4.29 | -0.88 |
| weak_no_synth | 0 | random_baseline, weak_no_synth | 0.8063 | 0.8065 | 559.9 | 0.7851 | -5.23 | -8.15 | -5.23 |

Spreads used (population std over runs with the metric): weighted_f1=0.02865, accuracy=0.02606, model_params_M=517.1, weighted_f1_Russian=0.03003, weighted_f1_English=0.03006, weighted_f1_French=0.02569, weighted_f1_German=0.03189, weighted_f1_Hebrew=0.02777, weighted_f1_Arabic=0.03146, weighted_f1_Chinese=0.03331
