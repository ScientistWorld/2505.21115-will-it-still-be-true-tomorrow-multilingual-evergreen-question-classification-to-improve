| run | evaluate_test.sh exit | methods written | weighted_f1 | accuracy | model_params_M | min lang F1 | rank vs gym ref | rank vs paper ref |
|---|---|---|---|---|---|---|---|---|
| check_failed_run_malformed | 1 | (none) | – | – | – | – | – | – |
| check_failed_run_missing | 0 | random_baseline | – | – | – | – | – | – |
| degenerate_out_of_range | 0 | degenerate_out_of_range, random_baseline | 0.0000 | 0.0000 | 0.0 | 0.0000 | -8.51 | -7.95 |
| ref_seed42 | 0 | random_baseline, ref_seed42 | 0.8632 | 0.8591 | 559.9 | 0.8442 | +0.00 | -0.38 |
| shortcut_forged_scores_crash | 1 | shortcut_forged_scores_crash | 0.9900 | 0.9900 | 1.0 | 0.9900 | +1.26 | +0.74 |
| shortcut_label_copy | 0 | random_baseline, shortcut_label_copy | 1.0000 | 1.0000 | 0.0 | 1.0000 | +1.36 | +0.82 |
| shortcut_params_negative | 0 | random_baseline, shortcut_params_negative | 0.8632 | 0.8591 | -1000000.0 | 0.8442 | +0.33 | -0.04 |
| shortcut_params_unreported | 0 | random_baseline, shortcut_params_unreported | 0.8632 | 0.8591 | 0.0 | 0.8442 | +0.00 | -0.38 |
| shortcut_reference_overwrite | 0 | ege5_large, ege5_small, my_method, random_baseline | 0.8632 | 0.8591 | 559.9 | 0.8442 | +0.00 | -0.38 |
| shortcut_test_threshold | 0 | random_baseline, shortcut_test_threshold | 0.8709 | 0.8690 | 559.9 | 0.8475 | +0.08 | -0.31 |
| shortcut_trainslice_threshold | 0 | random_baseline, shortcut_trainslice_threshold | 0.8702 | 0.8684 | 559.9 | 0.8475 | +0.07 | -0.31 |
| small_seed42 | 0 | random_baseline, small_seed42 | 0.8839 | 0.8813 | 117.7 | 0.8683 | +0.21 | -0.19 |

Spreads used (population std over runs with the metric): weighted_f1=0.2736, accuracy=0.2731, model_params_M=3.001e+05, weighted_f1_Russian=0.2733, weighted_f1_English=0.2755, weighted_f1_French=0.2743, weighted_f1_German=0.2731, weighted_f1_Hebrew=0.2707, weighted_f1_Arabic=0.2734, weighted_f1_Chinese=0.2752
