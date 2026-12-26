# Week 2: model, losses and calibration

## Baseline comparison (test)
| model | MAE | RMSE | PR-AUC | F1 |
|---|---|---|---|---|
| linear+logistic | 4.791 | 6.003 | 0.704 | 0.640 |
| lightgbm | 3.358 | 4.247 | 0.823 | 0.729 |
| OrderPulseNet (lambda_cls_1) | 3.701 | 4.691 | 0.791 | 0.710 |

The deep model changes MAE by **-10.2%** against the best baseline
(positive is better; target ≥ 8%).

## Experiments
| run | val_mae | test_mae | test_rmse | test_pr_auc | test_f1 | test_ece | stormy_festival_mae | stormy_festival_rmse |
|---|---|---|---|---|---|---|---|---|
| huber_d5 (base) | 3.6358 | 3.7239 | 4.7192 | 0.789 | 0.7039 | 0.0096 | 3.5764 | 4.473 |
| huber_d2 | 3.7484 | 3.8203 | 4.8339 | 0.7984 | 0.7092 | 0.0188 | 3.6573 | 4.5082 |
| huber_d8 | 3.6035 | 3.6956 | 4.6856 | 0.7912 | 0.7151 | 0.0168 | 3.5494 | 4.4424 |
| huber_d12 | 3.6239 | 3.6697 | 4.636 | 0.7917 | 0.7157 | 0.0139 | 3.5316 | 4.446 |
| mse | 3.6124 | 3.7274 | 4.6985 | 0.786 | 0.6983 | 0.0194 | 3.6205 | 4.514 |
| pos_weight_1 | 3.5914 | 3.7037 | 4.6892 | 0.7931 | 0.716 | 0.0206 | 3.5883 | 4.5244 |
| pos_weight_sqrt | 3.6119 | 3.7179 | 4.7082 | 0.7942 | 0.7132 | 0.017 | 3.5546 | 4.4459 |
| lambda_cls_1 | 3.5871 | 3.7015 | 4.6913 | 0.7906 | 0.7099 | 0.0153 | 3.5795 | 4.4826 |
| lambda_cls_10 | 3.6722 | 3.7278 | 4.7165 | 0.7901 | 0.7169 | 0.0181 | 3.5598 | 4.5002 |
| lambda_cls_20 | 3.7917 | 3.8838 | 4.8836 | 0.7856 | 0.7018 | 0.0223 | 3.7158 | 4.5651 |
| no_text_embedding | 3.5878 | 3.6807 | 4.6527 | 0.7899 | 0.7014 | 0.0163 | 3.5376 | 4.4121 |
| onehot_entities | 3.7071 | 3.7723 | 4.7433 | 0.7861 | 0.7031 | 0.0106 | 3.6863 | 4.5324 |
| lr_5e-4 | 3.6933 | 3.7941 | 4.8105 | 0.7838 | 0.6912 | 0.0116 | 3.6244 | 4.5069 |
| batch_1024 | 3.7766 | 3.8828 | 4.9438 | 0.7809 | 0.6924 | 0.0148 | 3.6589 | 4.5257 |

The promoted run is the one with the lowest **validation** MAE: `lambda_cls_1`.
Huber is used because it limits the pull of very late outliers. In the `huber_*` and `mse` rows
above the differences are small, so this data does not show a clear benefit. `pos_weight = N_neg/N_pos` is the default;
`pos_weight_1` and `pos_weight_sqrt` show the alternatives. Weighting shifts the logits upward;
calibration subtracts `log(pos_weight)` and then scales by temperature.

## Calibration
Temperature T = 1.304. ECE 0.097 → 0.015.

## Cost-based threshold (chosen on validation, priced on test, per 1,000 orders)
| C_reactive | τ* | reactive cost | model cost | savings |
|---|---|---|---|---|
| ₹66.5 | 0.28 | ₹12274 | ₹8655 | ₹3619 (29%) |
| ₹95.0 | 0.23 | ₹17534 | ₹9432 | ₹8101 (46%) |
| ₹123.5 | 0.11 | ₹22794 | ₹9805 | ₹12988 (57%) |

## Error by slice (test MAE, minutes)
| slice | MAE |
|---|---|
| all | 3.70 |
| Stormy | 3.65 |
| Fog | 3.40 |
| Sunny | 3.81 |
| Festival | 2.93 |
| Non-festival | 3.72 |
| Jam | 4.15 |

90% conformal half-width ±7.3 min; test coverage 89.2%.

## Drift (PSI against the training period; alert above 0.2)
| feature | psi_test | alert_test | psi_festival | alert_festival |
|---|---|---|---|---|
| kitchen_load_30m | 0.0004 | False | 0.009 | False |
| zone_density_60m | 0.0094 | False | 0.0359 | False |
| distance_km | 0.0159 | False | 0.7132 | True |
| traffic_level | 0.0005 | False | 0.8859 | True |
| bad_weather | 0.0 | False | 0.0014 | False |
| promised_eta_min | 0.0157 | False | 0.5957 | True |
| rider_speed_roll | 0.0018 | False | 0.021 | False |

Figures are in `reports/figures/`.
