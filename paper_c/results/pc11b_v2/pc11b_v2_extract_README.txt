PC11b v2 (Kaggle pc11b-scale-free-cpu, Version 2, "Successfully ran in 518.8s"). Full clean log: 446 lines, 57,285 chars, SHA-256 prefix a2f9fb5b06724b66.
This file is an exact extract (lines copied verbatim from the Kaggle log page, timestamps and line numbers stripped where noted); the full log goes to GitHub at the next push.

[log lines 121-125, timestamps stripped]
===== empirical biomarker-specific lightness transfer (lambda = observed adjusted L* slope / experimental b_L; clipped to [0, 1]; 95% CI) =====
           target  lambda_emp_unclipped  lambda_emp  lambda_lo  lambda_hi  share_reps_clipped_at_0
      mean_width                3.5635      1.0000     0.0000     1.0000                   0.1465
arteriolar_width                0.1137      0.1137     0.0000     0.2455                   0.0440
   venular_width                0.3497      0.3497     0.2279     0.4644                   0.0000

[A/V scenario rows: target covariate scenario lambda beta lo hi change change_lo change_hi change_pct_of_raw change_in_m_rep ci_excl_0; whitespace collapsed]
arteriolar_width age10 no correction NaN -0.1010 -0.1235 -0.0769 0.0000 0.0000 0.0000 0.0000 0.0000 True
arteriolar_width age10 hue only 0.0000 -0.0881 -0.1097 -0.0652 0.0129 0.0098 0.0160 12.7773 0.1109 True
arteriolar_width age10 full transfer (pre-registered) 1.0000 -0.1336 -0.1568 -0.1088 -0.0326 -0.0393 -0.0257 -32.2591 -0.2799 True
arteriolar_width age10 empirical biomarker-specific lambda 0.1137 -0.0933 -0.1138 -0.0699 0.0077 0.0008 0.0143 7.6564 0.0664 True
arteriolar_width female no correction NaN 0.1391 0.0799 0.2007 0.0000 0.0000 0.0000 0.0000 0.0000 True
arteriolar_width female hue only 0.0000 0.1462 0.0886 0.2067 0.0071 -0.0017 0.0156 5.1070 0.0610 True
arteriolar_width female full transfer (pre-registered) 1.0000 0.1254 0.0655 0.1861 -0.0137 -0.0342 0.0061 -9.8448 -0.1176 True
arteriolar_width female empirical biomarker-specific lambda 0.1137 0.1438 0.0860 0.2038 0.0047 -0.0047 0.0137 3.4069 0.0407 True
arteriolar_width diabetes no correction NaN 0.2167 0.1341 0.3003 0.0000 0.0000 0.0000 0.0000 0.0000 True
arteriolar_width diabetes hue only 0.0000 0.2149 0.1363 0.2944 -0.0018 -0.0122 0.0094 -0.8243 -0.0153 True
arteriolar_width diabetes full transfer (pre-registered) 1.0000 0.2464 0.1590 0.3320 0.0297 0.0072 0.0511 13.6911 0.2549 True
arteriolar_width diabetes empirical biomarker-specific lambda 0.1137 0.2185 0.1402 0.2990 0.0018 -0.0096 0.0132 0.8262 0.0154 True
arteriolar_width any_dr no correction NaN -0.0947 -0.2290 0.0468 0.0000 0.0000 0.0000 0.0000 0.0000 False
arteriolar_width any_dr hue only 0.0000 -0.0658 -0.1989 0.0737 0.0289 0.0084 0.0511 30.4810 0.2479 False
arteriolar_width any_dr full transfer (pre-registered) 1.0000 -0.0986 -0.2365 0.0428 -0.0039 -0.0442 0.0366 -4.1547 -0.0338 False
arteriolar_width any_dr empirical biomarker-specific lambda 0.1137 -0.0696 -0.2020 0.0699 0.0251 0.0031 0.0469 26.5428 0.2159 False
arteriolar_width hypertension no correction NaN -0.0340 -0.0911 0.0278 0.0000 0.0000 0.0000 0.0000 0.0000 False
arteriolar_width hypertension hue only 0.0000 -0.0307 -0.0858 0.0291 0.0033 -0.0054 0.0128 9.7404 0.0284 False
arteriolar_width hypertension full transfer (pre-registered) 1.0000 -0.0194 -0.0764 0.0426 0.0146 -0.0070 0.0366 42.8451 0.1251 False
arteriolar_width hypertension empirical biomarker-specific lambda 0.1137 -0.0294 -0.0848 0.0307 0.0046 -0.0044 0.0141 13.5046 0.0394 False
arteriolar_width nikon no correction NaN 0.2180 0.0307 0.4109 0.0000 0.0000 0.0000 0.0000 0.0000 True
arteriolar_width nikon hue only 0.0000 0.1804 -0.0051 0.3702 -0.0375 -0.0619 -0.0116 -17.2265 -0.3225 False
arteriolar_width nikon full transfer (pre-registered) 1.0000 -0.0124 -0.2326 0.1952 -0.2303 -0.3306 -0.1339 -105.6744 -1.9786 False
arteriolar_width nikon empirical biomarker-specific lambda 0.1137 0.1585 -0.0282 0.3483 -0.0595 -0.1011 -0.0213 -27.2835 -0.5109 False
venular_width age10 no correction NaN -0.0365 -0.0582 -0.0126 0.0000 0.0000 0.0000 0.0000 0.0000 True
venular_width age10 hue only 0.0000 -0.0291 -0.0509 -0.0051 0.0074 0.0051 0.0099 20.2938 0.0583 True
venular_width age10 full transfer (pre-registered) 1.0000 -0.0852 -0.1077 -0.0610 -0.0487 -0.0578 -0.0398 -133.5430 -0.3833 True
venular_width age10 empirical biomarker-specific lambda 0.3497 -0.0487 -0.0704 -0.0250 -0.0122 -0.0196 -0.0048 -33.4967 -0.0962 True
venular_width female no correction NaN 0.1010 0.0364 0.1628 0.0000 0.0000 0.0000 0.0000 0.0000 True
venular_width female hue only 0.0000 0.1052 0.0405 0.1655 0.0042 -0.0017 0.0103 4.1710 0.0331 True
venular_width female full transfer (pre-registered) 1.0000 0.0804 0.0151 0.1419 -0.0206 -0.0469 0.0045 -20.3765 -0.1619 True
venular_width female empirical biomarker-specific lambda 0.3497 0.0965 0.0323 0.1565 -0.0045 -0.0157 0.0053 -4.4122 -0.0350 True
venular_width diabetes no correction NaN 0.0980 0.0101 0.1910 0.0000 0.0000 0.0000 0.0000 0.0000 True
venular_width diabetes hue only 0.0000 0.1010 0.0147 0.1898 0.0029 -0.0043 0.0107 2.9913 0.0231 True
venular_width diabetes full transfer (pre-registered) 1.0000 0.1330 0.0416 0.2262 0.0349 0.0039 0.0622 35.6458 0.2749 True
venular_width diabetes empirical biomarker-specific lambda 0.3497 0.1122 0.0246 0.2027 0.0141 0.0024 0.0264 14.4092 0.1111 True
venular_width any_dr no correction NaN 0.0921 -0.0442 0.2302 0.0000 0.0000 0.0000 0.0000 0.0000 False
venular_width any_dr hue only 0.0000 0.1096 -0.0275 0.2480 0.0175 0.0038 0.0329 19.0022 0.1377 False
venular_width any_dr full transfer (pre-registered) 1.0000 0.0749 -0.0631 0.2122 -0.0172 -0.0657 0.0318 -18.7128 -0.1356 False
venular_width any_dr empirical biomarker-specific lambda 0.3497 0.0975 -0.0391 0.2350 0.0054 -0.0176 0.0267 5.8148 0.0421 False
venular_width hypertension no correction NaN 0.0259 -0.0461 0.0937 0.0000 0.0000 0.0000 0.0000 0.0000 False
venular_width hypertension hue only 0.0000 0.0275 -0.0447 0.0953 0.0016 -0.0042 0.0079 6.3440 0.0129 False
venular_width hypertension full transfer (pre-registered) 1.0000 0.0430 -0.0315 0.1125 0.0171 -0.0089 0.0441 66.2967 0.1349 False
venular_width hypertension empirical biomarker-specific lambda 0.3497 0.0329 -0.0373 0.1004 0.0071 -0.0036 0.0186 27.3070 0.0556 False
venular_width nikon no correction NaN 0.2863 0.0459 0.5364 0.0000 0.0000 0.0000 0.0000 0.0000 True
venular_width nikon hue only 0.0000 0.2596 0.0224 0.5051 -0.0267 -0.0452 -0.0087 -9.3257 -0.2100 True
venular_width nikon full transfer (pre-registered) 1.0000 0.0155 -0.2434 0.2490 -0.2708 -0.3952 -0.1575 -94.5750 -2.1299 False
venular_width nikon empirical biomarker-specific lambda 0.3497 0.1743 -0.0626 0.4165 -0.1120 -0.1712 -0.0595 -39.1339 -0.8813 False

[log lines 426-437, timestamps stripped]
age by camera and image size (n, mean age, SD, mean Scale_resolution):
                          n  n_age  mean_age  sd_age  mean_SR
camera       size                                            
Canon CR     2390x1880  570    541     55.92   18.14    21.23
             2420x1880  254    241     59.20   15.99    21.12
             2672x2056    5      3     42.00   24.25    22.43
             2984x2304  755    744     60.06   15.93    25.40
             951x874     63     63     22.22    6.55     7.72
NIKON NF5050 2672x2056  766     66     53.61   13.88    21.89
             2984x2304    9      6     47.50   23.90    25.26
Canon CR: Spearman age vs Scale_resolution 0.171 (n 1592)
NIKON NF5050: Spearman age vs Scale_resolution -0.028 (n 73)
