# Phase 8H — Representative Failure Examples

1. **Frozen-Calibration Normal Distribution Shift (`wood`):** Under `G3`, `wood` achieves `60/60` (`100%`) recall and `0.9965` image AUROC (`0.9333` retro recall @ 5% FPR), yet suffers `9/19` (`47.37%`) false positives at its frozen `calib_nominal` threshold (`3.8245`), accounting for nearly half of all `19/162` pooled FPs.
2. **Fine-Scale Representation Limit (`screw`):** Under `G3`, `screw` (`119` defects, `100` tiny) reaches `90/119` (`75.63%`) recall at `2/41` (`4.88%`) FPR (`0.9004` AUROC, `0.7731` retro recall @ 5% FPR), leaving `29/38` of all `G3` missed defects in `screw` alone.
3. **Synthetic-to-Real Spatial Gate Misplacement (`ADAPTIVE_SPATIAL` vs `G3` & `ADAPTIVE_IMG_MEAN`):** Although `ADAPTIVE_SPATIAL` beat `G3` (`0.5745` vs `0.2847`) and `ADAPTIVE_SHUFFLED` (`0.4653`) on synthetic `dev_val`, on real `test_final` defects it underperformed `G3` (`-0.0111` AP, `[-0.0159, -0.0061]`), `ADAPTIVE_IMG_MEAN` (`-0.0105` AP, `[-0.0126, -0.0086]`), and `ADAPTIVE_SHUFFLED` (`-0.0067` AP, `[-0.0090, -0.0045]`), recovering `7` defects but missing `4` and introducing `4` new FPs vs `G3`.

