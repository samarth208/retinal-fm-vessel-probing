import numpy as np, sys
sys.path.insert(0, '.')
import recolor as R
rng = np.random.default_rng(1)
# fake population of 300 background colours (log linear RGB)
X = np.log(np.array([0.28, 0.10, 0.035])) + rng.normal(0, [0.25, 0.2, 0.3], (300, 3))
p = R.proj_melanin(X); sd = p.std()
for k in (1, 2, 3):
    d0 = R.d0_for_shift(k, sd); shift = R.proj_melanin(np.log(R.t_melanin(d0)))
    print(k, 'd0', round(d0, 4), 'achieved shift / sd', round(shift / sd, 6), 'T', R.t_melanin(d0).round(3))
s = R.s_for_shift(0.1); print('lens s for 0.1', round(s, 3), 'achieved', round(R.proj_lens(np.log(R.t_lens(s))), 6))
