# WHY: Joint optimization of the reduced model. For fixed T12, the objective is quadratic in
# (A_r, d_r, B_r) — the deterministic transient part is a simple recursion; the stochastic part
# uses the exact steady-state covariance via the analytic PSD. I use an alternating scheme:
# (1) linear-regression update of (A_r,d_r,B_r) on the deterministic transient + covariance fitting,
# (2) closed-form T12 update. Objective and gradients are computed entirely from weights and the
# public input-law PSD. Also evaluate a "truncate-then-balance" strategy: truncate the balanced
# system to 12 states, then re-optimize the whole 12-state model.
import numpy as np
import scipy.linalg as sla

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_Acc782… (error: file not found)
