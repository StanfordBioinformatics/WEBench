# WHY: Compute the analytical mean and covariance of the input distribution.
import numpy as np

# The input x has 8 channels.
# We'll compute mean and covariance analytically.

# Channels 0,1,2: uniform over multiples of 1/64 in [-1,1].
# There are 129 values: from -128/128? Actually multiples of 1/64: -1 = -64/64, ... , 1 = 64/64, step 1/64.
vals_012 = np.linspace(-1, 1, 129)  # 129 values
mean_012 = np.mean(vals_012)
var_012 = np.var(vals_012)  # population variance (not sample)
print("ch0-2 mean:", mean_012, "var:", var_012)

# Channels 3,4,5: 
# a uniform over multiples of 1/64 in [1/4, 1]. 1/4 = 16/64, 1 = 64/64.
a_vals = np.linspace(0.25, 1.0, 49)  # 49 values? Let's count: 0.25 to 1.0 step 1/64 => (1-0.25)*64 + 1 = 0.75*64+1 = 48+1=49.
# For each a, x is uniform over multiples of 1/64 in [-a, a]. Number of values = 2*a*64 + 1.
# The variance of x given a: for continuous uniform on [-a,a], var = a^2/3. For discrete uniform with n points, var = a^2/3 * (n+1)/(n-1)? Actually, for symmetric discrete uniform with spacing d, var = (d^2/12)*(n^2 - 1) where n is number of points. Here d=1/64, n = 2*a*64 + 1. Then var = (1/64^2)/12 * (n^2 - 1) = (1/49152) * (n^2 - 1). Let's compute exact.
# E[x^2] given a = (1/n) * sum_{i=0}^{n-1} ( -a + i*d )^2. We can compute numerically.
# Since we need the overall variance, we can compute by iterating over a and x.
# But we can also compute analytically: For each a, E[x|a]=0, E[x^2|a] = (a^2) * (n^2 - 1) / (3 * (n^2 - 1)? Wait, formula: variance of discrete uniform on n points from -a to a inclusive is (a^2) * (n+1) / (3*(n-1))? Let's derive: points: x_i = -a + (i-1)*d, i=1..n, d = 2a/(n-1). Then sum x_i^2 = sum (-a + (i-1)d)^2. Known formula: variance = a^2 * (n+1) / (3*(n-1)). Let's verify with n=3, a=1: points -1,0,1; var = (1+0+1)/3 = 2/3; formula: 1 * 4/(3*2) = 4/6 = 2/3. Yes. So var = a^2 * (n+1)/(3*(n-1)). Here n = 2*a*64 + 1.
# We'll compute exactly by averaging over a.
var_345 = 0.0
for a in a_vals:
    n = int(2 * a * 64) + 1
    var_given_a = a**2 * (n + 1) / (3 * (n - 1))
    var_345 += var_given_a / len(a_vals)
mean_345 = 0.0
print("ch3-5 var:", var_345)

# Channels 6,7: correlated pulses.
# First, compute probability that at a given step, a pulse is active.
# Pulse starts with prob 1/24 each step. Duration L in {1,2,3} equally likely.
# This is a discrete-time renewal process. The stationary probability of being in a pulse can be computed.
# Let p_start = 1/24. Expected duration E[L] = 2. Then the mean time between pulses is 1/p_start = 24 steps. 
# The stationary probability of being in a pulse is E[L] / (E[L] + 1/p_start?) Actually, for a renewal process with cycle length C = L + I, where I is inter-pulse interval (geometric with mean 1/p_start - 1? Because start prob per step when not in pulse). 
# More precisely: At each step, if no pulse is in progress, a pulse starts with prob p. Once started, it lasts L steps. L is independent.
# The process is a Markov chain: state 0 = no pulse, states 1,2,3 = remaining pulse duration.
# We can compute stationary distribution.
# But simpler: The fraction of steps that are during a pulse is approximately E[L] / (E[L] + (1/p_start))? Actually, the average cycle length = E[L] + E[I], where I is the number of steps with no pulse before the next pulse starts. I is geometric with success prob p_start? Starting from a step with no pulse, the probability that a pulse starts is p_start, so the number of steps until start is geometric with mean 1/p_start. However, after a pulse ends, we are at a step with no pulse; the next step, a pulse may start with prob p_start. So the inter-pulse interval I is geometric with mean 1/p_start (number of steps with no pulse, including the step when it starts? Usually, if we just ended a pulse, the next step has prob p_start of starting a new pulse. If it doesn't start, we wait another step. So the number of consecutive non-pulse steps is geometric with mean 1/p_start. But careful: the step when the pulse starts is the first step of the pulse, not a non-pulse step. So I is the number of non-pulse steps before a pulse starts. That has mean 1/p_start - 1? Let's define: at a step, if no pulse in progress, with prob p_start a pulse begins at that step? The description: "going through the steps in order, at each step at which no pulse is in progress a pulse starts with probability 1/24". So at a step where no pulse is ongoing, we check: with prob 1/24, a pulse starts at that step (so that step becomes the first step of the pulse). With prob 23/24, no pulse starts, and the step remains non-pulse. So the number of consecutive non-pulse steps before a pulse starts is geometric with success prob 1/24, where success means the step becomes the start of a pulse. The number of non-pulse steps in a cycle is the number of failures before the success, which has mean (1-p)/p = 23. So on average, there are 23 non-pulse steps followed by 1 step that starts the pulse, then L-1 additional pulse steps. So the average total pulse steps = E[L] = 2. The average total non-pulse steps = 23. So the fraction of steps in a pulse = 2 / (23+2) = 2/25 = 0.08. Let's verify with stationary distribution.
# We'll compute exactly by solving the Markov chain. But for covariance, we can compute the moments of x_6, x_7 at a random step.
# Let's define the distribution of the pulse value a.
# a is uniform on multiples of 1/64 with 1/2 <= |a| <= 1. The set: absolute values from 32/64 to 64/64, step 1/64. That's 33 possible absolute values? 64/64 - 32/64 = 32/64, step 1/64 => 33 values. Each has two signs, so 66 values? Actually, 0 is not included because |a| >= 1/2. So total 66 values. But wait, "multiples of 1/64 with 1/2 <= |a| <= 1": the multiples of 1/64 in that range are -64/64, -63/64, ..., -32/64, 32/64, ..., 64/64. That's 33 positive + 33 negative = 66 values. Uniform over these 66 values.
# So a has mean 0, variance: E[a^2] = average of squares of these 66 values. Let's compute.

a_pulse_vals = []
for i in range(32, 65):  # 32 to 64 inclusive
    a_pulse_vals.append(i/64)
    if i != 0:
        a_pulse_vals.append(-i/64)
a_pulse_vals = np.array(a_pulse_vals)  # 66 values
mean_a = np.mean(a_pulse_vals)
var_a = np.var(a_pulse_vals)
print("Pulse a mean:", mean_a, "var:", var_a)

# Now, at a random step, the distribution of (x6, x7):
# With prob p_pulse, we are in a pulse. During a pulse, x6 = a (the value drawn at pulse start, constant over the pulse). x7 = a, -a, or 0 with probs 1/2, 1/4, 1/4.
# With prob 1 - p_pulse, x6=0, x7=0.
# To compute stationary probability p_pulse, we can compute the fraction of time spent in pulses.
# Let's simulate mentally or compute via Markov chain.
# States: 
# 0: no pulse
# 1: pulse with 1 step remaining (i.e., current step is the last of the pulse)
# 2: pulse with 2 steps remaining
# 3: pulse with 3 steps remaining
# Actually, the duration is determined at start. We can model the process as: at a non-pulse step, with prob p=1/24, a pulse starts; its length L is drawn from {1,2,3} equally. Then for the next L-1 steps, the pulse continues.
# So we can define a Markov chain with states: 'off', and 'on_k' for k=1,2,3 (remaining steps inclusive?).
# Let's set up state at a step: 
# If no pulse at this step, next step: with prob p start a pulse of length L; with prob 1-p remain off.
# If a pulse is ongoing with remaining steps r (including current step? Actually, at the start step, r = L; after that step, r decreases by 1). So state can be the remaining steps after the current step? It's easier to think of the process at the beginning of each step.
# Alternatively, compute expected number of pulse steps in a long sequence.
# Let's write a quick exact calculation using python (not a network run).
p_start = 1/24
dur_probs = [1/3, 1/3, 1/3]  # for L=1,2,3
# We can compute the stationary probability of being in a pulse by considering the limit of a Markov chain on the remaining duration.
# State space: 0 (off), 1 (on with 1 step left, i.e., current step is last), 2 (on with 2 steps left), 3 (on with 3 steps left).
# Transition:
# From 0: to 0 with prob 1-p_start; to 1 with prob p_start * P(L=1); to 2 with prob p_start * P(L=2); to 3 with prob p_start * P(L=3).
# From 1: to 0 with prob 1 (since after this step, pulse ends, so next step is off, unless a new pulse starts? But the description: "at each step at which no pulse is in progress a pulse starts". At the step after the pulse ends, there is no pulse in progress, so a new pulse could start at that step. So from state 1, the next step is off, but at that off step, a pulse may start. So the transition from 1 should go to the state representing the situation at the next step. If the current step is the last of the pulse, then at the beginning of the next step, there is no pulse in progress. So the state at the next step is determined by whether a pulse starts at that step. So from 1, we go to 0 with prob 1-p_start? Actually, the state at the next step is the status at that step. If we are at the last step of a pulse, after that step ends, the next step begins with no pulse. Then, at that next step, with prob p_start a new pulse starts. So the state at that next step could be 1,2,3 with prob p_start * P(L), or 0 with prob 1-p_start. So transition from 1 is the same as from 0, because after the pulse ends, we are effectively in the off state at the decision moment.
# Similarly, from 2: the current step is not the last; after this step, remaining steps become 1. But at the next step, the pulse is still in progress, so no decision. So from 2, next state is 1 deterministically.
# From 3: next state is 2 deterministically.
# So transition matrix P:
# State order: 0, 1, 2, 3.
# Rows: current state, columns: next state.
P_mat = np.zeros((4,4))
p = p_start
# from 0:
P_mat[0,0] = 1 - p
P_mat[0,1] = p * dur_probs[0]  # L=1
P_mat[0,2] = p * dur_probs[1]  # L=2
P_mat[0,3] = p * dur_probs[2]  # L=3
# from 1: same as from 0 (since after the pulse ends, we are off at the start of next step)
P_mat[1,:] = P_mat[0,:]
# from 2: deterministic to 1
P_mat[2,1] = 1.0
# from 3: deterministic to 2
P_mat[3,2] = 1.0

# Solve for stationary distribution pi = pi @ P, sum pi = 1
eigvals, eigvecs = np.linalg.eig(P_mat.T)
# find eigenvector for eigenvalue 1
idx = np.argmin(np.abs(eigvals - 1.0))
pi = np.real(eigvecs[:, idx])
pi = pi / pi.sum()
print("Stationary distribution:", pi)
p_pulse = pi[1:].sum()  # states 1,2,3 are pulse steps
print("Probability of pulse step:", p_pulse)

# Now compute moments of x6, x7.
# During a pulse, x6 = a (constant for the duration), x7 = a, -a, or 0 with probs 1/2, 1/4, 1/4.
# Since a has mean 0, E[x6] = 0, E[x7] = 0.
# E[x6^2] = P(pulse) * E[a^2] = p_pulse * var_a (since mean 0, var = E[a^2]).
# E[x7^2] = P(pulse) * ( (1/2)E[a^2] + (1/4)E[(-a)^2] + (1/4)*0 ) = p_pulse * (3/4) E[a^2]
# E[x6 x7] = P(pulse) * E[a * (a with prob 1/2, -a with 1/4, 0 with 1/4)] = p_pulse * ( (1/2)E[a^2] - (1/4)E[a^2] + 0 ) = p_pulse * (1/4) E[a^2]
var_6 = p_pulse * var_a
var_7 = p_pulse * 0.75 * var_a
cov_67 = p_pulse * 0.25 * var_a
print("var_6:", var_6, "var_7:", var_7, "cov_67:", cov_67)

# Build covariance matrix Sigma_x (8x8)
Sigma_x = np.zeros((8,8))
Sigma_x[0,0] = var_012
Sigma_x[1,1] = var_012
Sigma_x[2,2] = var_012
Sigma_x[3,3] = var_345
Sigma_x[4,4] = var_345
Sigma_x[5,5] = var_345
Sigma_x[6,6] = var_6
Sigma_x[7,7] = var_7
Sigma_x[6,7] = cov_67
Sigma_x[7,6] = cov_67
mu_x = np.zeros(8)  # all zero mean

print("Sigma_x:\n", Sigma_x)
print("mu_x:", mu_x)
