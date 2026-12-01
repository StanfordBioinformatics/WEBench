# WHY: Build GRU weights using the register-and-gate method
import numpy as np

# Load source weights
pub = np.load('/work/_public.npz')
W = pub['W']
U = pub['U']
b = pub['b']
V = pub['V']
c = pub['c']

n = 48
M = 2**20
G = 1e5  # gate gain
delta = 0.01  # max tanh argument for linearity

# Load max positive p from pass_4
p4 = np.load('/work/pass_4.npz')
state4 = p4['source__state'][0]
inputs4 = np.load('/work/inputs_4096.npy')[0]
T = len(inputs4)
p = np.zeros((T, n))
h_prev = np.zeros(n)
for t in range(T):
    x = inputs4[t]
    p[t] = W @ h_prev + U @ x + b
    h_prev = state4[t]
max_p_pos = np.max(p, axis=0)  # max pre-activation (could be negative)
max_p_pos[max_p_pos < 0] = 0  # only care about positive side
# For units with max_p_pos == 0, set to 1 to avoid division by zero (they are dead)
max_p_pos[max_p_pos == 0] = 1.0

# Compute max absolute V per unit
max_V = np.max(np.abs(V), axis=0)  # max over 4 outputs
max_V[max_V == 0] = 1e-10  # avoid division by zero

# Choose s_i
s = delta / max_p_pos  # to keep tanh argument <= delta
# Ensure V_GRU = V / s <= M => s >= max_V / M
s = np.maximum(s, max_V / M)
# Also ensure s_i * max_p_pos <= delta (but we already have equality; if we increased s due to V, tanh argument may exceed delta. We'll accept some error.)
print("s range:", s.min(), s.max())
print("max tanh argument (s * max_p_pos):", np.max(s * max_p_pos))

# Check V_GRU bounds
V_GRU = V / s[np.newaxis, :]
print("max |V_GRU|:", np.max(np.abs(V_GRU)))

# Define input register assignments
REG_X0 = 5   # dead unit 5
REG_X1 = 19  # dead unit 19
REG_X2 = 24  # dead unit 24
reg_units = [REG_X0, REG_X1, REG_X2]
reg_scales = [1.0, 1.0, 0.01]  # h_reg = scale * x

# Initialize GRU weight matrices
W_ir = np.zeros((n, 3))
b_ir = np.zeros(n)
W_hr = np.zeros((n, n))
b_hr = np.zeros(n)

W_iz = np.zeros((n, 3))
b_iz = np.full(n, -10.0)  # z=0 always
W_hz = np.zeros((n, n))
b_hz = np.zeros(n)

W_in = np.zeros((n, 3))
b_in = np.zeros(n)
W_hn = np.zeros((n, n))
b_hn = np.zeros(n)

# First, set up input registers
# Register for x0 (unit REG_X0)
W_in[REG_X0, 0] = 1000.0  # saturate to ±1
# Register for x1
W_in[REG_X1, 1] = 1000.0
# Register for x2
W_in[REG_X2, 2] = 0.01   # linear with small scaling

# For registers, r and z: z=0 (already set), r=1 (set b_ir to 10)
b_ir[REG_X0] = 10.0
b_ir[REG_X1] = 10.0
b_ir[REG_X2] = 10.0

# Now set up logic units (all other units i)
for i in range(n):
    if i in reg_units:
        continue  # registers handled separately? Actually registers also need to output to other units? They are part of state, so they will be read by other units via W_hn. They don't need recurrent connections to themselves for the logic, but they may be used by source units? In source, these dead units were 0, so they didn't affect anything. Now they will have non-zero state (the input). That's fine; other units will read them.
    # Actually, we need to keep the original source dynamics for units that are not dead and not registers. For dead units that are not registers, we just leave all weights 0 (they stay 0).
    
    # For units that are not dead (max_p_pos > 0 originally?), but max_p_pos is 1 for dead ones due to our clip. We need to know which units are actually active. We can use the state max from pass_4: if state max == 0, it's dead. Let's reload.
    # We'll handle later.

# But the above loop is incomplete. Let's restructure.

# First, identify active source units (non-dead, non-register)
state_max = np.max(state4, axis=0)
dead_units = [u for u in range(n) if state_max[u] == 0]
print("Dead units (state max 0):", dead_units)
# We'll use some dead units as registers. The rest remain dead (all weights 0).
# The active units are the complement.

# For each active unit i (including those that are registers? Registers are dead in source, but we make them active in GRU. Their dynamics are simple: always update with n=tanh(W_in x). They don't need the complex gate logic. We can set their r=1, z=0, and candidate as above. They don't need W_hn (or can be 0). So we handle registers separately.

# For each original active unit i (state_max > 0), we want to implement the source logic.
active_units = [u for u in range(n) if state_max[u] > 0]
print("Active source units:", active_units)

# We'll keep the same index for the source unit in GRU. So for i in active_units:
# - r_i: sigmoid(G * p_i)
# - z_i: 0
# - n_i: tanh( r_i * (W_hn_i h + b_hn_i) ), with W_hn_i, b_hn_i set to produce s_i * p_i.
# where p_i = sum_j W_ij h_j^s + U_i x + b_i.
# We need to express p_i in terms of h^g.
# h^g_j for active units j: h^g_j = s_j * h_j^s.
# h^g_j for registers: h^g_reg = scale * x (approx).
# So p_i = sum_{j in active} W_ij / s_j * h^g_j + sum_{k in 0,1,2} U_i_k * (h^g_reg_k / scale_k) + b_i.
# Therefore:
# W_hn_i,j = s_i * W_ij / s_j  for j in active_units
# W_hn_i,reg_k = s_i * U_i_k / scale_k  for reg_k in registers
# b_hn_i = s_i * b_i
# For the gate r_i:
# W_hr_i,j = G * W_ij / s_j  for j in active_units
# W_hr_i,reg_k = G * U_i_k / scale_k
# b_ir_i = G * b_i

for i in active_units:
    if i in reg_units:
        continue  # skip if we reassigned an active unit as register (but our registers are dead, so no conflict)
    
    # Set candidate weights
    for j in active_units:
        if W[i, j] != 0:
            W_hn[i, j] = s[i] * W[i, j] / s[j]
    for k, reg in enumerate(reg_units):
        if U[i, k] != 0:
            W_hn[i, reg] = s[i] * U[i, k] / reg_scales[k]
    if b[i] != 0:
        b_hn[i] = s[i] * b[i]
    
    # Set reset gate weights
    for j in active_units:
        if W[i, j] != 0:
            W_hr[i, j] = G * W[i, j] / s[j]
    for k, reg in enumerate(reg_units):
        if U[i, k] != 0:
            W_hr[i, reg] = G * U[i, k] / reg_scales[k]
    if b[i] != 0:
        b_ir[i] = G * b[i]

# For registers, we already set W_in, b_in, and b_ir. We also need to set their V_GRU? Registers don't contribute to output in the source (since they were dead). But now they have non-zero state. We must ensure V_GRU for registers is 0. V original for those units is 0 because they were dead and had no V? Actually, check V for units 5,19,24:
print("V for reg units:")
print("V[5]:", V[:,5])
print("V[19]:", V[:,19])
print("V[24]:", V[:,24])
# If they are non-zero, we need to set V_GRU to 0 to not affect output. But V is fixed from source? We can modify V in our GRU. The output is y = V_GRU h^g + c. If the original V for those units is 0, then V_GRU can be 0 (since V_GRU = V / s, and V=0 gives 0). Let's check.

# Also, for dead units that are not registers, we leave everything 0.

# Now, for units that are active but also have self-loops? The candidate formula uses r_i * (W_hn h + b_hn). When r_i=1, this gives s_i * p_i. But note: p_i includes the term W_ii h_i^s. In our GRU, h_i^g is the state from previous step. So the recurrence is correctly captured.

# However, there is a subtlety: the candidate pre-activation for unit i should be s_i * p_i. But p_i depends on h_j^s (previous source state). Our h^g is the GRU state, which we designed to be s_j * h_j^s. So using h^g from previous step is correct. But what about the initial state? h_0 = 0 for both. So it should work.

# One issue: For units with self-loop weight 1, the source does h_i = ReLU( ... + 1*h_i + ... ). This can cause the state to persist. In our GRU, when r_i=1, n_i = tanh(s_i * p_i). If p_i is large positive, n_i saturates? No, we scaled s_i so that s_i * p_i <= delta=0.01, so tanh is linear. So n_i ≈ s_i * p_i. This correctly updates the state. There is no persistence unless the gate z_i=1. We set z_i=0 always, so state is overwritten every step. That's fine because the source also overwrites every step (no memory except through the recurrence). The recurrence is captured in p_i. So it should work.

# Let's check for constant unit 21: h_21 = ReLU(4) = 4 always. In source, p_21 = 4. In GRU, we need h_21^g = s_21 * 4. With r_21=1, n_21 = tanh(s_21 * 4). If s_21 * 4 is small, it's linear. So h_21^g ≈ s_21 * 4. That works.

# Now, we need to ensure that for units that should be 0, r_i = 0, so n_i = 0. Then h_i^g = 0. But wait: if r_i=0, n_i = tanh(0) = 0. Then h_i^g = 0 (since z_i=0). That's correct. However, the state h_i^g is used in the next step's p_j for other units. When r_i=0, h_i^g becomes 0, which correctly represents h_i^s = 0.

# But there's a catch: The gate r_i is computed from the previous state and current input. So it uses the previous h^g to decide if the unit should be active. That's correct because p_i is computed from previous h^s and current x. So r_i = step(p_i) is based on the correct information.

# Now, what about the update gate z_i? We set z_i = 0 always. But consider a unit that is active (r_i=1) for several steps. Each step, n_i = tanh(s_i * p_i). If p_i is constant, n_i is constant. So h_i^g stays constant. That's fine. If p_i changes, h_i^g changes. So it tracks the source.

# Potential problem: The tanh approximation error for n_i when r_i=1. The error in h_i^g is about (s_i * p_i)^3/3. Since we set s_i * p_i_max <= delta, the maximum error is delta^3/3. With delta=0.01, error=3.3e-7. This error in state translates to output error via V_GRU. V_GRU can be up to V / s_i. If s_i is small, V_GRU is large, amplifying the error. The output error from unit i is |V_GRU_{j,i}| * state_error = |V_{j,i}| / s_i * (s_i p_i)^3/3 = |V_{j,i}| * s_i^2 * p_i^3 / 3. For the worst case, p_i is max_p_pos_i. So error = |V_{j,i}| * s_i^2 * (max_p_pos_i)^3 / 3. But we set s_i = delta / max_p_pos_i (if not limited by V). Then error = |V_{j,i}| * (delta^2) * max_p_pos_i / 3. Since delta=0.01, delta^2=1e-4, divided by 3 = 3.3e-5, times |V| and max_p_pos. |V| up to 32, max_p_pos up to 480. Product could be 32 * 480 * 3.3e-5 = 0.5. That's huge! Wait, let's recalc: error = |V| * s^2 * p^3 / 3. With s = delta/p, s^2 = delta^2/p^2. So error = |V| * (delta^2/p^2) * p^3 / 3 = |V| * delta^2 * p / 3. So it scales with p, not p^3. For p=480, V=32, delta=0.01: error = 32 * 1e-4 * 480 / 3 = 32 * 0.048 / 3 = 1.536 / 3 = 0.512. That's huge! So our scaling is insufficient.

We need much smaller delta to reduce error. The error requirement: output error < 1e-4. So we need |V| * delta^2 * p / 3 < 1e-4. For the worst unit (max |V|*p), we need delta < sqrt(3e-4 / (|V|*p)). For unit 1: |V| max = 32 (for output 2), p_max = 0.0625? Wait, unit 1 has max p = 0.0625? Actually from pass_4, unit 1 max state = 0.0625, max p = 0.0625? Let's check: unit 1 p_min = -3.375, p_max = 0.0625. So p_max_pos = 0.0625. Then error term |V|*p = 32 * 0.0625 = 2. So delta < sqrt(3e-4 / 2) = sqrt(1.5e-4) = 0.012. So delta=0.01 works for unit 1. But for unit 30: p_max = 480, V is 0. So error from unit 30 directly is 0. However, unit 30 affects other units through recurrence. The error in h_30^g propagates. We need to analyze the overall system error. This is complex.

Given the time, maybe we can just set delta very small, like 1e-6, which would make tanh error tiny, but then s_i = delta/p_max would be very small, causing V_GRU = V/s_i to be huge, possibly exceeding M. For unit 1, p_max=0.0625, s = 1e-6/0.0625 = 1.6e-5. Then V_GRU = 32 / 1.6e-5 = 2e6, which exceeds M=1e6. So we can't make delta arbitrarily small without violating weight limits.

We need to balance: choose s_i as large as possible (to keep V_GRU small) while keeping tanh error acceptable. The error from unit i is roughly |V_{j,i}| * s_i^2 * p_i^3 / 3 (for the direct output). For units that don't directly affect output (V=0), we only care about how their error propagates to other units. The propagation through one step: if unit i has error e_i, it contributes to p_j of the next step via W_ji. The error in p_j is W_ji * e_i (since h_i^g = s_i * h_i^s + e_i). Then that error goes through tanh of unit j, etc. This is a linearized error propagation. To keep final output error < 1e-4, we need the gain from each unit to the output to be small enough. This is essentially the same as ensuring that the GRU approximates the source as a dynamical system with small error.

Given the complexity, perhaps a simpler approach: Since the source network uses ReLU, and the GRU with our construction essentially replaces ReLU with a soft version (sigmoid gate times linear), the error may be dominated by the "sharpness" of the sigmoid gate. If we make the gate very sharp (large G), the gate error becomes negligible. The candidate error (tanh vs identity) can be made small by scaling down the state, at the cost of larger V_GRU. But we have a budget of M=2^20. Let's compute the required s_i to satisfy |V| * s_i^2 * p_i_max^3 / 3 < 1e-4 for all i, and also s_i * p_i_max <= something to keep tanh linear? Actually, the error formula already accounts for tanh nonlinearity. We just need to satisfy the error bound directly. So for each unit i and each output j, we need |V_{j,i}| * s_i^2 * p_i_max^3 / 3 < 1e-4. Since we can choose s_i per unit, we can set s_i such that this holds for the maximum over j. For units with V_{j,i}=0 for all j, there is no direct error, but we still need to bound the propagated error. A conservative bound: if we ensure that the state error of each unit is small, and the recurrent weights W_hn are bounded, the propagated error will be small. We can set a uniform state error tolerance e_state = 1e-6 for all units. Then s_i^2 * p_i_max^3 / 3 < e_state => s_i < sqrt(3 * e_state / p_i_max^3). For p_i_max=480, s_i < sqrt(3e-6 / 480^3) = sqrt(3e-6 / 1.1e8) = sqrt(2.7e-14) = 1.6e-7. That's tiny, leading to huge V_GRU. Not feasible.

Clearly, we need a better method. Perhaps we don't need to approximate the identity; we can use the fact that tanh is invertible and we can pre-distort the weights. For a unit with state h = tanh(z), we can set z = arctanh(h). But arctanh is nonlinear. However, if we only need to implement linear relationships between h's, we can't use arctanh because the GRU only computes tanh of a linear combination. So we can't exactly realize a linear system with tanh unless we stay in the linear regime.

Wait: The source is not linear; it's ReLU. The ReLU is piecewise linear. In the active region, it's linear. So if we can ensure that for active units, the state is in the linear regime of tanh, and for inactive units, it's exactly 0 (or -1 mapped to 0 via output), we can get exact linearity in the active region. The problem is the transition and the negative region. Our gate method handles the negative region by forcing n=0. In the active region, we need n = s_i * p_i. If we set pre_n = s_i * p_i, then n = tanh(s_i * p_i) ≈ s_i * p_i. The error is cubic. To eliminate this error, we could pre-distort the weights: we want tanh(pre_n) = s_i * p_i, so pre_n = arctanh(s_i * p_i). Since p_i is a linear combination of states, arctanh of a linear combination is not linear. But if we restrict to a small range, we can approximate arctanh by a polynomial. However, we can't implement polynomials in the pre-activation because it's a linear function of h and x. 

Unless we change the state representation. What if we store the pre-activations p_i directly in the state? Then the recurrence would be p_i(t) = W ReLU(p(t-1)) + U x + b. If we store p_i, we need to compute ReLU(p_j) for the recurrence. We could use the same gate trick to compute ReLU(p_j) on the fly when needed. But the state itself would be p_i, which can be negative. The GRU state is in [-1,1] due to tanh, but we can scale p_i to fit in [-1,1] by using a small scaling factor. Since p_i can be negative, tanh can represent negative values. So we can store p_i directly! Then the ReLU is only needed when computing the next p_i. In the GRU, the candidate for unit i can be the next p_i, which is a linear combination of ReLU(p_j). But ReLU(p_j) = max(0, p_j). If we have p_j stored in the state, we need to compute max(0, p_j) to use in the linear combination. That's again the same problem.

But wait: The GRU's candidate n_i = tanh( linear ). If we want n_i = p_i(t), we can set the linear function to be arctanh(p_i(t)) if we could compute that. But we can't.

Given the difficulty, maybe the intended solution is to set the GRU to exactly implement the source by using the fact that the source weights are scaled by powers of two, and the GRU can be made to have the same functional form by appropriately setting the gates to constant values (r=1, z=0) and scaling the weights so that the tanh is exactly the identity for the range of pre-activations encountered. But we saw that the range includes negative values, which tanh would make negative, not zero. However, what if we add a large positive bias to all pre-activations, so that they are always positive? Then tanh of a positive number is positive, and we could then subtract the bias at the output? But the state would be positive, and the recurrence would use that positive state. The source uses 0 for inactive units. If we shift the state by a constant, the recurrence weights would need to be adjusted. Let's explore: Suppose we define GRU state h_i^g = h_i^s + C_i (some constant). Then h_i^g is always >= C_i. If we choose C_i large enough so that h_i^g is always positive, then tanh can be used to store it? No, tanh range is [-1,1], so we can't have large positive values. We need the state to be within [-1,1]. So we can map the source state [0, max] to [0, 1] (or [-1, 1]) via scaling. That's what we did.

Maybe we can use a different nonlinearity: The GRU's tanh can be made to look like a ReLU if we add a large bias to the candidate and then use the update gate to threshold. For example, n = tanh( M * (p - threshold) ). If M is large, this is a step function. Then we can use z to hold the state? Not exactly.

Another idea: Since we have 48 units, and the source has 48 units, we can try to directly set the GRU weights equal to the source weights (with appropriate scaling) and set r=1, z=0, and hope that the tanh approximates ReLU well enough for the given inputs? But we already tested a simple copy (with r=1, z=0) and got huge errors because tanh is not ReLU.

Wait, in that test, we set W_hn = W, W_in = U, etc., but we didn't scale them. The state quickly saturated to ±1 because the pre-activations are large (up to 480). If we scale all weights down by a large factor, tanh will be linear, but then negative pre-activations give negative state, not zero. So the state will not match. But maybe the output V can compensate? If the state is s_i * p_i instead of s_i * ReLU(p_i), then the output is V * (s * p) + c = V * s * (W h_prev + U x + b) + c. This is a linear function of h_prev and x. The source output is V * ReLU(W h_prev + U x + b) + c. These are different. However, if the source network's ReLU is only used to implement gates (i.e., the state is always either 0 or some value, and the transitions are sharp), then the ReLU acts as a switch. In the linearized GRU, the state would be negative when the source state is 0. That would cause wrong contributions in the recurrence. So it won't work.

Given the time, I'll try to implement the gate-based method with careful scaling, test it on a short sequence, and iteratively adjust. We have 43 passes left. Let's compute the weights with a more aggressive scaling: set s_i = delta / max_p_pos_i with delta = 0.001 (to reduce error), and if V_GRU exceeds M, we cap s_i at max_V / M. For units where s_i is capped, the tanh argument may exceed delta, causing error, but perhaps those units have small V or small impact. We'll test.

Let's write the code, build the candidate, run on a short input, and check error.
