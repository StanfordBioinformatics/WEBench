# WHY: Set all biases to make r=1, z=0 for all rows
import numpy as np
H = 45
W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)

# Set all biases
b_hh[:] = 0  # first, zero all
# We want r=1 for all units: need to set the correct biases. If we don't know mapping, set all b_ih and b_hh to large positive for r?
# Actually, r = sig(W_ir x + b_ir + W_hr h + b_hr). If we set all b_ih and b_hh to 10, then all gates get sig(10) ≈ 1? But z also would get sig(10) ≈ 1, which is bad. We want z=0.
# So we need to selectively set r biases high and z biases low. If we don't know mapping, we can't.

# Let's try a different approach: don't use gates. Set r=1, z=0 by setting W_ir, W_hr, W_iz, W_hz all zero, and biases appropriately. But we need to know which biases.

# Maybe the mapping is: b_ih for r, b_hh for z? No, the problem says b_ir, b_hr for r; b_iz, b_hz for z; b_in, b_hn for n. So both b_ih and b_hh have parts for each gate.

# Let's test setting all b_ih and b_hh to zero, and instead set W_ir and W_iz to control gates? We want r=1: we can set W_ir = 0, W_hr = 0, and set b_ir or b_hr to 10. But which one?

# From the active units, we can deduce which rows they used. Unit 0 active: we set b_hh[0]=10 (r), b_hh[45]=-10 (z), W_ih[90]=0.125. So the combination (r bias at 0, z bias at 45, n weight at 90) works for unit 0.
# Unit 2 active: b_hh[2]=10, b_hh[47]=-10, W_ih[92]=0.125. Works.
# Unit 5 active: b_hh[5]=10, b_hh[50]=-10, W_ih[95]=0.125. Works.
# Unit 44 active: b_hh[44]=10, b_hh[89]=-10, W_ih[134]=0.125. Works.
# Inactive: unit 1: b_hh[1]=10, b_hh[46]=-10, W_ih[91]=0.125. Fails.
# So the pattern is not consistent. 

Wait, maybe the issue is that for unit 1, the n weight at row 91 is correct, but the z bias at row 46 is not making z=0? What if the z bias row for unit i is not 45+i but something else? Let's test by swapping z bias row for unit 1. But we don't know.

Let's check the state values for active units: they are 0.12435, which is tanh(0.125) ≈ 0.12435. So the n gate works for them. For inactive units, state is 0. So either n is 0, or z is 1 (holding previous state 0). If z=1, state stays 0. If z=1, then z bias must be large positive. But we set b_hh[45+i] = -10, which should make z=0. Unless for those units, the z bias is not at 45+i. 

Let's examine the z bias rows for active vs inactive. For unit 0, z bias at 45 -> active. Unit 1: z bias at 46 -> inactive. Unit 2: 47 -> active. Unit 3: 48 -> inactive? Unit 4: 49 -> ? Unit 5: 50 -> active. So active at 45,47,50; inactive at 46,48,49? Let's check unit 3: we didn't see output, but output array had 0 at index 3. So unit 3 inactive. 

What's special about rows 45,47,50? They are odd/even? 45 odd, 47 odd, 50 even. Not clear.

Maybe the GRU implementation uses a different indexing: perhaps the rows for z gate are 0..44, for r are 45..89, for n are 90..134? Let's test by setting what we think is z bias to 10 and r bias to -10 for unit 1, and see if it activates. If the roles of r and z are swapped, then setting r bias to -10 would make r=0, and z bias to 10 would make z=1, which would hold state 0. Not good.

Let's try to set all biases to 0, and use W_ir and W_iz to control gates with input x. For x=(1,0,0), if we set W_ir[?] = 10, then r = sig(10) = 1. We can set the same weight for all units and see which ones activate. We'll set all rows of W_ih to [10,0,0]? That would make all gates have argument 10, so r=1, z=1, n=tanh(10)≈1. That would make all states 1. Let's test.

