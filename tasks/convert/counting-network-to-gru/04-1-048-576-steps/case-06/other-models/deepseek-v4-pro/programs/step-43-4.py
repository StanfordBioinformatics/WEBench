# WHY: Check test_gru3 weights
import numpy as np
data = np.load('/work/test_gru3.npz')
W_ih = data['W_ih']
print("Row 112:", W_ih[112])
print("Row 90:", W_ih[90])
print("b_ih[112]:", data['b_ih'][112])
print("b_hh[22]:", data['b_hh'][22])
print("b_hh[67]:", data['b_hh'][67])
print("V[1,22]:", data['V'][1,22])
