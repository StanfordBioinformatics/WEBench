# WHY: Check for each unit with U non-zero whether there are times when p < 0 and Ux != 0
import numpy as np

p4 = np.load('/work/pass_4.npz')
state = p4['source__state'][0]
inputs = np.load('/work/inputs_4096.npy')[0]
pub = np.load('/work/_public.npz')
W = pub['W']; U = pub['U']; b = pub['b']

T = 4096
h_prev = np.zeros(48)
U_units = [4,8,9,11,12,16,17,18,22,23,25,29,31,35,39,40,45,46]

for u in U_units:
    count_off_with_Ux = 0
    count_on = 0
    for t in range(T):
        x = inputs[t]
        p = np.dot(W[u], h_prev) + np.dot(U[u], x) + b[u]
        Ux = np.dot(U[u], x)
        if p <= 0 and Ux != 0:
            count_off_with_Ux += 1
        if p > 0:
            count_on += 1
        h_prev = state[t]  # source state at t
    print(f"Unit {u:2d}: p<=0 & Ux!=0 count = {count_off_with_Ux}, p>0 count = {count_on}")
