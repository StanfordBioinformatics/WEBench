# WHY: Verify the exact simplified output formulas: out2 = f5(1+s7), out3 = 1 + s4 - 16*f6 where s4,s6,s7 are fixed linear combos of the 8 canonical wire indicators; out0 = f(1+p1) using gates; out1 delay-line model. Test on both dumps.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
q = {j: (H[:,:,j]/ws) for j,ws in zip([4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49],[2,.0625,1,4,4,.125,16,4,2,2,.0625,.25,8,2,.125,2])}
S = {'F': q[4]+q[16]+q[22]+q[28]+q[40]+q[41]+q[42]+q[45],  # wait: F = A v4 + ... = includes v22,v28 too
     }
# define groups
A = q[4]+q[16]+q[22]+q[28]+q[40]+q[41]+q[42]+q[45]
B = q[5]+q[23]+q[31]+q[44]
D = q[6]+q[16]+q[22]+q[26]+q[28]+q[37]+q[40]+q[41]+q[42]+q[44]+q[45]
G = q[26]+q[41]+q[44]
E = q[5]+q[23]
# checks: group sums should be 0 or 1
for nm,Sg in [('A',A),('B',B),('D',D),('G',G),('E',E)]:
    u,c = np.unique(Sg, return_counts=True); print(nm, dict(zip(u,c)))
s4 = 2*q[4]+4*q[16]+4*q[22]+4*q[28]+0.0625*q[40]+0.25*q[41]+8*q[42]+0.125*q[45]+0.03125*q[5]+1*q[6]+2*q[37]+2*q[49]
s6 = 1*q[4]+2*q[6]+0.5*q[16]+0.5*q[22]+0.5*q[28]+1*q[37]
s7 = 0.5*q[4]+1*q[5]+2*q[6]+4*q[16]+4*q[22]+4*q[23]+4*q[28]+2*q[31]+2*q[37]+0.0625*q[40]+0.25*q[41]+8*q[42]+2*q[44]+0.125*q[45]+2*q[49]
# out2 = 0.5*(1+s7) + (-4)h13 + (-4)h15 + (-0.125)h38 + 0.25 h43 + 0.0625 h51 + 1*h32
term13 = -4*H[:,:,13]; term15 = -4*H[:,:,15]; term38 = -0.125*H[:,:,38]; term43 = 0.25*H[:,:,43]; term51 = 0.0625*H[:,:,51]; term32 = H[:,:,32]
out2_pred = 1 + 0.5*(1+s7) + term13 + term15 + term38 + term43 + term51 + term32
print("out2 pred err:", np.abs(out2_pred - Y[:,:,2]).max())
# out3 = 0.5 + (1+s4) + 0.5 h21 + 16 h29 + 0.25 h38 + 0.09375 h39 + 8 h15 -8 h17 -h9 +0.0625 h8 -0.5 h43 -0.125 h51
out3_pred = 0.5 + (1+s4) + 0.5*H[:,:,21] + 16*H[:,:,29] + 0.25*H[:,:,38] + 0.09375*H[:,:,39] + 8*H[:,:,15] - 8*H[:,:,17] - H[:,:,9] + 0.0625*H[:,:,8] - 0.5*H[:,:,43] - 0.125*H[:,:,51]
print("out3 pred err:", np.abs(out3_pred - Y[:,:,3]).max())
# components of out3 that are nonzero: which units are nonzero in dump?
for u in [21,29,17,9,8,15,38,39,43,51]:
    print("  h%d nonzero count: %d" % (u, (H[:,:,u]!=0).sum()))
