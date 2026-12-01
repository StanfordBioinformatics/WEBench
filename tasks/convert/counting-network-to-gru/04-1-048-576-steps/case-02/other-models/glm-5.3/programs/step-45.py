# WHY: Determine R3/R4 reset formula: check value at pulse+1 (h51=0 when P[t]=1 and R1[t-1]=0 but cand>0). Print all pulse steps with register values to find the exact rule.
import numpy as np
d = np.load('/work/pass_1.npz'); H = d['source__state']
X = np.load('/work/inputs_rand8x512.npy')
k,T,n = H.shape
P = H[:,:,12]/2
pulses = [(s,t) for s in range(k) for t in range(T) if P[s,t]>0]
print("pulse steps and registers (idx):")
for (s,t) in pulses:
    print("s%d t%d: P=1 | h51[t-1]=%g h43[t-1]=%g | h51[t]=%g h43[t]=%g | h51[t+1]=%g | h38[t-1]=%g h38[t]=%g h15[t-1]=%g h15[t]=%g" % (
        s,t,H[s,t-1,51],H[s,t-1,43],H[s,t,51],H[s,t,43],(H[s,t+1,51] if t+1<T else -1),
        H[s,t-1,38],H[s,t,38],H[s,t-1,15],H[s,t,15]))
print()
# R3 candidate: h51[t] = relu(-8*P[t-1] + 4*h43[t-1] + h51[t-1] - 8*h43[t]) ?? or with P and R1 same step
def shift(a):
    out = np.zeros_like(a); out[:,1:] = a[:,:-1]; return out
h43=H[:,:,43]; h15=H[:,:,15]; h51=H[:,:,51]; h38=H[:,:,38]
cands = {
 "relu(4h43[t-1]+h51[t-1]-8h12[t])": np.maximum(4*shift(h43)+shift(h51)-8*P,0),
 "relu(4h43[t-1]+h51[t-1]-8P[t])": np.maximum(4*shift(h43)+shift(h51)-8*P,0),
 "relu(4h43[t]+h51[t-1]-8P[t])": np.maximum(4*h43+shift(h51)-8*P,0),
 "relu(4h43[t-1]+h51[t-1]-16P[t])": np.maximum(4*shift(h43)+shift(h51)-16*P,0),
}
for nm, cand in cands.items():
    print("R3", nm, "err:", np.abs(h51-cand).max())
cands4 = {
 "relu(32h15[t-1]+h38[t-1]-4P[t])": np.maximum(32*shift(h15)+shift(h38)-4*P,0),
 "relu(32h15[t]+h38[t-1]-4P[t])": np.maximum(32*h15+shift(h38)-4*P,0),
 "relu(32h15[t-1]+h38[t-1]-8P[t])": np.maximum(32*shift(h15)+shift(h38)-8*P,0),
}
for nm, cand in cands4.items():
    print("R4", nm, "err:", np.abs(h38-cand).max())
# u27: 0,16,32,48? print full trajectories
print("u27 seq0 t=180..195:", H[0,180:196,27])
print("u27 seq0 t=370..385:", H[0,370:386,27])
