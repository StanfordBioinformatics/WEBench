# WHY: Verify the complete decoded mechanism end-to-end: wires, counter, pulse, delay lines (lag 7), registers (R1..R4), h39, h3, and all four outputs vs dump.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
wire_units = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
wscale = {4:2,5:.0625,6:1,16:4,22:4,23:.125,26:16,28:4,31:2,37:2,40:.0625,41:.25,42:8,44:2,45:.125,49:2}
wire_sim = np.load('/work/wire_sim.npy')
def shift(a):
    out = np.zeros_like(a); out[:,1:] = a[:,:-1]; return out
def tap(arr,d):
    if d==0: return arr
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
pos = np.maximum(X[:,:,2],0); neg = np.maximum(-X[:,:,2],0)
h18 = H[:,:,18]; h25 = H[:,:,25]; h39 = H[:,:,39]; h3 = H[:,:,3]
h43=H[:,:,43]; h15=H[:,:,15]; h51=H[:,:,51]; h38=H[:,:,38]
print("delay: h18=16pos7 err", np.abs(h18-16*tap(pos,7)).max(), "h25=8neg7 err", np.abs(h25-8*tap(neg,7)).max())
qD = H[:,:,31]/2 + H[:,:,44]/2
print("h39=relu(h18[t-1]-16qD[t-1]) err", np.abs(h39-np.maximum(shift(h18)-16*shift(qD),0)).max())
P = H[:,:,12]/2
print("R1(h43)=relu(4P[t-1]+4*neg6[t-1]-4) err", np.abs(h43-np.maximum(4*shift(P)+4*shift(tap(neg,6))-4,0)).max())
print("R2(h15)=relu(0.25P[t-1]+pos6[t-1]-0.25) err", np.abs(h15-np.maximum(0.25*shift(P)+shift(tap(pos,6))-0.25,0)).max())
print("R3(h51)=relu(-8P[t-1]+4R1[t-1]+R3[t-1]) err", np.abs(h51-np.maximum(-8*shift(P)+4*shift(h43)+shift(h51),0)).max())
print("R4(h38)=relu(-4P[t-1]+32R2[t-1]+R4[t-1]) err", np.abs(h38-np.maximum(-4*shift(P)+32*shift(h15)+shift(h38),0)).max())
# h3 = 0.5 * g * neg(t-8), g=1 except wires v31,v44
g = np.ones((k,T))
g[wire_sim==8] = 0; g[wire_sim==13] = 0
print("h3 = 0.5 g neg8 err", np.abs(h3 - 0.5*g*tap(neg,8)).max())
# pulse parity register u27
h27 = H[:,:,27]/16
print("u27 rule: h27[t]=relu(8P[t-1]+h27[t-1])? err", np.abs(H[:,:,27]-np.maximum(8*shift(P)+H[:,:,27]*0+shift(H[:,:,27],1)*0+0,0)).max())
print("u27 uniq:", np.unique(h27), " relation to pulses:")
# reconstruct u27: check u27[t] = 0.5*u27[t-1]+8*P[t-1]? Let's fit: print sequence around pulse
for s in range(2):
    print("seq",s,"u27:", H[s,:20,27], H[s,185:195,27])
