# WHY: Verify out1 with the h12 term; determine h13/h35/h1/h32 exact formulas; verify out2 and out3 fully.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
out1_pred = 0.5 + 0.5*H[:,:,12] - 0.09375*H[:,:,18] - 8*H[:,:,15] + 0.1875*H[:,:,25] - 0.25*H[:,:,38] + 0.5*H[:,:,43] + 0.125*H[:,:,51]
print("out1 err:", np.abs(out1_pred - Y[:,:,1]).max())
# h13/h35: they are constant after t=3 (h13 = h35 = 0.269531 = 16*relu(x2(2))? 0.269531*64 = 17.25; 0.269531 = 16*0.016845? Let's see: seq with x2[1] (second input) negative: value = 0.26953125 = 17.25/64
# h13 = relu(8 h20 + 8 h36 - 0.5); h20 = -x2(2)/16 if negative; h36=0.0625 at t=1 only
# so h13[3] = relu(8*(-x2(2)/16) + 8*0.0625 - 0.5) = relu(-x2(2)/2 + 0.5)?? with x2(2)<0 gives positive
x2s = X[:,:,2]
v = 8*np.maximum(-x2s[:,1],0)/16
print("h13 predicted = relu(-x2(2)/2 + 0.5):", np.unique(np.round(np.maximum(v[:,None]*0+0,0),6)))
h13 = H[:,:,13]
# h13 nonzero only at seq 4 -> check
nz = np.argwhere(h13>0)
print("h13 nonzero:", nz[:10])
for s,t in nz[:5]:
    print("   s%d t%d h13=%g x2(2)=%g x2(1)=%g" % (s,t,h13[s,t], X[s,1,2], X[s,0,2]))
print("h35 nonzero times:", [(s,t) for s in range(k) for t in range(T) if H[s,t,35]>0][:8])
for s in range(k):
    tt = [t for t in range(T) if H[s,t,35]>0]
    if tt: print("seq %d h35>0 at %s value %g, x2(2)=%g" % (s, tt[:3], H[s,tt[0],35], X[s,1,2]))
# hypothesis: h13[2] = relu(-x2(2)/2 + 0.5)? check value 0.269531 with x2(2) = ?
print("0.26953125*2 =", 0.26953125*2, "; 1-0.5390625 =", 1-0.5390625)
# h1 = h1[t-1] + 2 h32[t-1] - 64 h36[t-1]; h32[1] = 0.25 h11[1] + 32 h36[1] - 2
h1=H[:,:,1]; h32=H[:,:,32]; h36=H[:,:,36]; h11=H[:,:,11]
print("h32[1] check: ", h32[:,1], " formula 0.25*h11[:,0]+32*h36[:,0]-2 =", 0.25*h11[:,0]+32*h36[:,0]-2)
print("h32[1] actual:", h32[:,1])
print("h36[1] values:", h36[:,0], " h11[:,0]:", h11[:,0])
print("h36[:,1]:", h36[:,1])
# h36[t] = relu(-0.5 h2[t-1]) = relu(-0.0625) = 0 for t>1. confirmed.
# h1[2] = h1[1] + 2 h32[1] - 64 h36[1]; h1[1] = relu(h1[0]+2h32[0]-64 h36[0]) = relu(0 + 2*0 - 64*0.0625)= relu(-4)=0
print("h1[1]:", h1[:,1], "pred:", np.maximum(0*h1[:,0]+2*h32[:,0]-64*h36[:,0],0))
print("h1[2] pred:", np.maximum(h1[:,1]+2*h32[:,1]-64*h36[:,1],0), " actual:", h1[:,2])
