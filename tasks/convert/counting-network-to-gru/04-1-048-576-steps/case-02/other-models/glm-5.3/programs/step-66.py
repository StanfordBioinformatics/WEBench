# WHY: Fix h15/h51/h38 with P lag 2; verify h36's initial value handling.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,_ = X.shape
pos = np.maximum(X[:,:,2],0); neg = np.maximum(-X[:,:,2],0)
def tap(arr,d):
    if d==0: return arr
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
P = H[:,:,12]/2
for dl in range(0,4):
    e15 = np.abs(H[:,:,15]-np.maximum(0.25*tap(P,dl)+tap(pos,6)-0.25,0)).max()
    e51 = np.abs(H[:,:,51]-np.maximum(4*tap(H[:,:,43],1)+tap(H[:,:,51],1)-8*tap(P,dl),0)).max()
    e38 = np.abs(H[:,:,38]-np.maximum(32*tap(H[:,:,15],1)+tap(H[:,:,38],1)-4*tap(P,dl),0)).max()
    print("P lag %d: h15 err=%g h51 err=%g h38 err=%g" % (dl, e15, e51, e38))
# maybe pos lag differs for h15
for dl in range(4,9):
    e15 = np.abs(H[:,:,15]-np.maximum(0.25*tap(P,1)+tap(pos,dl)-0.25,0)).max()
    print("h15 pos lag %d (P lag1): err=%g" % (dl, e15))
# h36: h36[i]=relu(-0.5 h2[i-1]); h2=0.125 const -> 0; but h36[0]=0.0625. So h36[0]=b=0.0625. Check h36[0]
print("h36[:,0]:", np.unique(H[:,:,36][:,0]))
# Actually h36[i] = relu(W36 h[i-1] + b36) = relu(-0.5*0.125) = 0 for i>0; at i=0, h[-1]=0 => relu(0.0625)=0.0625
# So h36[0]=0.0625, h36[i>0]=0. verified.
# h13 uses h36[i-1]: at i=1: h36[0]=0.0625 contributes 0.5. So the SMH loads at dump idx 1 (step 2).
# h32 uses h36[i-1] similarly; h32[1] = relu(0.25*h11[0]+32*0.0625-2)
print("h32[:,1] pred:", np.maximum(0.25*tap(H[:,:,11],1)+32*tap(H[:,:,36],1)-2,0)[:,1], "actual:", H[:,:,32][:,1])
