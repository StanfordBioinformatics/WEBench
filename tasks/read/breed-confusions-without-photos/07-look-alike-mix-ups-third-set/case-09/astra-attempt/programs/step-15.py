# WHY: Back-project directions derived solely from classifier weights through transposed
# weight operators. These are algebraic visual summaries, not input-conditioned gradients
# or network activations; no forward network evaluation occurs.
import numpy as np
from scipy.ndimage import zoom, gaussian_filter
np.set_printoptions(precision=3,suppress=True,linewidth=160)

def tr(V,K,stride=1,dilation=1):
    # V is a direction obtained from weights, not a hidden activation.
    b,cout,h,w=V.shape
    co,ci,kh,kw=K.shape
    assert co==cout
    out=np.zeros((b,ci,(h-1)*stride+(kh-1)*dilation+1,
                  (w-1)*stride+(kw-1)*dilation+1),dtype=np.float64)
    for y in range(kh):
        for x in range(kw):
            out[:,:,y*dilation:y*dilation+h*stride:stride,
                      x*dilation:x*dilation+w*stride:stride]+=np.einsum(
                "bohw,oi->bihw",V,K[:,:,y,x],optimize=True)
    return out

H=np.asarray(W["fc2_w"])
H=H-H.mean(0,keepdims=True)
V=np.maximum(H,0)@np.asarray(W["fc1_w"])
V=np.maximum(V,0)[:,:,None,None]
for l in (6,5):
    V=np.maximum(tr(V,np.asarray(W[f"conv{l}_w"])),0)
    V/=np.linalg.norm(V.reshape(8,-1),axis=1)[:,None,None,None]
K4=np.zeros((96,96,3,3))
for g in range(4):
    K4[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24]
for i in range(96): K4[i,i,1,1]+=1
V=np.maximum(tr(V,K4),0)
V=np.repeat(np.repeat(V,2,axis=2),2,axis=3)/4
V=np.maximum(tr(V,np.asarray(W["conv3_w"]),dilation=2),0)
V/=np.linalg.norm(V.reshape(8,-1),axis=1)[:,None,None,None]
V=np.maximum(tr(V,np.asarray(W["conv2_w"]),stride=2),0)
V/=np.linalg.norm(V.reshape(8,-1),axis=1)[:,None,None,None]
P=tr(V,np.asarray(W["conv1_w"]),stride=2)
np.save("/work/weight_backprojections.npy",P)
print("Backprojection shape",P.shape)
print("RGB integrals\n",P.sum((2,3)))
print("RGB norms\n",np.linalg.norm(P.reshape(8,3,-1),axis=2))
print("First-layer coefficient integrals\n",V.sum((2,3)))
chars=np.array(list(" .:-=+*#%@"))
for j in range(8):
    Q=P[j].mean(0)
    Q=gaussian_filter(Q,2)
    Q=zoom(Q,(24/Q.shape[0],24/Q.shape[1]),order=1)
    Q=(Q-Q.min())/(Q.max()-Q.min()+1e-12)
    print("\nWeight direction for unit",j)
    for row in Q: print("".join(chars[np.clip((row*9).astype(int),0,9)]))
