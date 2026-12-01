# WHY: Test robustness of weight-derived associations using regularized inverses of weight matrices.
# All least-squares factors are between supplied weights, not activations or examples.
import numpy as np
A=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
M={}
for i in [1,2,3,5,6]:
    M[i]=A[f"conv{i}_w"].sum((2,3))
M[4]=np.eye(96)
for gr in range(4):
    M[4][24*gr:24*(gr+1),24*gr:24*(gr+1)]+=A["conv4_w"][24*gr:24*(gr+1)].sum((2,3))
F=A["conv1_w"]
rgb=M[1]
e=np.linalg.norm(F.reshape(32,-1),axis=1)
dc=np.linalg.norm(rgb,axis=1)/np.sqrt(15)
tex=np.sqrt(np.maximum(e**2-dc**2,0))
properties=np.c_[rgb.sum(1),rgb@np.array([1.,0.,-1.]),rgb@np.array([-.5,1.,-.5]),tex]
D=A["fc2_w"]-A["fc2_w"].mean(0)
out={}
for frac in [.1,1.,10.]:
    for rect in [False,True]:
        T=D.copy()
        for mat in [A["fc1_w"]]+[M[i] for i in [6,5,4,3,2]]:
            gram=mat@mat.T
            inverse=np.linalg.solve(gram+np.eye(len(gram))*np.trace(gram)/len(gram)*frac,mat)
            T=T@inverse
            T-=T.mean(1,keepdims=True)
            if rect: T=np.maximum(T,0)
        T-=T.mean(0,keepdims=True)
        out[f"{frac}_{rect}"]=T
        C=T@properties
        C/=np.maximum(np.linalg.norm(C,axis=0,keepdims=True),1e-15)
        print("ridge",frac,"positive",rect,"[luminance,warm,green,texture]\n",C)
np.savez("/work/inverse_directions.npz",**out)
