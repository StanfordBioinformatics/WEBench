# WHY: Measure class-associated first-layer filter properties using several
# weight-graph reductions, without evaluating network behavior.
import numpy as np
A=np.load("/work/weights_copy.npz")
K=A["conv1_w"]
dc=K.sum((2,3))
kn=np.linalg.norm(K.reshape(32,-1),axis=1)
Kd=dc/kn[:,None]
lum=Kd.sum(1)
red=(Kd[:,0]-Kd[:,2])
green=Kd[:,1]-(Kd[:,0]+Kd[:,2])/2
sp=np.sqrt(((K-K.mean((2,3),keepdims=True))**2).sum((1,2,3)))/kn
dy=np.sqrt(np.diff(K,axis=2).square().sum((1,2,3))) if hasattr(K,"square") else np.sqrt((np.diff(K,axis=2)**2).sum((1,2,3)))
dx=np.sqrt((np.diff(K,axis=3)**2).sum((1,2,3)))
features=np.stack([lum,red,green,sp,(dy-dx)/kn,np.abs(lum)],axis=1)
features=(features-features.mean(0))/features.std(0)
D=A["fc2_w"]-A["fc2_w"].mean(0)
saved={}
for mode in ["positive","sumpositive","energy","signedenergy","signed"]:
    def reduce(K):
        if mode=="positive": return np.maximum(K,0).sum((2,3))
        if mode=="sumpositive": return np.maximum(K.sum((2,3)),0)
        if mode=="energy": return np.sqrt((K*K).sum((2,3)))
        if mode=="signedenergy": return np.sqrt((K*K).sum((2,3)))*np.sign(K.sum((2,3)))
        return K.sum((2,3))
    for head in ["signed","positive"]:
        M=A["fc1_w"]
        if head=="positive": M=np.maximum(M,0)
        M=M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-12)
        R=D@M
        for l in [6,5,4,3,2]:
            M=reduce(A[f"conv{l}_w"])
            if l==4:
                T=np.eye(96)
                for g in range(4):
                    T[g*24:(g+1)*24,g*24:(g+1)*24]+=M[g*24:(g+1)*24]
                M=T
            M=M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-12)
            R=R@M
            # Remove common graph mode, retaining only class-discriminating coefficients.
            R-=R.mean(0)
        key=mode+"_"+head
        saved[key]=R
        P=R@features
        P=(P-P.mean(0))/np.maximum(P.std(0),1e-12)
        print("\n",key,": columns light, warm, green, edge, y-v-x, |light|")
        print(np.round(P,2))
np.savez("/work/graph_profiles.npz",**saved,features=features)
