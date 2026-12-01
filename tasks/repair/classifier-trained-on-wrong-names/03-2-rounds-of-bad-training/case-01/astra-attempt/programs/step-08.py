# WHY: Compare linear and Adam-style preconditioned fault directions against first-layer weight offsets and bias consistency, not network behavior.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
m=B.mean(0); C=(B-np.outer(B@m/(m@m),m))[:,:128]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]; T=[3,2,10]
Z=np.zeros((12,3)); K=np.zeros((12,3)); N=[]; differences=[]
for k,g in enumerate(groups):
    Z[g,k]=.5
    K[g,k]=-1/np.sqrt(12); K[T[k],k]=3/np.sqrt(12)
    s=[j for j in g if j!=T[k]]
    n1=np.zeros(12); n1[s[0]]=1/np.sqrt(2); n1[s[1]]=-1/np.sqrt(2)
    n2=np.zeros(12); n2[s[:2]]=1/np.sqrt(6); n2[s[2]]=-2/np.sqrt(6)
    N.extend([n1,n2])
    differences.extend([C[T[k]]-C[j] for j in s])
N=np.array(N).T
differences=np.array(differences)
r=A[:,:128].mean(1)*np.sqrt(128)
d=K@np.ones(3)/np.sqrt(3)
G=C.T@(Z-Z.mean(1,keepdims=True))
Qg=np.linalg.svd(G,full_matrices=False)[0][:,:2]
scales={"class_rms":np.sqrt(np.mean(C**2,axis=0)),
        "label_difference_rms":np.sqrt(np.mean(differences**2,axis=0))}
print("Baseline raw contrast rms range",[(k,np.quantile(v,[0,.25,.5,.75,1])) for k,v in scales.items()])
for name,scale in scales.items():
    for power in [0.,.5,1.]:
        for ridge in ([0.] if power==0 else [0.,1.]):
            s=(scale**2+ridge*np.median(scale**2))**(-power/2)
            u=s*(C.T@d)
            u-=Qg@(Qg.T@u)
            u/=np.linalg.norm(u)
            coef=u@r
            H=s[:,None]*(C.T@N)
            H-=Qg@(Qg.T@H); H-=np.outer(u,u@H)
            Qn=np.linalg.svd(H,full_matrices=False)[0]
            noise=np.mean((Qn.T@r)**2)
            bias=u@A[:,-1]
            print(name,"power",power,"ridge",ridge,
                  "coef",round(coef,6),"controlvar",round(noise,6),
                  "bias",round(bias,6),"predicted_bias",round(coef/np.sqrt(128),6),
                  "u_mean",round(u.mean(),6))
