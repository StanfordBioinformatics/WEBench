# WHY: Analyze exact pooled weight products and weight-tensor symmetry; no inputs or activations are used.
import numpy as np
z=np.load("/work/folded.npz")
C,b,F,H,gamma,beta=[z[k] for k in ["C","b","F","H","gamma","beta"]]
P=np.zeros((7,8))
for k in range(7):
    for r in range(8):
        if 0 <= r-(k-3) < 8:
            P[k,r]=1/8
Cp=(C.reshape(128,128,7)@P).reshape(128,-1)
Hc=H-H.mean(0)
M=Hc.T@Hc
metric=M+np.diag(np.diag(M))
eig,V=np.linalg.eigh(metric)
G=(V*np.sqrt(eig))@V.T
for name,mat in [("pooled C",Cp),("pooled FC",F@Cp),
                 ("pooled HFC",Hc@F@Cp),("weighted pooled FC",G@F@Cp)]:
    sv=np.linalg.svd(mat,compute_uv=False)
    frac=np.cumsum(sv**2)/np.sum(sv**2)
    print(name,"sv",np.round(sv[:20],4))
    print("energy 4,8,12,16,24,32",frac[np.array([4,8,12,16,24,32])-1])
# Tensor norms follow directly from inner products of the folded weight rows.
# T_m = sum_i outgoing[:,i] * gamma_i * (unit_filter_i ** tensor_power m).
U=C/np.linalg.norm(C,axis=1)[:,None]
K=U@U.T
for name, A in [("fc1", F*gamma[None,:]),("fc2 product", (Hc@F)*gamma[None,:])]:
    B=A.T@A
    norms=[np.sqrt(max(0,np.sum(B*(K**m)))) for m in [1,2,3,4]]
    print(name,"weight tensor norms orders 1..4",np.round(norms,5),
          "constant vector norm",np.linalg.norm(A.sum(1)))
print("pooled kernel tap metric eigenvalues",np.linalg.eigvalsh(P@P.T))
print("importance metric condition",eig[-1]/eig[0])
np.savez("/work/weight_analysis.npz",P=P,Cp=Cp,G=G,metric=metric)
