# WHY: Compare analytic, label-informed inverse edits using weight geometry only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
un=np.array([1,2,7,10]); bad=np.array([0,4,5,6,8,11])
M=np.asarray(W["mislabel_matrix"]); L=np.eye(12)-M.T
groups=[[9,0,5,6],[3,4,8,11]]
def balance(A,B,scale=2.1):
    s=A.sum(1); r=np.linalg.norm(A,axis=1)
    q=(s+np.sqrt(s*s+(scale*r)**2))/2; q/=q.mean()
    v=.5*(1+s/np.sqrt(s*s+(scale*r)**2))
    C=B-B.mean(0); P=C-np.outer(C@v/(v@v),v)
    z=np.sum(P*P,axis=1); y=B@q/(v@q)
    coef=np.linalg.lstsq(np.c_[np.ones(4),z[un]],y[un],rcond=None)[0]
    d=coef[0]+coef[1]*z-y; d[un]=0
    return B+np.outer(d,v),d
def gaps(T):
    T=T-T.mean(0)
    T=T-T.mean(1,keepdims=True)
    C=T@T.T/np.outer(np.linalg.norm(T,axis=1),np.linalg.norm(T,axis=1))
    return np.array([C[g[0],g[1:]].mean()-
                     (C[g[1],g[2]]+C[g[1],g[3]]+C[g[2],g[3]])/3 for g in groups])
B0,d0=balance(A,B)
C=B0-B0.mean(0)
Q=np.eye(128)-np.linalg.pinv(C[un])@C[un]
F=C@A; F-=F.mean(1,keepdims=True)
DA=Q@C.T@L@F
print("rank-six A correction: norm",np.linalg.norm(DA),
      "max",abs(DA).max(),"rank",np.linalg.matrix_rank(DA))
print("linear unaffected leakage:",np.linalg.norm(C[un]@DA))
print("Each row: lambda_A, lambda_B, ||dA||, ||dB||, B group gaps, BA group gaps, mean A-alignment victim/unaffected")
for la in [0., .10, .20, .30]:
    Ar=A+la*DA
    for lb in [0., .10, .20, .30]:
        Bu=B+lb*L@C
        Br,dr=balance(Ar,Bu)
        Cr=Br-Br.mean(0)
        align=np.sum((Cr@Ar)**2,1)/np.sum(Cr**2,1)
        print(la,lb,np.linalg.norm(Ar-A),np.linalg.norm(Br-B),
              gaps(Br),gaps(Br@Ar),align[bad].mean(),align[un].mean())
np.savez("/work/analytic_basis.npz",DA=DA,B_balanced=B0,C=C,L=L,Q=Q)
