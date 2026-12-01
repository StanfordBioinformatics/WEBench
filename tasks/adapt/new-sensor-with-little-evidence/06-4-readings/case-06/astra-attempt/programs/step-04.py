# WHY: Construct an affine physical reconstruction from posterior moments,
# then compose it algebraically with the unchanged source classifier.
import numpy as np
D = np.load("/work/source_arrays.npz")
Q = np.load("/work/calibration_posterior.npz")
C = np.load("/work/source_cov.npy")
planes = D["planes"].astype(int)
mu = D["mu"]
t, l, beta, w = Q["theta"], Q["logg"], Q["beta"], Q["weights"]
N = len(w)

def moments(start_all, stop_all):
    ww=w[start_all:stop_all]
    ww=ww/ww.sum()
    EA=np.zeros((12,12))
    em=np.zeros(12)
    ecov=np.zeros((12,12))
    emm=np.zeros((12,12))
    for start in range(start_all,stop_all,4000):
        stop=min(start+4000,stop_all)
        wc=ww[start-start_all:stop-start_all]
        A=np.zeros((stop-start,12,12))
        for b,ix in enumerate(planes):
            c=np.cos(t[start:stop,b])*np.exp(l[start:stop,b])
            s=np.sin(t[start:stop,b])*np.exp(l[start:stop,b])
            A[:,ix[0],ix[0]]=c
            A[:,ix[0],ix[1]]=-s
            A[:,ix[1],ix[0]]=s
            A[:,ix[1],ix[1]]=c
        sensor_means=A@mu+beta[start:stop]
        EA+=np.einsum("n,nij->ij",wc,A)
        em+=wc@sensor_means
        ecov+=np.einsum("n,nij->ij",wc,A@C@A.transpose(0,2,1))
        emm+=np.einsum("n,ni,nj->ij",wc,sensor_means,sensor_means,optimize=True)
    cov=ecov+emm-np.outer(em,em)
    cov=(cov+cov.T)/2
    cross=C@EA.T
    F=np.linalg.solve(cov,cross.T).T
    return EA,em,cov,F

EA,m_new,C_new,F=moments(0,N)
residual=C-F@EA@C
residual=(residual+residual.T)/2
answer={k:np.array(D[k],dtype=np.float64,copy=True)
        for k in ("mu","P","W1","b1","W2","b2","W3","b3")}
answer["mu"]=np.asarray(m_new,dtype=np.float64)
answer["P"]=np.asarray(D["P"]@F,dtype=np.float64)
np.savez("/work/answer.npz",**answer)
np.savez("/work/calibration_summary.npz",
         expected_A=EA,sensor_mean=m_new,sensor_cov=C_new,
         reconstruction=F,residual_cov=residual)
print("Submitted centering",m_new)
print("Predictive covariance eigenvalues",np.linalg.eigvalsh(C_new))
print("Relative reconstruction uncertainty eigenvalues",
      np.linalg.eigvalsh(D["P"]@residual@D["P"].T))
print("Moment-equation residual",np.max(np.abs(F@C_new-C@EA.T)))
_,m_a,_,F_a=moments(0,N//2)
_,m_b,_,F_b=moments(N//2,N)
print("Split-sample integration differences: mean max",np.max(np.abs(m_a-m_b)),
      "reconstruction max",np.max(np.abs(F_a-F_b)))
for k,a in answer.items():
    print(k,a.shape,a.dtype,"finite",np.isfinite(a).all(),"max abs",np.max(np.abs(a)))
