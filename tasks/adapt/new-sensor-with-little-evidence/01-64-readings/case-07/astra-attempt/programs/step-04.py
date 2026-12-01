# WHY: Compose an analytic inverse-sensor correction with the source normalization; no network is run.
import numpy as np
D=np.load("/work/evidence.npz")
N=np.load("/work/source.npz")
H=np.load("/work/sensor_posterior.npz")
samples=H["samples"]
q=samples.reshape(-1,24)
pairs=D["planes"].astype(int); C=D["C"]; mu=N["mu"]; P=N["P"]
def moments_and_map(q):
    A=np.zeros((len(q),12,12))
    for b,(i,j) in enumerate(pairs):
        gc=np.exp(q[:,6+b])*np.cos(q[:,b])
        gs=np.exp(q[:,6+b])*np.sin(q[:,b])
        A[:,i,i]=gc; A[:,i,j]=-gs
        A[:,j,i]=gs; A[:,j,j]=gc
    # Predictive mean/covariance follow directly from x' = A x + beta.
    t=np.einsum("bij,j->bi",A,mu)+q[:,12:]
    tbar=t.mean(axis=0)
    Abar=A.mean(axis=0)
    V=(A@C@A.transpose(0,2,1)).mean(axis=0)
    V+=(t-tbar).T@(t-tbar)/len(q)
    # Best linear inverse for original readings:
    # x_est = mu + L (x' - tbar).
    L=np.linalg.solve(V,Abar@C).T
    return tbar,P@L,Abar,V
munew,Pnew,Abar,V=moments_and_map(q)
answer={k:np.array(N[k],dtype=np.float64,copy=True)
        for k in ["mu","P","W1","b1","W2","b2","W3","b3"]}
answer["mu"]=np.asarray(munew,dtype=np.float64)
answer["P"]=np.asarray(Pnew,dtype=np.float64)
for k,v in answer.items():
    assert np.isfinite(v).all() and np.max(np.abs(v))<=1e6
np.savez("/work/answer.npz",**answer)
# Monte Carlo stability checks concern the analytic transform, not classifier behavior.
maps=[]; means=[]
for chain in range(samples.shape[1]):
    mm,pp,_,_=moments_and_map(samples[:,chain,:])
    maps.append(pp); means.append(mm)
maps=np.asarray(maps); means=np.asarray(means)
U=P@C@P.T-Pnew@(Abar@C)@P.T
U=(U+U.T)/2
np.set_printoptions(precision=7,suppress=True,linewidth=140)
print("submitted new-sensor centering:",munew)
print("centering adjustment from deployment sample mean:",munew-D["mean"])
print("inverse-map chain SE, max entry:",np.max(maps.std(axis=0,ddof=1)/np.sqrt(len(maps))))
print("centering chain SE, max entry:",np.max(means.std(axis=0,ddof=1)/np.sqrt(len(means))))
print("moment-model residual covariance eigenvalues in source-normalized units:",np.linalg.eigvalsh(U))
print("unchanged classifier layers:",
      all(np.array_equal(answer[k],N[k]) for k in ["W1","b1","W2","b2","W3","b3"]))
print("saved tensors:",[(k,v.shape,str(v.dtype)) for k,v in answer.items()])
print("largest submitted absolute entry:",max(np.max(np.abs(v)) for v in answer.values()))
np.savez("/work/transform_summary.npz",mean=munew,normalizer=Pnew,
         expected_A=Abar,predictive_cov=V,residual_cov=U)
