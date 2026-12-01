# WHY: Fit centered offsets from folded biases, using exact kernel boundary multiplicities.
# All least-squares targets here are supplied parameter vectors.
import numpy as np
w=np.load("/work/source_weights.npz")
settings={1:(64,64,32,32,2,1,1,2),2:(32,32,16,16,2,1,2,1),
          3:(16,16,16,16,1,2,2,2),4:(8,8,8,8,1,1,1,1),
          5:(8,8,8,8,1,1,0,3),6:(8,8,8,8,1,1,3,0)}
out={}
for i in range(1,7):
    K=w[f"conv{i}_w"]
    H,Wid,Ho,Wo,stride,dil,py,px=settings[i]
    fy=np.array([np.mean((np.arange(Ho)*stride-py+y*dil>=0)&
                         (np.arange(Ho)*stride-py+y*dil<H)) for y in range(K.shape[2])])
    fx=np.array([np.mean((np.arange(Wo)*stride-px+x*dil>=0)&
                         (np.arange(Wo)*stride-px+x*dil<Wid)) for x in range(K.shape[3])])
    S=np.einsum("oiyx,y,x->oi",K,fy,fx)
    if i==4:
        A=np.zeros((96,96))
        for g in range(4): A[24*g:24*g+24,24*g:24*g+24]=S[24*g:24*g+24]
        S=A
    out[f"S{i}"]=S
    if i>1:
        b=w[f"conv{i}_b"]
        V=np.column_stack([S.sum(1),np.ones(len(b))])
        common,nbeta=np.linalg.lstsq(V,-b,rcond=None)[0]
        beta=-nbeta
        ridge={2:2.,3:2.,4:2.,5:.5,6:2.}[i]
        delta=np.linalg.solve(S.T@S+ridge*np.eye(S.shape[1]),
                              -S.T@(b+S.sum(1)*common-beta))
        mu=common+delta
        out[f"mu{i-1}"]=mu
        out[f"beta{i}"]=b+S@mu
        print(i,"boundary factors",fy,fx,
              "\n mean offset",common,"beta",beta,"offset range",np.round([mu.min(),mu.mean(),mu.max()],4),
              "beta residual std",np.std(out[f"beta{i}"]))
A=w["conv1_w"].sum((2,3))
v=np.linalg.lstsq(np.column_stack([A,np.ones(32)]),-w["conv1_b"],rcond=None)[0]
out["input_mean"]=v[:3]
out["beta1"]=w["conv1_b"]+A@v[:3]
print("input centering derived from biases",v[:3],"beta intercept",-v[-1],
      "beta residual std",np.std(out["beta1"]))
print("mu1",np.round(out["mu1"],4))
print("beta1",np.round(out["beta1"],4))
np.savez("/work/centering.npz",**out)
