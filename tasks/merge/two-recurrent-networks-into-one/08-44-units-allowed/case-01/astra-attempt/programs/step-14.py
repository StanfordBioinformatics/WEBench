# WHY: Complete the same matrix-only optimization and encode its result as a GRU by the previously stated construction.
import sys,time,numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from weight_reduction import objective,unpack
x=np.load("/work/refined_vector.npy")
res=minimize(objective,x,jac=True,method="L-BFGS-B",
             options={"maxiter":10000,"maxls":40,"maxcor":50,"ftol":1e-13,"gtol":2e-9})
a,g,b,Hmap=unpack(res.x); Hmap=.01*Hmap
print("optimizer",res.message,"iterations",res.nit,"matrix objective",res.fun,
      "gradient norm",np.linalg.norm(res.jac))
np.save("/work/refined_vector.npy",res.x)
np.savez("/work/refined12.npz",a=a,g=g,d=b,H=Hmap,objective=res.fun)
S=np.load("/work/shared16.npz"); D=np.load("/work/linear_parts.npz"); W0=np.load("/work/sources.npz")
power=np.eye(12); bound=np.zeros(12)
for _ in range(2048):
    bound+=np.sum(np.abs(power@g),axis=1)+np.abs(power@b)
    power=power@a
scale=1e-4/max(bound)
I=np.zeros((3,44,8)); R=np.zeros((3,44,44))
bi=np.zeros((3,44)); bh=np.zeros((3,44)); V=np.zeros((8,44))
I[2,:12]=2*scale*g; R[2,:12,:12]=4*(a-.5*np.eye(12)); bi[2,:12]=2*scale*b
for p,off,coff,yoff in [("A",0,12,0),("B",48,28,4)]:
    K,L=D[p+"_K"],D[p+"_L"]
    E=S["U"][off:off+48]@Hmap/scale
    Wi=W0[p+"_W_ih"].reshape(3,64,8); Wh=W0[p+"_W_hh"].reshape(3,64,64)
    b0=W0[p+"_b_ih"].reshape(3,64); b1=W0[p+"_b_hh"].reshape(3,64)
    ids=np.arange(coff,coff+16)
    for gate in range(3):
        I[gate,ids]=Wi[gate,K]; bi[gate,ids]=b0[gate,K]; bh[gate,ids]=b1[gate,K]
        R[gate][np.ix_(ids,ids)]=Wh[gate][np.ix_(K,K)]
        R[gate,ids,:12]=Wh[gate][np.ix_(K,L)]@E
    V[yoff:yoff+4,:12]=W0[p+"_V"][:,L]@E
    V[yoff:yoff+4,ids]=W0[p+"_V"][:,K]
answer=dict(W_ih=I.reshape(132,8),W_hh=R.reshape(132,44),
            b_ih=bi.reshape(132),b_hh=bh.reshape(132),V=V,c=np.r_[W0["A_c"],W0["B_c"]])
np.savez("/work/answer.npz",**answer)
print("maximum entry",max(np.max(np.abs(v)) for v in answer.values()),"scale",scale)
# Save disjoint validation batches for fixed-candidate evaluation.
X=np.load("/work/validation_inputs.npy")
for start in range(8,128,5):
    np.save(f"/work/val_{start}.npy",X[start:min(start+5,128)])
