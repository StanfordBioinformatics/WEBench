# WHY: Construct a weight-only repair and measure its algebraic size and protected subspaces.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
a=A[:,:128]; b=B[:,:128]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
unaffected=[0,1,3,6]; recipients=[4,8]; suppressed=[2,5,7,9,10,11]
ac=a-a.mean(1,keepdims=True)
energy=(ac*ac).sum(1)
x=(energy-energy.mean())/energy.std()
u,s,v=np.linalg.svd(ac,full_matrices=False)
ds=[];dt=[]
for r in [8,10,12,16]:
 X=np.column_stack((np.ones(128),x,u[:,:r]))
 co=np.linalg.lstsq(X,b.T,rcond=None)[0][:2].T
 ds.append(co[unaffected].mean(0)-co[suppressed].mean(0))
 dt.append(co[unaffected].mean(0)-co[recipients].mean(0))
ds=np.mean(ds,axis=0);dt=np.mean(dt,axis=0)
Bnew=B.copy()
Bnew[suppressed,:128]+=ds[0]+ds[1]*x
Bnew[recipients,:128]+=dt[0]+dt[1]*x
# Bias gradients lack the hidden-coordinate sparsity/dropout of weight gradients.
Bnew[suppressed,-1]+=1.8*ds[0]
Bnew[recipients,-1]+=1.8*dt[0]
groups=[[0],[1],[3],[6],[4,5,9,11],[2,7,8,10]]
C=np.zeros((12,6)); K=np.eye(12)
for k,g in enumerate(groups):
 C[g,k]=1/len(g)
 K[np.ix_(g,g)]-=np.ones((len(g),len(g)))/len(g)
C-=C.mean(0)
Q=np.zeros((12,2))
Q[4,0]=1;Q[[5,9,11],0]=-1/3
Q[8,1]=1;Q[[2,7,10],1]=-1/3
bn=Bnew[:,:128]
N=np.column_stack((np.ones(128),bn.T@C))
def protect(X):
 return X-N@np.linalg.lstsq(N,X,rcond=None)[0]
F=protect(bn.T@Q)
coef=np.linalg.lstsq(F,a.mean(1),rcond=None)[0]
bcoef=np.linalg.lstsq(F,A[:,-1],rcond=None)[0]
hh,ss,vv=np.linalg.svd(protect(bn.T@K),full_matrices=False)
H=hh[:,:6]
dc=-0.9*(F@coef)[:,None]*np.ones((1,128))
contrast=0.10*H@(H.T@ac)
dA=np.column_stack((dc+contrast,-0.9*F@bcoef))
# Represent the edit in its six-dimensional protected column space.
dA=H@(H.T@dA)
print("output correction coefficients: suppressed",ds,"recipients",dt)
print("corrected output means",bn.mean(1))
print("first-layer correction coefficients",coef,"bias",bcoef)
print("first-layer DC, contrast, total edit norms",np.linalg.norm(dc),np.linalg.norm(contrast),np.linalg.norm(dA))
print("first-layer original/repaired norms",np.linalg.norm(A),np.linalg.norm(A+dA))
print("first-layer edit singular values",np.linalg.svd(dA,compute_uv=False)[:14])
print("protected linear group-direction residual",np.linalg.norm(N.T@dA))
print("output edit norms by class",np.linalg.norm(Bnew-B,axis=1))
print("output unchanged unaffected:",np.array_equal(Bnew[unaffected],B[unaffected]))
np.savez("/work/repair_design.npz",Anew=A+dA,Bnew=Bnew,H=H,dA=dA,ds=ds,dt=dt,coef=coef,bcoef=bcoef)
