# WHY: Identify weight-space repair mechanisms through projections, centering, and cross-layer comparisons.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
def cos(a,b): return np.vdot(a,b)/np.linalg.norm(a)/np.linalg.norm(b)
for j in [0,1,3,4,5,7,8,9]:
    d,e=D[j]
    u,s,v=np.linalg.svd(d,full_matrices=False)
    print("\ncand",j)
    print("D1 principal right: mean,std,min,max,bias",v[0,:-1].mean(),v[0,:-1].std(),v[0,:-1].min(),v[0,:-1].max(),v[0,-1])
    print("D1 principal left: mean,std,min,max",u[:,0].mean(),u[:,0].std(),u[:,0].min(),u[:,0].max())
    print("D1 right cos uniform and A leading right",cos(v[0,:-1],np.ones(128)),cos(v[0],np.linalg.svd(A,full_matrices=False)[2][0]))
    print("D1 left cos A rowmean, bias",cos(u[:,0],A[:,:-1].mean(1)),cos(u[:,0],A[:,-1]))
    print("edit/source cos",cos(d,A),cos(e,B))
    print("repaired fc1 rowmean [min,median,max]",np.quantile((A+d)[:,:-1].mean(1),[0,.5,1]))
    print("repaired fc2 row means",(B+e)[:,:-1].mean(1))
    print("repaired fc2 row norms",np.linalg.norm((B+e)[:,:-1],axis=1))
    print("D2 right cos uniform",cos(np.linalg.svd(e,full_matrices=False)[2][0],np.ones(129)))
for j,k in [(4,5),(0,7),(7,9),(1,2),(3,8)]:
    print("\nFIT",j,k)
    for l in range(2):
        x,y=D[j][l],D[k][l]
        t=np.vdot(x,y)/np.vdot(x,x)
        r=y-t*x
        print("layer",l+1,"scale",t,"residual",np.linalg.norm(r),"top sv",np.linalg.svd(r,compute_uv=False)[:15])
