# WHY: Identify algebraic relationships among head tensors, including centering, spectral edits, and class mixing.
import numpy as np
z=np.load("/work/heads.npz")
A1,A2,D1,D2=[z[k] for k in ["A1","A2","D1","D2"]]
B1=A1+D1; B2=A2+D2
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for k,A,D in [(1,A1,D1),(2,A2,D2)]:
    u,s,v=np.linalg.svd(A,full_matrices=False)
    print("SOURCE",k,"singular values",s[:15])
    for j in range(10):
        ud,sd,vd=np.linalg.svd(D[j],full_matrices=False)
        print("layer/cand",k,j,"leading overlap source left",np.round(ud[:,0]@u[:,:5],3),
              "right",np.round(vd[0]@v[:5].T,3),
              "row-mean cos",np.dot(ud[:,0],A[:,:-1].mean(1))/(np.linalg.norm(A[:,:-1].mean(1))),
              "common-col cos",vd[0,:-1].sum()/np.sqrt(128))
print("Uniform-column first-layer edits versus source row mean")
for j in [2,7]:
    x=-A1[:,:-1].mean(1); y=D1[j,:,:-1].mean(1)
    alpha=np.dot(x,y)/np.dot(x,x)
    print(j,alpha,np.linalg.norm(y-alpha*x),np.linalg.norm(y), "bias D",np.linalg.norm(D1[j,:,-1]))
print("Layer 1 shared subspaces (singular cosines)")
for i,j in [(0,8),(0,9),(1,4),(1,5),(3,6)]:
    ui,si,vi=np.linalg.svd(D1[i],full_matrices=False)
    uj,sj,vj=np.linalg.svd(D1[j],full_matrices=False)
    ri=np.sum(si>1e-6);rj=np.sum(sj>1e-6)
    print(i,j,"ranks",ri,rj,"left",np.linalg.svd(ui[:,:ri].T@uj[:,:rj],compute_uv=False),
          "right",np.linalg.svd(vi[:ri]@vj[:rj].T,compute_uv=False),
          "delta sv",np.linalg.svd(D1[i]-D1[j],compute_uv=False)[:15])
print("Output-row mixing decompositions, with residuals (weights only)")
for i,j in [(9,0),(4,1),(6,3),(0,8)]:
    T=np.linalg.lstsq(B2[j].T,B2[i].T,rcond=None)[0].T
    print("new/base",i,j,"residual",np.linalg.norm(B2[i]-T@B2[j]),"T\n",T)
print("FC2 candidate difference row norms")
for i,j in [(9,0),(4,1),(6,3),(0,8)]:
    print(i,j,np.linalg.norm(B2[i]-B2[j],axis=1))
