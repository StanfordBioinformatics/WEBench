# WHY: Identify algebraic repair mechanisms and row-mixing damage from weight matrices, without computing network activations.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ["A1","A2","D1","D2"]]
B1=A1+D1; B2=A2+D2
us=[];vs=[]
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    us.append(u[:,0]);vs.append(v[0])
us=np.array(us);vs=np.array(vs)
print("Top head1 left-direction dot products\n",us@us.T)
print("Top head1 right-direction dot products\n",vs@vs.T)
u,s,v=np.linalg.svd(A1[:,:-1],full_matrices=False)
print("Source fc1 top singular values",s[:15])
for j in range(10):
    print(j,"top-right bias",vs[j,-1],"top-left/ones",sum(us[j])/np.sqrt(128),
          "source singular alignment L",np.abs(u[:,:4].T@us[j]),
          "R",np.abs(v[:4]@vs[j,:-1]))
    print("head1 entry mean/std",B1[j,:,:-1].mean(),B1[j,:,:-1].std(),
          "bias mean/min/max",B1[j,:,-1].mean(),B1[j,:,-1].min(),B1[j,:,-1].max(),
          "neg fraction",np.mean(B1[j,:,:-1]<0))
print("Source head1 mean/std",A1[:,:-1].mean(),A1[:,:-1].std(),"bias",A1[:,-1].mean(),A1[:,-1].min(),A1[:,-1].max())
print("Head2 row means (source, 0..9)")
print(np.array([C[:,:-1].mean(axis=1) for C in [A2,*B2]]))
print("head2 row sums over only positive source fc1 row means")
print("fc1 source row mean range",np.percentile(A1[:,:-1].mean(axis=1),[0,25,50,75,100]))
for i,j in [(7,9),(4,5),(4,2),(6,1),(3,0)]:
    print("\nPAIR",i,j)
    for k,D,B in [(1,D1,B1),(2,D2,B2)]:
        fac=np.vdot(D[i],D[j])/np.vdot(D[i],D[i])
        print("layer",k,"delta scalar",fac,"residual",np.linalg.norm(D[j]-fac*D[i]))
        print("difference sv",np.linalg.svd(B[j]-B[i],compute_uv=False)[:12])
    mix=B2[j]@np.linalg.pinv(B2[i])
    print("row mapping from",i,"to",j,"\n",mix)
    print("mix residual",np.linalg.norm(B2[j]-mix@B2[i]))
