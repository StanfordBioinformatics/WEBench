# WHY: Analyze co-selectivity and spectra of head weight tensors to distinguish possible confusion-cycle structures.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
F=W["fc2_w"]; H=W["fc1_w"]
U,s,Vt=np.linalg.svd(H,full_matrices=False)
heads={"fc2":F,"fc2_fc1":F@H}
for k in (4,8,16,32):
    heads[f"fc2_projected_{k}"]=F@U[:,:k]@U[:,:k].T
for name,A in heads.items():
    print("\n",name)
    for quad in ([0,1,3,7],[2,4,5,6]):
        Q=A[quad]
        Q=Q-Q.mean(0)
        G=Q@Q.T
        cos=G/np.sqrt(np.maximum(np.outer(np.diag(G),np.diag(G)),1e-20))
        print("quad",quad,"centered cosine\n",cos)
        print("centered eigenvalues",np.linalg.eigvalsh(G))
        if name!="fc2_fc1":
            order=np.argsort(Q,axis=0)
            co=np.zeros((4,4)); counts=np.zeros((4,4),int)
            for j in range(Q.shape[1]):
                first,second=order[-1,j],order[-2,j]
                gap=Q[first,j]-Q[order[-3,j],j]
                co[first,second]+=max(gap,0)**2
                counts[first,second]+=1
            print("top/runner-up weighted co-selectivity\n",co/(co.sum()+1e-20))
            print("top/runner-up counts\n",counts)
print("\nRaw head columns strongly favoring each cat unit: [column, all four cat weights, fc1 row norm]")
cats=[2,4,5,6]
C=F[cats]-F[cats].mean(0)
for k,u in enumerate(cats):
    margin=C[k]-np.max(np.delete(C,k,0),axis=0)
    ix=np.argsort(margin)[-10:][::-1]
    print("UNIT",u)
    print(np.column_stack((ix,F[cats][:,ix].T,np.linalg.norm(H[ix],axis=1))))
