# WHY: Form algebraic absolute-value groups and rank possible merges by covariance-weighted differences between weight tensors.
import numpy as np
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]
T=np.column_stack((S,b))
mom=np.load("/work/moments.npz"); mu=mom["mu"]; cov=mom["cov"]
H=np.zeros((129,129)); H[:128,:128]=cov+np.outer(mu,mu)
H[:128,128]=mu; H[128,:128]=mu; H[128,128]=1
pairs=np.load("/work/pairs.npz")["pairs"]
pos={3,14,22,42,71,74,82,93,98,105,112,120}
dead={16,38,67}
cancel={0,33,9,123,28,90,73,94}
used=set(pos)|dead|cancel
rows=[]; cols=[]; labels=[]
for i,j,s in pairs:
    if int(i) in used: continue
    ni=np.linalg.norm(T[i]); nj=np.linalg.norm(T[j])
    ui=T[i]/ni; uj=s*T[j]/nj
    bi=.5*A[:,i]*ni; bj=.5*A[:,j]*nj
    # Output-magnitude-weighted centroid of split/antipodal weight directions.
    wi=np.linalg.norm(bi); wj=np.linalg.norm(bj)
    v=(wi*ui+wj*uj)/(wi+wj)
    rows.append(v); cols.append(bi+bj); labels.append(f"{i},{j}")
    used|={int(i),int(j)}
for i in range(128):
    if i not in used:
        rows.append(T[i]); cols.append(.5*A[:,i]); labels.append(str(i))
U=np.array(rows); B=np.array(cols).T
n=np.sqrt(np.einsum("ij,jk,ik->i",U,H,U))
U/=n[:,None]; B*=n[None,:]
G=U@H@U.T
bn=np.linalg.norm(B,axis=0)
scores=[]
for i in range(len(U)):
    for j in range(i):
        r=abs(G[i,j]); s=np.sign(G[i,j])
        w=bn[i]/(bn[i]+bn[j])
        v=w*U[i]+(1-w)*s*U[j]
        di=np.sqrt(max(0,(U[i]-v)@H@(U[i]-v)))
        dj=np.sqrt(max(0,(s*U[j]-v)@H@(s*U[j]-v)))
        bound=(bn[i]*di+bn[j]*dj)/np.sqrt(12)
        oc=B[:,i]@B[:,j]/(bn[i]*bn[j])
        scores.append((bound,i,j,r,oc))
print("nonlinear groups",len(U))
print("best 35 pair bounds: bound, labels, input-correlation, output-correlation")
for z,i,j,r,oc in sorted(scores)[:35]:
    print(f"{z:.6f} {labels[i]:>7s} {labels[j]:>7s} {r:.5f} {oc:.5f}")
print("small nonlinear column norms:", sorted(zip(bn,labels))[:20])
np.savez("/work/grouped.npz",U=U,B=B,H=H,labels=np.array(labels),pos=np.array(sorted(pos)),dead=np.array(sorted(dead)),cancel=np.array(sorted(cancel)))
