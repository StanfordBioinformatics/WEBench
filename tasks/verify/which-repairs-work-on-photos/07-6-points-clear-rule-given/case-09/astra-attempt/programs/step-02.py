# WHY: Compare weight-only repair signatures with the median, including row identity.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/head_edits.npz")
b1,b2,d1,d2=(z[k] for k in ("base1","base2","d1","d2"))
features={
    "fc1_rowmean_step":d1[:,:,:-1].mean(axis=2),
    "fc2_weight_change":d2[:,:,:-1],
    "fc1_bias_change":d1[:,:,-1],
    "fc2_bias_change":d2[:,:,-1],
}
np.set_printoptions(precision=4,suppress=True,linewidth=180)
dist=[]
print("Feature distances from coordinate-wise median:")
for name,f in features.items():
    med=np.median(f,axis=0)
    ds=np.linalg.norm((f-med).reshape(10,-1),axis=1)
    dist.append(ds)
    print(name)
    print(" median norm:",np.linalg.norm(med)," median edit norm:",np.median(np.linalg.norm(f.reshape(10,-1),axis=1)))
    print(" distances:",ds)
dist=np.stack(dist,axis=1)
print("Distances normalized by column median:")
print(dist/np.median(dist,axis=0))
print("Sum:",(dist/np.median(dist,axis=0)).sum(axis=1))
print("RMS:",np.sqrt(((dist/np.median(dist,axis=0))**2).mean(axis=1)))

for name,base,ds in (("fc1",b1,d1),("fc2",b2,d2)):
    ref=base[:,:-1]
    ref=ref-ref.mean(axis=1,keepdims=True)
    print("\nCentered row alignment:",name)
    for j in range(10):
        repaired=(base+ds[j])[:,:-1]
        centered=repaired-repaired.mean(axis=1,keepdims=True)
        costs=((centered[:,None,:]-ref[None,:,:])**2).sum(axis=2)
        nn=np.argmin(costs,axis=1)
        row,col=linear_sum_assignment(costs)
        own=np.sqrt(np.diag(costs).sum())
        aligned=np.sqrt(costs[row,col].sum())
        cos=(centered*ref).sum(axis=1)/(np.linalg.norm(centered,axis=1)*np.linalg.norm(ref,axis=1)+1e-30)
        print(j,"nearest own",np.sum(nn==np.arange(len(nn))),
              "assigned own",np.sum(row==col),"own/aligned",round(own,4),round(aligned,4),
              "cosine min/median",np.round([cos.min(),np.median(cos)],4),
              ("assignment "+str(col.tolist())) if name=="fc2" else "")
print("\nfc2 bias changes:\n",d2[:,:,-1])
