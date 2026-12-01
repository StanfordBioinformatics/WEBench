# WHY: Diagnose inhibitory weight shifts and candidate inactive channels from weight signs and sums alone.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
for s in ["base","A","B"]:
    print("\n",s)
    w=W[s+"_conv6_w"].reshape(128,-1)
    sums=w.sum(1)
    print("conv6 sums sorted",np.sort(sums))
    print("conv6 positive fractions sorted",np.sort((w>0).mean(1)))
    print("conv6 b",W[s+"_conv6_b"])
    f=W[s+"_fc1_w"]
    print("fc1 sums sorted",np.sort(f.sum(1)))
    print("fc1 positive fractions sorted",np.sort((f>0).mean(1)))
    if s!="base":
        d=w-W["base_conv6_w"].reshape(128,-1)
        u,z,v=np.linalg.svd(d,full_matrices=False)
        if v[0].sum()<0: u[:,0]*=-1;v[0]*=-1
        print("leading delta left coefficients",u[:,0]*z[0])
        print("leading right sign frac",np.mean(v[0]>0),"range",v[0].min(),v[0].max())
        print("coeff/sum corr",np.corrcoef(u[:,0]*z[0],sums)[0,1])
        ids=np.argsort(sums)
        print("64 smallest sum rows",ids[:64])
        print("fc1 column norms for small/large conv sums",
              np.quantile(np.linalg.norm(f[:,ids[:64]],axis=0),[0,.25,.5,.75,1]),
              np.quantile(np.linalg.norm(f[:,ids[64:]],axis=0),[0,.25,.5,.75,1]))
        print("fc1 sums restricted to 64 large conv sums sorted",np.sort(f[:,ids[64:]].sum(1)))
