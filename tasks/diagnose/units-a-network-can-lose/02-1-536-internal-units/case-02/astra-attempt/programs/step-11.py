# WHY: Bound affine preactivations on a certified activation region and test a kink's uniqueness under up to two first-layer removals.
exec(open("/work/region_proofs.py").read())
import time
R=np.load("/work/region_0.npz")
signs=R["signs"]; act=R["act"]; Z=R["Z"]
start=time.time()
ranges=np.array([affine_range(z,signs) for z in Z])
cross=np.flatnonzero((ranges[:,0]<-1e-6)&(ranges[:,1]>1e-6))
print("regional positive-capable rows",np.sum(ranges[:,1]>1e-6))
print("crossing rows",cross.tolist())
chosen=-1
for j in cross[:8]:
    ok,info=kink_rank_certificate(Z,int(j))
    print("rank certificate",int(j),ok,info)
    if ok:
        chosen=int(j); break
np.savez("/work/region_0.npz",signs=signs,act=act,Z=Z,margin=R["margin"],kink=chosen,ranges=ranges)
print("elapsed",time.time()-start)
