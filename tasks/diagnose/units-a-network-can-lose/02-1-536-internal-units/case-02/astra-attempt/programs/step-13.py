# WHY: Complete first-layer exclusion with unique-kink certificates and a symbolic regional difference for the exceptional pair.
exec(open("/work/region_proofs.py").read())
import time
state=load_state(); start=time.time()
pair_certificate=None
for cell in range(11):
    R=np.load(f"/work/region_{cell}.npz")
    if not R["act"][47]: continue
    Z=R["Z"]; signs=R["signs"]
    changed=Z[[403,438]].copy()
    changed[0]-=.4375*A[47]
    changed[1]+=.375*A[47]
    original_ranges=np.array([affine_range(Z[j],signs) for j in [403,438]])
    new_ranges=np.array([affine_range(z,signs) for z in changed])
    if np.all((original_ranges[:,0]>1e-6)|(original_ranges[:,1]<-1e-6)) and np.all((new_ranges[:,0]>1e-6)|(new_ranges[:,1]<-1e-6)):
        old_on=original_ranges[:,0]>0; new_on=new_ranges[:,0]>0
        difference=(w[[403,438]]*new_on)@changed-(w[[403,438]]*old_on)@Z[[403,438]]
        if np.any(difference!=0):
            pair_certificate=(cell,original_ranges.tolist(),new_ranges.tolist(),difference.tolist())
            state[1][47,454]=False; state[1][454,47]=False
            break
print("47–454 non-silence certificate",pair_certificate)
last=10
for cell in range(11,31):
    missing=np.flatnonzero(state[2])
    if not len(missing): break
    i=int(missing[0])
    signs,act,Z,margin=region(1103+cell,{int(group[i]):int(orientation[i])})
    ranges=region_evidence(signs,Z)
    crossing=np.flatnonzero((ranges[:,0]<-1e-6)&(ranges[:,1]>1e-6))
    j=-1
    for candidate in crossing:
        ok,info=kink_rank_certificate(Z,int(candidate))
        if ok: j=int(candidate); break
    apply_region(state,act,Z,ranges,j)
    np.savez(f"/work/region_{cell}.npz",signs=signs,act=act,Z=Z,margin=margin,kink=j,ranges=ranges)
    last=cell; save_state(state)
    print("cell",cell,"forced first unit",i,"kink",j,"remaining first singles/mixed",state[2].sum(),
          "first pairs",state[1].sum()//2,"elapsed",round(time.time()-start,2),flush=True)
save_state(state)
print("first singles",np.flatnonzero(state[0]).tolist())
print("first mixed possibilities",np.flatnonzero(state[2]).tolist())
print("first pairs",np.transpose(np.nonzero(np.triu(state[1],1))).tolist())
print("last cell",last)
np.save("/work/last_region.npy",last)
