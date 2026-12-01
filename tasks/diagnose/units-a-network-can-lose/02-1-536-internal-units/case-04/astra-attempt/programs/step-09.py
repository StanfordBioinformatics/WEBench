# WHY: Exhaustively prune removal sets using exact hyperplane-matching necessities on full-dimensional regions.
import numpy as np,pickle,time
D=np.load("/work/source_copy.npz")
with open("/work/geometry.pkl","rb") as f:G=pickle.load(f)
with open("/work/reference_cells.pkl","rb") as f:refs=pickle.load(f)
R=np.c_[D["W1"],D["b1"]];V=D["W2"]
Ri=np.rint(R*64).astype(np.int64); Vi=np.rint(V*128).astype(np.int64)
assert np.array_equal(Ri/64,R) and np.array_equal(Vi/128,V)
S1=np.ones(768,bool); FF=np.triu(np.ones((768,768),bool),1)
FS=np.ones((768,768),bool)
records=[]
for ci,j in refs:
    mask=G["cells"][ci][3]
    M=V[:,mask]@R[mask];M[:,-1]+=D["b2"]
    Mi=np.rint(M*8192).astype(np.int64)
    assert np.array_equal(Mi/8192,M)
    r=Mi[j]//np.gcd.reduce(abs(Mi[j]))
    p=int(np.argmax(abs(r)))
    RP=Ri*r[p]-Ri[:,p,None]*r
    RP[~mask]=0
    MP=Mi*r[p]-Mi[:,p,None]*r
    assert np.flatnonzero(np.all(MP==0,axis=1)).tolist()==[j]
    matchpair=np.zeros((768,768),bool)
    matchsingle=np.zeros((768,768),bool) # i, retained second row l
    for l in range(768):
        terms=Vi[l,:,None]*RP
        td={}
        for i,row in enumerate(terms):
            key=tuple(row)
            td.setdefault(key,[]).append(i)
        target=MP[l]
        inds=td.get(tuple(target))
        if inds is not None:matchsingle[inds,l]=True
        for key,inds in td.items():
            other=td.get(tuple(target-np.asarray(key,dtype=np.int64)))
            if other is not None:
                matchpair[np.ix_(inds,other)]=True
    FF&=matchpair
    nmatch=matchsingle.sum(axis=1)
    S1&=nmatch>0
    FS[nmatch==0]=False
    inds=np.flatnonzero(nmatch==1)
    if len(inds):
        ls=np.argmax(matchsingle[inds],axis=1)
        FS[inds,ls]=False
    records.append((ci,j,int(S1.sum()),int(FF.sum()),int(FS.sum())))
    print("after reference",ci,j,"first singletons",int(S1.sum()),
          "first pairs",int(FF.sum()),"mixed pairs",int(FS.sum()),flush=True)
print("surviving first singles",np.flatnonzero(S1).tolist())
print("surviving first pairs",np.argwhere(FF).tolist())
if FS.sum()<100:print("surviving mixed pairs",np.argwhere(FS).tolist())
np.savez("/work/pruned_sets.npz",S1=S1,FF=FF,FS=FS,records=np.array(records))
