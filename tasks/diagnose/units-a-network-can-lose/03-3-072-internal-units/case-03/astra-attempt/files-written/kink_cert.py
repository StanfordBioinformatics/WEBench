
import numpy as np
def kink_screen(H, active, target, Eint, Cint, verbose=True):
    # H uses denominator 8192; E uses 64; C uses 128.
    Hi=np.rint(H*8192).astype(np.int64)
    assert np.array_equal(Hi/8192,H)
    t=Hi[target]; p=int(np.argmax(np.abs(t)))
    pe=t[p]*Eint-Eint[:,p,None]*t
    ph=t[p]*Hi-Hi[:,p,None]*t
    coords=[q for q in range(13) if q!=p][:4]
    aa=np.flatnonzero(active); zz=np.flatnonzero(~active)
    pair=np.zeros((1536,1536),dtype=bool)
    single=np.zeros(1536,dtype=bool)
    original=np.flatnonzero(np.all(ph==0,axis=1))
    if verbose: print('original coincident hyperplanes',original.tolist())
    exceptions=[]
    for r in range(1536):
        D=Cint[r,aa,None]*pe[aa]
        F=ph[r]
        # Contributions from inactive units are zero.
        same=np.flatnonzero(np.all(D==F,axis=1))
        if np.all(F==0):
            single[zz]=True;pair[np.ix_(zz,zz)]=True
        if len(same):
            ids=aa[same];single[ids]=True
            pair[np.ix_(ids,zz)]=True;pair[np.ix_(zz,ids)]=True
            if r!=target: exceptions.append((r,'single',ids.tolist()))
        hashes={}
        for a,k in enumerate(map(tuple,D[:,coords].tolist())):
            hashes.setdefault(k,[]).append(a)
        for a,k in enumerate(map(tuple,(F[coords]-D[:,coords]).tolist())):
            for b in hashes.get(k,()):
                if b<=a: continue
                if np.array_equal(D[a]+D[b],F):
                    i,j=aa[a],aa[b]
                    pair[i,j]=pair[j,i]=True
                    if r!=target: exceptions.append((r,int(i),int(j)))
    np.fill_diagonal(pair,False)
    if verbose:
        print('kink-preserving first singles',single.sum(),'first pairs',np.count_nonzero(np.triu(pair,1)))
        print('cross-row matches',exceptions[:50], 'total',len(exceptions))
    return single,pair,original,exceptions
