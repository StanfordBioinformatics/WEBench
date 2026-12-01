# WHY: Apply necessary algebraic conditions for silence over whole activation regions, exhaustively to all singleton/pair sets.
import numpy as np
from pathlib import Path
code=r'''
import numpy as np
D=np.load('/work/source_arrays.npz')
C=D['W2']; v=D['W3'].ravel()
def filter_cell(cell,ff,fs,ss,verbose=False):
    H,G=cell['H'],cell['G']
    active=cell['active']; positive=cell['ups']>1e-6
    # For second-only sets, cancellation on a nonempty active open set
    # requires equality of the weighted affine preactivation polynomials.
    weighted=v[:,None]*G
    for j,k in zip(*np.where(ss)):
        if j==k:
            if positive[j]: ss[j,k]=False
        elif positive[j] or positive[k]:
            if np.any(weighted[j]+weighted[k]!=0) or v[j]*v[k]>=0:
                ss[j,k]=False
    fs[np.ix_(~active,positive)]=False
    for j in cell['kinks']:
        p=np.argmax(abs(G[j,:12]))
        origmatch=np.all(G*G[j,p]==G[:,p,None]*G[j],axis=1)
        target=np.sum(v[origmatch]*abs(G[origmatch,p]))
        ii,kk=np.where(ff)
        relevant=active[ii]|active[kk]
        ii,kk=ii[relevant],kk[relevant]
        for start in range(0,len(ii),256):
            i=ii[start:start+256]; k=kk[start:start+256]
            GN=G[None,:,:]-C[:,i].T[:,:,None]*H[i,None,:]
            GN-=C[:,k].T[:,:,None]*H[k,None,:]*(i!=k)[:,None,None]
            matches=np.all(GN*G[j,p]==GN[:,:,p,None]*G[j],axis=2)
            jumps=np.sum(matches*v[None,:]*abs(GN[:,:,p]),axis=1)
            bad=jumps!=target
            ff[i[bad],k[bad]]=False
        # For mixed-layer sets, subtract the kink contribution of the
        # removed second-layer unit after accounting for the first removal.
        ii=np.flatnonzero(np.any(fs,axis=1)&active)
        if len(ii):
            GN=G[None,:,:]-C[:,ii].T[:,:,None]*H[ii,None,:]
            matches=np.all(GN*G[j,p]==GN[:,:,p,None]*G[j],axis=2)
            contrib=matches*v[None,:]*abs(GN[:,:,p])
            jumps=contrib.sum(axis=1)
            fs[ii] &= ((jumps[:,None]-contrib)==target)
    if verbose:
        print('remaining ff/fs/ss',np.sum(ff),np.sum(fs),np.sum(ss))
    return ff,fs,ss
'''
Path('/work/filter_tools.py').write_text(code)
exec(code)
ff=np.triu(np.ones((192,192),bool))
fs=np.ones((192,192),bool)
ss=np.triu(np.ones((192,192),bool))
for c in range(4):
    print('cell',c)
    ff,fs,ss=filter_cell(np.load(f'/work/cell_{c}.npz'),ff,fs,ss,True)
np.savez('/work/candidates.npz',ff=ff,fs=fs,ss=ss)
print('first-layer units in remaining ff',np.flatnonzero(np.any(ff,axis=0)|np.any(ff,axis=1)).tolist())
print('second-layer units in remaining ss',np.flatnonzero(np.any(ss,axis=0)|np.any(ss,axis=1)).tolist())
print('remaining mixed sets',np.argwhere(fs).tolist() if fs.sum()<100 else int(fs.sum()))
