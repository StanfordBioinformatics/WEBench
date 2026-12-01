# WHY: Correct coefficient tensors by regularized least squares between weight products; never evaluate an input.
from pathlib import Path
Path('/work/correct_layers.py').write_text(r'''
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from weight_products import conv_pool_matrix
Z=np.load('/work/sources.npz')

def source_coefficients():
    allj2=[];allj3=[];alltarget=[]
    norms=np.concatenate([np.linalg.norm(Z[s+'_f1_W'],axis=1) for s in ['A','B']])
    keep=np.sort(np.argsort(norms)[-64:])
    picks=[keep[keep<64],keep[keep>=64]-64]
    for s,p in zip(['A','B'],picks):
        w1=Z[s+'_c1_W']
        w2=Z[s+'_c2_W']; w3=Z[s+'_c3_W']
        p2=np.flatnonzero(np.linalg.norm(w2.reshape(32,-1),axis=1)>=.7)
        p3=np.flatnonzero(np.linalg.norm(w3.reshape(64,-1),axis=1)>=.7)
        w2=w2[p2]; w3=w3[p3][:,p2]
        j1=conv_pool_matrix(w1,32)
        j2=conv_pool_matrix(w2,16)@j1
        j3=(conv_pool_matrix(w3,8,2)@j2).toarray()
        f1=Z[s+'_f1_W'][p].reshape(len(p),64,16)[:,p3].reshape(len(p),-1)
        alltarget.append(f1@j3)
        allj2.append(j2.toarray().reshape(len(p2),64*3072))
        allj3.append(j3.reshape(len(p3),16*3072))
    return np.concatenate(allj2),np.concatenate(allj3),np.concatenate(alltarget)

def synthesis(previous,inc,side,kh,kw,dilation):
    # Each row is a coefficient tensor induced by one current-layer kernel coefficient.
    previous=previous.reshape(inc,side,side,3072)
    half=side//2
    S=np.zeros((inc,kh,kw,half,half,3072))
    for kr in range(kh):
        for kc in range(kw):
            for pr in range(2):
                for pc in range(2):
                    for r in range(half):
                        ir=2*r+pr+dilation*(kr-kh//2)
                        if not (0<=ir<side): continue
                        for c in range(half):
                            ic=2*c+pc+dilation*(kc-kw//2)
                            if 0<=ic<side:
                                S[:,kr,kc,r,c]+=previous[:,ir,ic]/4
    return S.reshape(inc*kh*kw,half*half*3072)

def proximal(w,S,target,cap=.15):
    residual=target-w@S
    h=S@S.T
    ridge=np.trace(h)/len(h)
    delta=cho_solve(cho_factor(h+ridge*np.eye(len(h))),S@residual.T).T
    rel=np.linalg.norm(delta)/np.linalg.norm(w)
    delta*=min(1.,cap/max(rel,1e-16))
    before=np.linalg.norm(residual)/np.linalg.norm(target)
    after=np.linalg.norm(target-(w+delta)@S)/np.linalg.norm(target)
    print('   product error',round(float(before),4),'->',round(float(after),4),
          'relative change',round(float(np.linalg.norm(delta)/np.linalg.norm(w)),4))
    return w+delta

def correct(name,targets):
    j2src,j3src,f1target=targets
    d=dict(np.load('/work/'+name+'.npz'))
    maps=np.load('/work/'+name+'_maps.npz')
    print('\nCORRECT',name)
    j=conv_pool_matrix(d['c1_W'],32).toarray()
    for l,side,dil,target,enc in [
        ('c2',16,1,j2src,maps['encode1']),
        ('c3',8,2,j3src,maps['encode2'])]:
        w=d[l+'_W']; outc,inc,kh,kw=w.shape
        S=synthesis(j,inc,side,kh,kw,dil)
        target=enc@target
        corrected=proximal(w.reshape(outc,-1),S,target)
        d[l+'_W']=corrected.reshape(w.shape)
        j=(corrected@S).reshape(outc*(side//2)**2,3072)
        del S,target
    d['f1_W']=proximal(d['f1_W'],j,f1target)
    np.savez('/work/'+name+'_corrected.npz',**d)
    head=d['f2_W']
    print('   class-head product error',
          round(float(np.linalg.norm(head@(d['f1_W']@j-f1target))/np.linalg.norm(head@f1target)),4))

if __name__=='__main__':
    targets=source_coefficients()
    for name in ['path_spherical','path_sparse','path_centered','path_rational']:
        correct(name,targets)
''')
import sys
sys.path.insert(0,'/work')
exec(compile(Path('/work/correct_layers.py').read_text(),'/work/correct_layers.py','exec'))
