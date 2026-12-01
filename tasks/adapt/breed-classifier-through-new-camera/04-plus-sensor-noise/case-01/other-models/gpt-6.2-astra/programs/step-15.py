# WHY: Add dark/bright camera transfer metrics to the regularized, DC-preserving conv2 weight-product correction.
from pathlib import Path
Path('/work/tworeg.py').write_text(r'''
import numpy as np
from scipy.linalg import null_space
from spat import makegrams
from tone import aligns
def regiongrams(W,o,info,S,bl,nom):
    gs=[nom]; gc=[np.ones(480)]
    align=aligns(W,bl)
    cal=info['cal']
    for side,sgn in [(1,-1),(2,1)]:
        # Mean scalar transfer in each tone range (secant and differential slopes).
        sl=.58*cal[side,:,2]+.42*cal[side,:,3]
        aux=dict(lin=o['conv1_w']*sl[None,:,None,None],
                 nt=np.broadcast_to(cal[side,:,4],(32,3)))
        gs.append(makegrams(W,o,aux,S))
        # Emphasise kernels pointing toward the corresponding half of luminance space.
        pref=1+sgn*(2/np.pi)*np.arcsin(align.clip(-.999,.999))
        gc.append(np.repeat(pref,15))
    return gs,gc
def update(w2,gs,gc):
    b=w2.reshape(64,480)
    B=np.kron(np.eye(32),np.ones((15,15)))
    G=np.zeros((480,480)); K=G.copy()
    # Includes a nominal component since many edges span both tone ranges.
    for q,(M,C,L),g in zip([.48,.26,.26],gs,gc):
        t=q*(.57*g[:,None]*g+.43*B*g)
        G+=t*M
        K+=t*(C-M)
    m=gs[0][0]
    d0=np.sqrt(np.diag(m))
    even=m**2/(d0*d0[:,None])
    G+=.50*even+np.diag(.50*d0**2)+.25*(m*B)
    P=np.kron(np.eye(32),null_space(np.ones((1,15))))
    delta=(P@np.linalg.solve(P.T@G@P,P.T@(K@b.T))).T
    return (b+delta).reshape(w2.shape)
''')
import sys
sys.path.insert(0,'/work')
from tworeg import *
from spat import setup,design,spat_report
mu,S,bl,m=setup(W)
o,info=design(W)
z=np.load('/work/grams.npz')
nom=tuple(z[k] for k in ('M','C','L'))
gs,gc=regiongrams(W,o,info,S,bl,nom)
v=update(W['conv2_w'],gs,gc)
spat_report(W,v,nom)
print("relative change vs spatial-only",np.linalg.norm(v-np.load('/work/spatial.npz')['conv2_w'])/np.linalg.norm(v))
o['conv2_w']=v
np.savez('/work/tworeg.npz',**o)
