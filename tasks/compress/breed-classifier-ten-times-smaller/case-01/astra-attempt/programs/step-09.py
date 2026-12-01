# WHY: Incorporate the PSD weight-derived stem metric into coefficient projection.
# All calculations are on parameters and zero-padding operator geometry.
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,"/work")
from weight_ops import atoms, spatial_design
from compress import root

z=np.load("/work/source_weights.npz")
m=np.load("/work/stem_metric.npz")
a2=[(y,x,.25) for y in [0,1] for x in [0,1]]
src=atoms(range(-1,2),range(-2,3))
dst=atoms([-2,0,2],[-2,0,2],a2)
supports=src+dst
yy,xx=np.mgrid[:32,:32]
oy,ox=yy.ravel()*2,xx.ravel()*2

def gram(length):
    G=np.zeros((24,24))
    for a,sa in enumerate(supports):
        for b in range(a+1):
            total=0.
            for dy,dx,c in sa:
                va=(oy+dy>=0)&(oy+dy<64)&(ox+dx>=0)&(ox+dx<64)
                for ey,ex,d in supports[b]:
                    vb=(oy+ey>=0)&(oy+ey<64)&(ox+ex>=0)&(ox+ex<64)
                    r2=(dy-ey)**2+(dx-ex)**2
                    cov=float(r2==0) if length==0 else np.exp(-r2/(2*length*length))
                    total+=c*d*cov*np.mean(va&vb)
            G[a,b]=G[b,a]=total
    return G

Gss=np.zeros((45,45));Gtt=np.zeros((27,27));Gts=np.zeros((27,45))
coef=m["coefficients"].reshape(3,-1)
for ci,c in enumerate(m["colors"]):
    C=np.outer(c,c)
    for li,length in enumerate(m["lengths"]):
        G=gram(length)
        a=coef[ci,li]
        Gss+=a*np.kron(C,G[:15,:15])
        Gtt+=a*np.kron(C,G[15:,15:])
        Gts+=a*np.kron(C,G[15:,:15])
# Ten percent normalized generic-metric shrinkage prevents a singular color metric.
P,Q,G=spatial_design()[0]
C=.2*np.eye(3)+.8*np.ones((3,3))
oldss=np.kron(C,G)
oldtt=np.kron(C,Q)
oldts=np.kron(C,Q@P)
f=z["conv1_w"].reshape(32,-1)
scale=np.einsum("oi,ij,oj->",f,Gss,f)/np.einsum("oi,ij,oj->",f,oldss,f)
Gss=.9*Gss+.1*scale*oldss
Gtt=.9*Gtt+.1*scale*oldtt
Gts=.9*Gts+.1*scale*oldts
Pfull=np.linalg.solve(Gtt+1e-10*np.eye(27),Gts)
np.savez("/work/stem_projection.npz",Gss=Gss,Gtt=Gtt,Gts=Gts,P=Pfull)
p=f@Pfull.T
print("Stem metric retained energy:",
      np.einsum("oi,ij,oj->",p,Gtt,p)/np.einsum("oi,ij,oj->",f,Gss,f))
print("Target metric condition:",np.linalg.cond(Gtt))

path=Path("/work/compress.py")
s=path.read_text()
s=s.replace('head="soft", attention_scale=1., verbose=True):',
            'head="soft", attention_scale=1., verbose=True, fitted_stem=False):')
s=s.replace('    C={0:.2*np.eye(3)+.8*np.ones((3,3))}',
'''    if fitted_stem:
        sm=np.load("/work/stem_projection.npz")
        projected[1]=(source[1].reshape(32,-1)@sm["P"].T).reshape(32,3,9)
    C={0:.2*np.eye(3)+.8*np.ones((3,3))}''')
s=s.replace('        F[k]=whiten(source[k],C[k-1],metric[k-1][2])',
'''        if k==1 and fitted_stem:
            F[k]=source[k].reshape(32,-1)@root(sm["Gss"])
        else:
            F[k]=whiten(source[k],C[k-1],metric[k-1][2])''')
s=s.replace('        Fselect=whiten(projected[k],C[k-1],Q)',
'''        if k==1 and fitted_stem:
            Fselect=projected[k].reshape(32,-1)@root(sm["Gtt"])
        else:
            Fselect=whiten(projected[k],C[k-1],Q)''')
s=s.replace('        an=np.linalg.norm(whiten(approx,Cs,Q),axis=1)',
'''        if k==1 and fitted_stem:
            an=np.linalg.norm(approx.reshape(16,-1)@root(sm["Gtt"]),axis=1)
        else:
            an=np.linalg.norm(whiten(approx,Cs,Q),axis=1)''')
s=s.replace('    report={}', '    report={f"C{k}":v for k,v in C.items()}')
path.write_text(s)
import importlib, compress
importlib.reload(compress)
compress.build("/work/metric_candidate.npz",fitted_stem=True)
