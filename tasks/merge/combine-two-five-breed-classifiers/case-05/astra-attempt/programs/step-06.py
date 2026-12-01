# WHY: Build soft channel-folding candidates by convex least squares between affine kernel weights.
from pathlib import Path
p=Path("/work/merge_weights.py")
s=p.read_text()
s=s.replace("def build(path,ells=(1.25,1.0,.75),color=2.,power=1.,spherical=True,refine=True):",
"""def simplex_fold(z,cent,labels,neighbors=5):
    from scipy.optimize import minimize
    coeff=np.zeros((len(z),len(cent)))
    for i in range(len(z)):
        sim=cent@z[i]
        ix=np.argsort(sim)[-neighbors:]
        if labels[i] not in ix:
            ix[0]=labels[i]
        Q=cent[ix]@cent[ix].T
        r=cent[ix]@z[i]
        start=np.zeros(len(ix)); start[np.argmax(sim[ix])]=1
        result=minimize(lambda a: .5*a@Q@a-a@r, start,
            jac=lambda a: Q@a-r, method="SLSQP",
            bounds=[(0,1)]*len(ix),
            constraints=[{"type":"eq","fun":lambda a:a.sum()-1,
                          "jac":lambda a:np.ones(len(a))}],
            options={"ftol":1e-12,"maxiter":100})
        a=np.maximum(result.x,0); a/=a.sum()
        coeff[i,ix]=a
    return coeff

def build(path,ells=(1.25,1.0,.75),color=2.,power=1.,spherical=True,refine=True,soft=0):""")
old='''        net[l+"_W"]=np.array(neww);net[l+"_b"]=np.array(newb)
        nxt=LAYERS[LAYERS.index(l)+1]'''
new='''        net[l+"_W"]=np.array(neww);net[l+"_b"]=np.array(newb)
        if soft:
            cent=metric(net[l+"_W"],net[l+"_b"],ell,color if l=="c1" else 1.)
            cent/=np.linalg.norm(cent,axis=1,keepdims=True)
            labels=np.argmax(U,axis=1)
            fold=simplex_fold(z,cent,labels,neighbors=5)
            U=norm[:,None]*((1-soft)*(U>0)+soft*fold)
        nxt=LAYERS[LAYERS.index(l)+1]'''
assert old in s
s=s.replace(old,new)
p.write_text(s)
exec(s)
import json
for name,ells,col,soft in [
    ("merge_soft",(1.25,1.,.75),2.,1.),
    ("merge_halfsoft",(1.25,1.,.75),2.,.5),
    ("merge_softsmooth",(2.,1.5,1.),2.,1.)
]:
    report=build("/work/"+name+".npz",ells,col,1.,soft=soft)
    print(name,json.dumps(report))
D=np.load("/work/sources.npz")
for source in ["A","B"]:
    mask=np.linalg.norm(D[source+"_f1_W"],axis=1)>1
    v=D[source+"_f1_W"][mask].reshape(-1,64,16).transpose(1,0,2).reshape(64,-1)
    v=v/np.linalg.norm(v,axis=1,keepdims=True)
    cos=v@v.T
    np.fill_diagonal(cos,-2)
    print(source,"c3 outgoing nearest cos",np.percentile(cos.max(1),[0,25,50,75,100]))
