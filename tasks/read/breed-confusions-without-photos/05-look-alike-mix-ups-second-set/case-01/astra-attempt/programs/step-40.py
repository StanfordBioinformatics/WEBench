# WHY: Summarize the texture diagnostic and build a fixed morphology-factorial probe bank.
import numpy as np
from pathlib import Path
Z=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(25,33)])
M=np.load("/work/texture_factorial_metadata.npy").reshape(-1,5)
np.save("/work/texture_factorial_logits.npy",Z)
D=(Z[:,3]-Z[:,6]).reshape(-1,2)
d=D[:,1]-D[:,0]
print("Matched texture: long-streaked minus rosette preference for unit 3 over 6")
print("Overall",float(d.mean()),"per batch",np.round(d.reshape(8,8).mean(axis=1),4))
print("Small/large texture scales",np.round(d.reshape(8,4,2).mean(axis=(0,1)),4))

src=Path("/work/three_d_probes.py").read_text()
src=src.replace("def render(j,v):","def render(j,v,color=0,pattern=0):")
old='''        rx=.325 if j!=6 else .36
        ry=.315 if j!=6 else .365
        add([0,0,0],[rx,ry,.245])
        add([-.078,-.12,.218],[.10,.071,.083],2)
        add([.078,-.12,.218],[.10,.071,.083],2)
        add([0,-.19,.17],[.085,.045,.08],2)
        add([0,-.09,.308],[.042,.022,.021],4)'''
new='''        rx=.325 if j!=6 else .35
        ry=.305 if j!=6 else .385
        if j==6:
            add([0,-.32,-.06],[.41,.38,.28])
            add([0,-.055,.22],[.085,.13,.075])
        add([0,0,0],[rx,ry,.245])
        if j==6:
            add([-.085,-.16,.26],[.115,.085,.095],2)
            add([.085,-.16,.26],[.115,.085,.095],2)
            add([0,-.235,.24],[.11,.05,.08],2)
            add([0,-.115,.36],[.047,.025,.025],4)
        else:
            add([-.078,-.12,.218],[.10,.071,.083],2)
            add([.078,-.12,.218],[.10,.071,.083],2)
            add([0,-.19,.17],[.085,.045,.08],2)
            add([0,-.09,.308],[.042,.022,.021],4)'''
assert old in src
src=src.replace(old,new)
src=src.replace(".60 if j==6 else .56",".66 if j==6 else .49")
src=src.replace("base=np.array(palettes[j][v%4])*rng.uniform(.92,1.08)",
'''base=np.array([[.72,.53,.31],[.55,.46,.35],[.64,.64,.60],[.39,.35,.30]][color])*rng.uniform(.92,1.08)''')
src=src.replace("if j in (3,5):\n        spacing=.12 if j==3 else .095",
                "if pattern==0:\n        spacing=.14")
src=src.replace("spot=np.exp(-((d-.8)/.34)**2) if j==3 else np.exp(-d*d*1.4)",
                "spot=np.exp(-((d-.8)/.34)**2)")
src=src.replace("if j==3:spot*=","if pattern==0:spot*=")
src=src.replace("col*=1-(.66 if j==3 else .62)*dark[...,None]","col*=1-.66*dark[...,None]")
old='''    if j==6:
        stripe=np.maximum(np.cos(x*44+3*np.sin(y*17)+coarse*2),0)**4
        col*=1-.36*stripe[...,None]
        ruff=(y<-.16)&(y>-.58)&(z>.02)
        col[ruff]=.65*col[ruff]+.35*np.array([.69,.65,.55])'''
new='''    if pattern==1:
        stripe=np.maximum(np.cos(x*44+3*np.sin(y*17)+coarse*2),0)**4
        col*=1-.36*stripe[...,None]
    if j==6:
        ruff=(y<-.16)&(y>-.61)&(z>.02)
        col[ruff]=.60*col[ruff]+.40*np.array([.72,.68,.59])'''
assert old in src
src=src.replace(old,new)
src=src.replace("rng.uniform(1.5,5.5,count) if j==6","rng.uniform(5.0,11.0,count) if j==6")
old="    img=gaussian_filter(np.clip(img,0,1),[.35,.35,0])"
new='''    # Fixed, thin projected whiskers on both morphologies.
    for side in [-1,1]:
        for k in range(5):
            a=np.array([side*.08,-.14-k*.012,.36 if j==6 else .30])
            b=np.array([side*(.45+.025*k)*(1.15 if j==6 else 1),-.08-.065*k,.33])
            c=(a+b)/2+np.array([0,.02,0])
            for t in np.linspace(0,1,70):
                q=R@((1-t)**2*a+2*t*(1-t)*c+t*t*b)
                fx=(q[0]/scale+.5)*(N-1)
                fy=(.5-(q[1]+(.04 if close else .26))/scale)*(N-1)
                ix=int(round(fx));iy=int(round(fy))
                if 0<=ix<N and 0<=iy<N:
                    img[iy,ix]=.68*img[iy,ix]+.32*np.array([.81,.79,.71])
    img=gaussian_filter(np.clip(img,0,1),[.35,.35,0])'''
assert old in src
src=src.replace(old,new)
# Do not invoke the original bank builder.
ns={"__name__":"morphology_module"}
exec(compile(src,"morphology_probes.py","exec"),ns)
Path("/work/morphology_probes.py").write_text(src)
metadata=[]
for batch in range(8):
    X=[];meta=[]
    for color in range(4):
        for pattern in range(2):
            for morph in range(2):
                j=3 if morph==0 else 6
                X.append(ns["render"](j,batch+24,color,pattern))
                meta.append([batch,color,pattern,morph])
    np.save(f"/work/morphology_{batch:02d}.npy",np.stack(X))
    metadata.append(meta)
np.save("/work/morphology_metadata.npy",np.array(metadata))
print("Saved eight fixed morphology batches (128 probes).")
