# WHY: Recover longer-range filter structure through a spatial, weight-only decoder;
# all matrix entries are contractions of filter tensors and the declared metric.
from pathlib import Path
p=Path("/work/construct.py")
s=p.read_text()
s=s.replace('sel3=sel,ell3=max(.6,ell/2),late_kernel=Klate)',
'''sel3=sel,ell3=max(.6,ell/2),late_kernel=Klate,
             source_proxy=Wa,projected_all=Wp,beta_source=beta_dark,beta_projected=beta_p,
             pre_source=gs,pre_projected=gp)''')
p.write_text(s+r'''

def third_spatial_decoder():
    E=np.load("/work/early_blocks.npz"); M=np.load("/work/middle_block.npz")
    ell=float(E["ell2"]); Wa=M["source_proxy"]
    sel=M["sel3"]; Wc=M["projected_all"][sel]
    pa=np.array([(y,x) for y in range(-2,4) for x in range(-2,4)])
    pc=np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
    shifts=np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
    n=len(sel); Gcross=np.empty((96,n,9)); Gdict=np.empty((n,9,n,9))
    cache={}
    for j,d in enumerate(shifts):
        Gcross[:,:,j]=tensor_gram(Wa,E["C2cross"],spatial_cov(pa,pc+2*d,ell),Wc)
        for k,e in enumerate(shifts):
            key=tuple(e-d)
            if key not in cache:
                cache[key]=tensor_gram(Wc,E["C2"],spatial_cov(pc,pc+2*(e-d),ell))
            Gdict[:,j,:,k]=cache[key]
    Gcross=Gcross.reshape(96,n*9); Gdict=Gdict.reshape(n*9,n*9)
    vs=np.diag(M["pre_source"]); vc=np.diag(M["pre_projected"])[sel]
    bs=M["beta_source"]; bc=M["beta_projected"][sel]
    Ks=M["C3source"]
    Kx=threshold_geometry(Gcross,bs,np.repeat(bc,9),vs,np.repeat(vc,9))
    Kd=threshold_geometry(Gdict,np.repeat(bc,9),va=np.repeat(vc,9))
    reg=.012*np.maximum(np.diag(Kd),np.mean(np.diag(Kd))*.05)
    D=Kx@np.linalg.inv(Kd+np.diag(reg))
    R=Ks-D@Kx.T-Kx@D.T+D@Kd@D.T
    Qlate=outgoing_metric(M["late_kernel"]); W4,_,_,_=residual_weights()
    Qres=outgoing_metric(W4)
    Q=.7*Qlate/np.trace(Qlate)+.3*Qres/np.trace(Qres)
    err=float(np.sum(Q*R)/np.sum(Q*Ks))
    print("spatial c3 decoder weighted tensor error",round(err,4))
    print("decoder coefficient quantiles",np.round(np.quantile(D,[0,.01,.5,.99,1]),4))
    print("source/student c3 proxy scale medians",
          round(float(np.median(np.sqrt(vs))),3),round(float(np.median(np.sqrt(vc))),3))
    np.savez("/work/middle_spatial_decoder.npz",D3sp=D.reshape(96,n,3,3),
             geometry_error=err)
''')
import sys
sys.path.insert(0,"/work")
import construct
construct.third_block()
construct.third_spatial_decoder()
