# WHY: Compute a finite-grid metric for dense weight tensors and compare normalization scales;
# no network is evaluated on an input.
from pathlib import Path
p=Path("/work/construct.py")
p.write_text(p.read_text()+r'''

def dense_head_geometry():
    E=np.load("/work/early_blocks.npz"); M=np.load("/work/middle_block.npz")
    H=np.load("/work/head_uncompressed.npz"); LATE=np.load("/work/late_statistics.npz")
    sel=M["sel3"]; W3=M["projected_all"][sel]
    beta3=M["beta_projected"][sel]; var3=np.diag(M["pre_projected"])[sel]
    pc=np.array([(y,x) for y in [-1,0,1] for x in [-1,0,1]])
    ell=float(E["ell2"]); B=H["c4_w"][:,:,0,0]
    beta4=H["c4_beta"]; var4=H["c4_variance"]
    cache={}
    for dy in range(-7,8):
        for dx in range(-7,8):
            G=tensor_gram(W3,E["C2"],spatial_cov(pc,pc+2*np.array([dy,dx]),ell))
            C3cross=threshold_geometry(G,beta3,beta3,var3,var3)
            G4=B@C3cross@B.T
            cache[(dy,dx)]=threshold_geometry(G4,beta4,beta4,var4,var4)
    grid=np.array([(y,x) for y in range(8) for x in range(8)])
    field=np.empty((16,64,16,64))
    for i,a in enumerate(grid):
        for j,b in enumerate(grid):
            field[:,i,:,j]=cache[tuple(b-a)]
    field=field.reshape(1024,1024)
    field=(field+field.T)/2
    W=H["f1_w"]
    G=W@field@W.T
    G=(G+G.T)/2
    source_r=float(axis_cov(grid,grid,LATE["lengths6"]).mean())
    Gsrc=Z["fc1_w"]@((source_r+.25*(1-source_r))*LATE["C6"])@Z["fc1_w"].T
    F2=Z["fc2_w"]-Z["fc2_w"].mean(0,keepdims=True)
    Q=F2.T@F2
    # A fixed partial norm-restoration rule, not an output calibration.
    ratio=float(np.sum(Q*Gsrc)/max(np.sum(Q*G),1e-12))
    gain=float(np.clip(max(ratio,1e-6)**.25,.8,1.6))
    print("dense pre-rectification filter-scale medians (candidate/source)",
          round(float(np.median(np.sqrt(np.maximum(np.diag(G),0)))),4),
          round(float(np.median(np.sqrt(np.maximum(np.diag(Gsrc),0)))),4))
    print("class-weighted metric energy ratio",round(ratio,4),"partial restoration",round(gain,4))
    print("dense metric smallest eigenvalue",round(float(np.linalg.eigvalsh(G).min()),10))
    np.savez("/work/dense_geometry.npz",G=G,Gsource=Gsrc,gain=gain,field=field)

def write_answer():
    E=np.load("/work/early_blocks.npz"); M=np.load("/work/middle_block.npz")
    H=np.load("/work/head_uncompressed.npz"); LATE=np.load("/work/late_statistics.npz")
    DENSE=np.load("/work/dense_geometry.npz")
    gain=float(DENSE["gain"])
    W=H["f1_w"]*gain
    center=LATE["head_center"]
    b=center-W.reshape(128,16,64).sum(2)@H["c4_center"]
    G=DENSE["G"]*(gain*gain)
    K=threshold_geometry(G,center)
    F2=Z["fc2_w"]-Z["fc2_w"].mean(0,keepdims=True)
    Q=.95*(F2.T@F2)+.05*np.diag(np.sum(F2*F2,axis=0))
    sel,D,err=representatives_q(K,K,K,48,Q,ridge=.003)
    mean=normal_mean(center,np.sqrt(np.maximum(np.diag(G),1e-12)))
    out={k:E[k] for k in ["c1_w","c1_b","c2_w","c2_b"]}
    out.update({k:M[k] for k in ["c3_w","c3_b"]})
    out.update({k:H[k] for k in ["c4_w","c4_b"]})
    out["f1_w"]=W[sel]; out["f1_b"]=b[sel]
    out["f2_w"]=F2@D
    out["f2_b"]=Z["fc2_b"]-Z["fc2_b"].mean()+F2@(mean-D@mean[sel])
    out={k:np.asarray(v,dtype=np.float64) for k,v in out.items()}
    np.savez("/work/answer.npz",**out)
    np.savez("/work/final_head_projection.npz",selection=sel,decoder=D,
             geometry_error=err,normalization_gain=gain)
    print("f1 representatives",sel.tolist())
    print("head weighted tensor error",round(err,6))
    print("submitted parameter count",sum(a.size for a in out.values()))
    for k,a in out.items():
        print(k,a.shape,str(a.dtype),"finite",bool(np.isfinite(a).all()),
              "maxabs",round(float(np.max(np.abs(a))),5))
''')
import sys
sys.path.insert(0,"/work")
import construct
construct.dense_head_geometry()
construct.write_answer()
