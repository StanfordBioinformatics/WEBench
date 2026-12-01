# WHY: Add an analytic, centered nonlinear residual for the omitted conv6 ReLU,
# and compress the resulting coefficient bank directly in weight space.
from pathlib import Path
import shutil
shutil.copyfile("/work/answer.npz","/work/composed_affine_late_design.npz")
p=Path("/work/construct.py")
p.write_text(p.read_text()+r'''

def write_residual_head():
    E=np.load("/work/early_blocks.npz"); M=np.load("/work/middle_block.npz")
    S=np.load("/work/middle_spatial_decoder.npz"); H=np.load("/work/head_uncompressed.npz")
    LATE=np.load("/work/late_statistics.npz"); DG=np.load("/work/dense_geometry.npz")
    W4,_,_,_=residual_weights()
    # Coefficients of four regional averages of each conv6 pre-rectification channel.
    regional=np.zeros((512,128,8,8))
    for c in range(128):
        for ry in range(2):
            for rx in range(2):
                regional[c*4+ry*2+rx,c,ry*4:ry*4+4,rx*4:rx*4+4]=1/16
    regional=adjoint_weight_conv(regional,Z["conv6_w"])
    regional=adjoint_weight_conv(regional*LATE["p5"][None,:,None,None],Z["conv5_w"])
    regional=adjoint_weight_conv(regional*LATE["p4"][None,:,None,None],W4)
    regional=adjoint_weight_conv(regional,S["D3sp"])
    R=np.einsum("hip,ij->hjp",regional.reshape(512,48,64),H["decoder"],optimize=True).reshape(512,1024)
    # Verify an operator identity, not a network response.
    reconstructed=Z["fc1_w"]@(LATE["p6"][:,None]*R.reshape(128,4,1024).mean(1))
    op_error=np.linalg.norm(reconstructed-H["f1_w"])/np.linalg.norm(H["f1_w"])
    field=DG["field"]
    rawvar=np.einsum("ni,ij,nj->n",R,field,R,optimize=True)
    beta6=Z["conv6_b"]+CENT["dc6"]@LATE["m5"]
    sigma6=scale_from_center(LATE["m6"],beta6)
    subgrid=np.array([(y,x) for y in range(4) for x in range(4)])
    regional_correlation=float(axis_cov(subgrid,subgrid,LATE["lengths6"]).mean())
    desired=np.repeat(sigma6*np.sqrt(regional_correlation),4)
    restore=np.clip(desired/np.sqrt(np.maximum(rawvar,1e-12)),.6,2.5)**.5
    R*=restore[:,None]
    regstd=np.sqrt(np.maximum(rawvar,1e-12))*restore
    # Preserve source threshold/norm ratios; attenuate residuals according to
    # the retained linear scale, as suggested by their quadratic tensor term.
    regcenter=np.repeat(beta6/sigma6,4)*regstd
    reg_slope=ndtr(regcenter/regstd)
    attenuation=np.clip(regstd/np.repeat(sigma6,4),0,1)
    gain=float(DG["gain"])
    base=H["f1_w"]*gain
    basecenter=LATE["head_center"]
    basevar=np.diag(DG["G"])*gain*gain
    head_slope=ndtr(basecenter/np.sqrt(np.maximum(basevar,1e-12)))
    F2=Z["fc2_w"]-Z["fc2_w"].mean(0,keepdims=True)
    through=(F2*head_slope[None,:])@Z["fc1_w"]
    corr=np.repeat(through,4,axis=1)/4*attenuation[None,:]
    linear=-(corr*reg_slope[None,:])@R
    bank=np.vstack([base,R,linear,-linear])
    centers=np.r_[basecenter,regcenter,np.zeros(20)]
    coefficients=np.hstack([F2,corr,np.eye(10),-np.eye(10)])
    G=bank@field@bank.T
    G=(G+G.T)/2
    K=threshold_geometry(G,centers)
    target_cross=coefficients@K
    target_gram=target_cross@coefficients.T
    sel,Fout,err=representatives_q(target_gram,target_cross,K,48,np.eye(10),ridge=.003)
    means=normal_mean(centers,np.sqrt(np.maximum(np.diag(G),1e-12)))
    target_center=(Z["fc2_b"]-Z["fc2_b"].mean())+F2@means[:128]
    biasbank=centers-bank.reshape(len(bank),16,64).sum(2)@H["c4_center"]
    out={k:E[k] for k in ["c1_w","c1_b","c2_w","c2_b"]}
    out.update({k:M[k] for k in ["c3_w","c3_b"]})
    out.update({k:H[k] for k in ["c4_w","c4_b"]})
    out["f1_w"]=bank[sel]; out["f1_b"]=biasbank[sel]
    out["f2_w"]=Fout; out["f2_b"]=target_center-Fout@means[sel]
    out={k:np.asarray(v,dtype=np.float64) for k,v in out.items()}
    np.savez("/work/answer.npz",**out)
    np.savez("/work/final_residual_head.npz",selection=sel,coefficient_error=err,
             regional_restore=restore,attenuation=attenuation,operator_identity_error=op_error)
    print("regional/head operator identity relative error",float(op_error))
    print("selected head blocks:",{"source_head":int(np.sum(sel<128)),
          "regional_conv6":int(np.sum((sel>=128)&(sel<640))),"linear_correction":int(np.sum(sel>=640))})
    print("selected bank indices",sel.tolist())
    print("output-coefficient tensor error",round(err,6))
    print("regional curvature attenuation quantiles",np.round(np.quantile(attenuation,[0,.25,.5,.75,1]),3))
    print("parameter count",sum(x.size for x in out.values()),"all finite",all(np.isfinite(x).all() for x in out.values()))
    print("maximum absolute values",{k:round(float(np.max(np.abs(v))),4) for k,v in out.items()})
''')
import sys
sys.path.insert(0,"/work")
import construct
construct.write_residual_head()
