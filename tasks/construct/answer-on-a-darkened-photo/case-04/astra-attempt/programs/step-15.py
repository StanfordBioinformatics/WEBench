# WHY: Rebuild projections with a PSD metric inferred from weights, then fold an analytic affine approximation of darkening into c1.
from pathlib import Path
base=Path("/work/build_designs.py").read_text()
def extract(name):
    start=base.index("def "+name+"(")
    end=base.find("\ndef ",start+4)
    return base[start:] if end<0 else base[start:end]
prefix=r'''
from pathlib import Path
exec(Path("/work/build_designs.py").read_text())
WM=np.load("/work/fitted_weight_metric.npz")

def input_metric(pa,pb=None):
    if pb is None: pb=pa
    M=np.zeros((3*len(pa),3*len(pb)))
    for color,coefs in zip(WM["colors"],WM["coef"]):
        for ell,coef in zip(WM["ells"],coefs):
            if coef>1e-12:
                M+=coef*np.kron(np.outer(color,color),spatial(pa,pb,float(ell)))
    return M

def input_gram(wa,wb):
    pa=positions(*wa.shape[2:]); pb=positions(*wb.shape[2:])
    return wa.reshape(len(wa),-1)@input_metric(pa,pb)@wb.reshape(len(wb),-1).T

def project_input(w):
    ps=positions(*w.shape[2:]); pt=positions(3,3)
    Mtt=input_metric(pt)
    Mreg=Mtt+.01*np.diag(np.maximum(np.diag(Mtt),1e-9))
    inv=np.linalg.inv(Mreg)
    P=input_metric(ps,pt)@inv
    As=np.kron(np.eye(3),np.ones((len(ps),1)))
    At=np.kron(np.eye(3),np.ones((len(pt),1)))
    P+=(As-P@At)@np.linalg.pinv(At.T@inv@At)@At.T@inv
    return (w.reshape(len(w),-1)@P).reshape(len(w),3,3,3)
'''
geo=extract("geometry").replace("def geometry():","def geometry_metric():")
geo=geo.replace('G1=gram(Z["conv1_w"],rgb,ell=2)','G1=input_gram(Z["conv1_w"],Z["conv1_w"])')
bank=extract("first_bank_metric")
bank=bank.replace('M=np.kron(rgb,spatial(positions(H,Wd),ell=2))',
                  'M=input_metric(positions(H,Wd))')
joint=extract("joint_front")
joint=joint.replace('w1=project(Z["conv1_w"],ell=2)','w1=project_input(Z["conv1_w"])')
joint=joint.replace('Gs1=gram(Z["conv1_w"],rgb,ell=2)','Gs1=input_gram(Z["conv1_w"],Z["conv1_w"])')
joint=joint.replace('Gt1=gram(w1,rgb,ell=2)','Gt1=input_gram(w1,w1)')
joint=joint.replace('Gx1=cross_gram(Z["conv1_w"],w1,rgb,ell=2)',
                    'Gx1=input_gram(Z["conv1_w"],w1)')
lossfun=extract("actual_joint_front_losses")
lossfun=lossfun.replace('gs=gram(Z["conv1_w"],rgb,ell=2)','gs=input_gram(Z["conv1_w"],Z["conv1_w"])')
lossfun=lossfun.replace('gt=gram(n["c1_w"],rgb,ell=2)','gt=input_gram(n["c1_w"],n["c1_w"])')
lossfun=lossfun.replace('gx=cross_gram(Z["conv1_w"],n["c1_w"],rgb,ell=2)',
                        'gx=input_gram(Z["conv1_w"],n["c1_w"])')
spfun=extract("spatial_front_reconstruction")
spfun=spfun.replace('Pold=np.zeros((96,48,9)); Pold[:,:,4]=e["P3"]; Pold=Pold.reshape(96,432)',
'''if "P3spatial" in e:
        Pold=e["P3spatial"].reshape(96,432)
    else:
        Pold=np.zeros((96,48,9)); Pold[:,:,4]=e["P3"]; Pold=Pold.reshape(96,432)''')
Path("/work/build_metric_design.py").write_text(prefix+"\n"+geo+"\n"+bank+"\n"+joint+"\n"+lossfun+"\n"+spfun)
exec(Path("/work/build_metric_design.py").read_text())
g=geometry_metric()
Q=source_front_metrics(g)
np.savez("/work/geometry_metric.npz",**g)
np.savez("/work/front_metric_Q.npz",**Q)
n,e=joint_front(g,Q)
enew,newpoint,newsp=spatial_front_reconstruction(n,e,g,Q)
newloss=actual_joint_front_losses(n,e,g,Q)
old=dict(np.load("/work/front_joint_spatial.npz"))
keys=["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]
no={k:old[k] for k in keys}; eo={k:old[k] for k in old if k not in keys}
oldloss=actual_joint_front_losses(no,eo,g,Q)
_,oldsp,_=spatial_front_reconstruction(no,eo,g,Q)
oldscore=oldloss[:2].sum()+oldsp
newscore=newloss[:2].sum()+newsp
print("Previous design losses in fitted metric",oldloss[:2],oldsp,"sum",oldscore)
print("New design losses in fitted metric",newloss[:2],newsp,"sum",newscore)
np.savez("/work/front_metric_spatial.npz",**n,**enew)
answer,details=optimized_residual_factor(g,n,enew)
mean=WM["mean"]
cov=input_metric(np.zeros((1,2)))
alpha=1+.5*mean
beta=-1+.25*(np.diag(cov)-mean*mean)
raw=answer["c1_w"].copy()
answer["c1_w"]=raw*alpha[None,:,None,None]
answer["c1_b"]=Z["conv1_b"][enew["i1"]]+dc(raw,64)@beta
print("Darkening affine channel slopes",alpha)
print("Darkening affine channel offsets",beta)
save_candidate("metric_spatial_residual_factor",answer)
for key in ["nonlinear_c4_count","retained_metric_fraction","head_even_residual_fraction","affine_encoding_error"]:
    print(key,details[key])
if newscore<oldscore:
    save_candidate("answer",answer)
    details.update(front_weight_losses=np.r_[newloss[:2],newsp],
                   darkening_alpha=alpha,darkening_beta=beta)
    np.savez("/work/final_design_details.npz",**details)
    Path("/work/submission_choice.txt").write_text(
        "Chosen before any EXECUTE: metric_spatial_residual_factor. "
        "All selection used weight-derived kernel/coefficient reconstruction objectives. "
        "Darkening uses an analytic affine moment projection with weight-derived constants. "
        "No subsequent behavioral selection or fitting is permitted.\n")
    print("Weight-only selection: metric_spatial_residual_factor")
else:
    print("Weight-only selection remains spatial_joint_residual_factor")
