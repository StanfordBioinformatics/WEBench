# WHY: Use a spatial weight-kernel reconstruction and contract it into the dense tail, without running a network.
from pathlib import Path
p=Path("/work/build_designs.py")
text=p.read_text()
text=text.replace('A3=map_channels(A3,e["P3"])','A3=source_to_front(A3,e)')
text=text.replace('A3=map_channels(adjoint(A3,g["R4"]),e["P3"])',
                  'A3=source_to_front(adjoint(A3,g["R4"]),e)')
addition=r'''
def source_to_front(A,e):
    if "P3spatial" in e:
        return adjoint(A,e["P3spatial"])
    return map_channels(A,e["P3"])

def spatial_front_reconstruction(n,e,g,Q):
    Css,Ctt,Cst=first_bank_metric(n["c1_w"],g["m1"][e["i1"]],g)
    ws=Z["conv2_w"].reshape(64,-1); wt=n["c2_w"].reshape(32,-1)
    S2,T2,X2=joint_rect(ws@Css@ws.T,wt@Ctt@wt.T,ws@Cst@wt.T,
                       1.46*g["m2"],1.46*g["m2"][e["i2"]])
    wp,pp=poolkernel(Z["conv3_w"]); pp+=.5
    w3=n["c3_w"]; pt=positions(3,3)
    Gs=gram(wp,S2,pos=pp)
    offsets=positions(3,3)
    Gx=np.zeros((96,48,9))
    Gt=np.zeros((48,9,48,9))
    cache={}
    for j,off in enumerate(offsets):
        Gx[:,:,j]=cross_gram(wp,w3,X2,pa=pp,pb=pt+2*off)
    for j,offj in enumerate(offsets):
        for k,offk in enumerate(offsets):
            delta=tuple((2*(offk-offj)).astype(int))
            if delta not in cache:
                cache[delta]=cross_gram(w3,w3,T2,pa=pt,pb=pt+np.array(delta))
            Gt[:,j,:,k]=cache[delta]
    Gx=Gx.reshape(96,432); Gt=Gt.reshape(432,432)
    S,T,X=joint_rect(Gs,Gt,Gx,g["m3"],np.repeat(g["m3"][e["i3"]],9))
    P=X@np.linalg.pinv(T+.03*np.diag(np.maximum(np.diag(T),1e-12)),rcond=1e-10)
    Pold=np.zeros((96,48,9)); Pold[:,:,4]=e["P3"]; Pold=Pold.reshape(96,432)
    def loss(F):
        R=S-F@X.T-X@F.T+F@T@F.T
        return float(np.sum(Q["Q3"]*R)/np.sum(Q["Q3"]*S))
    oldloss=loss(Pold); newloss=loss(P)
    enew=dict(e)
    enew["P3spatial"]=P.reshape(96,48,3,3)
    enew["P3"]=dc(enew["P3spatial"],8)
    return enew,oldloss,newloss
'''
p.write_text(text+addition)
exec(p.read_text())
g=dict(np.load("/work/geometry.npz")); Q=dict(np.load("/work/front_coefficient_metrics.npz"))
data=dict(np.load("/work/front_joint.npz"))
keys=["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]
n={k:data[k] for k in keys}; e={k:data[k] for k in data if k not in keys}
enew,oldloss,newloss=spatial_front_reconstruction(n,e,g,Q)
print("Third-block same-location joint weight-Gram loss",oldloss)
print("Third-block neighboring-location joint weight-Gram loss",newloss)
np.savez("/work/front_joint_spatial.npz",**n,**enew)
answer,details=optimized_residual_factor(g,n,enew)
save_candidate("spatial_joint_residual_factor",answer)
for key in ["nonlinear_c4_count","retained_metric_fraction","head_even_residual_fraction","affine_encoding_error"]:
    print(key,details[key])
if newloss<oldloss:
    save_candidate("answer",answer)
    details["third_block_spatial_weight_loss"]=np.array(newloss)
    np.savez("/work/final_design_details.npz",**details)
    Path("/work/submission_choice.txt").write_text(
        "Chosen before any EXECUTE: spatial_joint_residual_factor. "
        "All selections used weight-Gram/coefficient reconstruction objectives only. "
        "No subsequent behavioral selection or fitting is permitted.\n")
    print("Weight-only selection: spatial_joint_residual_factor")
else:
    print("Weight-only selection remains joint_residual_factor")
