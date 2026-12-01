# WHY: Compare analytically defined drift-removal designs using weight geometry only.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; b=z["fc1_b"]; c=z["fc2_b"]
D=np.where(z["mislabel_matrix"].sum(1)>0)[0]
T=np.where(z["mislabel_matrix"].sum(0)>0)[0]
groups=[np.r_[np.where(z["mislabel_matrix"][:,t]>0)[0],t] for t in T]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
Bc=B-B.mean(1,keepdims=True)
d=Bc[D].mean(0); t=Bc[T].mean(0)
m=A.mean(1); mc=m-m.mean()
tp=mc*np.dot(mc,t)/np.dot(mc,mc)
designs={}
designs["row_center_only"]=Bc.copy()
designs["remove_donor_common"]=Bc.copy()
designs["remove_donor_common"][D]-=d
designs["equalize_D_T_averages"]=Bc.copy()
designs["equalize_D_T_averages"][D]-=d-t
designs["remove_D_and_T_mean_correlated_with_fc1_mean"]=Bc.copy()
designs["remove_D_and_T_mean_correlated_with_fc1_mean"][D]-=d
designs["remove_D_and_T_mean_correlated_with_fc1_mean"][T]-=tp
for name, C in designs.items():
    C=C-C.mean(0)
    print("\nDESIGN",name)
    print("row norms",np.linalg.norm(C,axis=1))
    print("Gram:\n",C@C.T)
    print("Group mean norms, donor contrast rms, target-minus-donor-mean norm, target alignment with donor group mean:")
    for ids in groups:
        ds=ids[:3]; target=ids[3]; u=C[ds].mean(0)
        print(np.linalg.norm(C[ids].mean(0)),
              np.sqrt(np.mean(np.sum((C[ds]-u)**2,axis=1))),
              np.linalg.norm(C[target]-u),
              np.dot(C[target],u)/np.dot(u,u))
    # All donor-target distances classified by group, compared to donor-donor distances.
    for same in [True,False]:
        dd=[]; dt=[]
        for i in D:
            for j in D:
                if i<j and (np.argmax(z["mislabel_matrix"][i])==np.argmax(z["mislabel_matrix"][j]))==same:
                    dd.append(np.sum((C[i]-C[j])**2))
            for j in T:
                if (z["mislabel_matrix"][i,j]>0)==same:
                    dt.append(np.sum((C[i]-C[j])**2))
        print("same group",same,"DD vs DT squared distance",np.mean(dd),np.mean(dt))
print("\nRecipient-common component aligned with fc1 row means:",np.linalg.norm(tp),"of",np.linalg.norm(t))
print("All-row centered fc2 singular values",np.linalg.svd(B-B.mean(0),compute_uv=False))
