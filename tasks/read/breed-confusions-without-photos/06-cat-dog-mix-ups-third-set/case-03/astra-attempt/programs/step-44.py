# WHY: Consolidate saved EXECUTE results and report direct descriptive contrasts.
# This does not fit or optimize any weights, images, or answer parameters.
import numpy as np,json
from scipy.special import softmax
np.set_printoptions(precision=4,suppress=True,linewidth=180)
meta=json.load(open("/work/probe_metadata.json"))
Z=np.load("/work/measured_logits.npy")
chunks=json.load(open("/work/focus_indices.json"))
for b,inds in enumerate(chunks):
    Z[inds]=np.load(f"/work/pass_{20+b}.npz")["source__outputs"]
np.save("/work/measured_logits.npy",Z)
print("Measured images:",np.isfinite(Z[:,0]).sum(),"passes: 35")
pairs=[(0,2),(1,7),(3,6),(4,5)]
names=["Abyssinian","Bengal","Chihuahua","Egyptian Mau","Japanese Chin","Maine Coon","Pomeranian","Yorkshire Terrier"]
def inds(kind,j):
    return [i for i,m in enumerate(meta) if np.isfinite(Z[i,0]) and m["kind"]==kind and m.get("breed")==j]
print("\nPortrait means")
for j in range(8):
    ids=inds("portrait",j)
    print(j,names[j],"n",len(ids),"mean P",softmax(Z[ids],axis=1).mean(0))
for kind in ["portrait","swatch"]:
    print("\nPair contrast: swapped-minus-unswapped, by probe family:",kind)
    for a,b in pairs:
        ia,ib=inds(kind,a),inds(kind,b)
        if not ia or not ib:continue
        da=Z[ia,b]-Z[ia,a];db=Z[ib,a]-Z[ib,b]
        print((a,b),"n",len(ia),len(ib),"individual",round(float(da.mean()),4),
              round(float(db.mean()),4),"sum",round(float(da.mean()+db.mean()),4))
controls={}
for i,m in enumerate(meta):
    if m["kind"]=="control" and np.isfinite(Z[i,0]):
        controls[(m["variant"],m["coat"],m["morph"])]=Z[i]
differences=[]
for k,c,m in controls:
    if m==0 and (k,c,2) in controls:
        differences.append((k,c,controls[k,c,0]-controls[k,c,2]))
D=np.stack([d for k,c,d in differences])
print("\nMatched control cat-like minus dog-like logit changes")
print("matched pairs:",len(D),"mean:",D.mean(0))
# Predicted cat/dog assignments under the current interpretation, shown only
# as direct paired output contrasts, not as a trained classification rule.
for cu,du in [(2,0),(7,1),(3,6),(4,5)]:
    d=D[:,cu]-D[:,du]
    print("cat-unit",cu,"dog-unit",du,"mean change",round(float(d.mean()),4),
          "positive count",int((d>0).sum()),"/",len(d))
print("\nMatched effects by coat (cat-like minus dog-like):")
for c in range(8):
    sub=np.stack([d for k,cc,d in differences if cc==c])
    print(c,"n",len(sub),"2-0",round(float((sub[:,2]-sub[:,0]).mean()),3),
          "7-1",round(float((sub[:,7]-sub[:,1]).mean()),3),
          "3-6",round(float((sub[:,3]-sub[:,6]).mean()),3),
          "4-5",round(float((sub[:,4]-sub[:,5]).mean()),3))
