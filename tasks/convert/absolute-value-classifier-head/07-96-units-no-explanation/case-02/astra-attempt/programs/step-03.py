# WHY: Analyze only weight alignments, bias offsets, and output-column cancellation to identify compression mechanisms.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
S,b,A,c = (np.asarray(W[k]) for k in ['src_W','src_b','src_A','src_c'])
Q=np.load('/work/structure.npz')
rn=np.linalg.norm(S,axis=1)
U=S/rn[:,None]
dist=np.sqrt(np.maximum(0,2-2*np.abs(U@U.T)))
np.fill_diagonal(dist,0)
labs=fcluster(linkage(squareform(dist,checks=False),method='complete'),.02,criterion='distance')
print("W-only groups",len(np.unique(labs)))
for lab in np.unique(labs):
    ix=np.flatnonzero(labs==lab)
    if len(ix)>1:
        signs=np.sign(S[ix]@S[ix[0]])
        dirs=A[:,ix]*rn[ix][None,:]
        an=np.linalg.norm(dirs,axis=0)
        ac=(dirs.T@dirs)/(an[:,None]*an[None,:])
        print("units",ix.tolist(),
              "sign",signs.tolist(),
              "row norm",np.round(rn[ix],4).tolist(),
              "signed b/norm",np.round(signs*b[ix]/rn[ix],4).tolist(),
              "out norm",np.round(an,4).tolist(),
              "out cos",np.round(ac[np.triu_indices(len(ix),1)],4).tolist(),
              "margin",np.round(Q['mz'][ix]/Q['sz'][ix],3).tolist(),
              "diam",float(dist[np.ix_(ix,ix)].max()))
print("strong-margin units:")
for k in np.flatnonzero(np.abs(Q['mz']/Q['sz'])>1.4):
    print(k,"b",round(b[k],4),"Wnorm",round(rn[k],4),
          "Anorm",round(np.linalg.norm(A[:,k]),4),
          "mean",round(Q['mz'][k],4),"sd",round(Q['sz'][k],4))
np.save('/work/direction_labels.npy',labs)
