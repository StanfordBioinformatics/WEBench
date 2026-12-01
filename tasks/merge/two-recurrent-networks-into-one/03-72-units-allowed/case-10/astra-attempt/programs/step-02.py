# WHY: Analyze weight-only connectivity, row signatures, and singular values to locate compressible or shared substructures.
import numpy as np
import networkx as nx
D = np.load('/work/sources.npz')
for p in ['A','B']:
    wi, wh = D[p+'_W_ih'].reshape(3,64,8), D[p+'_W_hh'].reshape(3,64,64)
    bi,bh=D[p+'_b_ih'].reshape(3,64),D[p+'_b_hh'].reshape(3,64)
    print('\nSOURCE', p)
    print('unit: input-nnz(r,z,n); recurrent-nnz(r,z,n); row norms(r,z,n); V norm')
    for u in range(64):
        print(u, np.count_nonzero(wi[:,u],axis=1).tolist(),
              np.count_nonzero(wh[:,u],axis=1).tolist(),
              np.round(np.linalg.norm(wh[:,u],axis=1),3).tolist(),
              round(np.linalg.norm(D[p+'_V'][:,u]),3))
    G=nx.DiGraph()
    G.add_nodes_from(range(64))
    dest,src=np.where(np.any(wh!=0,axis=0))
    G.add_edges_from(zip(src.tolist(),dest.tolist()))
    print('SCCs',list(nx.strongly_connected_components(G)))
    print('input SV', np.linalg.svd(wi.reshape(192,8),compute_uv=False))
    print('recurrent SV', np.linalg.svd(wh.reshape(192,64),compute_uv=False))
    sig=np.concatenate([wi.transpose(1,0,2).reshape(64,-1),bi.T,bh.T],axis=1)
    dist=np.linalg.norm(sig[:,None]-sig[None,:],axis=2)
    np.fill_diagonal(dist,np.inf)
    print('nearest signature distances',np.round(np.min(dist,axis=1),6))
