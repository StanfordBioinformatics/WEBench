# WHY: Evaluate closed-loop errors for pass 9 (weighted joint PCA, K=12, weight_B=2) and pass 10 (balanced truncation, K=12).
import numpy as np

data1 = np.load('/work/pass_1.npz')
B_out_true = data1['B__outputs']  # (8,256,4)

for pass_num in [9, 10]:
    try:
        data_pass = np.load(f'/work/pass_{pass_num}.npz')
        A_out = data_pass['A__outputs']
        answer_out = data_pass['answer__outputs']
        
        my_A = answer_out[:, :, 0:4]
        my_B = answer_out[:, :, 4:8]
        
        def metrics(y_true, y_pred):
            n_seq, T, k = y_true.shape
            yt = y_true.reshape(-1, k)
            yp = y_pred.reshape(-1, k)
            mse = np.mean(np.sum((yp - yt)**2, axis=1))
            y_mean = np.mean(yt, axis=0)
            denom = np.mean(np.sum((yt - y_mean)**2, axis=1))
            E = np.sqrt(mse / denom)
            last_mask = np.zeros(yt.shape[0], dtype=bool)
            for s in range(n_seq):
                last_mask[s*T + 192:s*T + 256] = True
            mse_last = np.mean(np.sum((yp[last_mask] - yt[last_mask])**2, axis=1))
            y_mean_last = np.mean(yt[last_mask], axis=0)
            denom_last = np.mean(np.sum((yt[last_mask] - y_mean_last)**2, axis=1))
            F = np.sqrt(mse_last / denom_last)
            return E, F
        
        E_A, F_A = metrics(A_out, my_A)
        E_B, F_B = metrics(B_out_true, my_B)
        print(f"Pass {pass_num}:")
        print(f"  E_A={E_A:.6f}, F_A={F_A:.6f}")
        print(f"  E_B={E_B:.6f}, F_B={F_B:.6f}")
        print(f"  max(E_A,E_B)={max(E_A,E_B):.6f}, max(F_A,F_B)={max(F_A,F_B):.6f}")
    except FileNotFoundError:
        print(f"Pass {pass_num} data not found.")
