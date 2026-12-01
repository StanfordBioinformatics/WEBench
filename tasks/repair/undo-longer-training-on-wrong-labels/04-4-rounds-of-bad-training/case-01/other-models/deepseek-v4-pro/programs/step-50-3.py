# WHY: Load logits from pass_2 (source) and pass_4 (gs) and compare predictions.
import numpy as np

data_src = np.load('/work/pass_2.npz')['source__outputs']
data_gs = np.load('/work/pass_4.npz')['answer_gs__outputs']

print("Source predictions:", np.argmax(data_src, axis=1))
print("GS predictions:", np.argmax(data_gs, axis=1))

# For each input, see if the change is consistent with mislabeling.
M = W['mislabel_matrix']
for i in range(len(data_src)):
    pred_src = np.argmax(data_src[i])
    pred_gs = np.argmax(data_gs[i])
    # True class possibilities from source: any j such that M[j, pred_src] == 1
    possible_true = np.where(M[:, pred_src] == 1)[0]
    print(f"Input {i}: src={pred_src} -> gs={pred_gs}, possible true={possible_true}")
    if pred_gs in possible_true:
        print("  OK")
    else:
        print("  CHANGED TO OUTSIDE GROUP")
