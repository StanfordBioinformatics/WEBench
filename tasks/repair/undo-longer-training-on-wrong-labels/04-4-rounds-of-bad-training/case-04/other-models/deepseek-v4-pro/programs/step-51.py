# WHY: Analyze the unaffected rows to find the balance between shared mean and individual variation.
import numpy as np

W2 = W['fc2_w']
unaff = [0,1,4,7]
rows = W2[unaff]  # 4x128
mean_row = np.mean(rows, axis=0)
print("Norm of mean row:", np.linalg.norm(mean_row))
residuals = rows - mean_row
res_norms = np.linalg.norm(residuals, axis=1)
print("Residual norms:", res_norms)
print("Average residual norm:", np.mean(res_norms))
# Total variance per row: norm^2 = mean_norm^2 + residual_norm^2 (if residuals orthogonal to mean)
# Check if residuals are orthogonal to mean
for i in unaff:
    print(f"Dot(mean, residual {i}):", np.dot(mean_row, residuals[i]))
print("Norms of rows:", np.linalg.norm(rows, axis=1))
