import glob, os, numpy as np
from sklearn.metrics import roc_auc_score
def crit(name):
    v = []
    for f in glob.glob(os.path.join(os.environ.get('CAFT_WORK', './work'), 'select', 'preds', name, 'seed*', '*.npz')):
        z = np.load(f)
        if 0 < z['val_y'].sum() < len(z['val_y']): v.append(roc_auc_score(z['val_y'], z['val_probs']))
    return np.mean(v), len(v)
for n in ['std_gated', 'std_gatedme']:
    m, k = crit(n); print(f'{n}: mean validation ROC-AUC = {m:.4f} over {k} fold-seed runs')
