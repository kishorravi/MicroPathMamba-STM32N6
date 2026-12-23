import sys; sys.path.insert(0,'/home/user/MicroPathMamba-STM32N6')
import numpy as np, pandas as pd
from common import PatchDataset, eval_tf
f=pd.read_csv('/tmp/kg3/MicroPathMamba-STM32N6/folds.csv'); va=f[f.fold==0]
sub=pd.concat([d.sample(n=120,random_state=1) for _,d in va.groupby('label')])
ds=PatchDataset(sub,eval_tf(224)); X=np.stack([ds[i][0].numpy() for i in range(len(ds))]); np.savez('/tmp/q/val_sub.npz',X=X,y=sub.label.values); print(X.shape)
