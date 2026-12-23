import sys; sys.path.insert(0,'/home/user/MicroPathMamba-STM32N6')
import numpy as np, pandas as pd
from common import PatchDataset, eval_tf, list_folder
ext=list_folder('/tmp/data/CRC-VAL-HE-7K'); sub=pd.concat([d.sample(n=min(len(d),120),random_state=0) for _,d in ext.groupby('label')])
ds=PatchDataset(sub,eval_tf(224)); X=np.stack([ds[i][0].numpy() for i in range(len(ds))]); y=sub.label.values
np.savez('/tmp/q/ext_sub.npz',X=X,y=y); print(X.shape)
f=pd.read_csv('/tmp/kg3/MicroPathMamba-STM32N6/folds.csv'); tr=f[f.fold!=0]
for n in [512]:
    c=PatchDataset(tr.sample(n=n,random_state=0),eval_tf(224)); C=np.stack([c[i][0].numpy() for i in range(len(c))]); np.save(f'/tmp/q/calib{n}.npy',C)
print('ok')
