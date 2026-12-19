"""Per-class sensitivity/specificity/PPV/F1, macro-F1 bootstrap CI, MUS/STR/DEB errors and
confidence-based referral (risk-coverage) from runs/*/f0_s1/ext_preds.npz.

python scripts/external_analysis.py runs results/external_analysis
"""
import numpy as np, json, glob, os, csv
C=['ADI','BACK','DEB','LYM','MUC','MUS','NORM','STR','TUM']
import sys
R=sys.argv[1] if len(sys.argv)>1 else 'runs'; O=sys.argv[2] if len(sys.argv)>2 else 'results/external_analysis'; os.makedirs(O, exist_ok=True)
rng=np.random.default_rng(0)
def f1s(y,p):
    out=[]
    for k in range(9):
        tp=((p==k)&(y==k)).sum(); fp=((p==k)&(y!=k)).sum(); fn=((p!=k)&(y==k)).sum()
        out.append(2*tp/max(2*tp+fp+fn,1))
    return np.array(out)
rows=[];per=[];ref=[];conf={}
for f in sorted(glob.glob(R+'/*/f0_s1/ext_preds.npz')):
    m=f.split('/')[-3]; d=np.load(f); P=d['probs'].astype(np.float64); y=d['labels']; p=P.argmax(1); n=len(y)
    cm=np.zeros((9,9),int); np.add.at(cm,(y,p),1); conf[m]=cm.tolist()
    sens=np.diag(cm)/cm.sum(1); spec=np.array([(n-cm[k].sum()-cm[:,k].sum()+cm[k,k])/(n-cm[k].sum()) for k in range(9)])
    ppv=np.diag(cm)/np.maximum(cm.sum(0),1); f1=f1s(y,p)
    bs=[f1s(y[i],p[i]).mean() for i in (rng.integers(0,n,n) for _ in range(1000))]
    for k in range(9): per.append(dict(model=m,cls=C[k],n=int(cm[k].sum()),sens=sens[k],spec=spec[k],ppv=ppv[k],f1=f1[k]))
    # referral: refer lowest max-prob
    conf_s=P.max(1); o=np.argsort(-conf_s); corr=(p==y)[o]
    cumacc=np.cumsum(corr)/np.arange(1,n+1); aurc=float((1-cumacc).mean())
    r=dict(model=m,acc=(p==y).mean(),bal_acc=sens.mean(),macro_f1=f1.mean(),macro_f1_lo=np.percentile(bs,2.5),macro_f1_hi=np.percentile(bs,97.5),
           macro_sens=sens.mean(),macro_spec=spec.mean(),aurc=aurc)
    for cov in (0.95,0.90,0.80):
        k=int(round(cov*n)); r[f'acc@{int(cov*100)}']=cumacc[k-1]
    # coverage needed for 99% accuracy
    ok=np.where(cumacc>=0.99)[0]; r['cov@99acc']=(ok.max()+1)/n if len(ok) else 0.0
    # MUS/STR/DEB
    for a in ('MUS','STR','DEB'):
        i=C.index(a); r[f'{a}_sens']=sens[i]
    i,j,k_=C.index('MUS'),C.index('STR'),C.index('DEB')
    r['MUS<->STR']=int(cm[i,j]+cm[j,i]); r['errors']=int(n-np.trace(cm))
    r['err_in_MUS_STR_DEB_rows']=int(sum(cm[c].sum()-cm[c,c] for c in (i,j,k_)))
    # referral by class: among referred 10%, share of MUS/STR/DEB
    rows.append(r)
def w(fn,L):
    with open(fn,'w',newline='') as fh:
        wr=csv.DictWriter(fh,fieldnames=list(L[0].keys())); wr.writeheader()
        for x in L: wr.writerow({k:(round(v,4) if isinstance(v,float) else v) for k,v in x.items()})
w(O+'/external_summary_f0s1.csv',rows); w(O+'/external_per_class_f0s1.csv',per)
json.dump({'classes':C,'confusion':conf},open(O+'/external_confusion_f0s1.json','w'))
for r in sorted(rows,key=lambda r:-r['macro_f1']):
    print(f"{r['model']:34s} acc={r['acc']:.4f} mF1={r['macro_f1']:.4f}[{r['macro_f1_lo']:.4f},{r['macro_f1_hi']:.4f}] spec={r['macro_spec']:.4f} MUS={r['MUS_sens']:.3f} STR={r['STR_sens']:.3f} DEB={r['DEB_sens']:.3f} M<>S={r['MUS<->STR']} errs={r['errors']} MSDrows={r['err_in_MUS_STR_DEB_rows']} acc@90={r['acc@90']:.4f} acc@80={r['acc@80']:.4f} cov@99={r['cov@99acc']:.3f} aurc={r['aurc']:.4f}")
