import sys,time,gc; sys.path.insert(0,'/tmp/q')
from qexp import q, acc
model=sys.argv[1]; which=sys.argv[2:]
CF={'pct999':dict(method='percentile',ncal=128,extra={'CalibPercentile':99.9}),
    'pct9999':dict(method='percentile',ncal=128,extra={'CalibPercentile':99.99}),
    'pct9999_noSE':dict(method='percentile',ncal=128,extra={'CalibPercentile':99.99},excl_types=('HardSigmoid',)),
    'pct9999_noGELU':dict(method='percentile',ncal=128,extra={'CalibPercentile':99.99},excl_types=('Erf','Div')),
    'pct9999_c256':dict(method='percentile',ncal=256,extra={'CalibPercentile':99.99}),
    'mm_noSE':dict(excl_types=('HardSigmoid','Mul')),
    'mm_noGELU':dict(excl_types=('Erf','Div','Mul'))}
for tag in which:
    t=time.time()
    try: print(model,tag, round(acc(q(model,tag,**CF[tag])),2), f'{time.time()-t:.0f}s',flush=True)
    except Exception as e: print(model,tag,'ERR',str(e)[:200],flush=True)
    gc.collect()
