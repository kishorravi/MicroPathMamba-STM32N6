import sys,numpy as np,onnx
sys.path.insert(0,'/tmp/q')
from qexp import q, Rd, C, X
from onnxruntime.quantization.qdq_loss_debug import modify_model_output_intermediate_tensors, collect_activations, create_activation_matching, compute_activation_error
m=sys.argv[1]
qp=f'/tmp/q/{m}_mm.onnx'
import os
if not os.path.exists(qp): q(m,'mm')
fa=f'/tmp/q/{m}_fp_aug.onnx'; qa=f'/tmp/q/{m}_q_aug.onnx'
modify_model_output_intermediate_tensors(f'deploy/{m}_fp32_pre.onnx',fa); modify_model_output_intermediate_tensors(qp,qa)
fd=collect_activations(fa,Rd(X[::40])); qd=collect_activations(qa,Rd(X[::40]))
mt=create_activation_matching(qd,fd); err=compute_activation_error(mt)
g=onnx.load(f'deploy/{m}_fp32_pre.onnx').graph; prod={o:n for n in g.node for o in n.output}
order=[o for n in g.node for o in n.output]
rows=[(order.index(k) if k in order else -1,k,v.get('xmodel_err',np.nan),v.get('qdq_err',np.nan)) for k,v in err.items()]
rows.sort()
for i,k,xe,qe in rows[::max(1,len(rows)//30)]+rows[-3:]:
    print(i, prod[k].op_type if k in prod else '?', k[-45:], 'xmodel SQNR %.1f'%xe, 'qdq SQNR %.1f'%qe)
