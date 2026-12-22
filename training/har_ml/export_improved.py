from improve import B,OLD,OUT,LABELS,transformed,dump,sha
import tensorflow as tf
import numpy as np
from tensorflow.lite.python import schema_py_generated as schema
ops={v:k for k,v in vars(schema.BuiltinOperator).items() if isinstance(v,int)}
d=np.load(OLD/'development.npz',allow_pickle=False)
r={}
for name,kind in [('cnn_meanmax','unchanged'),('statistics_mlp','statistics128')]:
 m=tf.keras.models.load_model(OUT/'models'/(name+'.keras'))
 x=transformed(d['X'],kind);expected=m(x,training=False).numpy()
 c=tf.lite.TFLiteConverter.from_keras_model(m);c.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
 binary=c.convert();p=OUT/'models'/(name+'_fp32.tflite');p.write_bytes(binary)
 it=tf.lite.Interpreter(model_content=binary,num_threads=1,experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF);it.allocate_tensors()
 ii=it.get_input_details()[0];oi=it.get_output_details()[0];prob=[]
 for z in x:
  it.set_tensor(ii['index'],z[None]);it.invoke();prob.append(it.get_tensor(oi['index'])[0].copy())
 prob=np.asarray(prob);err=float(np.max(np.abs(prob-expected)));agree=float(np.mean(prob.argmax(1)==expected.argmax(1)))
 assert np.isfinite(prob).all() and err<.00001 and agree==1
 np.savez_compressed(OUT/(name+'_tflite_development.npz'),probabilities=prob,prediction=prob.argmax(1),trial_id=d['trial_id'])
 model=schema.Model.GetRootAsModel(binary,0)
 r[name]={'bytes':len(binary),'sha256':sha(p),'input_shape':ii['shape'].tolist(),'input_dtype':str(ii['dtype']),'transform':kind,'parameters':m.count_params(),'operators':[{'name':ops[model.OperatorCodes(i).BuiltinCode()],'version':model.OperatorCodes(i).Version()} for i in range(model.OperatorCodesLength())],'maximum_keras_tflite_probability_difference':err,'prediction_agreement_all_540_development_windows':agree,'on_board_verified':False}
 print('EXPORT_PASS',name,r[name],flush=True)
dump(OUT/'export_checks.json',r)
