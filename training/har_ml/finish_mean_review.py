from pathlib import Path
import json,hashlib,statistics,html,os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema
from mean_reduced_review import stats,SEEDS,LABELS,SPECS
B=Path(__file__).resolve().parent;R=B/'run_v3';D=B.parent/'deployment_work';results=json.loads((R/'development_results.json').read_text());baseline=json.loads((B/'run_v2/development_results.json').read_text())
selected=json.loads((R/'selection.json').read_text())['candidate'];name=selected['name']+'_seed'+str(SEEDS[0]);model=tf.keras.models.load_model(R/'models'/(name+'.keras'))
t=np.load(B/'run_v1/train.npz');dev=np.load(B/'run_v1/development.npz');oldnorm=np.load(B/'run_v2/statistics_normalization.npz');n128=np.load(R/'normalization_128.npz')
assert np.array_equal(oldnorm['mean'],n128['mean']) and np.array_equal(oldnorm['scale'],n128['scale'])
rows=[];base_names=['statistics_mlp','statistics_mlp_seed20261123','statistics_mlp_seed20261124']
base_f1=[baseline[n]['development']['macro_f1'] for n in base_names];base_acc=[baseline[n]['development']['accuracy'] for n in base_names]
rows.append({'name':'current_statistics_mlp','primary_accuracy':base_acc[0],'mean_accuracy':statistics.mean(base_acc),'mean_macro_f1':statistics.mean(base_f1),'seed_accuracies':base_acc,'primary_recall':{l:baseline[base_names[0]]['development']['per_class'][l]['recall'] for l in LABELS}})
for spec in SPECS:
 rr=[results[spec['name']+'_seed'+str(seed)] for seed in SEEDS]
 rows.append({'name':spec['name'],'primary_accuracy':rr[0]['development']['accuracy'],'mean_accuracy':statistics.mean(r['development']['accuracy'] for r in rr),'mean_macro_f1':statistics.mean(r['development']['macro_f1'] for r in rr),'seed_accuracies':[r['development']['accuracy'] for r in rr],'primary_recall':{l:rr[0]['development']['per_class'][l]['recall'] for l in LABELS}})
# Secondary descriptive replay after architecture ranking is already saved.
live={}
for condition in ['standing','walking']:
 p=D/f'live_validation/input_diagnostics/analysis/live_{condition}_diagnostic/model_inputs.npz';z=np.load(p)['X'];raw=z*oldnorm['scale']+oldnorm['mean'];live[condition]={}
 for spec in SPECS:
  norm=np.load(R/f'normalization_{spec["features"]}.npz');features=raw[:,32:] if spec['features']==96 else raw;x=((features-norm['mean'])/norm['scale']).astype('f4')
  m=tf.keras.models.load_model(R/'models'/(spec['name']+'_seed'+str(SEEDS[0])+'.keras'));pred=m(x,training=False).numpy().argmax(1)
  intended=LABELS.index('standing' if condition=='standing' else 'walking_in_place')
  live[condition][spec['name']]={'input_vectors':len(pred),'matching_requested_activity':int((pred==intended).sum()),'predicted_counts':{l:int((pred==i).sum()) for i,l in enumerate(LABELS)}}
 old=tf.keras.models.load_model(B/'run_v2/models/statistics_mlp.keras');pold=old(z,training=False).numpy().argmax(1);live[condition]['current_statistics_mlp']={'input_vectors':len(pold),'matching_requested_activity':int((pold==LABELS.index('standing' if condition=='standing' else 'walking_in_place')).sum()),'predicted_counts':{l:int((pold==i).sum()) for i,l in enumerate(LABELS)}}
width=selected['features'];norm=np.load(R/f'normalization_{width}.npz');f=stats(dev['X']);x=((f[:,32:] if width==96 else f)-norm['mean'])/norm['scale'];expected=model(x,training=False).numpy()
c=tf.lite.TFLiteConverter.from_keras_model(model);c.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS];binary=c.convert();export=R/'models'/(name+'_fp32.tflite');export.write_bytes(binary)
it=tf.lite.Interpreter(model_content=binary,num_threads=1,experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF);it.allocate_tensors();ii=it.get_input_details()[0];oi=it.get_output_details()[0];probs=[]
for a in x:
 it.set_tensor(ii['index'],a[None]);it.invoke();probs.append(it.get_tensor(oi['index'])[0].copy())
probs=np.asarray(probs);error=float(np.max(np.abs(probs-expected)));agreement=float((probs.argmax(1)==expected.argmax(1)).mean());assert agreement==1 and error<1e-5
opnames={v:k for k,v in vars(schema.BuiltinOperator).items() if isinstance(v,int)};sm=schema.Model.GetRootAsModel(binary,0);ops=[opnames[sm.OperatorCodes(i).BuiltinCode()] for i in range(sm.OperatorCodesLength())];assert set(ops)=={'FULLY_CONNECTED','SOFTMAX'}
np.savez_compressed(R/'selected_tflite_development.npz',probabilities=probs,prediction=probs.argmax(1));fixture=R/'host_fixtures';fixture.mkdir(exist_ok=True);dev['X'].astype('<f4').tofile(fixture/'development_input.f32');probs.astype('<f4').tofile(fixture/'selected_probabilities.f32')
summary={'status':'mean_reduced_local_comparison_complete_micro_check_pending','comparison':rows,'ranked_candidate':selected['name'],'primary_seed_retained':SEEDS[0],'secondary_diagnostic_replay':live,'diagnostic_replay_note':'Same recorded vectors used to motivate this study; secondary development observations only. Not fresh live tests and not used for ranking or fitting. Only two activities are available.','decision':'Do not replace the current board model. None of the three candidates improves mean development macro F1 over the baseline; secondary live-input results alone do not justify promotion.','candidate_export':{'name':name,'bytes':len(binary),'sha256':hashlib.sha256(binary).hexdigest(),'operators':ops,'maximum_probability_difference':error,'prediction_agreement_all_540_windows':agreement},'model_deployed_changed':False,'final_test_used':False,'next_requirement':'More representative labelled development examples from multiple sessions and activity performances, with a separate new validation session; preserve the frozen final test.'}
(R/'review_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
text='''<!doctype html><html><meta charset="utf-8"><title>Mean-reduced model comparison</title><style>body{font:16px/1.5 Arial;max-width:1050px;margin:35px auto;padding:0 20px}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:8px;text-align:left}</style><h1>Mean-reduced model comparison — November 28, 2026</h1><p>Three candidates were trained with three fixed seeds each. Window preparation, trial splits and final-test reservation were unchanged. Training used 1,075 windows from 30 trials; development used 540 windows from 15 trials. Windows overlap, so these scores are not independent observations.</p><p>Two candidates remove the 32 channel-average inputs and use the remaining 96 movement statistics. The third retains all 128 features but adds one fixed noisy-mean copy of the training set. Scalers are fitted only on original training windows. No live vectors are fitted.</p><table><tr><th>Model</th><th>Primary-seed accuracy</th><th>Three-seed mean accuracy</th><th>Mean macro F1</th></tr>'''
for r in rows:text+=f'<tr><td>{r["name"]}</td><td>{r["primary_accuracy"]:.1%}</td><td>{r["mean_accuracy"]:.1%}</td><td>{r["mean_macro_f1"]:.3f}</td></tr>'
text+='</table><h2>Secondary replay of recorded live inputs</h2><p>This replay is descriptive development evidence only. It is not a new live run, and only standing and walking inputs are available.</p><table><tr><th>Model</th><th>Standing matches</th><th>Walking matches</th></tr>'
for r in rows:
 n=r['name'];s=live['standing'][n];w=live['walking'][n];text+=f'<tr><td>{n}</td><td>{s["matching_requested_activity"]}/{s["input_vectors"]}</td><td>{w["matching_requested_activity"]}/{w["input_vectors"]}</td></tr>'
text+='</table><h2>Decision</h2><p>'+html.escape(summary['decision'])+'</p><p>'+html.escape(summary['next_requirement'])+'</p><p>The best candidate by the frozen three-seed ranking was exported and checked against Keras on all 540 development windows. Embedded Micro verification is recorded separately. No new model was copied to Dropbox or flashed. No final-test features or predictions were made.</p></html>'
(R/'review.html').write_text(text)
print('REVIEW_SUMMARY',json.dumps(summary),flush=True)
