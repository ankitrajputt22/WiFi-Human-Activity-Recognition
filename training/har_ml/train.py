"""Train development baselines and compact FP32 CNNs, without evaluating final-test trials."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MPLCONFIGDIR',str(__import__('pathlib').Path(__file__).resolve().parent/'plot_cache'))
from pathlib import Path
import copy, hashlib, html, json, platform, subprocess, sys, time
import numpy as np
import joblib
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,classification_report,confusion_matrix,f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent
OUT=BASE/'run_v1';MODELS=OUT/'models';MODELS.mkdir(exist_ok=True)
POLICY=json.loads((OUT/'preprocessing_protocol.json').read_text());LABELS=POLICY['labels'];SEED=POLICY['seed']

def dump(name,value): (OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def features(x):
    # All quantities use only the current window; fitted scaling is in the sklearn pipeline.
    centred=x-x.mean(axis=1,keepdims=True)
    spectrum=np.abs(np.fft.rfft(centred,axis=1))**2
    hz=np.fft.rfftfreq(x.shape[1],d=.01)
    band=spectrum[:,(hz>=.5)&(hz<=5),:].sum(axis=1)/(spectrum[:,1:,:].sum(axis=1)+1e-9)
    return np.concatenate([x.mean(axis=1),x.std(axis=1),np.abs(np.diff(x,axis=1)).mean(axis=1),np.ptp(x,axis=1),band],axis=1).astype(np.float32)

def metric(y,p):
    return {'accuracy':float(accuracy_score(y,p)), 'macro_f1':float(f1_score(y,p,labels=range(5),average='macro',zero_division=0)),
            'balanced_accuracy':float(balanced_accuracy_score(y,p)),
            'confusion_matrix':confusion_matrix(y,p,labels=range(5)).tolist(),
            'per_class':classification_report(y,p,labels=range(5),target_names=LABELS,output_dict=True,zero_division=0)}

def evaluate(y,p,ids):
    result=metric(y,p)
    grouped=[]
    for trial in sorted(set(ids)):
        index=ids==trial;true=np.unique(y[index]);assert len(true)==1
        vote=int(np.bincount(p[index],minlength=5).argmax())
        grouped.append({'trial_id':str(trial),'true':int(true[0]),'predicted':vote,'window_count':int(index.sum())})
    result['trial_majority_vote']=metric(np.array([x['true'] for x in grouped]),np.array([x['predicted'] for x in grouped]))
    result['trial_predictions']=grouped
    result['by_collection_block']={}
    for block in sorted(set(str(t).split('_')[0]+'_'+str(t).split('_')[2] for t in ids)):
        idx=np.array([str(t).split('_')[0]+'_'+str(t).split('_')[2]==block for t in ids])
        result['by_collection_block'][block]=metric(y[idx],p[idx])
    return result

def figure(results,name):
    r=results[name]['development'];cm=np.array(r['confusion_matrix'])
    fig,ax=plt.subplots(figsize=(7.4,5.5),layout='constrained')
    im=ax.imshow(cm,cmap='Blues');fig.colorbar(im,ax=ax,label='Windows')
    labels=[x.replace('_',' ') for x in LABELS]
    ax.set(xticks=range(5),yticks=range(5),xticklabels=labels,yticklabels=labels,
           xlabel='Predicted label',ylabel='Recorded label',title=f'{name}: development data only')
    plt.setp(ax.get_xticklabels(),rotation=30,ha='right')
    for i in range(5):
        for j in range(5):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    fig.savefig(OUT/(name+'_confusion.png'),dpi=180);plt.close(fig)

def train_cnn(train,dev,filters,name,results):
    import tensorflow as tf
    tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    model=tf.keras.Sequential([
       tf.keras.Input(shape=(200,32),name='csi_amplitude'),
       tf.keras.layers.Conv1D(filters[0],5,strides=2,padding='same',activation='relu'),
       tf.keras.layers.MaxPooling1D(2),
       tf.keras.layers.Conv1D(filters[1],3,strides=2,padding='same',activation='relu'),
       tf.keras.layers.GlobalAveragePooling1D(),
       tf.keras.layers.Dense(5,activation='softmax',name='probabilities')],name=name)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    options=tf.data.Options();options.threading.private_threadpool_size=2
    train_ds=tf.data.Dataset.from_tensor_slices((train['X'],train['y'])).shuffle(len(train['y']),seed=SEED,reshuffle_each_iteration=True).batch(32).with_options(options)
    dev_ds=tf.data.Dataset.from_tensor_slices((dev['X'],dev['y'])).batch(64).with_options(options)
    class Progress(tf.keras.callbacks.Callback):
        def on_epoch_end(self,epoch,logs=None):
            if epoch==0 or (epoch+1)%10==0:print(name,'epoch',epoch+1,{k:round(float(v),4) for k,v in logs.items()},flush=True)
    begin=time.monotonic()
    hist=model.fit(train_ds,validation_data=dev_ds,epochs=80,verbose=0,callbacks=[Progress(),tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=10,restore_best_weights=True)])
    seconds=time.monotonic()-begin
    probability=model(dev['X'],training=False).numpy();pred=probability.argmax(axis=1)
    model.save(MODELS/(name+'.keras'))
    with (MODELS/(name+'_architecture.json')).open('w') as f:f.write(model.to_json())
    results[name]={'kind':'FP32 Conv1D','parameter_count':int(model.count_params()),'epochs_run':len(hist.history['loss']),
                   'best_epoch_by_development_loss':int(np.argmin(hist.history['val_loss'])+1),
                   'training_seconds_on_mac':seconds,'development':evaluate(dev['y'],pred,dev['trial_id']),
                   'history':{k:[float(v) for v in values] for k,values in hist.history.items()},
                   'embedded_execution_verified':False}
    np.savez_compressed(OUT/(name+'_development_predictions.npz'),probabilities=probability,prediction=pred,truth=dev['y'],trial_id=dev['trial_id'],window_start_s=dev['window_start_s'])
    dump('development_results.json',results)
    # Export the baseline FP32 model. No quantization calibration or final-test samples used.
    try:
        converter=tf.lite.TFLiteConverter.from_keras_model(model)
        converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
        binary=converter.convert();path=MODELS/(name+'_fp32.tflite');path.write_bytes(binary)
        interpreter=tf.lite.Interpreter(model_content=binary,num_threads=1);interpreter.allocate_tensors()
        inp=interpreter.get_input_details()[0];out=interpreter.get_output_details()[0]
        errors=[];conversion_pred=[]
        for x,expected in zip(dev['X'],probability):
            interpreter.set_tensor(inp['index'],x[None].astype(np.float32));interpreter.invoke();y=interpreter.get_tensor(out['index'])[0]
            errors.append(float(np.max(np.abs(y-expected))));conversion_pred.append(int(y.argmax()))
        results[name]['tflite']={'bytes':len(binary),'input_dtype':str(inp['dtype']),'input_shape':inp['shape'].tolist(),
                               'maximum_development_probability_difference':max(errors),'prediction_agreement':float(np.mean(np.asarray(conversion_pred)==pred)),
                               'host_conversion_check_only':True}
        # Compute operators from public interpreter details when available; no fit or tuning.
        print(name,'TFLite export verified',len(binary),'bytes, prediction agreement',results[name]['tflite']['prediction_agreement'],flush=True)
    except Exception as exc:
        results[name]['tflite']={'export_error':str(exc)}
        print(name,'TFLite conversion issue:',exc,flush=True)
    dump('development_results.json',results);figure(results,name)
    return model

def main():
    train=np.load(OUT/'train.npz',allow_pickle=False);dev=np.load(OUT/'development.npz',allow_pickle=False)
    assert train['X'].shape[1:]==dev['X'].shape[1:]==(200,32)
    assert not(set(train['trial_id'])&set(dev['trial_id']))
    assert not any('20261116' in x for x in np.concatenate([train['trial_id'],dev['trial_id']]))
    assert np.isfinite(train['X']).all() and np.isfinite(dev['X']).all()
    assert np.max(np.abs(train['X'].mean(axis=(0,1))))<.0001
    assert np.max(np.abs(train['X'].std(axis=(0,1))-1))<.0001
    ft,fd=features(train['X']),features(dev['X']);assert ft.shape[1]==160
    specs={
      'majority':DummyClassifier(strategy='most_frequent'),
      'logistic_regression':make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=SEED)),
      'random_forest':RandomForestClassifier(n_estimators=200,max_depth=10,min_samples_leaf=3,class_weight='balanced',random_state=SEED,n_jobs=2)}
    results={}
    for name,model in specs.items():
        begin=time.monotonic();model.fit(ft,train['y']);p=model.predict(fd)
        results[name]={'kind':'window features','feature_count':160,'training_seconds_on_mac':time.monotonic()-begin,'development':evaluate(dev['y'],p,dev['trial_id']),
                       'embedded_execution_verified':False}
        joblib.dump(model,MODELS/(name+'.joblib'))
        np.savez_compressed(OUT/(name+'_development_predictions.npz'),prediction=p,truth=dev['y'],trial_id=dev['trial_id'],window_start_s=dev['window_start_s'])
        print(name,'development accuracy',round(results[name]['development']['accuracy'],4),'macro F1',round(results[name]['development']['macro_f1'],4),flush=True)
        figure(results,name)
    dump('development_results.json',results)
    train_cnn(train,dev,(4,8),'cnn_tiny',results)
    train_cnn(train,dev,(8,16),'cnn_small',results)
    ranking=sorted(results,key=lambda n:(results[n]['development']['macro_f1'],results[n]['development']['trial_majority_vote']['macro_f1']),reverse=True)
    summary={'status':'development_only','ranking_by_development_macro_f1':ranking,'recommended_development_candidate':ranking[0],
             'final_test_evaluated':False,'final_test_date':'2026-11-16',
             'acceptance_recall_floor':None,'acceptance_status':'Advisor-approved recall floor above 0.50 remains unset; final testing deferred.',
             'limitations':['15 development trials; overlapping windows are correlated, not independent observations.','Fixed activity blocks and one room/layout may create session/background cues.','No live prediction, ESP32 inference timing, tensor-arena memory or power has been measured.','Subcarrier and normalization choices define a baseline, not a completed optimization study.','FP32 TFLite export verified on Mac only; Micro/ESP-NN operator compatibility and memory still require board validation.']}
    dump('training_summary.json',summary)
    (OUT/'requirements_locked.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    dump('reproducibility.json',{'python':sys.version,'platform':platform.platform(),'seed':SEED,
         'prepare_script_sha256':hashlib.sha256((BASE/'prepare.py').read_bytes()).hexdigest(),
         'train_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'protocol_sha256':hashlib.sha256((OUT/'preprocessing_protocol.json').read_bytes()).hexdigest()})
    report(results,summary)
    print('TRAINING_COMPLETE',json.dumps(summary),flush=True)

def report(results,summary):
    dataset=json.loads((OUT/'dataset_summary.json').read_text());rows=''
    for name in summary['ranking_by_development_macro_f1']:
        d=results[name]['development'];t=results[name].get('tflite',{})
        rows+=f'<tr><td>{name}</td><td>{d["accuracy"]:.1%}</td><td>{d["macro_f1"]:.3f}</td><td>{d["balanced_accuracy"]:.1%}</td><td>{d["trial_majority_vote"]["accuracy"]:.1%}</td><td>{results[name].get("parameter_count","—")}</td><td>{t.get("bytes","—")}</td></tr>'
    text=f'''<!doctype html><html><head><meta charset="utf-8"><title>Wi-Fi HAR development results</title><style>body{{font:16px/1.5 Arial,sans-serif;max-width:1000px;margin:40px auto;padding:0 24px;color:#222}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:8px;text-align:left}}th{{background:#eee}}img{{max-width:100%}}code{{background:#eee}}h1,h2{{line-height:1.2}}</style></head><body>
    <h1>Wi-Fi HAR: prepared data and first models</h1>
    <p>The original 75 recordings passed integrity and capture-quality checks. This run prepares training/development inputs and trains five baseline candidates. November 16 remains reserved for final testing.</p>
    <h2>Data split</h2><p>Training: 30 whole trials, {dataset['window_counts']['train']} windows. Development: 15 whole trials, {dataset['window_counts']['development']} windows. Reserved final test: 30 trials. No trial or overlapping window crosses a split.</p>
    <p>November 10 and November 12 repetitions 1 and 2 train the models. Repetition 3 from those dates is development data. November 10 adds P01 data, so participant counts are unequal; class counts are balanced apart from five rejected standing windows.</p>
    <h2>Preprocessing</h2><p>Two-second windows, half-second step, 100 Hz time grid, 200 × 32 input. Signed imaginary/real pairs become amplitude. A conservative documented HT-LTF subset excludes DC, guard, edge and pilot bins. Thirty-two fixed bins are sampled from that set. Each frame is divided by its selected-bin RMS; channel normalization is fitted only on training windows.</p>
    <p>Linear interpolation is restricted to gaps at most 0.2 s; no extrapolation. Windows need 100 records and no more than 20% missing sender IDs. {dataset['excluded_window_count']} training windows were excluded. All raw files remain unchanged.</p>
    <h2>Development results</h2><p>These are repeated-trial development results, not final-test accuracy. Overlapping windows are correlated. Trial voting provides an additional view but does not remove session correlation.</p>
    <table><tr><th>Model</th><th>Window accuracy</th><th>Macro F1</th><th>Balanced accuracy</th><th>Trial-vote accuracy</th><th>Parameters</th><th>FP32 TFLite bytes</th></tr>{rows}</table>
    <h2>Per-class recall on development windows</h2><table><tr><th>Model</th>{''.join('<th>'+html.escape(l.replace('_',' '))+'</th>' for l in LABELS)}</tr>
    {''.join('<tr><td>'+name+'</td>'+''.join(f'<td>{results[name]["development"]["per_class"][l]["recall"]:.1%}</td>' for l in LABELS)+'</tr>' for name in summary['ranking_by_development_macro_f1'])}</table>
    <h2>Confusion matrices</h2>{''.join('<h3>'+n+'</h3><img src="'+n+'_confusion.png" alt="Development confusion matrix for '+n+'">' for n in summary['ranking_by_development_macro_f1'])}
    <h2>What remains</h2><ul>{''.join('<li>'+html.escape(x)+'</li>' for x in summary['limitations'])}</ul>
    <p>Freeze the model, preprocessing and an advisor-approved minimum per-class recall above 0.50 before final testing. Then evaluate the held-out date once, and report all results without tuning on it. Embedded build/flash, inference timing, SRAM/PSRAM placement and measured power need the Windows laptop and boards.</p>
    <p>Capture quality was checked on the held-out date; its model features, predictions and scores have not been computed.</p>
    <p>Mapping reference: <a href="https://docs.espressif.com/projects/esp-idf/en/v5.5.6/esp32s3/api-guides/wifi.html#wi-fi-channel-state-information">Espressif ESP32-S3 CSI guide, ESP-IDF 5.5.6</a>.</p>
    </body></html>'''
    (OUT/'results.html').write_text(text)

if __name__=='__main__':main()
