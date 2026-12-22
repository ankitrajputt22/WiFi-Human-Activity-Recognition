"""Audit the pilot and prepare only training/development windows; never fit on final-test data."""
from pathlib import Path
import collections, csv, hashlib, importlib.util, json, math, os
import numpy as np

BASE = Path(__file__).resolve().parent
RAW = Path('<original-data-root>/recordings/pilot')
OUT = BASE / 'run_v1'
LABELS = ['standing','walking_in_place','arm_raises','torso_bends','background']
SEED = 20261122

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def dump(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

def protocol():
    # Conservative subset of the documented HT40 HT-LTF order 0..63,-64..-1.
    # Skip DC, +/-1, edge +/-58 (documentation boundary differs), guard bins and pilots.
    pilots={-53,-25,-11,11,25,53}
    safe=[k for k in list(range(-57,-1))+list(range(2,58)) if k not in pilots]
    selected=[safe[i] for i in np.rint(np.linspace(0,len(safe)-1,32)).astype(int)]
    return {'version':'v1','seed':SEED,'labels':LABELS,
      'source_firmware_sha256':'4cb0376afcfa4dd867b673e638f5f93ad047e85ee7c102aeb2bbeffbf026232a',
      'split_policy':'November 10 and 12 R01/R02 train; R03 development; all November 16 final_test_reserved. Background codes identify collection blocks, not people.',
      'sample_rate_hz':100,'window_duration_s':2,'window_step_s':0.5,
      'samples_per_window':200,'maximum_interpolation_gap_s':0.2,
      'minimum_window_records':100,'maximum_window_missing_sequence_fraction':0.2,
      'amplitude':'hypot(imaginary,real) from signed driver CSI, without compensation multiplication',
      'gain_handling':'divide each frame by RMS amplitude across selected pairs; then apply per-channel training-only mean/std',
      'interpolation':'linear in receiver microsecond time; bracket every window; no extrapolation or bridging gaps above 0.2 s',
      'ht_ltf_complex_pair_offset':64,'safe_signed_subcarrier_indices':safe,
      'selected_signed_subcarrier_indices':selected,
      'selected_complex_pair_indices':[64+(k%128) for k in selected],
      'mapping_limits':'Conservative HT-LTF subset for sig_mode=1, bandwidth=1, stbc=0, secondary_channel=2, len=384; not a claim that all 192 pairs are independent valid subcarriers. Driver LTF merging/filtering remains enabled.',
      'documentation':'https://docs.espressif.com/projects/esp-idf/en/v5.5.6/esp32s3/api-guides/wifi.html#wi-fi-channel-state-information',
      'final_test_policy':'Audit integrity and capture quality only; do not construct model features or evaluate predictions until model/preprocessing and acceptance targets are frozen.',
      'split_limitation':'Trial-grouped development from the same dates/sessions remains correlated; the date-held-out test is the main generalization check. Only two participants and one room/layout.',
      'known_prior_inspection':'Earlier setup/collection checks and summary quality metrics on November 16 were viewed; no November 16 model accuracy or label-conditioned feature selection is used.'}

def read_valid(path):
    ts=[]; ids=[]; values=[];phy=collections.Counter()
    with path.open('rb') as f:
        for raw in f:
            if not raw.endswith(b'\n') or not raw.startswith(b'CSI_RAW_V1,'):continue
            try:
                row=next(csv.reader([raw.decode('utf8').rstrip('\r\n')],strict=True))
                if len(row)!=28:continue
                ints={k:int(row[k]) for k in [1,*range(3,24),25,26]}
                gain=float(row[27]);a=json.loads(row[24])
                if not (0<=ints[1]<2**32 and 0<=ints[18]<2**32):continue
                if not math.isfinite(gain) or gain<=0:continue
                if not isinstance(a,list) or len(a)!=ints[22] or not a or len(a)%2:continue
                if not all(type(x) is int and -128<=x<=127 for x in a):continue
                if row[2].lower()!='1a:00:00:00:00:00' or ints[16]!=11 or ints[17]!=2 or ints[23] not in (0,1):continue
            except (ValueError,TypeError,csv.Error,UnicodeError):continue
            signature=tuple(ints[k] for k in [5,7,11,17,22])
            if signature!=(1,1,0,2,384):raise ValueError(f'Unexpected PHY layout: {signature}')
            ts.append(ints[18]);ids.append(ints[1]);values.append(a);phy[str(signature)]+=1
    return np.array(ts,dtype=np.int64),np.array(ids,dtype=np.int64),np.array(values,dtype=np.int16),dict(phy)

def make_windows(ts,ids,buf,policy):
    idx=np.array(policy['selected_complex_pair_indices'])
    pairs=buf.reshape(len(buf),192,2).astype(np.float32)
    amp=np.hypot(pairs[:,idx,0],pairs[:,idx,1])
    scale=np.sqrt(np.mean(amp**2,axis=1,keepdims=True))
    if np.any(scale<1e-6):raise ValueError('Zero frame RMS')
    amp/=scale
    t=(ts-ts[0])/1e6
    n=int(np.floor((t[-1]-2)/0.5))+1
    windows=[];starts=[];excluded=[];coverage=[]
    for j in range(max(n,0)):
        start=j*.5;end=start+2
        lo=max(0,int(np.searchsorted(t,start,side='right'))-1)
        hi=int(np.searchsorted(t,end,side='left'))
        reason=None
        if hi>=len(t) or t[lo]>start:reason='unbracketed window'
        elif np.max(np.diff(t[lo:hi+1]))>policy['maximum_interpolation_gap_s']:reason='gap above interpolation limit'
        count=int(((t>=start)&(t<end)).sum())
        if count<policy['minimum_window_records']:reason='too few records'
        missing=float((np.diff(ids[lo:hi+1])-1).clip(min=0).sum()/(ids[hi]-ids[lo]+1)) if hi<len(t) else None
        if missing is not None and missing>policy['maximum_window_missing_sequence_fraction']:reason='too many missing sender IDs'
        if reason:
            excluded.append({'start_s':start,'reason':reason});continue
        query=start+np.arange(200)/100
        assert query[0]>=t[lo] and query[-1]<=t[hi]
        w=np.stack([np.interp(query,t[lo:hi+1],amp[lo:hi+1,c]) for c in range(32)],axis=1).astype(np.float32)
        windows.append(w);starts.append(start);coverage.append({'records':count,'missing_sequence_fraction':missing})
    return np.asarray(windows,dtype=np.float32),starts,excluded,coverage

def main():
    OUT.mkdir(exist_ok=True)
    policy=protocol(); pp=OUT/'preprocessing_protocol.json'
    if pp.exists():assert json.loads(pp.read_text())==policy,'Protocol changed; use a new run directory'
    else:dump(pp,policy)
    metadata=[json.loads(x) for x in (RAW/'manifest.jsonl').read_text().splitlines() if x.strip()]
    expected={(date,p,l,r) for date in ['2026-11-12','2026-11-16'] for p in ['P01','P02'] for l in LABELS for r in [1,2,3]}
    expected|={('2026-11-10','P01',l,r) for l in LABELS for r in [1,2,3]}
    keys=[(d['recording_date'],d['participant_code'],d['activity_label'],d['repetition']) for d in metadata]
    assert set(keys)==expected and len(keys)==len(expected)==75,'Missing/duplicate/unexpected trial slots'
    assert len({d['trial_id'] for d in metadata})==75
    spec=importlib.util.spec_from_file_location('recorder',BASE.parent/'pilot_recorder/pilot_recorder.py')
    recorder=importlib.util.module_from_spec(spec);spec.loader.exec_module(recorder)
    split=[]
    for d in sorted(metadata,key=lambda d:d['trial_id']):
        target='final_test_reserved' if d['recording_date']=='2026-11-16' else ('development' if d['repetition']==3 else 'train')
        split.append({'trial_id':d['trial_id'],'recording_date':d['recording_date'],'participant_code':d['participant_code'],
                      'activity_label':d['activity_label'],'repetition':d['repetition'],'split':target,'raw_sha256':d['quality']['sha256']})
    dump(OUT/'trial_splits.json',split)  # Assigned before reading waveforms or making windows.
    audits=[];seen_hashes=set();X=collections.defaultdict(list);Y=collections.defaultdict(list);trial=collections.defaultdict(list);start_list=collections.defaultdict(list)
    for i,(d,assignment) in enumerate(zip(sorted(metadata,key=lambda d:d['trial_id']),split),1):
        path=RAW/(d['trial_id']+'.txt');side=json.loads((RAW/(d['trial_id']+'.json')).read_text())
        assert side==d,'Sidecar/manifest differ'
        assert d['accepted'] and d['capture_error'] is None
        assert d['occupancy_count']==(0 if d['activity_label']=='background' else 1)
        assert d['firmware_source_sha256']==policy['source_firmware_sha256']
        quality=recorder.analyze(path,20)
        assert quality['accepted'],(d['trial_id'],quality['exclusion_reasons'])
        assert quality['sha256']==d['quality']['sha256']
        assert all(quality[k]==v for k,v in d['quality'].items() if k!='raw_file_path')
        assert quality['sha256'] not in seen_hashes,'Identical raw files'
        seen_hashes.add(quality['sha256'])
        audit={'trial_id':d['trial_id'],'split':assignment['split'],'quality':quality,
               'setup_sha256':d['setup_sha256'],'metadata_sha256':sha(RAW/(d['trial_id']+'.json'))}
        target=assignment['split']
        if target!='final_test_reserved':
            ts,ids,buf,phy=read_valid(path)
            assert len(ts)==quality['complete_record_count']
            assert np.all(np.diff(ts)>0) and np.all(np.diff(ids)>0)
            windows,starts,excluded,coverage=make_windows(ts,ids,buf,policy)
            assert windows.ndim==3 and windows.shape[1:]==(200,32) and np.isfinite(windows).all()
            X[target].extend(windows);Y[target].extend([LABELS.index(d['activity_label'])]*len(windows))
            trial[target].extend([d['trial_id']]*len(windows));start_list[target].extend(starts)
            audit.update(window_count=len(windows),excluded_windows=excluded,window_coverage=coverage,phy=phy)
        else:audit['window_count']='not constructed; reserved'
        audits.append(audit)
        if i%15==0:print('Audited',i,'of 75',flush=True)
    xt=np.asarray(X['train'],dtype=np.float32)
    mean=xt.mean(axis=(0,1),dtype=np.float64).astype(np.float32)
    scale=xt.std(axis=(0,1),dtype=np.float64).astype(np.float32);scale=np.maximum(scale,1e-6)
    np.savez(OUT/'normalization.npz',mean=mean,scale=scale)
    for target in ['train','development']:
        arr=np.asarray(X[target],dtype=np.float32)
        z=(arr-mean)/scale
        np.savez_compressed(OUT/(target+'.npz'),X=z,y=np.asarray(Y[target],dtype=np.int64),trial_id=np.asarray(trial[target]),window_start_s=np.asarray(start_list[target],dtype=np.float64))
    assert not(set(trial['train'])&set(trial['development']))
    assert not(set(trial['train'])|set(trial['development']))&{s['trial_id'] for s in split if s['split']=='final_test_reserved'}
    summary={'trial_counts':dict(collections.Counter(s['split'] for s in split)),
             'window_counts':{k:len(v) for k,v in X.items()},'input_shape':[200,32],
             'labels':LABELS,'selected_signed_subcarrier_indices':policy['selected_signed_subcarrier_indices'],
             'class_window_counts':{k:dict(collections.Counter(LABELS[y] for y in Y[k])) for k in Y},
             'excluded_window_count':sum(len(a.get('excluded_windows',[])) for a in audits),
             'final_test_evaluated':False,'normalization_fit_split':'train only',
             'quality_range':{'record_rate_hz':[min(a['quality']['record_rate_hz'] for a in audits),max(a['quality']['record_rate_hz'] for a in audits)],
                              'maximum_gap_s':max(a['quality']['maximum_gap_s'] for a in audits)},
             'protocol_sha256':sha(pp),'split_sha256':sha(OUT/'trial_splits.json')}
    dump(OUT/'dataset_audit.json',audits);dump(OUT/'dataset_summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
