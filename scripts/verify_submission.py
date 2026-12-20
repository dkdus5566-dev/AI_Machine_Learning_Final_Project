"""Rebuild saved sequences and reproduce frozen checkpoint predictions offline."""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np
import torch
from p3_train_mlp import ActionMLP
from experiment_compare_mlp_cnn import TemporalCNN

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "verification"
OUT.mkdir(exist_ok=True)
LABELS = ["A", "B", "C", "D"]

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def sequence(npz, fps, nframes):
    with np.load(npz, allow_pickle=True) as f:
        data = np.asarray(f["data"], dtype=np.float64)
    data = data[np.lexsort((data[:, 1], data[:, 0]))]
    all_rows_frames = data[:, 0].astype(int)
    _, counts = np.unique(all_rows_frames, return_counts=True)
    if len(data) % 33 or not np.all(counts == 33):
        raise ValueError(f"NPZ does not contain complete 33-landmark frames: {npz}")
    frames = all_rows_frames[::33]
    motion = data[:, 2:5].reshape(-1, 33, 3)
    times = frames / fps
    target = np.linspace(0, (nframes - 1) / fps, 30)
    flat = motion.reshape(len(frames), 99)
    x = np.empty((30, 99), dtype=np.float32)
    for j in range(99):
        x[:, j] = np.interp(target, times, flat[:, j])
    return x

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()

meta = rows(ROOT / "data/dataset/dataset_metadata.csv")
groups = {"train": [], "val": []}
labels = {"train": [], "val": []}
for r in meta:
    stem=Path(r['filename']).stem
    x=sequence(ROOT/'data/raw_keypoints_cropped'/(stem+'.npz'),float(r['fps']),int(r['total_frames']))
    groups[r['split']].append(x); labels[r['split']].append(LABELS.index(r['class']))
results=[]
for split in ('train','val'):
    rebuilt=np.asarray(groups[split],dtype=np.float32); y=np.asarray(labels[split],dtype=np.int64)
    oldx=np.load(ROOT/'data/dataset'/f'X_{split}.npy'); oldy=np.load(ROOT/'data/dataset'/f'y_{split}.npy')
    results.append(dict(split=split,shape_match=rebuilt.shape==oldx.shape,dtype_match=str(rebuilt.dtype)==str(oldx.dtype),label_order_match=bool(np.array_equal(y,oldy)),max_abs_error=float(np.max(np.abs(rebuilt-oldx))),exact=bool(np.array_equal(rebuilt,oldx))))
    np.save(OUT/f'X_{split}_rebuilt.npy',rebuilt)

test_sets=[]
for name,base,x_path,y_path in [
    ('test1','results/final_test','data/test_dataset/X_test.npy','data/test_dataset/y_test.npy'),
    ('test2','results/final_test2/test2_20261220_061714_523266',
     'results/final_test2/test2_20261220_061714_523266/X_test2.npy',
     'results/final_test2/test2_20261220_061714_523266/y_test2.npy'),
]:
    b=ROOT/base
    xx=np.load(ROOT/x_path,allow_pickle=False)
    yy=np.load(ROOT/y_path,allow_pickle=False)
    prediction_rows=rows(b/'test_predictions.csv')
    names=[Path(r['filename']).stem for r in prediction_rows if r['model']=='mlp']
    if len(names)!=len(xx) or yy.shape!=(len(xx),):
        raise ValueError(f"Test array, labels, and saved prediction rows do not align: {name}")
    test_sets.append((name,xx,yy,names,b))

torch.set_num_threads(1)
models={}
for n,m,p in [('mlp',ActionMLP(num_classes=4),ROOT/'checkpoints/best_mlp.pth'),('mlp_compare',ActionMLP(num_classes=4),ROOT/'results/experiments/mlp_vs_cnn/mlp_best.pth'),('cnn_1d',TemporalCNN(),ROOT/'results/experiments/mlp_vs_cnn/cnn_1d_best.pth'),('cnn_shift',TemporalCNN(),ROOT/'results/experiments/temporal_shift/shift_20261219_141456_910100/shift_best.pth')]:
    m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));m.eval();models[n]=m
for split,x,y,names in [('val',np.load(ROOT/'data/dataset/X_val.npy'),np.load(ROOT/'data/dataset/y_val.npy'),[Path(r['filename']).stem for r in meta if r['split']=='val']),*[(n,x,y,nm) for n,x,y,nm,_ in test_sets]]:
    predrows=[]
    for model_name,m in models.items():
        with torch.no_grad():
            logits=m(torch.from_numpy(x).float()); probs=logits.softmax(1); losses=torch.nn.functional.cross_entropy(logits,torch.from_numpy(y).long(),reduction='none')
        for i,n in enumerate(names): predrows.append(dict(model=model_name,filename=n,actual=LABELS[y[i]],predicted=LABELS[int(probs[i].argmax())],sample_loss=float(losses[i]),**{f'prob_{c}':float(probs[i,j]) for j,c in enumerate(LABELS)}))
    with (OUT/f'{split}_predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=predrows[0].keys());w.writeheader();w.writerows(predrows)
(OUT/'rebuild_metrics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print(json.dumps(results,indent=2));print('saved offline predictions to',OUT)
