"""Figure 4A-F: stage-resolved structural/dynamical motif co-evolution.
Standalone; uses saved initialization + 20 stages from Figure 1. No retraining.
Independent discovery/validation/test samples; all learned tasks, no accuracy exclusion.
Stage-specific rank criteria are observational, not Fig.1's expensive causal rank scan.
Prospective reuse is measured BEFORE new-task training; final references are retrospective only.
Run: python fig4_motif_coevolution.py --no-show
Optional: --cpu --force --self-test (isolated synthetic checkpoint/figure test).
Dependencies: torch numpy scipy scikit-learn matplotlib threadpoolctl.
Load only trusted local checkpoints.
"""
import argparse, csv, hashlib, json, random, warnings, tempfile
from pathlib import Path
from dataclasses import dataclass, fields, asdict
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment, nnls
from scipy.stats import spearmanr, wilcoxon, rankdata
from sklearn.decomposition import NMF
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

@dataclass
class Config:
    seed: int = 42
    hidden: int = 128
    directions: int = 8
    T: int = 24
    batch: int = 96
    min_steps: int = 400
    max_steps: int = 1600
    check_every: int = 200
    lr: float = 0.001
    replay_fraction: float = 0.5
    target_new: float = 0.85
    target_old_mean: float = 0.80
    target_old_min: float = 0.65
    val_n: int = 192
    test_n: int = 256
    sensitivity_batches: int = 16
    sensitivity_n: int = 64
    motifs: int = 6  # updated to each candidate, then to the selected K
    min_motifs: int = 2
    max_motifs: int = 12
    nmf_iter: int = 600
    doses: tuple = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    null_repeats: int = 12
    strength_bins: int = 10
    alpha: float = 0.4
    noise: float = 0.035
    eval_chunk: int = 512

TASKS = ['Go','RT Go','Dly Go','Anti','RT Anti','Dly Anti',
         'DM1','DM2','Ctx DM1','Ctx DM2','Multi DM',
         'Dly DM1','Dly DM2','Ctx Dly DM1','Ctx Dly DM2','Multi Dly DM',
         'DMS','DNMS','DMC','DNMC']

FAMILIES = np.repeat(np.arange(5), [3,3,5,5,4])

FAMILY_NAMES = ['Go','Anti','Decision','Delayed decision','Matching']

COLORS = ['#6486B1','#9B77A6','#55988D','#C39155','#B76C73']

N_TASK = len(TASKS)

ORDER = list(range(N_TASK))

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def trials(task, n, rng, c, return_meta=False, fixed_start=None):
    """Simplified 20-task family implementation: discrete ring, shared 24-step trials.
    Returns input, action labels, decision mask, and per-trial action target.
    0 = maintain fixation; 1..D = report direction.
    All rule cues are one-hot and remain on. Fixation input cannot leak match labels.
    """
    D, T = c.directions, c.T
    x = np.zeros((n,T,1+2*D+N_TASK),np.float32)
    x[:,:,1+2*D+task] = 1
    y = np.zeros((n,T),np.int64)
    mask = np.zeros((n,T),bool)
    d1 = rng.integers(D,size=n)
    d2 = (d1+rng.integers(1,D,size=n))%D
    ix = np.arange(n)
    angles = np.arange(D)*2*np.pi/D
    ring = np.exp(2.5*(np.cos(angles[:,None]-angles[None,:])-1)).astype(np.float32)
    def stim(d, strength, mod, start, end):
        # Modality can vary across trials. Add independent tuned sensory inputs.
        mod = np.broadcast_to(mod,(n,))
        strength = np.broadcast_to(strength,(n,)).astype(np.float32)
        for m in (0,1):
            sel = np.flatnonzero(mod==m)
            if len(sel):
                x[sel,start:end,1+m*D:1+(m+1)*D] += (ring[d[sel]]*strength[sel,None])[:,None,:]
    fix_end = 16
    response_start = 16
    start = int(rng.integers(3,6)) if fixed_start is None else int(fixed_start)
    if task < 6:
        anti = task >= 3
        typ = task % 3
        mod = rng.integers(2,size=n)
        if typ == 0: # stimulus stays visible through response
            stim(d1,1.,mod,start,T)
        elif typ == 1: # react immediately to stimulus onset (no fixation offset cue)
            response_start = start
            fix_end = T
            stim(d1,1.,mod,start,T)
        else: # memory-guided response
            stim(d1,1.,mod,start,start+4)
        target = (d1+D//2 if anti else d1)%D + 1
    elif task < 16:
        delayed = task >= 11
        subtype = (task-6)%5
        # independent signed evidence, not equal-sized opposite evidence on every trial
        diff = rng.choice([-1.,1.],size=(n,2))*rng.uniform(.18,.8,size=(n,2))
        # prevent near ties in the multisensory task (pilot difficulty control)
        if subtype == 4:
            bad = np.abs(diff.sum(axis=1))<.18
            while bad.any():
                diff[bad] = rng.choice([-1.,1.],size=(bad.sum(),2))*rng.uniform(.18,.8,size=(bad.sum(),2))
                bad = np.abs(diff.sum(axis=1))<.18
        base = rng.uniform(.85,1.15,size=(n,2))
        s1 = base + diff/2; s2 = base - diff/2
        modalities = [subtype] if subtype<2 else [0,1]
        for m in modalities:
            if delayed:
                stim(d1,s1[:,m],m,start,start+4)
                stim(d2,s2[:,m],m,12,16)
            else:
                stim(d1,s1[:,m],m,start,16)
                stim(d2,s2[:,m],m,start,16)
        evidence = diff[:,subtype%2] if subtype<4 else diff.sum(axis=1)
        target = np.where(evidence>0,d1,d2)+1
    else:
        # balanced match/non-match; category boundary is between ring halves
        match = np.arange(n)%2==0; rng.shuffle(match)
        if task in (16,17):
            d2 = np.where(match,d1,d2)
        else:
            half = D//2
            cat = d1//half
            cat2 = np.where(match,cat,1-cat)
            d2 = cat2*half+rng.integers(half,size=n)
        stim(d1,1.,rng.integers(2,size=n),start,start+4)
        response_start = 16
        # original matching-family logic: fixation input stays ON regardless of target
        fix_end = T
        stim(d2,1.,rng.integers(2,size=n),response_start,T)
        go = match if task in (16,18) else ~match
        target = np.where(go,d2+1,0)
    x[:,:fix_end,0] = 1
    y[:,response_start:] = target[:,None]
    # discard first 2 response steps for leaky network transients
    mask[:,response_start+2:] = True
    # sensory noise only: never perturb task cue or fixation cue
    x[:,:,1:1+2*D] += rng.normal(0,c.noise,(n,T,2*D)).astype(np.float32)
    if return_meta:
        # Exactly the original task generator, with event metadata added.
        phase=np.full(T,4,dtype=int)  # response by default
        phase[:start]=0
        if response_start>start:
            phase[start:response_start]=1
            if task in (2,5) or task>=16:
                phase[start+4:response_start]=2
            elif 11<=task<16:
                phase[start+4:12]=2
                phase[12:16]=3
        meta=dict(phase=phase,d1=d1.copy(),d2=d2.copy(),target=target.copy(),
                  start=start,response_start=response_start)
        if task>=16: meta['match']=match.copy()
        return x,y,mask,target.astype(np.int64),meta
    return x,y,mask,target.astype(np.int64)

def tensor_batch(tasks,n,rng,c,device):
    if isinstance(tasks,int): tasks=[tasks]
    b=[trials(t,n,rng,c) for t in tasks]
    return tuple(torch.as_tensor(np.concatenate(a,axis=0),device=device) for a in zip(*b))

class RateRNN(nn.Module):
    """h(t+1)=(1-alpha)h(t)+alpha*tanh(Wrec h(t)+Win x(t)+b)."""
    def __init__(self,c):
        super().__init__(); self.alpha=c.alpha; self.hidden=c.hidden
        self.inp=nn.Linear(1+2*c.directions+N_TASK,c.hidden)
        self.Wrec=nn.Parameter(torch.empty(c.hidden,c.hidden))
        nn.init.orthogonal_(self.Wrec,gain=0.95)
        self.brec=nn.Parameter(torch.zeros(c.hidden))
        self.out=nn.Linear(c.hidden,c.directions+1)
    def forward(self,x,W=None):
        W=self.Wrec if W is None else W
        u=self.inp(x)
        h=x.new_zeros((x.shape[0],self.hidden))
        states=[]
        for t in range(x.shape[1]):
            h=(1-self.alpha)*h+self.alpha*torch.tanh(F.linear(h,W,self.brec)+u[:,t])
            states.append(h)
        h=torch.stack(states,dim=1)
        return self.out(h),h

def arr(x):
    if isinstance(x,torch.Tensor): return x.detach().cpu().numpy()
    return np.asarray(x)

def mean_finite(a,axis=0):
    a=np.asarray(a,float); ok=np.isfinite(a); n=ok.sum(axis)
    return np.divide(np.where(ok,a,0).sum(axis),n,out=np.full(np.shape(n),np.nan,dtype=float),where=n>0)

def sem(a,axis=0):
    a=np.asarray(a,float); ok=np.isfinite(a); n=ok.sum(axis)
    m=mean_finite(a,axis); dev=np.where(ok,a-np.expand_dims(m,axis),0.)
    return np.sqrt(np.divide((dev**2).sum(axis),n*(n-1),out=np.full(np.shape(n),np.nan,dtype=float),where=n>1))

@torch.no_grad()
def states(model,x):
    out=[]
    for a in np.array_split(x,max(1,int(np.ceil(len(x)/256)))):
        _,h=model(torch.as_tensor(a,device=model.Wrec.device,dtype=torch.float32))
        out.append(torch.cat([torch.zeros_like(h[:,:1]),h],1).cpu().numpy())
    return np.concatenate(out)

def condition_labels(t,p,m,c):
    # Variables available in the phase; RT response includes the stimulus.
    if p==4 and t>=16: return m['d2']+c.directions*m['match'].astype(int),2*c.directions
    if p==4 or (p==1 and 6<=t<11): return m['target']-1,c.directions
    if p==3: return m['d2'],c.directions
    return m['d1'],c.directions

def sample_task(t,c,model,n,seed):
    rng=np.random.default_rng(seed); cc=Config(**{f.name:getattr(c,f.name) for f in fields(Config)});cc.noise=0.
    x,_,_,_,meta=trials(t,n,rng,cc,True,fixed_start=4)
    noisy=x.copy();noisy[:,:,1:1+2*c.directions]+=rng.normal(0,c.noise,(n,c.T,2*c.directions)).astype(np.float32)
    return x,states(model,noisy),meta

def resample_path(z,n=9):
    pos=np.linspace(0,z.shape[1]-1,n);i=np.floor(pos).astype(int);j=np.minimum(i+1,z.shape[1]-1);a=pos-i
    return z[:,i]*(1-a)[None,:,None]+z[:,j]*a[None,:,None]

def epoch_data(t,p,h,meta,c):
    times=np.flatnonzero(meta['phase']==p)
    if not len(times):return None
    a,b=int(times[0]),int(times[-1])+1; labels,nlab=condition_labels(t,p,meta,c)
    counts=np.bincount(labels,minlength=nlab)
    if len(counts)!=nlab or counts.min()<2:raise ValueError(f'Insufficient conditions: {TASKS[t]} {PHASES[p]} {counts}; increase --trials')
    raw=np.stack([h[labels==j,a:b+1].mean(0) for j in range(nlab)]).astype(float)
    return dict(a=a,b=b,labels=labels,raw=raw,centered=raw-raw.mean(0,keepdims=True))

def signature(z,frame):
    # Same neural basis across epochs. Preserve geometry, velocity directions,
    # directed state-velocity relation and temporal geometry. No FP or structure.
    z=resample_path(z)@frame;v=np.diff(z,axis=1);mid=(z[:,1:]+z[:,:-1])/2
    a=z.reshape(-1,z.shape[-1]);b=v.reshape(-1,v.shape[-1]);m=mid.reshape(-1,mid.shape[-1]);temporal=z.transpose(1,0,2).reshape(z.shape[1],-1)
    blocks=[a.T@a,b.T@b,m.T@b,temporal@temporal.T]
    return np.concatenate([q.ravel()/max(np.linalg.norm(q),1e-12) for q in blocks])/np.sqrt(len(blocks))

def memberships(d,tau):
    z=-(d-d.min(1,keepdims=True))/tau;p=np.exp(z);return p/p.sum(1,keepdims=True)

def response_logits(z,mask):
    return (z*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)

def true_margin(logits,target):
    # Smooth correct-class logit minus logsumexp of alternatives, not saturated CE.
    z=logits.gather(1,target[:,None]).squeeze(1)
    other=logits.masked_fill(F.one_hot(target,logits.shape[-1]).bool(),-torch.inf)
    return z-torch.logsumexp(other,dim=1)

@torch.no_grad()
def evaluate(model,batch,n_tasks,c,W=None):
    x,_,mask,target=batch
    acc=[]; margins=[]
    for j in range(0,len(x),c.eval_chunk):
        z,_=model(x[j:j+c.eval_chunk],W)
        logits=response_logits(z,mask[j:j+c.eval_chunk]); tar=target[j:j+c.eval_chunk]
        acc.append((logits.argmax(1)==tar).float()); margins.append(true_margin(logits,tar))
    a=torch.cat(acc).reshape(n_tasks,-1).mean(1).cpu().numpy()
    m=torch.cat(margins).reshape(n_tasks,-1).mean(1).cpu().numpy()
    return a,m

def normalized_loadings(A):
    """Row-normalized positive-contribution NMF loadings; not causal dependence."""
    return A / (A.sum(axis=1, keepdims=True) + 1e-15)

ROOT=Path(r'D:\vscode_python\RNN_multitask_modelling_NMI')
FIG1=ROOT/'new_fig1_structural_motifs'
FIG2=ROOT/'new_fig2_structural_dynamical_motifs_correlation'
FIG4=ROOT/'new_fig4_motif_coevolution'
PHASES=['Cue','Stimulus 1','Delay','Stimulus 2','Response']
VERSION='fig4_stage_motifs_v2'
EPS=1e-12
N=N_TASK
COL=['#6486B1','#55988D','#B76C73','#957CA9','#C39155','#8F9E65','#829FAE','#999999','#4C708A','#B294C5','#708D80','#BB876B']


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def load_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def save_npz(path,**kw):
    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**kw);tmp.replace(path)


def unit_rows(x):
    x=np.asarray(x,dtype=float);return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),EPS)


def cosine(a,b):
    return np.clip(unit_rows(a)@unit_rows(b).T,-1,1)


def paired_cos(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    den=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    return np.clip(np.divide(np.sum(a*b,axis=-1),den,out=np.full(den.shape,np.nan),where=den>EPS),-1,1)


def spearman(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);ok=np.isfinite(a)&np.isfinite(b);a=a[ok];b=b[ok]
    if len(a)<4 or np.ptp(a)<EPS or np.ptp(b)<EPS:return np.nan
    return float(spearmanr(a,b)[0])


def partial_rank(a,b,cov,min_n=8):
    # Rank transform outcomes, remove nuisance terms, correlate residuals.
    a=np.asarray(a,float);b=np.asarray(b,float);cov=np.asarray(cov,float).reshape(len(a),-1)
    ok=np.isfinite(a)&np.isfinite(b)&np.isfinite(cov).all(1);a=a[ok];b=b[ok];cov=cov[ok]
    if len(a)<min_n or np.ptp(a)<EPS or np.ptp(b)<EPS:return np.nan
    X=np.column_stack([np.ones(len(a)),cov]);rank=np.linalg.matrix_rank(X)
    if len(a)-rank<4:return np.nan
    y=np.column_stack([rankdata(a),rankdata(b)]);r=y-X@np.linalg.lstsq(X,y,rcond=None)[0]
    return float(paired_cos(r[:,0][None],r[:,1][None])[0])


def two_way_rank(a,b):
    # Matrices: transition x old task. Remove both stage and task fixed effects
    # inside each RNN. Do not treat task-stage cells as independent replicates.
    a=np.asarray(a,float);b=np.asarray(b,float);i,j=np.where(np.isfinite(a)&np.isfinite(b))
    if len(i)<12:return np.nan
    X=np.column_stack([np.eye(a.shape[0])[i],np.eye(a.shape[1])[j]])
    return partial_rank(a[i,j],b[i,j],X,min_n=12)


def load_checkpoint(path,i,device):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    if list(ck.get('task_order',[]))!=ORDER or list(ck.get('task_names',[]))!=TASKS:raise ValueError(f'{path}: task order mismatch')
    if ck.get('analysis_version')!='commonK_v2_all_tasks' or not ck.get('analysis_complete'):raise ValueError(f'{path}: need completed final Fig.1 checkpoint')
    if int(ck.get('model_index',-1))!=i:raise ValueError(f'{path}: wrong RNN index')
    c=Config(**{k:v for k,v in ck['training_config'].items() if k in {f.name for f in fields(Config)}})
    if c.T!=24 or c.directions!=8:raise ValueError('Expected original 24-step, 8-direction tasks')
    ss=ck.get('stage_state_dicts');a=arr(ck.get('stage_accuracy'));steps=arr(ck.get('stage_steps'))
    if ss is None or len(ss)!=N+1 or a.shape!=(N,N) or steps.shape!=(N,):raise ValueError(f'{path}: expected initialization + 20 complete stage states, stage_accuracy and stage_steps. No automatic retraining.')
    if not np.isfinite(a).all() or not np.isfinite(steps).all() or np.any(steps<=0):raise ValueError('Invalid saved behavior')
    if not all(torch.equal(ss[-1][k],v) for k,v in ck['model_state_dict'].items()):raise ValueError('Final stage weights differ from saved final network')
    S=int(ck['common_K']);g=ck['group_alignment'];perm=arr(g['permutation']).astype(int)
    if not np.array_equal(np.sort(perm),np.arange(S)) or not arr(ck['analysis']['eligible']).all():raise ValueError('Invalid Fig.1 alignment or excluded tasks')
    M=arr(ck['analysis']['M'])[perm].astype(float)
    if M.shape!=(S,c.hidden,c.hidden):raise ValueError('Invalid final S reference')
    return ck,c,RateRNN(c).to(device),M


def final_reference(path,cp,group,i,c,args):
    r=load_npz(cp);j=i-1
    settings=dict(trials=1024,dim=24,persistence_steps=12,root_probes=4,fp_steps=160,fp_newton=18,fp_chunk=128,fp_tol=1e-6,merge_tol=.001,stability_band=.01,slow_q=1e-3,max_seeds=16)
    expected=hashlib.sha256(('conditional_manifold_v1'+digest(path)+json.dumps(settings,sort_keys=True)).encode()).hexdigest()
    if str(r['cache_key'])!=expected and not args.self_test:
        if not args.allow_custom_fig2:raise ValueError(f'{cp}: Fig.2 fingerprint mismatch; verify checkpoint and settings before --allow-custom-fig2')
        print('WARNING: custom Fig.2 fingerprint not verified',flush=True)
    if not np.array_equal(r['epochs'],group['epochs']):raise ValueError('Fig.2 epoch mismatch')
    frame=r['frame'];center=group['centroids'][j];tau=float(group['temperatures'][j]);d=np.sum((r['features'][0,:,None]-center[None])**2,axis=-1)
    if frame.shape[0]!=c.hidden or not np.allclose(memberships(d,tau),group['discovery_memberships'][j],atol=2e-5):raise ValueError('Fig.2 reference alignment mismatch')
    return frame,center


def saliency_split(model,c,device,nt,seed,batches):
    # Exact Fig.1 signed W*gradient then positive clip, per task row normalization.
    rng=np.random.default_rng(seed);model.eval();rows=[]
    for t in ORDER[:nt]:
        signed=torch.zeros_like(model.Wrec)
        for _ in range(batches):
            x,_,mask,target=tensor_batch(t,c.sensitivity_n,rng,c,device)
            z,_=model(x);margin=true_margin(response_logits(z,mask),target).mean()
            g,=torch.autograd.grad(margin,model.Wrec);signed+=g*model.Wrec.detach()
        rows.append((signed/batches).clamp_min(0).flatten().cpu().numpy())
    raw=np.stack(rows).astype(float)
    if not np.isfinite(raw).all():raise ValueError('Non-finite saliency')
    return raw/(raw.sum(1,keepdims=True)+1e-15)


def dynamic_paths(model,c,nt,args):
    epochs=[];paths=[[],[],[]]
    for t in ORDER[:nt]:
        sets=[sample_task(t,c,model,args.trials,c.seed+1000000+100*t+s) for s in range(3)]
        for p in range(1,5):
            es=[epoch_data(t,p,h,m,c) for x,h,m in sets]
            if es[0] is None:continue
            epochs.append((t,p))
            # Same 9-point interpolation as Fig.2; store resampled paths only.
            for j,e in enumerate(es):paths[j].append(resample_path(e['centered'].astype(np.float32)).astype(np.float32))
    z=np.zeros((3,len(epochs),16,9,c.hidden),np.float32);counts=np.array([len(q) for q in paths[0]])
    for j,ps in enumerate(paths):
        for e,q in enumerate(ps):z[j,e,:len(q)]=q
    return np.asarray(epochs,int),counts,z


def stage_data(model,c,device,k,args,cache,key):
    p=cache/f'stage_{k:02d}.npz'
    if p.is_file() and not args.force:
        q=load_npz(p)
        if str(q['key'])==key:return q
    # Only already learned tasks plus the single next (untrained) task are probed.
    # The next task is never included in fitting any motif at stage k.
    nt=min(k+1,N);bs=args.saliency_batches or c.sensitivity_batches
    ss=np.stack([saliency_split(model,c,device,nt,c.seed+300,bs),saliency_split(model,c,device,nt,c.seed+3901,bs),saliency_split(model,c,device,nt,c.seed+3902,bs)])
    ep,count,paths=dynamic_paths(model,c,nt,args)
    # Same held-out evaluation trials at every checkpoint, different from training validation.
    batch=tensor_batch(ORDER,args.behavior_trials,np.random.default_rng(c.seed+4400000),c,device)
    acc,margin=evaluate(model,batch,N,c)
    out=dict(key=np.asarray(key),saliency=ss.astype(np.float32),epochs=ep,counts=count,paths=paths,accuracy=acc,margin=margin)
    if args.keep_stage_cache:save_npz(p,**out)
    return out


def nmf_fit(V,k,c,seed):
    m=NMF(n_components=k,init='random',solver='cd',max_iter=c.nmf_iter,random_state=seed,tol=1e-5)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always',ConvergenceWarning);a=m.fit_transform(V)
    return m,a,any(issubclass(x.category,ConvergenceWarning) for x in w)


def structural_fit(q,W,k,c,args):
    S=q['saliency'][0,:k].astype(float);V=S*W.size;Vv=q['saliency'][1,:k].astype(float)*W.size
    scan=np.full((args.max_s,5),np.nan);fits={}
    if np.linalg.norm(V)<=EPS or np.linalg.norm(Vv)<=EPS:return None,scan
    for r in range(1,min(args.max_s,k)+1):
        m,A,w=nmf_fit(V,r,c,c.seed+302);mv,_,wv=nmf_fit(Vv,r,c,c.seed+1302)
        H=m.components_;Hv=mv.components_
        if np.any(H.sum(1)<=EPS) or np.any(Hv.sum(1)<=EPS):continue
        with warnings.catch_warnings(record=True) as wt:
            warnings.simplefilter('always',ConvergenceWarning);av=m.transform(Vv)
        er=np.linalg.norm(Vv-av@H)/np.linalg.norm(Vv);sim=cosine(H,Hv);a,b=linear_sum_assignment(-sim);st=float(sim[a,b].mean())
        score=er+args.rank_penalty*(r-1);scan[r-1]=[er,st,score,float(w or wv or any(issubclass(x.category,ConvergenceWarning) for x in wt)),float(st>=args.min_s_stability)]
        scale=H.sum(1);H=H/scale[:,None];A=A*scale[None,:];order=np.argsort(-A.sum(0));A=A[:,order];H=H[order]
        # Exact Fig.1 soft allocation of signed recurrent weights.
        contrib=A.sum(0)[:,None]*H;mask=contrib/(contrib.sum(0,keepdims=True)+1e-15);M=mask.reshape(r,*W.shape)*W[None]
        fits[r]=dict(H=H,M=M.reshape(r,-1),load=normalized_loadings(A),rank=r,fit=m,scale=scale,order=order)
    good=[r for r in fits if r==1 or scan[r-1,4]==1]
    if not good:return None,scan
    r=min(good,key=lambda r:(scan[r-1,2],r));out=fits[r]
    # Held-out task loading in the SAME discovery basis, for cross-stage drift.
    m=out.pop('fit');scale=out.pop('scale');order=out.pop('order')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',ConvergenceWarning)
        a=m.transform(q['saliency'][2,:k].astype(float)*W.size)
    out['test_load']=normalized_loadings((a*scale[None,:])[:,order])
    return out,scan


def path_list(q,split,ids):
    return [q['paths'][split,e,:q['counts'][e]].astype(float) for e in ids]


def frame_for(paths,dim):
    # Fig.2 discovery frame: SVD of per-epoch Frobenius-normalized resampled states.
    # eigh on the Gram matrix is equivalent up to basis signs/degenerate rotations.
    cov=np.zeros((paths[0].shape[-1],)*2)
    for z in paths:
        a=z.reshape(-1,z.shape[-1]);a=a/max(np.linalg.norm(a),EPS);cov+=a.T@a
    _,v=np.linalg.eigh(cov);return v[:,-min(dim,len(v)):][:,::-1]


def feature_rows(paths,frame):return np.stack([signature(z,frame) for z in paths])


def full_signature(z):
    # Same four normalized blocks as Fig.2 in the original hidden-unit axes.
    # Across stages this avoids comparing PCA coordinates that have rotated.
    return signature(z,np.eye(z.shape[-1]))


def dynamic_fit(q,k,args,final_frame):
    ids=np.flatnonzero(q['epochs'][:,0]<k);ep=q['epochs'][ids];paths=[path_list(q,s,ids) for s in range(3)]
    frame=frame_for(paths[0],args.dim);f=np.stack([feature_rows(ps,frame) for ps in paths]);a,b,test=f
    scan=np.full((args.max_d,3),np.nan);fits={}
    # Same Fig.2 validation criterion, with K=1 permitted at every stage.
    for r in range(2,min(args.max_d,len(ids)-1)+1):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',ConvergenceWarning)
            m=KMeans(n_clusters=r,n_init=args.kmeans_init,random_state=101+r).fit(a)
            v=KMeans(n_clusters=r,n_init=args.kmeans_init,random_state=201+r).fit(b)
        pred=m.predict(b);ari=adjusted_rand_score(m.labels_,v.labels_)
        sil=float(silhouette_samples(b,pred).mean()) if len(np.unique(pred))==r else -1.
        scan[r-1]=[ari,sil,(ari+sil)/2];fits[r]=m
    valid=[r for r in fits if scan[r-1,0]>=args.min_ari and scan[r-1,1]>=args.min_silhouette]
    r=max(valid,key=lambda r:(scan[r-1,2],-r)) if valid else 1
    center=fits[r].cluster_centers_ if r>1 else a.mean(0,keepdims=True)
    d=np.sum((a[:,None]-center[None])**2,axis=-1);tau=max(float(np.median(d.min(1))),1e-5) if r>1 else 1.
    label=d.argmin(1);tm=memberships(np.sum((test[:,None]-center[None])**2,axis=-1),tau)
    load=np.stack([tm[ep[:,0]==t].mean(0) for t in range(k)])
    full_disc=np.stack([full_signature(z) for z in paths[0]])
    full_test=np.stack([full_signature(z) for z in paths[2]])
    # Discovery class prototypes expressed in shared original hidden coordinates.
    proto=np.stack([full_disc[label==j].mean(0) for j in range(r)])
    ref_features=feature_rows(paths[0],final_frame)
    ref_proto=np.stack([ref_features[label==j].mean(0) for j in range(r)])
    return dict(rank=r,load=load,proto=proto,ref_proto=ref_proto,full_test=full_test,epochs=ep,label=label,frame=frame,centers=center,tau=tau),scan


def match_motifs(prev,now,threshold):
    # Optional unmatched assignments via dummy rows/columns. A match must exceed
    # threshold; unmatched clusters are operational new/lost classes, not proof of birth/death.
    sim=cosine(prev,now);a,b=sim.shape
    score=np.zeros((a+b,a+b));score[:a,:b]=sim-threshold
    i,j=linear_sum_assignment(-score);ok=(i<a)&(j<b);i=i[ok];j=j[ok];ok=sim[i,j]>threshold
    return i[ok],j[ok],sim[i[ok],j[ok]]


def track(prev,now,old_ids,next_id,threshold):
    if prev is None:
        ids=np.arange(next_id,next_id+len(now));return ids,next_id+len(now),[0,len(now),0,np.nan,0.],np.empty((0,2),int)
    a,b,s=match_motifs(prev,now,threshold);ids=np.full(len(now),-1,int);ids[b]=old_ids[a]
    for j in np.flatnonzero(ids<0):ids[j]=next_id;next_id+=1
    return ids,next_id,[len(a),len(now)-len(a),len(prev)-len(a),float(s.mean()) if len(s) else np.nan,len(a)/max(len(now),len(prev))],np.column_stack([a,b])


def best_similarity(x,ref):
    x=np.asarray(x,float);ref=np.asarray(ref,float)
    if not len(x) or not len(ref):return np.nan
    vals=cosine(x,ref).max(1);vals[np.linalg.norm(x,axis=1)<=EPS]=np.nan
    return float(mean_finite(vals,0))


def loading_drift(a,b,old_ids,new_ids):
    # Total variation on the union of adjacent-stage matched motif identities.
    # Unmatched motif mass contributes to redistribution; no forced correspondence.
    ids=np.union1d(old_ids,new_ids);x=np.zeros((len(a),len(ids)));y=x.copy()
    x[:,np.searchsorted(ids,old_ids)]=a;y[:,np.searchsorted(ids,new_ids)]=b
    valid=(x.sum(1)>EPS)&(y.sum(1)>EPS)&np.isfinite(x).all(1)&np.isfinite(y).all(1)
    z=np.full(len(a),np.nan);z[valid]=.5*np.abs(x[valid]/x[valid].sum(1,keepdims=True)-y[valid]/y[valid].sum(1,keepdims=True)).sum(1)
    return z


def cross_association(s,d):
    # Same task-level signed Spearman matrix as Fig.3A.
    a=np.asarray(s,float);b=np.asarray(d,float)
    if len(a)<4:return np.full((a.shape[1],b.shape[1]),np.nan)
    x=rankdata(a,axis=0);y=rankdata(b,axis=0);x-=x.mean(0);y-=y.mean(0)
    den=np.linalg.norm(x,axis=0)[:,None]*np.linalg.norm(y,axis=0)[None,:]
    return np.divide(x.T@y,den,out=np.full(den.shape,np.nan),where=den>EPS)


def assoc_strength(s,d,seed,nshuffle):
    A=cross_association(s,d)
    if not np.isfinite(A).any():return A,[np.nan,np.nan,np.nan]
    obs=float(mean_finite(np.abs(A).ravel(),0));rng=np.random.default_rng(seed)
    null=[mean_finite(np.abs(cross_association(s,d[rng.permutation(len(d))])).ravel(),0) for _ in range(nshuffle)]
    avg=float(mean_finite(null,0));return A,[obs,avg,obs-avg]


def analyze_network(path,refcache,group,i,device,args,key,stage_cache):
    ck,c,model,final_M=load_checkpoint(path,i,device);final_frame,final_D=final_reference(path,refcache,group,i,c,args)
    seed_all(c.seed);K1=len(final_M);K2=len(final_D);stages=N+1;prev=None;sid=did=0;prev_sids=prev_dids=None
    r=dict(accuracy=np.full((stages,N),np.nan),margin=np.full((stages,N),np.nan),saved_accuracy=arr(ck['stage_accuracy']),steps=arr(ck['stage_steps']),
           s_rank=np.full(stages,np.nan),d_rank=np.full(stages,np.nan),s_scan=np.full((stages,args.max_s,5),np.nan),d_scan=np.full((stages,args.max_d,3),np.nan),
           s_final=np.full((stages,K1),np.nan),d_final=np.full((stages,K2),np.nan),s_track=np.full((stages,5),np.nan),d_track=np.full((stages,5),np.nan),
           s_ids=np.full((stages,args.max_s),-1,int),d_ids=np.full((stages,args.max_d),-1,int),s_load=np.full((stages,N,args.max_s),np.nan),d_load=np.full((stages,N,args.max_d),np.nan),
           association=np.full((stages,args.max_s,args.max_d),np.nan),association_strength=np.full((stages,3),np.nan),association_drift=np.full(stages,np.nan),
           s_drift=np.full((stages,N),np.nan),d_drift=np.full((stages,N),np.nan),reuse_pre=np.full((stages,2),np.nan),reuse_post=np.full((stages,2),np.nan),
           s_motif_drift=np.full((stages,N),np.nan),d_motif_drift=np.full((stages,N),np.nan),forgetting=np.full((stages,N),np.nan),matching_sensitivity=np.full((stages,2,3),np.nan))
    stage_cache.mkdir(parents=True,exist_ok=True) if args.keep_stage_cache else None
    for k in range(stages):
        model.load_state_dict(ck['stage_state_dicts'][k]);model.eval();W=arr(model.Wrec).astype(float)
        if k==0:
            # Initialization: behavior only; no trained motif exists.
            batch=tensor_batch(ORDER,args.behavior_trials,np.random.default_rng(c.seed+4400000),c,device)
            r['accuracy'][k],r['margin'][k]=evaluate(model,batch,N,c);continue
        q=stage_data(model,c,device,k,args,stage_cache,key);r['accuracy'][k]=q['accuracy'];r['margin'][k]=q['margin']
        s,ss=structural_fit(q,W,k,c,args);d,ds=dynamic_fit(q,k,args,final_frame);r['s_scan'][k]=ss;r['d_scan'][k]=ds
        r['d_rank'][k]=d['rank'];r['d_load'][k,:k,:d['rank']]=d['load'];r['d_final'][k]=cosine(final_D,d['ref_proto']).max(1)
        if s is not None:
            r['s_rank'][k]=s['rank'];r['s_load'][k,:k,:s['rank']]=s['load'];r['s_final'][k]=cosine(final_M.reshape(K1,-1),s['M']).max(1)
        old_s=prev['s'] if prev is not None else None;old_d=prev['d'] if prev is not None else None
        old_sids,old_dids=prev_sids,prev_dids
        if s is not None:
            ids,sid,st,sm=track(None if old_s is None else old_s['M'],s['M'],prev_sids,sid,args.s_match);r['s_ids'][k,:len(ids)]=ids;r['s_track'][k]=st;prev_sids=ids
        else:sm=np.empty((0,2),int);prev_sids=None
        ids,did,st,dm=track(None if old_d is None else old_d['proto'],d['proto'],prev_dids,did,args.d_match);r['d_ids'][k,:len(ids)]=ids;r['d_track'][k]=st;prev_dids=ids
        # Absolute association strength minus task-permuted expectation, not a causal effect.
        if s is not None and k>=5 and min(s['rank'],d['rank'])>=2:
            A,st=assoc_strength(s['load'],d['load'],c.seed+4500000+k,args.association_shuffles);r['association'][k,:s['rank'],:d['rank']]=A;r['association_strength'][k]=st
        if prev is not None:
            oldq=prev['q']
            if old_s is not None and s is not None:r['s_motif_drift'][k,:k-1]=loading_drift(old_s['test_load'],s['test_load'][:k-1],old_sids,prev_sids)
            r['d_motif_drift'][k,:k-1]=loading_drift(old_d['load'],d['load'][:k-1],old_dids,prev_dids)
            r['forgetting'][k,:k-1]=r['accuracy'][k-1,:k-1]-r['accuracy'][k,:k-1]
            r['s_drift'][k,:k-1]=1-paired_cos(oldq['saliency'][2,:k-1],q['saliency'][2,:k-1])
            for t in range(k-1):
                ids0=old_d['epochs'][:,0]==t;ids1=d['epochs'][:,0]==t
                if not np.array_equal(old_d['epochs'][ids0],d['epochs'][ids1]):raise ValueError('Stage epoch mismatch')
                r['d_drift'][k,t]=mean_finite(1-paired_cos(old_d['full_test'][ids0],d['full_test'][ids1]),0)
            # At k-1 the new task is a held-out probe; at k it has been trained.
            # Both are compared against exactly the SAME previous discovery motifs.
            if old_s is not None:
                r['reuse_pre'][k,0]=best_similarity(oldq['saliency'][2,k-1:k],old_s['H']);r['reuse_post'][k,0]=best_similarity(q['saliency'][2,k-1:k],old_s['H'])
            epids=np.flatnonzero(oldq['epochs'][:,0]==k-1);new_pre=np.stack([full_signature(z) for z in path_list(oldq,2,epids)])
            new_post=d['full_test'][d['epochs'][:,0]==k-1];r['reuse_pre'][k,1]=best_similarity(new_pre,old_d['proto']);r['reuse_post'][k,1]=best_similarity(new_post,old_d['proto'])
            for j,(x,y,th) in enumerate([(None if old_s is None else old_s['M'],None if s is None else s['M'],args.s_match),(old_d['proto'],d['proto'],args.d_match)]):
                if x is None or y is None:continue
                for m,v in enumerate([th-.1,th,th+.1]):r['matching_sensitivity'][k,j,m]=len(match_motifs(x,y,np.clip(v,0,1))[0])/max(len(x),len(y))
            # Compare A on the SAME previously learned tasks, only matched S and D.
            if k>=6 and s is not None and old_s is not None and len(sm)>=2 and len(dm)>=2:
                a0=cross_association(old_s['load'][:,sm[:,0]],old_d['load'][:,dm[:,0]])
                a1=cross_association(s['load'][:k-1,sm[:,1]],d['load'][:k-1,dm[:,1]])
                r['association_drift'][k]=mean_finite(np.abs(a1-a0).ravel(),0)
        # Save the contemporaneous bases for later Fig.5 interventions, not final-basis proxies.
        basis_dir=args.output_dir/'stage_motif_bases'/f'RNN_{i:02d}';basis_dir.mkdir(parents=True,exist_ok=True)
        save_npz(basis_dir/f'stage_{k:02d}.npz',key=np.asarray(key),S_M=s['M'].reshape(-1,*W.shape).astype(np.float32) if s is not None else np.empty((0,*W.shape),np.float32),S_H=s['H'].astype(np.float32) if s is not None else np.empty((0,W.size),np.float32),S_ids=prev_sids if s is not None else np.empty(0,int),S_load=s['load'] if s is not None else np.empty((k,0)),S_test_load=s['test_load'] if s is not None else np.empty((k,0)),D_frame=d['frame'],D_centers=d['centers'],D_temperature=d['tau'],D_ids=prev_dids,D_epochs=d['epochs'],D_discovery_labels=d['label'],D_test_load=d['load'])
        prev=dict(q=q,s=s,d=d)
        print(f'  Stage {k:02d} | {TASKS[k-1]:14s} | S={r["s_rank"][k]:g}, D={d["rank"]} | new held-out acc={r["accuracy"][k,k-1]:.3f}',flush=True)
    return r


def holm(p):
    p=np.asarray(p,float);q=np.full_like(p,np.nan);idx=np.flatnonzero(np.isfinite(p));idx=idx[np.argsort(p[idx])];last=0.
    for j,k in enumerate(idx):last=max(last,min(1.,(len(p)-j)*p[k]));q[k]=last
    return q


def zero_p(v,formal):
    v=np.asarray(v,float);v=v[np.isfinite(v)]
    if not formal or len(v)!=20:return np.nan
    if np.all(np.abs(v)<EPS):return 1.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');return float(wilcoxon(v)[1])


def stats_for(g,formal):
    n=len(g['accuracy']);d=np.full((n,5),np.nan);e=np.full((n,2,2),np.nan);f=np.full((n,4),np.nan)
    for i in range(n):
        pre=g['reuse_pre'][i];post=g['reuse_post'][i];acc=g['accuracy'][i];oldrank=np.column_stack([g['s_rank'][i,:-1],g['d_rank'][i,:-1]])
        stage=np.arange(1,N+1);before=acc[np.arange(N),np.arange(N)];after=acc[np.arange(1,N+1),np.arange(N)]
        cov=np.column_stack([stage,oldrank]);cov_e=np.column_stack([stage,oldrank,before])
        d[i,0]=two_way_rank(g['s_drift'][i],g['d_drift'][i])
        d[i,1]=partial_rank(pre[1:,0],pre[1:,1],cov)
        d[i,2]=partial_rank(post[1:,0],post[1:,1],cov)
        d[i,3]=mean_finite(g['association_strength'][i,:,2],0)
        d[i,4]=two_way_rank(g['s_motif_drift'][i],g['d_motif_drift'][i])
        for j in range(2):
            e[i,j,0]=partial_rank(pre[1:,j],np.log(g['steps'][i]),cov_e)
            e[i,j,1]=partial_rank(pre[1:,j],after-before,cov_e)
        f[i,0]=two_way_rank(g['s_drift'][i],g['forgetting'][i]);f[i,1]=two_way_rank(g['d_drift'][i],g['forgetting'][i])
        f[i,2]=two_way_rank(g['s_motif_drift'][i],g['forgetting'][i]);f[i,3]=two_way_rank(g['d_motif_drift'][i],g['forgetting'][i])
    rows=[];qs=[]
    specs=[('D',d,['Old-task co-drift (stage/task adjusted)','Pre-learning co-reuse (stage/rank adjusted)','Post-learning co-reuse (stage/rank adjusted)','Association strength minus task-shuffle','Matched motif-loading co-drift (stage/task adjusted)']),('E',e.reshape(n,4),['Structural pre-reuse vs log training steps','Structural pre-reuse vs accuracy gain','Dynamical pre-reuse vs log training steps','Dynamical pre-reuse vs accuracy gain']),('F',f,['Structural drift vs immediate forgetting','Dynamical drift vs immediate forgetting','Structural motif-loading drift vs immediate forgetting','Dynamical motif-loading drift vs immediate forgetting'])]
    for family,x,labels in specs:
        p=np.array([zero_p(v,formal) for v in x.T]);q=holm(p);qs.append(q)
        for j,label in enumerate(labels):rows.append(dict(panel=family,contrast=label,n=int(np.isfinite(x[:,j]).sum()),effect=float(mean_finite(x[:,j],0)),p=float(p[j]),holm_p=float(q[j])))
    return d,e,f,rows,qs


def line(ax,x,y,label=None,color=None):
    m=mean_finite(y,0);s=sem(y);ax.plot(x,m,'o-',ms=3,lw=1.6,label=label,color=color);ax.fill_between(x,m-s,m+s,alpha=.15,color=color)


def groupbars(ax,v,labels,q=None):
    v=np.asarray(v,float);m=mean_finite(v,0);err=sem(v);x=np.arange(v.shape[1]);ax.axhline(0,color='#999999',ls=':',lw=.9)
    ax.bar(x,m,color=[COL[j%len(COL)] for j in x],width=.58);ax.errorbar(x,m,yerr=err,fmt='none',ecolor='#333333',capsize=4)
    rng=np.random.default_rng(718)
    for j in x:
        good=v[:,j][np.isfinite(v[:,j])];ax.scatter(j+rng.uniform(-.12,.12,len(good)),good,color='#555555',s=17,alpha=.65,zorder=4)
        if q is not None and np.isfinite(q[j]) and q[j]<.05:ax.annotate('*',(j,m[j]+np.sign(m[j])*np.nan_to_num(err[j])),xytext=(0,6 if m[j]>=0 else -13),textcoords='offset points',ha='center')
    ax.set_xticks(x,labels);ax.margins(y=.22)


def curve_axis(ax):ax.set_xlabel('Learning stage');ax.set_xticks([1,5,10,15,20]);ax.set_xlim(.5,20.5)


def savefig(fig,name,args):
    if args.self_test:fig.text(.99,.995,'SYNTHETIC TEST',ha='right',va='top',fontsize=8,color='#B76C73')
    fig.savefig(args.output_dir/f'Figure_4{name}.png',dpi=120 if args.self_test else 300,facecolor='white');plt.close(fig)


def figures(records,args):
    g={k:np.stack([r[k] for r in records]) for k in records[0] if k!='key'};n=len(records);formal=n==20 and not args.self_test;stage=np.arange(1,N+1)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110})
    acc=g['accuracy'];diag=acc[:,np.arange(1,N+1),np.arange(N)];pre=acc[:,np.arange(N),np.arange(N)];learned=np.stack([acc[:,k,:k].mean(1) for k in stage],axis=1)
    old=np.full((n,N),np.nan)
    for k in range(2,N+1):old[:,k-1]=acc[:,k,:k-1].mean(1)
    d,e,f,rows,qs=stats_for(g,formal)
    fig,ax=plt.subplots(1,3,figsize=(16,5.2),layout='constrained');a=ax[0];m=mean_finite(acc[:,1:],0).T;im=a.imshow(m,aspect='auto',vmin=0,vmax=1,cmap='viridis');a.plot(np.arange(N),np.arange(N),'w--',lw=.8);a.set_xticks([0,4,9,14,19],[1,5,10,15,20]);a.set_yticks(range(N),TASKS,fontsize=8);a.set(xlabel='Learning stage',ylabel='Task',title='Held-out accuracy');fig.colorbar(im,ax=a,shrink=.75)
    line(ax[1],stage,pre,'Before learning',COL[3]);line(ax[1],stage,diag,'New task',COL[0]);line(ax[1],stage,old,'Previously learned',COL[1]);ax[1].set(ylim=(0,1.05),ylabel='Accuracy',title='Acquisition and retention');ax[1].legend(frameon=False,fontsize=8);curve_axis(ax[1])
    line(ax[2],stage,g['steps'],color=COL[0]);ax[2].set(ylabel='Training steps',title='Time to stopping criterion / cap');curve_axis(ax[2]);fig.suptitle(f'A  Continual learning | n={n} RNNs',fontweight='bold');savefig(fig,'A',args)
    for prefix,panel,title,th in [('s','B','Structural motif evolution',args.s_match),('d','C','Dynamical motif evolution',args.d_match)]:
        fig,ax=plt.subplots(1,3,figsize=(14.5,4.4),layout='constrained');line(ax[0],stage,g[prefix+'_rank'][:,1:],color=COL[0]);ax[0].set(ylabel='Selected rank',title='Independent stage discovery');curve_axis(ax[0]);ax[0].set_ylim(bottom=0)
        for j in range(g[prefix+'_final'].shape[-1]):line(ax[1],stage,g[prefix+'_final'][:,1:,j],f'{prefix.upper()}{j+1}',COL[j%len(COL)])
        ax[1].set(ylabel='Best cosine similarity',title='Final-reference resemblance',ylim=(-1.05,1.05) if np.nanmin(g[prefix+'_final'])<-.05 else (-.05,1.05));curve_axis(ax[1]);ax[1].legend(frameon=False,fontsize=8,ncol=2)
        tr=g[prefix+'_track'][:,1:];line(ax[2],stage,tr[:,:,0],'Matched',COL[0]);line(ax[2],stage,tr[:,:,1],'New / unmatched',COL[1]);line(ax[2],stage,tr[:,:,2],'Lost / unmatched',COL[2]);ax[2].set(ylabel='Motif count',title=f'Adjacent-stage matching (cos > {th:g})');curve_axis(ax[2]);ax[2].legend(frameon=False,fontsize=8);fig.suptitle(f'{panel}  {title} | n={n} RNNs',fontweight='bold');fig.supxlabel('Final-reference resemblance is retrospective; unmatched classes are operational, not evidence of literal motif birth/death.',fontsize=8);savefig(fig,panel,args)
    fig,ax=plt.subplots(1,3,figsize=(15,4.6),layout='constrained');line(ax[0],stage,g['association_strength'][:,1:,0],'Observed',COL[0]);line(ax[0],stage,g['association_strength'][:,1:,1],'Task shuffle',COL[2]);ax[0].set(ylabel='Mean |Spearman rho|',title='Stage-specific S–D association');curve_axis(ax[0]);ax[0].legend(frameon=False,fontsize=8)
    groupbars(ax[1],d[:,[0,4,1,2]],['Profile\nco-drift','Motif-load\nco-drift','Pre-learning\nco-reuse','Post-learning\nco-reuse'],qs[0][[0,4,1,2]]);ax[1].set(ylabel='Within-RNN partial rank r',title='Co-evolution')
    line(ax[2],stage,g['association_drift'][:,1:],color=COL[3]);ax[2].set(ylabel='Mean absolute change in rho',title='Matched S–D association change');curve_axis(ax[2]);fig.suptitle(f'D  Structural–dynamical co-evolution | n={n} RNNs',fontweight='bold');fig.supxlabel('Old-task drift adjusts for task and stage; new-task reuse adjusts for stage and prior ranks; association change uses identical old tasks.',fontsize=8);savefig(fig,'D',args)
    fig,ax=plt.subplots(1,3,figsize=(14.2,4.5),layout='constrained')
    for j,label in enumerate(['Structural','Dynamical']):
        line(ax[0],stage,g['reuse_pre'][:,1:,j],label+' pre',COL[j]);line(ax[1],stage,g['reuse_post'][:,1:,j],label+' post',COL[j])
    for j in range(2):ax[j].set(ylabel='Mean best cosine similarity',title=['Before new-task learning','After new-task learning'][j],ylim=(-.05,1.05));curve_axis(ax[j]);ax[j].legend(frameon=False,fontsize=8)
    groupbars(ax[2],e.reshape(n,4),['S–steps','S–gain','D–steps','D–gain'],qs[1]);ax[2].set(ylabel='Within-RNN partial rank r',title='Prospective reuse and learning');fig.suptitle(f'E  Reuse and subsequent learning | n={n} RNNs',fontweight='bold');fig.supxlabel('Both pre/post probes use the same pre-learning motifs; behavior associations adjust for stage, both prior ranks and pre-task accuracy. No causal transfer claim.',fontsize=8);savefig(fig,'E',args)
    fig,ax=plt.subplots(1,3,figsize=(13.5,4.4),layout='constrained');line(ax[0],stage,mean_finite(g['forgetting'][:,1:],2),color=COL[2]);ax[0].axhline(0,color='#999999',ls=':');ax[0].set(ylabel='Previous − current accuracy',title='Immediate old-task forgetting');curve_axis(ax[0]);line(ax[1],stage,mean_finite(g['s_drift'][:,1:],2),'Structural',COL[0]);line(ax[1],stage,mean_finite(g['d_drift'][:,1:],2),'Dynamical',COL[1]);ax[1].set(ylabel='1 − cosine similarity',title='Old-task representation drift');curve_axis(ax[1]);ax[1].legend(frameon=False,fontsize=8);groupbars(ax[2],f,['S profile','D profile','S loading','D loading'],qs[2]);ax[2].set(ylabel='Within-RNN partial rank r',title='Drift–forgetting association');fig.suptitle(f'F  Reorganization and forgetting | n={n} RNNs',fontweight='bold');fig.supxlabel('Signed forgetting; task and stage effects removed within each RNN. All learned tasks included.',fontsize=8);savefig(fig,'F',args)
    g.update(coevolution_r=d,reuse_behavior_r=e,drift_forgetting_r=f,coevolution_holm=qs[0],reuse_behavior_holm=qs[1],drift_forgetting_holm=qs[2],new_accuracy=diag,pre_accuracy=pre,learned_accuracy=learned,old_accuracy=old,accuracy_gain=diag-pre,task_names=np.asarray(TASKS))
    save_npz(args.output_dir/'Figure_4_group_results.npz',**g)
    with (args.output_dir/'Figure_4_statistics.csv').open('w',newline='',encoding='utf-8-sig') as file:
        w=csv.DictWriter(file,fieldnames=['panel','contrast','n','effect','p','holm_p']);w.writeheader();w.writerows(rows)
    with (args.output_dir/'Figure_4_stage_results.csv').open('w',newline='',encoding='utf-8-sig') as file:
        w=csv.writer(file);w.writerow(['RNN','stage','task','training_steps','pre_accuracy','new_accuracy','gain','mean_old_accuracy','mean_old_forgetting','S_rank','D_rank','S_pre_reuse','D_pre_reuse','S_post_reuse','D_post_reuse','S_old_drift','D_old_drift','S_D_association','shuffled_association','S_D_association_change'])
        for i in range(n):
            for k in stage:
                w.writerow([i+1,k,TASKS[k-1],g['steps'][i,k-1],pre[i,k-1],diag[i,k-1],diag[i,k-1]-pre[i,k-1],old[i,k-1],mean_finite(g['forgetting'][i,k],0),g['s_rank'][i,k],g['d_rank'][i,k],*g['reuse_pre'][i,k],*g['reuse_post'][i,k],mean_finite(g['s_drift'][i,k],0),mean_finite(g['d_drift'][i,k],0),*g['association_strength'][i,k,:2],g['association_drift'][i,k]])
    with (args.output_dir/'Figure_4_old_task_results.csv').open('w',newline='',encoding='utf-8-sig') as file:
        w=csv.writer(file);w.writerow(['RNN','stage','old_task','accuracy_before','accuracy_after','signed_forgetting','structural_drift','dynamical_drift','structural_motif_loading_drift','dynamical_motif_loading_drift'])
        for i in range(n):
            for k in range(2,N+1):
                for t in range(k-1):w.writerow([i+1,k,TASKS[t],acc[i,k-1,t],acc[i,k,t],g['forgetting'][i,k,t],g['s_drift'][i,k,t],g['d_drift'][i,k,t],g['s_motif_drift'][i,k,t],g['d_motif_drift'][i,k,t]])
    for row in rows:print(row,flush=True)


def synthetic_sources(args):
    # Deliberately synthetic drifting weights, NOT evidence from trained RNNs.
    args.input_dir.mkdir(parents=True,exist_ok=True);args.fig2_dir.mkdir(parents=True,exist_ok=True);cache=args.fig2_dir/'conditional_motif_cache_v1';cache.mkdir(exist_ok=True)
    groups=[]
    for i in range(1,args.n_models+1):
        c=Config(seed=100+i,hidden=8,sensitivity_n=12,sensitivity_batches=1,nmf_iter=35,eval_chunk=128);seed_all(c.seed);m=RateRNN(c);states_=[];rng=np.random.default_rng(c.seed)
        for k in range(N+1):
            if k:
                with torch.no_grad():
                    for p in m.parameters():p.add_(torch.randn_like(p)*.01)
            states_.append({k:v.detach().clone() for k,v in m.state_dict().items()})
        W=arr(m.Wrec).astype(float);mask=rng.uniform(.1,1,(3,*W.shape));mask/=mask.sum(0);M=mask*W
        ck=dict(training_config=asdict(c),task_order=ORDER,task_names=TASKS,model_index=i,model_state_dict=states_[-1],stage_state_dicts=states_,stage_accuracy=torch.from_numpy(rng.uniform(0,1,(N,N))),stage_steps=torch.from_numpy(rng.integers(400,1600,N)),analysis_complete=True,analysis_version='commonK_v2_all_tasks',common_K=3,group_alignment=dict(permutation=torch.arange(3)),analysis=dict(eligible=torch.ones(N,dtype=torch.bool),M=torch.from_numpy(M)))
        path=args.input_dir/f'RNN_{i:02d}.pt';torch.save(ck,path)
        ep,counts,z=dynamic_paths(m,c,N,args);q=dict(paths=z,counts=counts);paths=path_list(q,0,range(len(ep)));fr=frame_for(paths,args.dim);feat=feature_rows(paths,fr);fit=KMeans(n_clusters=3,n_init=3,random_state=42).fit(feat);cen=fit.cluster_centers_;dis=np.sum((feat[:,None]-cen[None])**2,axis=-1);tau=max(float(np.median(dis.min(1))),1e-5);mem=memberships(dis,tau)
        save_npz(cache/f'RNN_{i:02d}_conditional.npz',cache_key=np.asarray('synthetic'),epochs=ep,frame=fr,features=feat[None]);groups.append((cen,tau,mem))
    save_npz(args.fig2_dir/'Figure_2_group_results.npz',epochs=ep,K=3,centroids=np.stack([x[0] for x in groups]),temperatures=np.array([x[1] for x in groups]),discovery_memberships=np.stack([x[2] for x in groups]))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',type=Path,default=FIG1);p.add_argument('--fig2-dir',type=Path,default=FIG2);p.add_argument('--output-dir',type=Path,default=FIG4);p.add_argument('--n-models',type=int,default=20)
    p.add_argument('--trials',type=int,default=1024);p.add_argument('--behavior-trials',type=int,default=512);p.add_argument('--dim',type=int,default=24);p.add_argument('--saliency-batches',type=int,default=0,help='0: same number as original Fig.1 checkpoint, for each of 3 independent splits')
    p.add_argument('--max-s',type=int,default=12);p.add_argument('--max-d',type=int,default=8);p.add_argument('--rank-penalty',type=float,default=.02);p.add_argument('--min-s-stability',type=float,default=.70);p.add_argument('--min-ari',type=float,default=.5);p.add_argument('--min-silhouette',type=float,default=.1);p.add_argument('--kmeans-init',type=int,default=25)
    p.add_argument('--s-match',type=float,default=.70);p.add_argument('--d-match',type=float,default=.85);p.add_argument('--association-shuffles',type=int,default=99);p.add_argument('--keep-stage-cache',action='store_true',help='Optional per-stage raw sample cache; several GB for all 20 networks')
    p.add_argument('--cpu',action='store_true');p.add_argument('--no-show',action='store_true');p.add_argument('--force',action='store_true');p.add_argument('--allow-custom-fig2',action='store_true');p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:
        args.output_dir=Path(tempfile.mkdtemp(prefix='fig4_self_test_'));args.input_dir=args.output_dir/'synthetic_fig1';args.fig2_dir=args.output_dir/'synthetic_fig2';args.n_models=2;args.trials=256;args.behavior_trials=32;args.dim=6;args.max_s=3;args.max_d=3;args.kmeans_init=3;args.association_shuffles=9;args.cpu=True;args.no_show=True
    if not(1<=args.n_models<=20 and args.trials>=128 and args.behavior_trials>=8 and args.dim>=3 and 1<=args.max_s<=N and 2<=args.max_d<=12 and args.saliency_batches>=0 and args.association_shuffles>=1 and args.kmeans_init>=1 and args.rank_penalty>=0 and 0<=args.min_s_stability<=1 and 0<=args.s_match<=1 and 0<=args.d_match<=1):p.error('Invalid analysis settings')
    if args.no_show:plt.switch_backend('Agg')
    torch.set_num_threads(2);device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    with threadpool_limits(limits=2):
        if args.self_test:synthetic_sources(args)
        group_path=args.fig2_dir/'Figure_2_group_results.npz';paths=[args.input_dir/f'RNN_{i:02d}.pt' for i in range(1,args.n_models+1)];refs=[args.fig2_dir/'conditional_motif_cache_v1'/f'RNN_{i:02d}_conditional.npz' for i in range(1,args.n_models+1)]
        missing=[str(x) for x in [group_path,*paths,*refs] if not x.is_file()]
        if missing:raise FileNotFoundError('Required original Fig.1 and Fig.2 files missing:\n'+'\n'.join(missing))
        if args.output_dir.resolve() in [args.input_dir.resolve(),args.fig2_dir.resolve()]:raise ValueError('Use a separate Fig.4 output directory')
        group=load_npz(group_path)
        if len(group['centroids'])<args.n_models:raise ValueError('Insufficient Fig.2 reference networks')
        args.output_dir.mkdir(parents=True,exist_ok=True);cache=args.output_dir/'stage_motif_cache_v1';cache.mkdir(exist_ok=True)
        settings={k:getattr(args,k) for k in ['trials','behavior_trials','dim','saliency_batches','max_s','max_d','rank_penalty','min_s_stability','min_ari','min_silhouette','kmeans_init','s_match','d_match','association_shuffles','allow_custom_fig2']}
        settings['device_type']=device.type;settings['numpy']=np.__version__;settings['torch']=str(torch.__version__)
        print(f'{device} | {args.n_models} RNNs | {args.output_dir} | no retraining',flush=True);records=[];group_hash=digest(group_path)
        for i,(path,ref) in enumerate(zip(paths,refs),1):
            key=hashlib.sha256((VERSION+digest(path)+digest(ref)+group_hash+json.dumps(settings,sort_keys=True)).encode()).hexdigest();cp=cache/f'RNN_{i:02d}_fig4.npz';r=None
            print(f'===== RNN {i:02d}/{args.n_models} =====',flush=True)
            if cp.is_file() and not args.force:
                q=load_npz(cp)
                if str(q['key'])==key:r=q;print('  Reused completed stage analysis',flush=True)
            if r is None:
                r=analyze_network(path,ref,group,i,device,args,key,cache/f'RNN_{i:02d}_stages');r['key']=np.asarray(key);save_npz(cp,**r)
            records.append(r)
        (args.output_dir/'Figure_4_settings.json').write_text(json.dumps(dict(version=VERSION,n_models=args.n_models,**settings),indent=2),encoding='utf-8')
        figures(records,args)
    print(f'Finished Figure 4A–F: {args.output_dir}',flush=True)


if __name__=='__main__':main()
