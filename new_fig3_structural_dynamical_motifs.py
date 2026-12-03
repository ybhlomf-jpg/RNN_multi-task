"""Figure 3A-H: structural-dynamical motif mapping in existing multitask RNNs.
Standalone: embeds the exact Fig.2 task generator and Fig.1 null controls.
No retraining, reclustering, accuracy filtering, or edits to Fig.1/Fig.2 files.
F uses only the within-network Fig.3A association for S-D preference.
Existing A-F and GH raw perturbation caches remain reusable.
Dependencies: torch numpy scipy scikit-learn matplotlib threadpoolctl.
Run: python fig3_structural_dynamical_motifs.py
Optional: --cpu --force --no-show; --self-test (isolated synthetic data).
Load only trusted local PyTorch checkpoints.
"""
import argparse, random, hashlib, csv, json, warnings, tempfile
from dataclasses import dataclass, fields, asdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, wilcoxon, linregress
from sklearn.cluster import KMeans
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
# Explicit curriculum, edit to compare learning histories later.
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

def checkpoint(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    if list(ck.get('task_order',[]))!=ORDER or list(ck.get('task_names',TASKS))!=TASKS: raise ValueError(f'{path}: incompatible tasks')
    if ck.get('analysis_version')!='commonK_v2_all_tasks' or not ck.get('analysis_complete'): raise ValueError(f'{path}: expected final all-task checkpoint')
    c=Config(**{k:v for k,v in ck['training_config'].items() if k in {f.name for f in fields(Config)}})
    model=RateRNN(c).to(device); model.load_state_dict(ck['model_state_dict']); model.eval()
    if not arr(ck['analysis']['eligible']).all(): raise ValueError('Expected all-task checkpoints')
    if c.T!=24 or c.directions!=8: raise ValueError('Expected original 24-step, 8-direction tasks')
    return c,model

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

def memberships(d,tau):
    z=-(d-d.min(1,keepdims=True))/tau;p=np.exp(z);return p/p.sum(1,keepdims=True)

def get_path(r,s,i):
    a,b=r['trajectory_shape'][i];return r['trajectories'][s,i,:a,:b].astype(float)

def weight_bins(W,n_bins):
    flat=W.flatten(); bins=[]
    # Preserve sign and approximately preserve magnitude distribution of edges.
    # Keep self-connections separate from off-diagonal connections.
    diag=np.eye(W.shape[0],dtype=bool).ravel()
    for isdiag in (False,True):
        for pos in (False,True):
            idx=np.flatnonzero((diag==isdiag)&((flat>=0)==pos))
            idx=idx[np.argsort(np.abs(flat[idx]))]
            bins.extend(i for i in np.array_split(idx,n_bins) if len(i))
    return bins

def shuffle_mask(mask,bins,rng):
    a=mask.ravel(); b=a.copy()
    for ids in bins: b[ids]=a[rng.permutation(ids)]
    return b.reshape(mask.shape)

@torch.no_grad()
def task_variance(model,c,device):
    """Variance across trials averaged across time, normalized per unit across tasks."""
    rng=np.random.default_rng(c.seed+820); tv=[]
    for t in ORDER:
        x,_,_,_=tensor_batch(t,c.sensitivity_batches*c.sensitivity_n,rng,c,device)
        h=np.concatenate([model(x[j:j+c.eval_chunk])[1].cpu().numpy() for j in range(0,len(x),c.eval_chunk)],0)
        tv.append(h.var(axis=0).mean(axis=0))
    tv=np.asarray(tv,dtype=float).T
    return tv/np.maximum(tv.max(1,keepdims=True),1e-15)

def matched_downscale(a,b):
    na=np.linalg.norm(a); nb=np.linalg.norm(b); n=min(na,nb)
    if n<=1e-12: return None
    return a*(n/na),b*(n/nb),n

def node_preserving_null(delta,W,shared,rng,rounds=900):
    """Bounded 2x2 moves of squared weights, preserving each unit's incoming
    and outgoing squared perturbation norm separately for each weight sign.
    Same subset, no diagonal, no sign reversal, |delta|<=|W|.
    Constrained randomization; not guaranteed uniform over feasible matrices.
    """
    idx=np.asarray(shared); n=len(idx); half=n//2
    D=delta[np.ix_(idx,idx)]; WW=W[np.ix_(idx,idx)]
    q=D**2; original=q.copy(); cap=WW**2; sign=np.sign(WW); np.fill_diagonal(cap,0.)
    accepted=0; tol=max(float(cap.max())*1e-12,1e-20)
    for _ in range(rounds):
        i,j=rng.permutation(n)[:2*half].reshape(-1,2).T
        a,b=rng.permutation(n)[:2*half].reshape(-1,2).T
        s=sign[i,a]
        ok=(i!=a)&(i!=b)&(j!=a)&(j!=b)&(s!=0)&(sign[i,b]==s)&(sign[j,a]==s)&(sign[j,b]==s)
        i,j,a,b=[v[ok] for v in (i,j,a,b)]
        if not len(i): continue
        x,y,z,w=q[i,a],q[i,b],q[j,a],q[j,b]
        lo=np.maximum.reduce([-x,-w,y-cap[i,b],z-cap[j,a]])
        hi=np.minimum.reduce([cap[i,a]-x,cap[j,b]-w,y,z])
        ok=hi-lo>tol
        i,j,a,b,x,y,z,w,lo,hi=[v[ok] for v in (i,j,a,b,x,y,z,w,lo,hi)]
        t=lo+(hi-lo)*rng.random(len(lo)); accepted+=len(t)
        q[i,a]=x+t; q[i,b]=y-t; q[j,a]=z-t; q[j,b]=w+t
    q=np.maximum(q,0)
    err=max(np.max(np.abs(q.sum(0)-original.sum(0))),np.max(np.abs(q.sum(1)-original.sum(1))),np.max(q-cap))
    if err>1e-8*max(original.sum(),1e-15): raise RuntimeError('H: constrained null failed energy/cap check')
    result=np.zeros_like(W); result[np.ix_(idx,idx)]=np.sqrt(q)*sign
    sim=float(np.sum(result*delta)/max(np.linalg.norm(result)*np.linalg.norm(delta),1e-15))
    return result,accepted,sim

ROOT = Path(r'D:\vscode_python\RNN_multitask_modelling_NMI')
FIG1 = ROOT/'new_fig1_structural_motifs'
FIG2 = ROOT/'new_fig2_structural_dynamical_motifs_correlation'
FIG3 = ROOT/'new_fig3_structural_dynamical_motifs'  # explicitly requested
PHASES = ['Cue','Stimulus 1','Delay','Stimulus 2','Response']
# Raw perturbation cache compatibility; F summaries are recomputed on every run.
VERSION = 'fig3_epoch_mapping_v4_original_motifs'
METRICS = ['Trajectory deviation','State–velocity disruption']
DOSES = np.linspace(0, 1, 6)
EPS = 1e-12


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def atomic_npz(path, **data):
    tmp=path.with_suffix('.tmp.npz'); np.savez_compressed(tmp,**data); tmp.replace(path)


def load_npz(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k] for k in z.files}


def source_data(path, cache, group, i, args):
    # Strict default Fig.2 source fingerprint; supports explicitly acknowledged custom settings.
    ck=torch.load(path,map_location='cpu',weights_only=False)
    g=ck.get('group_alignment',{}); a=ck['analysis']; K=int(ck['common_K'])
    if ck.get('model_index',i+1)!=i+1 or g.get('n_models')!=args.n_models or g.get('common_K')!=K:
        raise ValueError(f'{path}: missing/incompatible Fig.1 group alignment')
    perm=arr(g['permutation']).astype(int)
    if not np.array_equal(np.sort(perm),np.arange(K)): raise ValueError('Invalid structural alignment')
    load=arr(a['load']).astype(float)[:,perm]; M=arr(a['M']).astype(float)[perm]
    W=arr(ck['model_state_dict']['Wrec']).astype(float)
    if not np.allclose(M,arr(a['masks'])[perm]*W,atol=1e-7): raise ValueError('Inconsistent motif weights')
    if not np.isfinite(M).all() or not np.isfinite(load).all() or load.shape!=(20,K): raise ValueError('Invalid structural arrays')
    r=load_npz(cache)
    # Defaults of the supplied final Fig.2 source. Only the source hash check may be waived.
    settings=dict(trials=1024,dim=24,persistence_steps=12,root_probes=4,fp_steps=160,fp_newton=18,fp_chunk=128,fp_tol=1e-6,merge_tol=.001,stability_band=.01,slow_q=1e-3,max_seeds=16)
    expected=hashlib.sha256(('conditional_manifold_v1'+digest(path)+json.dumps(settings,sort_keys=True)).encode()).hexdigest()
    if str(r['cache_key'])!=expected and not args.self_test:
        if not args.allow_custom_fig2: raise ValueError(f'{cache}: Fig.2 source fingerprint differs from default settings or checkpoint. Check that the Fig.2 cache belongs to this checkpoint; use --allow-custom-fig2 only if it does.')
        print('WARNING: custom Fig.2 cache fingerprint; model identity not verified by hash.',flush=True)
    if not np.array_equal(r['epochs'],group['epochs']): raise ValueError('Fig.2 epoch order mismatch')
    mem=group['discovery_memberships'][i]; testmem=group['test_memberships'][i]
    centers=group['centroids'][i]; tau=float(group['temperatures'][i]); d=np.sum((r['features'][0,:,None]-centers[None])**2,axis=-1)
    check=memberships(d,tau)
    if not np.allclose(check,mem,atol=2e-5): raise ValueError('Fig.2 discovery alignment/cache mismatch')
    d=np.sum((r['features'][2,:,None]-centers[None])**2,axis=-1)
    if not np.allclose(memberships(d,tau),testmem,atol=2e-5): raise ValueError('Fig.2 test alignment/cache mismatch')
    if not np.allclose(np.stack([testmem[r['epochs'][:,0]==t].mean(0) for t in ORDER]),group['task_loadings'][i],atol=1e-7): raise ValueError('Fig.2 task loading mismatch')
    return load,M,W,r


def aggregate(epoch_values,epochs,labels,K):
    """Within class: equal weight to each task, then equal weight to its epochs."""
    out=np.full((K,)+epoch_values.shape[1:],np.nan)
    for d in range(K):
        ids=labels==d
        if ids.any(): out[d]=mean_finite(np.stack([mean_finite(epoch_values[ids&(epochs[:,0]==t)],0) for t in np.unique(epochs[ids,0])]),0)
    return out


def safe_spearman(a,b):
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.ptp(a)<EPS or np.ptp(b)<EPS:return np.nan
    return float(spearmanr(a,b)[0])


# The sole S-D preference matrix is the within-RNN Fig.3A Spearman matrix.
F_SELECTION_VERSION = 'fig3_F_v2_association_only'


def association_matrix(load, dyn_load):
    return np.array([[safe_spearman(load[:,s],dyn_load[:,d])
                      for d in range(dyn_load.shape[1])] for s in range(load.shape[1])])


def unique_extreme(v, maximize=True):
    """Unique signed maximum/minimum; no perturbation results or abs(rho)."""
    v=np.asarray(v,float)
    if v.size<2 or not np.isfinite(v).all():return -1
    best=v.max() if maximize else v.min()
    ids=np.flatnonzero(np.abs(v-best)<=EPS)
    return int(ids[0]) if len(ids)==1 else -1


def matched_all(M):
    norm=np.linalg.norm(M.reshape(len(M),-1),axis=1); n=norm.min()
    if n<=EPS:raise ValueError('Zero structural motif norm; cannot match all motifs')
    return M*(n/norm)[:,None,None]


def standard_nulls(delta,W,bins,rng,n):
    mask=np.divide(delta,W,out=np.zeros_like(delta),where=W!=0);norm=np.linalg.norm(delta);out=[]
    for _ in range(n):
        q=W*shuffle_mask(mask,bins,rng); v=np.linalg.norm(q)
        if v<=EPS:raise ValueError('Degenerate random mask')
        # Exact Frobenius norm; same sign/magnitude/self-connection bins as Fig.1.
        out.append(q*(norm/v))
    return np.stack(out)


def make_interventions(model,c,W,M,load,args):
    """Intervention definitions fixed before test effects are computed."""
    S=len(M);rng=np.random.default_rng(c.seed+3300000);bins=weight_bins(W,c.strength_bins)
    definitions=[]; meta=[]; diag=[]
    def add(name,delta,null=None):
        if null is None:null=standard_nulls(delta,W,bins,rng,args.null_repeats)
        if len(null)==0:return -1
        index=len(definitions);definitions.append((delta,null));meta.append(name)
        return index
    # Fig.3B–E: original motif components, as in Fig.1C.
    # Match each random control to its own motif norm, not across motifs.
    main=[add(f'original_S{k+1}',d.copy()) for k,d in enumerate(M)]
    # Fig.1G's task-variance neuronal clusters, same normalization and seed.
    tv=task_variance(model,c,model.Wrec.device)
    grp=KMeans(n_clusters=S,n_init=20,random_state=c.seed+821).fit_predict(tv)
    pref=np.argmax(load,axis=1); unique=(load.max(1)>EPS)&((np.abs(load-load.max(1,keepdims=True))<EPS).sum(1)==1)
    # Physical interventions are independent of D preference; labels are selected from A afterwards.
    for k in range(S):
        tasks=unique&(pref==k)
        if not tasks.any():continue
        scores=[tv[grp==j][:,tasks].mean() if (grp==j).any() else -np.inf for j in range(S)]
        node=W*(grp==int(np.argmax(scores)))[None,:]
        q=matched_downscale(M[k],node)
        if q is None:continue
        ed,no,n=q;add(f'edge_S{k+1}',ed);add(f'node_S{k+1}',no)
    # Fig.1H: restricted common neurons; no self-connections. Each null
    # preserves per-neuron incoming/outgoing energy separately by weight sign.
    p=np.abs(M).sum(1)+np.abs(M).sum(2);p=p/np.maximum(p.sum(1,keepdims=True),EPS)
    for a in range(S):
        for b in range(a+1,S):
            joint=np.minimum(p[a],p[b]);order=np.argsort(-joint,kind='stable');shared=order[joint[order]>EPS][:max(4,len(W)//2)]
            if len(shared)<4:continue
            ix=np.zeros(len(W),bool);ix[shared]=True;inside=ix[:,None]&ix[None,:]&~np.eye(len(W),dtype=bool)
            q=matched_downscale(M[a]*inside,M[b]*inside)
            if q is None:continue
            null_sets=[]; quality=[]
            for delta in q[:2]:
                ns=[];sims=[];moves=[]
                for _ in range(args.null_repeats):
                    nd,n,sim=node_preserving_null(delta,W,shared,rng,rounds=args.shared_rounds)
                    if n>0:ns.append(nd);sims.append(sim);moves.append(n)
                null_sets.append(np.asarray(ns));quality.append([len(ns),mean_finite(sims),mean_finite(moves)])
            diag.append([a,b,len(shared),q[2],*quality[0],*quality[1]])
            # Require at least two feasible controls in formal analysis; report missing.
            if any(len(ns)<min(2,args.null_repeats) for ns in null_sets):continue
            add(f'shared_S{a+1}_{b+1}_a',q[0],null_sets[0]);add(f'shared_S{a+1}_{b+1}_b',q[1],null_sets[1])
    return definitions,meta,np.asarray(main),np.asarray(diag,float).reshape(-1,10)


@torch.inference_mode()
def perturb_paths(model,h0,x,labels,nlab,delta,doses,chunk):
    """Exact finite-epoch nonlinear rollouts; no earlier-stage perturbation.
    Return condition-centered population means [weight,dose,condition,time,unit].
    Dose zero is supplied by the caller (same h0, x, noise in all conditions).
    """
    device=model.Wrec.device; h0=torch.as_tensor(h0,dtype=torch.float32,device=device);x=torch.as_tensor(x,dtype=torch.float32,device=device)
    labels=torch.as_tensor(labels,dtype=torch.long,device=device)
    C=F.one_hot(labels,num_classes=nlab).to(torch.float32).T;C=C/C.sum(1,keepdim=True)
    u=model.inp(x)+model.brec; W=model.Wrec.detach();D=torch.as_tensor(np.asarray(delta),dtype=W.dtype,device=device)
    ds=torch.as_tensor(doses,dtype=W.dtype,device=device); weights=(W[None,None]-D[:,None]*ds[None,:,None,None]).flatten(0,1)
    out=[]
    for ww in weights.split(chunk):
        h=h0[None].expand(len(ww),-1,-1).contiguous(); z=[C@h]
        for t in range(x.shape[1]):
            h=(1-model.alpha)*h+model.alpha*torch.tanh(torch.bmm(h,ww.transpose(1,2))+u[None,:,t])
            z.append(C@h)
        z=torch.stack(z,dim=2);z=z-z.mean(1,keepdim=True);out.append(z.cpu().numpy())
    q=np.concatenate(out);return q.reshape(len(D),len(ds),*q.shape[1:])


def disruption(q,z):
    """Normalized trajectory error and energy-weighted velocity angular error.
    The latter is zero for identical velocity directions, one for no perturbed
    velocity when baseline is nonzero, and two for reversed directions.
    """
    q=np.asarray(q,dtype=np.float64);z=np.asarray(z,dtype=np.float64)
    energy=np.sum(z[:,1:]**2); v=np.diff(z,axis=1); vb=np.sum(v*v,axis=-1); tot=vb.sum()
    a=np.sum((q[...,1:,:]-z[:,1:])**2,axis=(-3,-2,-1))/energy if energy>EPS else np.full(q.shape[:-3],np.nan)
    u=np.diff(q,axis=-2);den=np.linalg.norm(u,axis=-1)*np.sqrt(vb);co=np.divide(np.sum(u*v,axis=-1),den,out=np.zeros_like(den),where=den>EPS)
    b=np.sum((1-np.clip(co,-1,1))*vb,axis=(-2,-1))/tot if tot>EPS else np.full(q.shape[:-3],np.nan)
    return np.stack([a,b],axis=-1)


def dose_auc(y,doses):
    # Normalized trapezoidal AUC on 0..1. Zero perturbation has zero effect.
    z=np.concatenate([np.zeros_like(y[:,:1]),y],axis=1)
    return np.sum((z[:,1:]+z[:,:-1])*.5*np.diff(doses)[None,:,None],axis=1)/(doses[-1]-doses[0])


def evaluate_epoch(model,x,h,ep,meta,t,p,c,defs,args,keep):
    labels,nlab=condition_labels(t,p,meta,c);a,b=ep['a'],ep['b'];z=ep['centered'];N=len(defs)
    base=np.full((N,2),np.nan);null=np.full((N,args.null_repeats,2),np.nan);curves=np.full((N,2,len(DOSES),2),np.nan);examples=[]
    # Re-run baseline from h(a) using exactly the SAME noisy trial inputs.
    check=perturb_paths(model,h[:,a],x[:,a:b],labels,nlab,np.zeros((1,c.hidden,c.hidden)),[0.],args.batch_weights)[0,0]
    if not np.allclose(check,z,atol=2e-5,rtol=1e-4):raise RuntimeError('Unperturbed epoch rollout does not match original trajectory')
    for j,(delta,controls) in enumerate(defs):
        # Keep a bounded number of perturbation batches on GPU.
        q=perturb_paths(model,h[:,a],x[:,a:b],labels,nlab,np.concatenate([delta[None],controls]),DOSES[1:],args.batch_weights)
        scores=disruption(q,z);auc=dose_auc(scores,DOSES);base[j]=auc[0];null[j,:len(controls)]=auc[1:]
        curves[j,0]=np.concatenate([np.zeros((1,2)),scores[0]],axis=0)
        curves[j,1]=np.concatenate([np.zeros((1,2)),mean_finite(scores[1:],0)],axis=0)
        if j in keep:examples.append(q[0,-1])
    return base,null,curves,examples


def context_stats(X,epochs,labels,load,K):
    """Within D, compare structurally preferred vs other task contexts.
    Balanced pairwise crossover eliminates additive context and S effects.
    """
    S=load.shape[1];pref=np.argmax(load,axis=1);unique=(load.max(1)>EPS)&((np.abs(load-load.max(1,keepdims=True))<EPS).sum(1)==1)
    mat=np.full((K,S,S,2),np.nan);pairs=np.full((K,2,2),np.nan)
    for d in range(K):
        for a in range(S):
            ids=(labels==d)&unique[epochs[:,0]]&(pref[epochs[:,0]]==a)
            if ids.any():mat[d,a]=mean_finite(np.stack([mean_finite(X[ids&(epochs[:,0]==t)],0) for t in np.unique(epochs[ids,0])]),0)
        vals=[]
        for a in range(S):
            for b in range(a+1,S):
                z=np.array([(mat[d,a,a]+mat[d,b,b])/2,(mat[d,a,b]+mat[d,b,a])/2])
                if np.isfinite(z).all():vals.append(z)
        if vals:pairs[d]=np.mean(vals,0)
    return mat,pairs


def selectivity_stats(X,epochs,labels,K,nodes,edges,targets,shared):
    G=aggregate(X,epochs,labels,K)  # D x intervention x metric
    node_edge=[];shared_pair=[]
    for a,b,d in zip(nodes,edges,targets):
        other=np.arange(K)!=d
        v=np.array([[G[d,a],mean_finite(G[other,a],0)],[G[d,b],mean_finite(G[other,b],0)]])
        if np.isfinite(v).all():node_edge.append(v)
    for a,b,da,db,_,_ in shared:
        v=np.array([(G[da,a]+G[db,b])/2,(G[da,b]+G[db,a])/2])
        if np.isfinite(v).all():shared_pair.append(v)
    return (np.mean(node_edge,0) if node_edge else np.full((2,2,2),np.nan),np.mean(shared_pair,0) if shared_pair else np.full((2,2),np.nan),len(node_edge),len(shared_pair))


def refresh_f(out):
    """Re-select F labels using A; reuse every epoch's saved perturbation effects.
    Legacy intervention indices/targets are never used for selection.
    Node matching still uses Fig.1 task preferences, not a second S-D matrix.
    """
    assoc=np.asarray(out['association'],float); S,K=assoc.shape
    labels=np.asarray(out['labels'],int); epochs=out['epochs']
    available=np.unique(labels)
    name_to_idx={str(name):j for j,name in enumerate(out['intervention_names'])}
    nodes=[];edges=[];targets=[];shared=[]
    preferred=np.full(S,-1,int); selected=np.full(S,-1,int)
    pair_ids=np.array([(a,b) for a in range(S) for b in range(a+1,S)],int).reshape(-1,2)
    pair_targets=np.full((len(pair_ids),2),-1,int);pair_used=np.zeros(len(pair_ids),bool)
    # Select over all D in A (not just the best of those with a large effect).
    # If the selected class has no assigned epoch, the comparison is undefined.
    for k in range(S):
        d=unique_extreme(assoc[k]);preferred[k]=d
        a=name_to_idx.get(f'node_S{k+1}',-1);b=name_to_idx.get(f'edge_S{k+1}',-1)
        if d<0 or d not in available or len(available)<2 or min(a,b)<0:continue
        nodes.append(a);edges.append(b);targets.append(d);selected[k]=d
    for j,(a,b) in enumerate(pair_ids):
        diff=assoc[a]-assoc[b];da=unique_extreme(diff);db=unique_extreme(diff,False)
        if min(da,db)<0 or da==db:continue
        pair_targets[j]=[da,db]
        ja=name_to_idx.get(f'shared_S{a+1}_{b+1}_a',-1);jb=name_to_idx.get(f'shared_S{a+1}_{b+1}_b',-1)
        if da not in available or db not in available or min(ja,jb)<0:continue
        shared.append([ja,jb,da,db,a,b]);pair_used[j]=True
    nodes=np.asarray(nodes,int);edges=np.asarray(edges,int);targets=np.asarray(targets,int);shared=np.asarray(shared,int).reshape(-1,6)
    ne,sh,nn,ns=selectivity_stats(out['all_excess'],epochs,labels,K,nodes,edges,targets,shared)
    out.update(node_indices=nodes,edge_indices=edges,preferred_d=targets,shared_specs=shared,
               node_edge=ne,shared_pair=sh,node_count=nn,shared_count=ns,
               f_preferred_d_by_structure=preferred,f_selected_d_by_structure=selected,
               f_structure_pairs=pair_ids,f_shared_preferred_d_by_pair=pair_targets,
               f_shared_pair_available=pair_used,f_selection_version=np.asarray(F_SELECTION_VERSION))
    out.pop('discovery_dload',None)
    return out


def analyze_network(path,r,group,i,load,M,W,device,args):
    c,model=checkpoint(path,device);seed_all(c.seed+3300000);epochs=r['epochs'];membership=group['discovery_memberships'][i];labels=membership.argmax(1);K=int(group['K']);S=len(M)
    defs,names,main,quality=make_interventions(model,c,W,M,load,args)
    # Representative epoch per D: closest discovery feature to saved centroid.
    rep=np.full(K,-1,int);cent=group['centroids'][i]
    for d in range(K):
        ids=np.flatnonzero(labels==d)
        if len(ids):rep[d]=ids[np.argmin(np.linalg.norm(r['features'][0,ids]-cent[d],axis=1))]
    E=len(epochs);J=len(defs);tar=np.full((E,J,2),np.nan);nul=np.full((E,J,args.null_repeats,2),np.nan);cur=np.full((E,J,2,len(DOSES),2),np.nan)
    ex=np.full((K,S+1,16,c.T+1,c.hidden),np.nan,np.float32);shape=np.zeros((K,2),int)
    # Exact same Fig.2 fixed-start generator, fresh independent trials & common noise.
    for t in ORDER:
        rng=np.random.default_rng(c.seed+3400000+100*t);cc=Config(**asdict(c));cc.noise=0.
        x,_,_,_,meta=trials(t,args.trials,rng,cc,True,fixed_start=4)
        x[:,:,1:1+2*c.directions]+=rng.normal(0,c.noise,(args.trials,c.T,2*c.directions)).astype(np.float32)
        h=states(model,x)
        for e in np.flatnonzero(epochs[:,0]==t):
            p=int(epochs[e,1]);ep=epoch_data(t,p,h,meta,c);d=int(labels[e]);keep=set(main) if i==0 and rep[d]==e else set()
            tar[e],nul[e],cur[e],examples=evaluate_epoch(model,x,h,ep,meta,t,p,c,defs,args,keep)
            if keep:
                z=ep['centered'];a,b=z.shape[:2];shape[d]=[a,b];ex[d,0,:a,:b]=z
                for k,q in enumerate(examples):ex[d,k+1,:a,:b]=q
        print(f'  {TASKS[t]}: epoch perturbations complete',flush=True)
    excess=tar-mean_finite(nul,2);X=excess[:,main];dependency=aggregate(X,epochs,labels,K).transpose(1,0,2)
    assoc=association_matrix(load,group['task_loadings'][i])
    context,ctxpairs=context_stats(X,epochs,labels,load,K)
    # Same common discovery PCA construction as Fig.2B, without fitting to intervention data.
    pool=[]
    if i==0:
        for j in range(E):
            z=resample_path(get_path(r,0,j));pool.append(z.reshape(-1,c.hidden)/np.sqrt(z.shape[0]*z.shape[1]))
        _,s,vt=np.linalg.svd(np.concatenate(pool),full_matrices=False);basis=vt[:3].T;frac=s[:3]**2/np.sum(s**2)
    else:basis=np.empty((0,3));frac=np.empty(0)
    return dict(epochs=epochs,labels=labels,load=load,association=assoc,dependency=dependency,epoch_excess=X,all_excess=excess,target_auc=tar,null_auc=nul,dose_curves=cur,intervention_names=np.asarray(names),intervention_deltas=np.stack([q[0] for q in defs]),intervention_norms=np.asarray([np.linalg.norm(q[0]) for q in defs]),null_norms=np.asarray([[np.linalg.norm(z) for z in q[1]]+[np.nan]*(args.null_repeats-len(q[1])) for q in defs]),main_indices=main,shared_null_quality=quality,context=context,context_pairs=ctxpairs,representative=rep,example_paths=ex,example_shape=shape,basis=basis,variance_fraction=frac)


def holm(p):
    p=np.asarray(p,float);out=np.full_like(p,np.nan);flat=p.ravel();o=out.ravel();ids=np.flatnonzero(np.isfinite(flat));ids=ids[np.argsort(flat[ids])];last=0.
    for j,k in enumerate(ids):last=max(last,min(1.,(flat.size-j)*flat[k]));o[k]=last
    return out


def p_zero(v,formal):
    v=np.asarray(v,float);v=v[np.isfinite(v)]
    if not formal or len(v)!=20:return np.nan
    if np.all(np.abs(v)<1e-14):return 1.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');return float(wilcoxon(v,alternative='two-sided')[1])


def matrix_p(X,formal):
    X=np.asarray(X,float);shape=X.shape[1:];p=np.full(shape,np.nan)
    if formal:
        for ix in np.ndindex(shape):p[ix]=p_zero(X[(slice(None),)+ix],True)
    return p,holm(p)


def effect_rows(family,X,formal,labels):
    p,q=matrix_p(X,formal);rows=[]
    for ix in np.ndindex(X.shape[1:]):
        a=X[(slice(None),)+ix];rows.append(dict(family=family,contrast=labels(ix),n=int(np.isfinite(a).sum()),effect=float(mean_finite(a)),p=float(p[ix]),holm_p=float(q[ix])))
    return rows,q


def effective(x,axis):
    x=np.maximum(np.where(np.isfinite(x),x,0),0);total=x.sum(axis,keepdims=True)
    p=x/np.maximum(total,EPS);ent=-np.sum(p*np.log(np.maximum(p,EPS)),axis=axis)
    return np.where(np.squeeze(total,axis=axis)>EPS,np.exp(ent),0.)


def supported_counts(X,q,formal):
    mean=mean_finite(X,0);supported=(q<.05)&(mean>0) if formal else mean>0
    positive=np.where(supported[None],np.maximum(X,0),0.)
    return effective(positive,axis=2),effective(positive,axis=1),supported


def mapping_null(records,dep,q,formal,args):
    rng=np.random.default_rng(330199);K=dep.shape[2];S=dep.shape[1];n=len(records)
    a,b,mask=supported_counts(dep[:,:,:,0],q[:,:,0],formal)
    na=np.zeros((args.mapping_shuffles,n,S));nb=np.zeros((args.mapping_shuffles,n,K))
    # Phase-preserving shuffle; same group-level support selection under null.
    for j in range(args.mapping_shuffles):
        xx=[]
        for r in records:
            lab=r['labels'].copy();epochs=r['epochs']
            for ph in np.unique(epochs[:,1]):
                ids=np.flatnonzero(epochs[:,1]==ph);lab[ids]=rng.permutation(lab[ids])
            xx.append(aggregate(r['epoch_excess'],epochs,lab,K).transpose(1,0,2))
        x=np.stack(xx);_,qq=matrix_p(x,formal);na[j],nb[j],_=supported_counts(x[:,:,:,0],qq[:,:,0],formal)
    return a,b,na,nb,mask


def format_p(p):return f'{p:.3g}' if np.isfinite(p) else 'descriptive'


def heat(fig,ax,x,title,yl,xl,lim=None,q=None):
    if lim is None:lim=max(float(np.nanmax(np.abs(x))) if np.isfinite(x).any() else 0.,1e-6)
    cm=plt.get_cmap('RdBu_r').copy();cm.set_bad('#E5E5E5');im=ax.imshow(x,cmap=cm,vmin=-lim,vmax=lim,aspect='auto')
    ax.set_xticks(range(len(xl)),xl);ax.set_yticks(range(len(yl)),yl);ax.set_title(title)
    for i,j in np.ndindex(x.shape):
        if np.isfinite(x[i,j]):
            sig='*' if q is not None and np.isfinite(q[i,j]) and q[i,j]<.05 else ''
            ax.text(j,i,f'{x[i,j]:+.2f}{sig}',ha='center',va='center',fontsize=9,color='white' if abs(x[i,j])>.68*lim else '#222222')
    fig.colorbar(im,ax=ax,shrink=.78)


def paired(ax,v,labels,title,colors=('#839DBC','#C8CDD3')):
    v=np.asarray(v,float);good=np.isfinite(v).all(1);v=v[good];ax.axhline(0,color='#999999',lw=.8,ls=':');ax.set_xticks([0,1],labels);ax.set_title(title+f'\nn={len(v)} RNNs')
    if not len(v):ax.text(.5,.5,'No valid pairs',transform=ax.transAxes,ha='center');return
    m=v.mean(0);e=sem(v);ax.bar([0,1],m,color=colors,width=.55);ax.errorbar([0,1],m,yerr=e,fmt='o',capsize=4,color='#333333',zorder=4)
    for x in v:ax.plot([0,1],x,'-o',color='#777777',alpha=.35,lw=.8,ms=3)
    ax.margins(y=.20);ax.set_xlim(-.6,1.6)


def bars(ax,x,labels,null=None):
    m=mean_finite(x,0);ax.bar(np.arange(len(labels)),m,color='#839DBC',width=.68);ax.errorbar(np.arange(len(labels)),m,yerr=sem(x),fmt='none',color='#333333',capsize=3)
    rng=np.random.default_rng(451)
    for k in range(len(labels)):
        v=x[:,k];v=v[np.isfinite(v)];ax.scatter(k+rng.uniform(-.12,.12,len(v)),v,s=15,color='#555555',alpha=.45)
    if null is not None:ax.scatter(np.arange(len(labels)),mean_finite(mean_finite(null,0),0),marker='D',s=36,facecolor='white',edgecolor='#333333',label='Phase-shuffled mean',zorder=5);ax.legend(frameon=False,fontsize=8)
    ax.set_xticks(np.arange(len(labels)),labels)


def plot_b(r,K,S):
    ncol=S+1;fig,axs=plt.subplots(K,ncol,figsize=(3.7*ncol,3.25*K+.8),subplot_kw={'projection':'3d'},squeeze=False)
    basis=r['basis'];proj=r['example_paths']@basis;span=max(float(np.nanmax(np.abs(proj)))*1.05,1e-3);cmap=plt.get_cmap('twilight_shifted')
    from matplotlib.ticker import MaxNLocator
    for d in range(K):
        for j,a in enumerate(axs[d]):
            nc,nt=r['example_shape'][d];q=proj[d,j,:nc,:nt]
            if nc:
                for lab,z in enumerate(q):
                    col=cmap((lab%8)/8);ls='--' if nc==16 and lab>=8 else '-';a.plot(*z.T,color=col,lw=2,ls=ls);a.scatter(*z[0],color=col,s=12,marker='o',depthshade=False);a.scatter(*z[-1],color=col,s=20,marker='^',depthshade=False)
                    if nt>2:
                        mid=(nt-2)//2;v=z[mid+1]-z[mid];a.quiver(*z[mid],*v,color=col,arrow_length_ratio=.4,lw=.9)
            else:a.text2D(.5,.5,'No assigned epoch',transform=a.transAxes,ha='center')
            a.set(xlim=(-span,span),ylim=(-span,span),zlim=(-span,span),xlabel='PC1',ylabel='PC2',zlabel='PC3');a.set_box_aspect((1,1,1));a.view_init(elev=23,azim=-58);a.tick_params(labelsize=7,pad=0)
            for axis in (a.xaxis,a.yaxis,a.zaxis):axis.set_major_locator(MaxNLocator(4))
            if d==0:a.set_title('Original' if j==0 else f'S{j} perturbed',fontsize=12,fontweight='bold')
            if j==0:
                e=r['representative'][d];lab='' if e<0 else f'{TASKS[r["epochs"][e,0]]} | {PHASES[r["epochs"][e,1]]}'
                a.text2D(-.11,.90,f'D{d+1}\n{lab}',transform=a.transAxes,fontsize=9,fontweight='bold')
    fig.suptitle('B  Structural perturbation of dynamical motifs | RNN 01',fontweight='bold',fontsize=17,y=.995)
    fig.text(.5,.009,'Independent trials; identical initial state and inputs; common discovery PCA and scale; 100% removal of the original motif component.',ha='center',fontsize=9)
    fig.subplots_adjust(top=.97,bottom=.025,left=.085,right=.97,wspace=.05,hspace=.1)
    return fig


def figure_f(records,args):
    n=len(records);formal=n==20 and not args.self_test
    ne=np.stack([r['node_edge'] for r in records]);sh=np.stack([r['shared_pair'] for r in records])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110})
    sel=ne[:,:,0,:]-ne[:,:,1,:];f_diff=np.stack([sel[:,1,:]-sel[:,0,:],sh[:,0,:]-sh[:,1,:]],axis=1)
    rows,fq=effect_rows('F_implementation',f_diff,formal,lambda ix:f'{["Edge vs node selectivity","Shared-neuron own vs other"][ix[0]]} | {METRICS[ix[1]]}');
    fig,axs=plt.subplots(1,3,figsize=(13.5,4.6),layout='constrained')
    aa=axs[0];v=ne[:,:,:,0];good=np.isfinite(v).all((1,2));v=v[good];pos=np.array([0,1]);aa.axhline(0,color='#999999',ls=':',lw=.8)
    if len(v):
        for j,col in enumerate(['#839DBC','#C8CDD3']):
            loc=pos+(j-.5)*.32;aa.bar(loc,v[:,:,j].mean(0),width=.29,color=col,label=['Preferred D','Other D'][j]);aa.errorbar(loc,v[:,:,j].mean(0),yerr=sem(v[:,:,j]),fmt='none',color='#333333',capsize=3)
            for z in v[:,:,j]:aa.plot(loc,z,'-o',color='#777777',alpha=.25,lw=.6,ms=2)
        aa.legend(frameon=False,fontsize=8)
    aa.set_xticks(pos,['Node','Edge']);aa.set_title('Dynamical dependence');aa.set_ylabel('Excess trajectory deviation')
    paired(axs[1],sel[:,:,0],['Node','Edge'],f'Selectivity | Holm p={format_p(fq[0,0])}',colors=('#C8CDD3','#839DBC'));axs[1].set_ylabel('Preferred − other')
    paired(axs[2],sh[:,:,0],['Own','Other'],f'Shared neurons | Holm p={format_p(fq[1,0])}');axs[2].set_ylabel('Excess trajectory deviation')
    fig.suptitle('F  Edge-specific implementation of dynamical motifs',fontweight='bold');fig.supxlabel('Preferred D and pairwise extremes from Fig.3A; matched recurrent norms; same-neuron energy-matched controls',fontsize=8)
    return fig,rows,fq


def f_metadata(records):
    return dict(f_selection_version=np.asarray(F_SELECTION_VERSION),
                f_preferred_d_by_structure=np.stack([r['f_preferred_d_by_structure'] for r in records]),
                f_selected_d_by_structure=np.stack([r['f_selected_d_by_structure'] for r in records]),
                f_structure_pairs=records[0]['f_structure_pairs'],
                f_shared_preferred_d_by_pair=np.stack([r['f_shared_preferred_d_by_pair'] for r in records]),
                f_shared_pair_available=np.stack([r['f_shared_pair_available'] for r in records]),
                f_node_count=np.array([r['node_count'] for r in records]),
                f_shared_count=np.array([r['shared_count'] for r in records]))


def save_f_selection(records,args):
    path=args.output_dir/'Figure_3F_preference_selection.csv'
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['RNN','comparison','structure_a','structure_b','preferred_D_a','preferred_D_b','association_a','association_b','interventions_available'])
        for i,r in enumerate(records):
            A=r['association']
            for a,d in enumerate(r['f_preferred_d_by_structure']):
                writer.writerow([i+1,'Node_vs_edge',f'S{a+1}','',f'D{d+1}' if d>=0 else '', '',A[a,d] if d>=0 else '', '',int(r['f_selected_d_by_structure'][a]>=0)])
            for (a,b),(da,db),used in zip(r['f_structure_pairs'],r['f_shared_preferred_d_by_pair'],r['f_shared_pair_available']):
                writer.writerow([i+1,'Shared_neurons',f'S{a+1}',f'S{b+1}',f'D{da+1}' if da>=0 else '',f'D{db+1}' if db>=0 else '',(A[a,da]-A[b,da]) if da>=0 else '',(A[b,db]-A[a,db]) if db>=0 else '',int(used)])


def update_f_only(records,args):
    """Do not redraw A-E or rerun D shuffles when their saved data match."""
    group_path=args.output_dir/'Figure_3_group_results.npz'
    stat_path=args.output_dir/'Figure_3_statistics.csv'
    old=load_npz(group_path)
    for k in ('association','dependency','context','context_pairs','epoch_excess'):
        value=np.stack([r[k] for r in records])
        if k not in old or old[k].shape!=value.shape or not np.allclose(old[k],value,equal_nan=True):
            print('Saved A-E summary differs; rebuilding figures from caches.',flush=True)
            figures(records,args);return
    fig,rows,fq=figure_f(records,args)
    if args.self_test:fig.text(.99,.995,'SYNTHETIC TEST',ha='right',va='top',fontsize=8,color='#B76C73')
    fig.savefig(args.output_dir/'Figure_3F.png',dpi=120 if args.self_test else 300,facecolor='white');plt.close(fig)
    old.update(node_edge=np.stack([r['node_edge'] for r in records]),shared_pair=np.stack([r['shared_pair'] for r in records]),implementation_holm=fq,**f_metadata(records))
    atomic_npz(group_path,**old)
    with stat_path.open('r',newline='',encoding='utf-8-sig') as f:
        stats=[r for r in csv.DictReader(f) if r['family']!='F_implementation']
    stats.extend(rows)
    tmp=stat_path.with_suffix('.tmp.csv')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['family','contrast','n','effect','p','holm_p']);writer.writeheader();writer.writerows(stats)
    tmp.replace(stat_path)
    for row in rows:print(row,flush=True)
    print('A-E preserved; F updated from saved epoch effects and Fig.3A.',flush=True)


def figures(records,args):
    n=len(records);formal=n==20 and not args.self_test;S,K=records[0]['association'].shape;sn=[f'S{i+1}' for i in range(S)];dn=[f'D{i+1}' for i in range(K)];figs={};stats=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110})
    assoc=np.stack([r['association'] for r in records]);dep=np.stack([r['dependency'] for r in records]);contexts=np.stack([r['context'] for r in records]);cp=np.stack([r['context_pairs'] for r in records]);ne=np.stack([r['node_edge'] for r in records]);sh=np.stack([r['shared_pair'] for r in records])
    rows,aq=effect_rows('A_association',assoc,formal,lambda ix:f'{sn[ix[0]]} x {dn[ix[1]]}');stats+=rows
    rows,cq=effect_rows('C_dependency',dep,formal,lambda ix:f'{sn[ix[0]]} x {dn[ix[1]]} | {METRICS[ix[2]]}');stats+=rows
    fig,ax=plt.subplots(figsize=(7.7,4.3),layout='constrained');figs['A']=fig
    heat(fig,ax,mean_finite(assoc,0),'A  Structural–dynamical association',sn,dn,lim=1,q=aq);ax.set_xlabel('Dynamical motif');ax.set_ylabel('Structural motif');fig.supxlabel(f'n = {n} RNNs; mean within-network Spearman rho; * Holm p < .05',fontsize=8)
    figs['B']=plot_b(records[0],K,S)
    fig,axs=plt.subplots(1,2,figsize=(13.4,4.6),layout='constrained');figs['C']=fig
    for m,ax in enumerate(axs):heat(fig,ax,mean_finite(dep[:,:,:,m],0),METRICS[m],sn,dn,q=cq[:,:,m]);ax.set_xlabel('Dynamical motif');ax.set_ylabel('Structural motif')
    fig.suptitle('C  Structural–dynamical dependency',fontweight='bold');fig.supxlabel(f'n = {n} RNNs; original motifs; excess over motif-specific norm-matched random edges; 0–100% normalized AUC; * Holm p < .05',fontsize=9)
    a,b,na,nb,support=mapping_null(records,dep,cq,formal,args)
    fig,axs=plt.subplots(1,2,figsize=(10.8,4.3),layout='constrained');figs['D']=fig
    bars(axs[0],a,sn,na);bars(axs[1],b,dn,nb);axs[0].set_title('Dynamics per structure');axs[1].set_title('Structures per dynamics');axs[0].set_ylim(0,K+.5);axs[1].set_ylim(0,S+.5)
    for ax in axs:ax.set_ylabel('Effective number of supported motifs')
    for j,(obs,null) in enumerate([(a,na),(b,nb)]):
        v=float(obs.mean());dist=null.mean(axis=(1,2));p=min(1.,2*min((1+np.count_nonzero(dist>=v-1e-12))/(len(dist)+1),(1+np.count_nonzero(dist<=v+1e-12))/(len(dist)+1))) if formal else np.nan
        stats.append(dict(family='D_mapping_null',contrast=['Dynamics per structure','Structures per dynamics'][j],n=n,effect=v-float(dist.mean()),p=p,holm_p=np.nan))
    adj=holm([r['p'] for r in stats[-2:]])
    for j,v in enumerate(adj):stats[-2+j]['holm_p']=float(v);axs[j].set_title(axs[j].get_title()+' | '+('Holm p='+format_p(v) if np.isfinite(v) else 'descriptive'))
    fig.suptitle('D  Mapping multiplicity',fontweight='bold');fig.supxlabel('Trajectory metric; positive links supported by C; 0 = no supported dependency; same selection under phase shuffle',fontsize=8)
    ep=mean_finite(cp,1);ec=cp[:,:,0,:]-cp[:,:,1,:];all_e=ep[:,0,:]-ep[:,1,:]
    e_all=np.concatenate([all_e[:,None,:],ec],axis=1);rows,eq=effect_rows('E_context',e_all,formal,lambda ix:f'{"All eligible D" if ix[0]==0 else dn[ix[0]-1]} | {METRICS[ix[1]]}');stats+=rows
    fig,axs=plt.subplots(1,3,figsize=(14.3,4.6),layout='constrained');figs['E']=fig;d=min(3,K-1)
    heat(fig,axs[0],mean_finite(contexts[:,d,:,:,0],0),f'{dn[d]} | task context',sn,sn);axs[0].set(xlabel='Perturbed structure',ylabel='Task-preferred structure')
    paired(axs[1],ep[:,:,0],['Context-preferred','Other'],f'All eligible motifs | Holm p={format_p(eq[0,0])}');axs[1].set_ylabel('Excess trajectory deviation')
    bars(axs[2],ec[:,:,0],dn);axs[2].axhline(0,color='#999999',ls=':',lw=.8);axs[2].set_title('Context-dependent selectivity');axs[2].set_ylabel('Preferred − other')
    for k in range(K):
        if np.isfinite(eq[k+1,0]) and eq[k+1,0]<.05:
            v=mean_finite(ec[:,k,0]);se=sem(ec[:,k,0]);axs[2].annotate('*',(k,v+np.sign(v)*np.nan_to_num(se)),xytext=(0,4 if v>=0 else -10),textcoords='offset points',ha='center')
    fig.suptitle('E  Context-dependent implementation of shared dynamics',fontweight='bold');fig.supxlabel('Balanced crossover within each D and each pair of task contexts; discovery labels fixed',fontsize=8)
    figs['F'],rows,fq=figure_f(records,args);stats+=rows
    for k,fig in figs.items():
        if args.self_test:fig.text(.99,.995,'SYNTHETIC TEST',ha='right',va='top',fontsize=8,color='#B76C73')
        fig.savefig(args.output_dir/f'Figure_3{k}.png',dpi=120 if args.self_test else 300,facecolor='white');plt.close(fig)
    atomic_npz(args.output_dir/'Figure_3_group_results.npz',epochs=records[0]['epochs'],S=S,K=K,doses=DOSES,association=assoc,association_holm=aq,dependency=dep,dependency_holm=cq,supported_links=support,effective_dynamics=a,effective_structures=b,shuffled_effective_dynamics=na,shuffled_effective_structures=nb,context=contexts,context_pairs=cp,context_holm=eq,node_edge=ne,shared_pair=sh,implementation_holm=fq,discovery_labels=np.stack([r['labels'] for r in records]),epoch_excess=np.stack([r['epoch_excess'] for r in records]),**f_metadata(records))
    with (args.output_dir/'Figure_3_statistics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['family','contrast','n','effect','p','holm_p']);writer.writeheader();writer.writerows(stats)
    for row in stats:
        if row['family'] in ['D_mapping_null','F_implementation'] or (row['family']=='E_context' and row['contrast'].startswith('All')):print(row,flush=True)


# Fig.3G/H: additional analyses; original A-F cache is unchanged.
GH_VERSION='fig3_GH_v1_fixed_fig2_signature'
H_METRICS=['Membership loss','Centroid distance increase']


def motif_signature(z,frame):
    # Exact Fig.2 conditional_manifold_v1 feature calculation.
    z=resample_path(z)@frame;v=np.diff(z,axis=1);mid=(z[:,1:]+z[:,:-1])/2
    a=z.reshape(-1,z.shape[-1]);b=v.reshape(-1,v.shape[-1]);m=mid.reshape(-1,mid.shape[-1]);temporal=z.transpose(1,0,2).reshape(z.shape[1],-1)
    blocks=[a.T@a,b.T@b,m.T@b,temporal@temporal.T]
    return np.concatenate([q.ravel()/max(np.linalg.norm(q),1e-12) for q in blocks])/np.sqrt(len(blocks))


def reference_scores(paths,frame,cent,tau,d):
    # Fixed original discovery label; membership and Euclidean distance.
    paths=np.asarray(paths,float);shape=paths.shape[:-3]
    f=np.stack([motif_signature(z,frame) for z in paths.reshape((-1,)+paths.shape[-3:])])
    dis=np.sum((f[:,None,:]-cent[None,:,:])**2,axis=-1)
    return np.stack([memberships(dis,tau)[:,d],np.sqrt(dis[:,d])],axis=-1).reshape(shape+(2,))


def gh_network(path,r,group,i,M,W,out,device,args):
    c,model=checkpoint(path,device);seed_all(c.seed+3300000)
    epochs=r['epochs'];labels=group['discovery_memberships'][i].argmax(1);K=int(group['K']);S=len(M);E=len(epochs)
    cent=np.asarray(group['centroids'][i],float);tau=float(group['temperatures'][i]);frame=np.asarray(r['frame'],float)
    if not np.isfinite(tau) or tau<=0:raise ValueError('Invalid Fig.2 temperature')
    for split in (0,2):
        f=np.stack([motif_signature(get_path(r,split,e),frame) for e in range(E)])
        if f.shape!=r['features'][split].shape or f.shape[1]!=cent.shape[1] or not np.allclose(f,r['features'][split],atol=2e-5,rtol=2e-4):
            raise ValueError('Saved Fig.2 feature mismatch; use original conditional_manifold_v1 cache')
    main=np.asarray(out['main_indices'],int)
    if not np.array_equal(out['labels'],labels) or not np.array_equal(out['epochs'],epochs) or not np.allclose(out['intervention_deltas'][main],M):raise ValueError('A-F cache mismatch')
    rng=np.random.default_rng(c.seed+3300000);bins=weight_bins(W,c.strength_bins)
    # Identical random controls: original interventions are the first S draws.
    controls=[standard_nulls(m,W,bins,rng,args.null_repeats) for m in M]
    norm=np.linalg.norm(M.reshape(S,-1),axis=1)
    if np.any(norm<=EPS):raise ValueError('Empty motif')
    scale=norm.min()/norm
    htar=np.full((E,S,2),np.nan);hnul=np.full((E,S,args.null_repeats,2),np.nan);hcur=np.full((E,S,2,len(DOSES),2),np.nan);baseline=np.full((E,2),np.nan)
    mtar=np.full((E,S,2),np.nan);mnul=np.full((E,S,args.null_repeats,2),np.nan);max_error=0.
    for t in ORDER:
        rng=np.random.default_rng(c.seed+3400000+100*t);cc=Config(**asdict(c));cc.noise=0.
        x,_,_,_,meta=trials(t,args.trials,rng,cc,True,fixed_start=4)
        x[:,:,1:1+2*c.directions]+=rng.normal(0,c.noise,(args.trials,c.T,2*c.directions)).astype(np.float32)
        h=states(model,x)
        for e in np.flatnonzero(epochs[:,0]==t):
            p=int(epochs[e,1]);d=int(labels[e]);ep=epoch_data(t,p,h,meta,c);a,b=ep['a'],ep['b'];z=ep['centered'];lab,nlab=condition_labels(t,p,meta,c)
            ref=reference_scores(z,frame,cent,tau,d);baseline[e]=ref
            for s in range(S):
                deltas=np.concatenate([M[s,None],controls[s]])
                q=perturb_paths(model,h[:,a],x[:,a:b],lab,nlab,deltas,DOSES[1:],args.batch_weights)
                check=dose_auc(disruption(q,z),DOSES)
                old=np.concatenate([out['target_auc'][e,main[s],None],out['null_auc'][e,main[s],:args.null_repeats]],axis=0)
                if not np.allclose(check,old,atol=3e-5,rtol=2e-3,equal_nan=True):raise RuntimeError(f'A-F replay mismatch: RNN {i+1}, {TASKS[t]}, {PHASES[p]}, S{s+1}. Check settings/device or use --force.')
                max_error=max(max_error,float(np.nanmax(np.abs(check-old))))
                val=reference_scores(q,frame,cent,tau,d);loss=np.stack([ref[0]-val[...,0],val[...,1]-ref[1]],axis=-1)
                auc=dose_auc(loss,DOSES);htar[e,s]=auc[0];hnul[e,s]=auc[1:]
                hcur[e,s,0]=np.concatenate([np.zeros((1,2)),loss[0]],axis=0);hcur[e,s,1]=np.concatenate([np.zeros((1,2)),mean_finite(loss[1:],0)],axis=0)
                del q,val,loss
                # G robustness: same masks and dose range, matched across S.
                if abs(scale[s]-1.)<1e-12: ma=check
                else:
                    q=perturb_paths(model,h[:,a],x[:,a:b],lab,nlab,deltas*scale[s],DOSES[1:],args.batch_weights)
                    ma=dose_auc(disruption(q,z),DOSES);del q
                mtar[e,s]=ma[0];mnul[e,s]=ma[1:]
        print(f'  G/H | {TASKS[t]} complete',flush=True)
    hx=htar-mean_finite(hnul,2);mx=mtar-mean_finite(mnul,2)
    return dict(h_dependency=aggregate(hx,epochs,labels,K).transpose(1,0,2),h_epoch_excess=hx,h_target_auc=htar,h_null_auc=hnul,h_dose_curves=hcur,h_baseline=baseline,matched_dependency=aggregate(mx,epochs,labels,K).transpose(1,0,2),matched_epoch_excess=mx,matched_target_auc=mtar,matched_null_auc=mnul,original_norms=norm,matched_scale=scale,replay_max_error=max_error)


def preference_pairs(assoc,dep):
    # Within RNN, each D selects S from A only, never from C or H.
    rows=[];S,K=assoc.shape
    for d in range(K):
        a=assoc[:,d];v=dep[:,d,:]
        if not np.isfinite(a).all() or not np.isfinite(v).all():continue
        s=unique_extreme(a)
        if s<0:continue
        rows.append(np.stack([v[s],v[np.arange(S)!=s].mean(0)],axis=-1))
    return (np.mean(rows,axis=0) if rows else np.full((dep.shape[-1],2),np.nan)),len(rows)


def gh_figures(records,extras,args):
    n=len(records);formal=n==20 and not args.self_test
    assoc=np.stack([r['association'] for r in records]);dep=np.stack([r['dependency'] for r in records]);matched=np.stack([r['matched_dependency'] for r in extras]);hd=np.stack([r['h_dependency'] for r in extras]);S,K=assoc.shape[1:]
    sn=[f'S{i+1}' for i in range(S)];dn=[f'D{i+1}' for i in range(K)];settings=['Original motifs','Norm-matched motifs'];stats=[]
    gc=np.full((n,2,2),np.nan);gp=np.full((n,2,2,2),np.nan);gn=np.zeros((n,2),int);hp=np.full((n,2,2),np.nan);hn=np.zeros(n,int)
    for i in range(n):
        for j,v in enumerate([dep[i],matched[i]]):
            for m in range(2):gc[i,j,m]=safe_spearman(assoc[i].ravel(),v[:,:,m].ravel())
            gp[i,j],gn[i,j]=preference_pairs(assoc[i],v)
        hp[i],hn[i]=preference_pairs(assoc[i],hd[i])
    gx=np.stack([gc,gp[...,0]-gp[...,1]],axis=-1)
    rows,gq=effect_rows('G_association_dependency',gx,formal,lambda ix:f'{settings[ix[0]]} | {METRICS[ix[1]]} | {("Spearman rho","Preferred - other")[ix[2]]}');stats+=rows
    rows,hq=effect_rows('H_integrity_matrix',hd,formal,lambda ix:f'{sn[ix[0]]} x {dn[ix[1]]} | {H_METRICS[ix[2]]}');stats+=rows
    rows,hpq=effect_rows('H_integrity_selectivity',hp[...,0]-hp[...,1],formal,lambda ix:H_METRICS[ix[0]]+' | Preferred - other');stats+=rows
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110})
    fig,axs=plt.subplots(2,2,figsize=(10.5,8.1),layout='constrained');cm=['#6486B1','#55988D','#B76C73'];am=mean_finite(assoc,0);dm=mean_finite(dep,0)
    # G top: fit exactly the group-mean S-D points displayed in each panel.
    # Nominal Pearson p is descriptive: cells share motifs and the same RNNs.
    # The original independent-RNN Spearman/Wilcoxon tests stay in g_correlation/g_holm and CSV.
    group_r=np.full(2,np.nan);group_p=np.full(2,np.nan)
    group_slope=np.full(2,np.nan);group_intercept=np.full(2,np.nan);group_n=np.zeros(2,int)
    for m in range(2):
        ax=axs[0,m]
        x=am.ravel();y=dm[:,:,m].ravel();ok=np.isfinite(x)&np.isfinite(y)
        x=x[ok];y=y[ok];group_n[m]=len(x)
        for s in range(S):
            good=np.isfinite(am[s])&np.isfinite(dm[s,:,m])
            ax.scatter(am[s,good],dm[s,good,m],s=38,color=cm[s%len(cm)],label=sn[s],alpha=.85,zorder=3)
        if len(x)>=3 and np.ptp(x)>EPS and np.ptp(y)>EPS:
            fit=linregress(x,y)
            group_r[m]=fit.rvalue;group_p[m]=fit.pvalue
            group_slope[m]=fit.slope;group_intercept[m]=fit.intercept
            xx=np.linspace(x.min(),x.max(),200)
            ax.plot(xx,fit.intercept+fit.slope*xx,color='#333333',lw=1.6,zorder=2)
        title=f'Pearson r={group_r[m]:.2f} | p={group_p[m]:.3g}' if np.isfinite(group_r[m]) else 'Pearson r and p unavailable'
        ax.axvline(0,color='#999999',ls=':',lw=.8);ax.set(xlabel='Structural–dynamical association (ρ)',ylabel='Excess '+METRICS[m].lower(),title=title)
        stats.append(dict(family='G_group_mean_Pearson_descriptive',contrast=f'Original motifs | {METRICS[m]} | Pearson r (S-D cells; nominal p)',n=int(group_n[m]),effect=float(group_r[m]),p=float(group_p[m]),holm_p=np.nan))
        if m==0:ax.legend(frameon=False)
        ax=axs[1,m];paired(ax,gp[:,0,m],['Preferred S','Other S'],f'{METRICS[m]} | Holm p={format_p(gq[0,m,1])}');ax.set_ylabel('Excess '+METRICS[m].lower())
    fig.suptitle('G  Association and perturbation dependency',fontweight='bold');fig.supxlabel(f'Top: {S*K} group-mean S–D cells; Pearson r and nominal p (descriptive). Bottom: paired RNNs. Within-RNN correlation tests in CSV.',fontsize=8)
    if args.self_test:fig.text(.99,.995,'SYNTHETIC TEST',ha='right',va='top',fontsize=8,color='#B76C73')
    fig.savefig(args.output_dir/'Figure_3G.png',dpi=120 if args.self_test else 300,facecolor='white');plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(11.6,8.3),layout='constrained')
    for m in range(2):
        ax=axs[0,m];heat(fig,ax,mean_finite(hd[:,:,:,m],0),H_METRICS[m],sn,dn,q=hq[:,:,m]);ax.set(xlabel='Dynamical motif',ylabel='Structural motif')
        ax=axs[1,m];paired(ax,hp[:,m],['Preferred S','Other S'],f'{H_METRICS[m]} | Holm p={format_p(hpq[m])}');ax.set_ylabel('Excess '+H_METRICS[m].lower())
    fig.suptitle('H  Perturbation of dynamical motif integrity',fontweight='bold');fig.supxlabel('Fixed Fig.2 frame, centroids, temperature and discovery labels; original motifs; excess over random edges; 0–100% normalized AUC.',fontsize=8)
    if args.self_test:fig.text(.99,.995,'SYNTHETIC TEST',ha='right',va='top',fontsize=8,color='#B76C73')
    fig.savefig(args.output_dir/'Figure_3H.png',dpi=120 if args.self_test else 300,facecolor='white');plt.close(fig)
    atomic_npz(args.output_dir/'Figure_3GH_group_results.npz',doses=DOSES,epochs=records[0]['epochs'],association=assoc,original_dependency=dep,matched_dependency=matched,g_correlation=gc,g_pairs=gp,g_n_motifs=gn,g_holm=gq,g_group_mean_pearson_r=group_r,g_group_mean_pearson_p=group_p,g_group_mean_slope=group_slope,g_group_mean_intercept=group_intercept,g_group_mean_n=group_n,h_dependency=hd,h_pairs=hp,h_n_motifs=hn,h_holm=hq,h_selectivity_holm=hpq,h_baseline=np.stack([r['h_baseline'] for r in extras]),original_norms=np.stack([r['original_norms'] for r in extras]),matched_scale=np.stack([r['matched_scale'] for r in extras]),replay_max_error=np.array([r['replay_max_error'] for r in extras]))
    with (args.output_dir/'Figure_3GH_statistics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['family','contrast','n','effect','p','holm_p']);writer.writeheader();writer.writerows(stats)
    for row in stats:
        if row['family']!='H_integrity_matrix':print(row,flush=True)


def synthetic_sources(root,n):
    # Randomized RNNs and artificial memberships: interface tests only.
    f1=root/'synthetic_fig1';f2=root/'synthetic_fig2';ca=f2/'conditional_motif_cache_v1';f1.mkdir(parents=True,exist_ok=True);ca.mkdir(parents=True,exist_ok=True)
    all_mem=[];all_test=[];all_cent=[];all_load=[];all_tau=[];K=3;S=3
    for i in range(n):
        c=Config(seed=100+i,hidden=12,sensitivity_batches=2,sensitivity_n=16);seed_all(c.seed);model=RateRNN(c);W=arr(model.Wrec);rng=np.random.default_rng(c.seed)
        masks=rng.uniform(.1,1,(S,*W.shape));masks/=masks.sum(0);load=rng.uniform(.01,1,(20,S));load/=load.sum(1,keepdims=True)
        ck=dict(model_index=i+1,training_config=asdict(c),task_order=ORDER,task_names=TASKS,analysis_complete=True,analysis_version='commonK_v2_all_tasks',common_K=S,model_state_dict=model.state_dict(),analysis=dict(eligible=torch.ones(20,dtype=torch.bool),load=torch.tensor(load),M=torch.tensor(masks*W),masks=torch.tensor(masks)),group_alignment=dict(common_K=S,n_models=n,permutation=torch.arange(S)))
        torch.save(ck,f1/f'RNN_{i+1:02d}.pt')
        epochs=[];paths=[]
        for t in ORDER:
            _,h,m=sample_task(t,c,model,256,c.seed+10000+t)
            for p in range(1,5):
                e=epoch_data(t,p,h,m,c)
                if e is not None:epochs.append((t,p));paths.append(e['centered'])
        epochs=np.array(epochs);E=len(epochs);shapes=np.array([z.shape[:2] for z in paths]);traj=np.full((3,E,16,25,c.hidden),np.nan,np.float32)
        for j,z in enumerate(paths):a,b=z.shape[:2];traj[:,j,:a,:b]=z
        pool=[resample_path(z).reshape(-1,c.hidden)/max(np.linalg.norm(resample_path(z)),EPS) for z in paths];_,_,vt=np.linalg.svd(np.concatenate(pool),full_matrices=False);frame=vt[:8].T;feat=np.stack([[motif_signature(z,frame) for z in paths]]*3);km=KMeans(n_clusters=K,n_init=10,random_state=c.seed).fit(feat[0]);cent=km.cluster_centers_;dist=np.sum((feat[0,:,None]-cent[None])**2,axis=-1);tau=max(float(np.median(dist.min(1))),1e-5);mem=memberships(dist,tau);te=mem.copy()
        atomic_npz(ca/f'RNN_{i+1:02d}_conditional.npz',cache_key='synthetic',epochs=epochs,features=feat,trajectories=traj,trajectory_shape=shapes,frame=frame)
        all_mem.append(mem);all_test.append(te);all_cent.append(cent);all_load.append(np.stack([te[epochs[:,0]==t].mean(0) for t in ORDER]));all_tau.append(tau)
    atomic_npz(f2/'Figure_2_group_results.npz',K=K,epochs=epochs,discovery_memberships=np.stack(all_mem),test_memberships=np.stack(all_test),centroids=np.stack(all_cent),temperatures=np.asarray(all_tau),task_loadings=np.stack(all_load))
    return f1,f2


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fig1-dir',type=Path,default=FIG1);p.add_argument('--fig2-dir',type=Path,default=FIG2);p.add_argument('--output-dir',type=Path,default=FIG3)
    p.add_argument('--trials',type=int,default=512);p.add_argument('--null-repeats',type=int,default=12);p.add_argument('--batch-weights',type=int,default=16);p.add_argument('--shared-rounds',type=int,default=900);p.add_argument('--mapping-shuffles',type=int,default=499);p.add_argument('--cpu',action='store_true');p.add_argument('--force',action='store_true');p.add_argument('--no-show',action='store_true',help='Figures always saved and closed');p.add_argument('--allow-custom-fig2',action='store_true');p.add_argument('--self-test',action='store_true');args=p.parse_args();args.n_models=20
    if args.self_test:
        args.n_models=2;args.trials=256;args.null_repeats=2;args.batch_weights=16;args.shared_rounds=100;args.mapping_shuffles=5;args.output_dir=args.output_dir.parent/(args.output_dir.name+'_self_test');args.output_dir.mkdir(parents=True,exist_ok=True);args.fig1_dir,args.fig2_dir=synthetic_sources(args.output_dir,args.n_models)
    if args.trials<128 or min(args.null_repeats,args.batch_weights,args.shared_rounds,args.mapping_shuffles)<1:p.error('Invalid analysis settings')
    if not args.self_test and args.null_repeats<2:p.error('At least two null repeats required')
    plt.switch_backend('Agg');torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu');group_path=args.fig2_dir/'Figure_2_group_results.npz';group=load_npz(group_path)
    if group['discovery_memberships'].shape[0]!=args.n_models:raise ValueError('Fig.2 RNN count mismatch')
    if not args.self_test and int(group['K'])!=7:raise ValueError('Expected the final Fig.2 K=7 result; check --fig2-dir')
    args.output_dir.mkdir(parents=True,exist_ok=True);cache=args.output_dir/'structural_dynamical_cache_v3_original_motifs';cache.mkdir(exist_ok=True);records=[];extras=[];gh=digest(group_path);ghcache=args.output_dir/'structural_dynamical_cache_GH_v1';ghcache.mkdir(exist_ok=True);af_changed=False
    print(f'{device}; n={args.n_models}; output={args.output_dir}; no retraining or reclustering',flush=True)
    with threadpool_limits(limits=2):
        for i in range(args.n_models):
            path=args.fig1_dir/f'RNN_{i+1:02d}.pt';src=args.fig2_dir/'conditional_motif_cache_v1'/f'RNN_{i+1:02d}_conditional.npz';cp=cache/f'RNN_{i+1:02d}_mapping.npz'
            print(f'===== RNN {i+1:02d}/{args.n_models} =====',flush=True)
            load,M,W,r=source_data(path,src,group,i,args)
            if not args.self_test and len(M)!=3:raise ValueError('Expected final Fig.1 K=3')
            cfg=dict(trials=args.trials,null_repeats=args.null_repeats,shared_rounds=args.shared_rounds,batch_weights=args.batch_weights,doses=DOSES.tolist())
            key=hashlib.sha256((VERSION+digest(path)+digest(src)+gh+json.dumps(cfg,sort_keys=True)).encode()).hexdigest();out=None
            if cp.exists() and not args.force:
                old=load_npz(cp)
                if str(old['cache_key'])==key:out={k:v for k,v in old.items() if k!='cache_key'};print('  Reused complete network cache',flush=True)
            if out is None:
                out=analyze_network(path,r,group,i,load,M,W,device,args);af_changed=True
            # A is verified before F is reselected; legacy F summaries are discarded.
            expected_a=association_matrix(load,group['task_loadings'][i])
            if not np.allclose(expected_a,out['association'],equal_nan=True):raise ValueError('Saved Fig.3A association mismatch')
            needs_f_update=str(out.get('f_selection_version',''))!=F_SELECTION_VERSION
            refresh_f(out)
            if needs_f_update:
                # Keep the raw simulation fingerprint and every perturbation array unchanged.
                # Update only derived F summaries so downstream users cannot read stale targets.
                atomic_npz(cp,cache_key=key,**out)
                print('  F preferences updated from A (no additional rollout for cached data)',flush=True)
            quality=out['shared_null_quality'];print(f'  node comparisons={out["node_count"]}; shared pairs={out["shared_count"]}',flush=True)
            if out['node_count']<len(M) or out['shared_count']<len(M)*(len(M)-1)//2:
                print('  NOTE: some F comparisons are unavailable (tied/nonfinite A, absent D, missing/invalid intervention); see F selection CSV and counts.',flush=True)
            if len(quality) and np.any(quality[:,[5,8]]>.95):print('  WARNING: some constrained nulls remain highly similar to target; inspect saved diagnostics.',flush=True)
            records.append(out)
            hp=ghcache/f'RNN_{i+1:02d}_GH.npz';hk=hashlib.sha256((GH_VERSION+key).encode()).hexdigest();extra=None
            if hp.exists() and not args.force:
                prev=load_npz(hp)
                if str(prev['cache_key'])==hk:extra={k:v for k,v in prev.items() if k!='cache_key'};print('  Reused G/H cache',flush=True)
            if extra is None:
                extra=gh_network(path,r,group,i,M,W,out,device,args);atomic_npz(hp,cache_key=hk,**extra)
            extras.append(extra);del r
            if device.type=='cuda':torch.cuda.empty_cache()
        af_files=[args.output_dir/f'Figure_3{k}.png' for k in 'ABCDE']+[args.output_dir/'Figure_3_group_results.npz',args.output_dir/'Figure_3_statistics.csv']
        if af_changed or not all(p.exists() for p in af_files):figures(records,args)
        else:update_f_only(records,args)
        save_f_selection(records,args)
        gh_figures(records,extras,args)
    print(f'Finished Figure_3A–H, statistics, group results and per-RNN caches: {args.output_dir}',flush=True)


if __name__=='__main__':main()
