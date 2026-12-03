"""Figure 5A-F: learning-history dependence of structural/dynamical organization.
Standalone. Reads original fixed-curriculum checkpoints and Fig.2 caches read-only.
Trains paired shuffled-curriculum RNNs; independently selects common ranks per group.
All quantitative inference at RNN/pair level (or whole-order randomization for E).
Run: python fig5_learning_history.py
Optional: --replot-only, --train-only, --cpu, --self-test, --force-analysis.
Existing group NPZ triggers a plotting-only path by default; original outputs remain intact.
Dependencies: torch numpy scipy scikit-learn matplotlib threadpoolctl.
Trusted local checkpoints only. Original Fig.1-4 outputs are not modified.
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

ROOT=Path(r'D:\vscode_python\RNN_multitask_modelling_NMI')
FIG1=ROOT/'new_fig1_structural_motifs'
FIG2=ROOT/'new_fig2_structural_dynamical_motifs_correlation'
FIG3=ROOT/'new_fig3_structural_dynamical_motifs'
FIG4=ROOT/'new_fig4_motif_coevolution_fixed_reference'
FIG5=ROOT/'new_fig5_learning_history'
PHASES=['Cue','Stimulus 1','Delay','Stimulus 2','Response']
EPS=1e-12
N=N_TASK
COL=['#6486B1','#55988D','#B76C73','#957CA9','#C39155','#8F9E65','#829FAE']
DOSES=np.linspace(0,1,6)
VERSION='fig5_history_v1'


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

def two_way_rank(a,b):
    # Matrices: transition x old task. Remove both stage and task fixed effects
    # inside each RNN. Do not treat task-stage cells as independent replicates.
    a=np.asarray(a,float);b=np.asarray(b,float);i,j=np.where(np.isfinite(a)&np.isfinite(b))
    if len(i)<12:return np.nan
    X=np.column_stack([np.eye(a.shape[0])[i],np.eye(a.shape[1])[j]])
    return partial_rank(a[i,j],b[i,j],X,min_n=12)

def partial_rank(a,b,cov,min_n=8):
    # Rank transform outcomes, remove nuisance terms, correlate residuals.
    a=np.asarray(a,float);b=np.asarray(b,float);cov=np.asarray(cov,float).reshape(len(a),-1)
    ok=np.isfinite(a)&np.isfinite(b)&np.isfinite(cov).all(1);a=a[ok];b=b[ok];cov=cov[ok]
    if len(a)<min_n or np.ptp(a)<EPS or np.ptp(b)<EPS:return np.nan
    X=np.column_stack([np.ones(len(a)),cov]);rank=np.linalg.matrix_rank(X)
    if len(a)-rank<4:return np.nan
    y=np.column_stack([rankdata(a),rankdata(b)]);r=y-X@np.linalg.lstsq(X,y,rcond=None)[0]
    return float(paired_cos(r[:,0][None],r[:,1][None])[0])

def holm(p):
    p=np.asarray(p,float);flat=p.ravel();q=np.full_like(flat,np.nan);idx=np.flatnonzero(np.isfinite(flat));idx=idx[np.argsort(flat[idx])];last=0.
    for j,k in enumerate(idx):last=max(last,min(1.,(len(flat)-j)*flat[k]));q[k]=last
    return q.reshape(p.shape)

def zero_p(v,formal):
    v=np.asarray(v,float);v=v[np.isfinite(v)]
    if not formal or len(v)!=20:return np.nan
    if np.all(np.abs(v)<EPS):return 1.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');return float(wilcoxon(v)[1])

def line(ax,x,y,label=None,color=None):
    m=mean_finite(y,0);s=sem(y);ax.plot(x,m,'o-',ms=3,lw=1.6,label=label,color=color);ax.fill_between(x,m-s,m+s,alpha=.15,color=color)

def structural_reference(ck,c,M):
    W=arr(ck['model_state_dict']['Wrec']).astype(float);K=len(M)
    A0=arr(ck['analysis']['load']).astype(float);perm=arr(ck['group_alignment']['permutation']).astype(int)
    # If the original program did not save H (the provided version does not),
    # regenerate from its exact saved discovery matrix, not from new trials.
    if 'S' not in ck.get('rank_scan',{}):
        raise ValueError('Missing original Fig.1 rank_scan.S; cannot recover the original NMF dictionary.')
    H,A,Mr,_=factor_reference(arr(ck['rank_scan']['S']),W,c,K)
    H,A,Mr=H[perm],A[:,perm],Mr[perm]
    sim=cosine(M.reshape(K,-1),Mr.reshape(K,-1));a,b=linear_sum_assignment(-sim);order=b[np.argsort(a)]
    H,A,Mr=H[order],A[:,order],Mr[order];saved=A0[:,perm]
    cos=paired_cos(M.reshape(K,-1),Mr.reshape(K,-1))
    rel=np.linalg.norm(Mr-M)/max(np.linalg.norm(M),EPS)
    err=float(np.max(np.abs(A-saved)))
    # Allow small numerical differences, never silently use a new decomposition.
    if not np.isfinite(cos).all() or cos.min()<.995 or rel>.06 or err>.04 or np.any(H.sum(1)<=EPS):
        raise ValueError(f'Cannot reproduce original Fig.1 dictionary (min cosine={cos.min():.5f}, relative M error={rel:.4g}, loading max error={err:.4g}). Use the original NumPy/scikit-learn environment and original checkpoint. No new S definition substituted.')
    return H,saved,np.array([cos.min(),rel,err])

def factor_reference(S,W,c,K):
    """Reproduce Fig.1's NMF exactly: H was not separately saved in old checkpoints."""
    V=np.asarray(S,float)*W.size
    m=NMF(n_components=K,init='random',solver='cd',max_iter=c.nmf_iter,random_state=c.seed+302,tol=1e-5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',ConvergenceWarning)
        A=m.fit_transform(V);H=m.components_
    scale=H.sum(1);H=H/(scale[:,None]+1e-15);A=A*scale[None,:]
    contrib=A.sum(0)[:,None]*H;mask=contrib/(contrib.sum(0,keepdims=True)+1e-15)
    masks=mask.reshape(K,*W.shape);M=masks*W[None]
    order=np.argsort(-A.sum(0))
    return H[order],normalized_loadings(A[:,order]),M[order],masks[order]

def project_s(X,H):
    """Fixed non-negative basis; relative loading and absolute profile resemblance."""
    X=np.asarray(X,float);K=len(H);load=np.full((len(X),K),np.nan);fit=np.full(len(X),np.nan);similarity=np.full((len(X),K),np.nan)
    # Unit-L2 dictionary for better numerical conditioning; undo scaling of coefficients.
    hnorm=np.linalg.norm(H,axis=1);B=(H/hnorm[:,None]).T.copy(order='C')
    for i,x in enumerate(X):
        if not np.isfinite(x).all() or np.linalg.norm(x)<=EPS:continue
        coef,_=nnls(B,x);a=coef/hnorm
        if a.sum()>EPS:load[i]=a/a.sum()
        y=a@H;fit[i]=paired_cos(x[None],y[None])[0]
        similarity[i]=cosine(x[None],H)[0]
    return load,similarity,fit

def task_mean(v,epochs,nt):
    return np.stack([mean_finite(v[epochs[:,0]==t],0) for t in range(nt)])

def project_d(paths,frame,center,tau):
    f=np.stack([signature(z,frame) for z in paths]);dist=np.sum((f[:,None]-center[None])**2,axis=-1)
    return memberships(dist,tau),np.sqrt(dist),f

def tv(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    return .5*np.abs(a-b).sum(axis=-1)

def cross_association(s,d):
    """Same signed task-level Spearman definition as Fig.3A."""
    a=np.asarray(s,float);b=np.asarray(d,float);out=np.full((a.shape[1],b.shape[1]),np.nan)
    if len(a)<5:return out
    # Do not change the task set cell by cell. Undefined constant/invalid columns stay NaN.
    ok1=np.isfinite(a).all(0);ok2=np.isfinite(b).all(0)
    if not ok1.any() or not ok2.any():return out
    x=rankdata(a[:,ok1],axis=0);y=rankdata(b[:,ok2],axis=0);x-=x.mean(0);y-=y.mean(0)
    den=np.linalg.norm(x,axis=0)[:,None]*np.linalg.norm(y,axis=0)[None,:]
    out[np.ix_(ok1,ok2)]=np.divide(x.T@y,den,out=np.full(den.shape,np.nan),where=den>EPS)
    return out

def assoc_strength(s,d,seed,nshuffle):
    A=cross_association(s,d);valid=np.isfinite(A)
    if not valid.any():return A,np.full(3,np.nan)
    obs=np.abs(A[valid]).mean();rng=np.random.default_rng(seed);null=[]
    for _ in range(nshuffle):
        B=cross_association(s,d[rng.permutation(len(d))]);null.append(np.abs(B[valid]).mean())
    v=mean_finite(null);return A,np.array([obs,v,obs-v])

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
    testmem=memberships(np.sum((r['features'][2,:,None]-center[None])**2,axis=-1),tau)
    if not np.allclose(testmem,group['test_memberships'][j],atol=2e-5):raise ValueError('Fig.2 test reference mismatch')
    taskload=np.asarray(group['task_loadings'][j],float)
    if not np.allclose(np.stack([testmem[r['epochs'][:,0]==t].mean(0) for t in ORDER]),taskload,atol=2e-5):raise ValueError('Fig.2 task-loading reference mismatch')
    return np.asarray(frame,float),np.asarray(center,float),tau,group['discovery_memberships'][j].argmax(1),taskload

def legacy_settings(args,device):
    # Exact original v2 key, when raw data were saved with --keep-stage-cache.
    return dict(trials=args.trials,behavior_trials=args.behavior_trials,dim=args.dim,saliency_batches=args.saliency_batches,
                max_s=12,max_d=8,rank_penalty=.02,min_s_stability=.70,min_ari=.5,min_silhouette=.1,kmeans_init=25,
                s_match=.70,d_match=.85,association_shuffles=99,allow_custom_fig2=args.allow_custom_fig2,
                device_type=device.type,numpy=np.__version__,torch=str(torch.__version__))

def task_loss(z,y,mask):
    # Equal trial weights; response and pre-response fixation each have separate weights.
    per=F.cross_entropy(z.transpose(1,2),y,reduction='none')
    resp=(per*mask).sum(1)/mask.sum(1).clamp_min(1)
    # exclude transition grace window, where the output is not yet scored
    pre=(~mask)&(y==0)
    fix=(per*pre).sum(1)/pre.sum(1).clamp_min(1)
    return resp.mean()+.25*fix.mean()

def saliency(model,c,device,seed):
    """Positive first-order contribution to true margin. Average SIGNED W*g
    across batches before clipping; attenuation predicts margin loss locally.
    NMF is candidate discovery, not causal evidence.
    """
    rng=np.random.default_rng(seed); model.eval()
    rows=[]
    for t in ORDER:
        signed=torch.zeros_like(model.Wrec)
        for _ in range(c.sensitivity_batches):
            x,_,mask,target=tensor_batch(t,c.sensitivity_n,rng,c,device)
            z,_=model(x)
            margin=true_margin(response_logits(z,mask),target).mean()
            g,=torch.autograd.grad(margin,model.Wrec)
            signed+=g*model.Wrec.detach()
        positive=(signed/c.sensitivity_batches).clamp_min(0)
        rows.append(positive.flatten().cpu().numpy())
    raw=np.stack(rows).astype(np.float64)
    if not np.isfinite(raw).all() or np.max(raw)<=0:
        raise RuntimeError('No valid positive connection contribution found.')
    for t,total in zip(ORDER,raw.sum(1)):
        if total<=1e-15:
            print(f'WARNING: {TASKS[t]} has no positive contribution; no loading prediction.',flush=True)
    return raw/(raw.sum(1,keepdims=True)+1e-15),raw

def factor(S,W,c,seed):
    """NMF in task x edge sensitivity space. Soft allocation of actual signed W.
    Each edge's memberships sum to one; edges with zero saliency remain background.
    W = background + sum(motifs), exactly (up to numerical precision).
    """
    # rescale for numerical conditioning of NMF objective
    V=S*W.size
    nmf=NMF(n_components=c.motifs,init='random',solver='cd',max_iter=c.nmf_iter,random_state=seed,tol=1e-5)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always',ConvergenceWarning)
        A=nmf.fit_transform(V); H=nmf.components_
    if any(issubclass(i.category,ConvergenceWarning) for i in w):
        print('NOTE: NMF reached iteration cap; increase nmf_iter to check convergence.')
    # resolve scale ambiguity before computing membership
    scale=H.sum(1); H=H/(scale[:,None]+1e-15); A=A*scale[None,:]
    # overall contribution of a factor to each edge across tasks
    contribution=A.sum(0)[:,None]*H
    memberships=contribution/(contribution.sum(0,keepdims=True)+1e-15)
    masks=memberships.reshape(c.motifs,*W.shape)
    M=masks*W[None,:,:]
    bg=W-M.sum(0)
    rel=np.linalg.norm(V-A@H)/(np.linalg.norm(V)+1e-15)
    # deterministic ordering by total contribution, not task label
    order=np.argsort(-A.sum(0))
    return A[:,order],masks[order],M[order],bg,rel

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
def evaluate_doses(model,batch,c,delta):
    """Parallel evaluation of all nonzero doses with identical trials.
    Only response-averaged hidden states are retained to limit GPU memory.
    No model parameter is changed.
    """
    x,_,mask,target=batch
    W=model.Wrec.detach()
    doses=torch.as_tensor(c.doses[1:],device=W.device,dtype=W.dtype)
    delta=torch.as_tensor(delta,device=W.device,dtype=W.dtype)
    weights_t=(W[None]-doses[:,None,None]*delta[None]).transpose(1,2).contiguous()
    D=len(doses)
    correct=[]
    for j in range(0,len(x),c.eval_chunk):
        xx=x[j:j+c.eval_chunk]; mm=mask[j:j+c.eval_chunk]
        tar=target[j:j+c.eval_chunk]
        u=model.inp(xx)
        h=xx.new_zeros((D,len(xx),model.hidden)); total=torch.zeros_like(h)
        for t in range(xx.shape[1]):
            h=(1-model.alpha)*h+model.alpha*torch.tanh(
                torch.bmm(h,weights_t)+model.brec+u[:,t].unsqueeze(0))
            total+=h*mm[None,:,t,None]
        logits=model.out(total/mm.sum(1)[None,:,None].clamp_min(1))
        correct.append((logits.argmax(-1)==tar[None,:]).float())
    return torch.cat(correct,dim=1).reshape(D,N_TASK,-1).mean(-1).T.cpu().numpy()

def test_motifs(model,c,device,W,masks,M,test,seed=None):
    """Target drop [task,motif,dose], null drop [task,motif,dose,repeat].
    Null masks are shuffled in sign/magnitude/diagonal bins, norm-matched,
    and reused at every dose. Dose zero is exactly the baseline.
    """
    rng=np.random.default_rng(c.seed+500 if seed is None else seed)
    bins=weight_bins(W,c.strength_bins)
    base,_=evaluate(model,test,N_TASK,c)
    D=len(c.doses)
    drop=np.zeros((N_TASK,c.motifs,D),dtype=np.float64)
    null=np.zeros((N_TASK,c.motifs,D,c.null_repeats),dtype=np.float64)
    for k in range(c.motifs):
        delta=M[k]; norm=np.linalg.norm(delta)
        if norm<=1e-15:
            print(f'Perturbation motif {k+1}/{c.motifs} | empty component',flush=True)
            continue
        at=evaluate_doses(model,test,c,delta)
        drop[:,k,1:]=base[:,None]-at
        for r in range(c.null_repeats):
            d=W*shuffle_mask(masks[k],bins,rng)
            d*=norm/max(np.linalg.norm(d),1e-15)
            ar=evaluate_doses(model,test,c,d)
            null[:,k,1:,r]=base[:,None]-ar
        print(f'Perturbation motif {k+1}/{c.motifs} | norm {norm:.3f} | '
              f'max accuracy drop {100*np.max(drop[:,k,:]):.1f} pp',flush=True)
    return base,drop,null

def excess_by_dose(drop,null):
    return 100*(drop-null.mean(axis=-1))

def dose_average(excess,c):
    """Trapezoidal average across 0–100%; units remain percentage points."""
    x=np.asarray(c.doses,dtype=float)
    return (((excess[...,1:]+excess[...,:-1])/2)*np.diff(x)).sum(-1)/(x[-1]-x[0])

def rank_agreement(x,y):
    """Spearman rank correlation; constant profiles carry no ranking evidence.
    Average ranks handle ties. A constant profile contributes zero, not NaN.
    """
    a=rankdata(x).astype(float); b=rankdata(y).astype(float)
    a-=a.mean(); b-=b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den>1e-12 else 0.0

def agreement(load,excess,eligible):
    """Two complementary dimensions of functional prediction.
    Within task: does a larger loading predict a larger excess drop across motifs?
    Within motif: does a larger loading predict a larger excess drop across tasks?
    Both use signed excess accuracy drop; negative effects are not clipped.
    """
    x=load[eligible]; y=excess[eligible]
    if len(x)<2:
        raise ValueError('At least two tasks are needed for rank agreement.')
    by_task=np.mean([rank_agreement(a,b) for a,b in zip(x,y)])
    by_motif=np.mean([rank_agreement(a,b) for a,b in zip(x.T,y.T)])
    return float(by_task),float(by_motif),float((by_task+by_motif)/2)

def scan_ranks(model,c,device,W,S,selection):
    val_base,_=evaluate(model,selection,N_TASK,c)
    # All tasks participate, irrespective of validation accuracy or saliency row sum.
    # Constant rank profiles contribute zero via rank_agreement(), as before.
    eligible=np.ones(N_TASK,dtype=bool)
    qualified=eligible.copy()  # compatibility with the existing checkpoint format
    fallback=False
    print(f'Rank selection: all {N_TASK} tasks; no accuracy threshold.',flush=True)
    ks=np.arange(c.min_motifs,c.max_motifs+1,dtype=int)
    scores=[]; initial=c.motifs
    for k in ks:
        c.motifs=int(k)
        A,masks,M,_,_=factor(S,W,c,c.seed+302)
        _,drop,null_a=test_motifs(model,c,device,W,masks,M,selection,seed=c.seed+700)
        score=agreement(normalized_loadings(A),dose_average(excess_by_dose(drop,null_a),c),eligible)
        scores.append(score); print(f'Validation K={k} | mean agreement {score[2]:+.4f}',flush=True)
    c.motifs=initial
    return dict(ks=ks,scores=np.asarray(scores),eligible=eligible,qualified=qualified,
                validation_accuracy=val_base,rank_fallback=bool(fallback),S=S)

def pack(x):
    if isinstance(x,np.ndarray): return torch.from_numpy(np.ascontiguousarray(x))
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {k:pack(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return [pack(v) for v in x]
    return x

def unpack(x):
    if isinstance(x,torch.Tensor): return x.cpu().numpy()
    if isinstance(x,dict): return {k:unpack(v) for k,v in x.items()}
    if isinstance(x,list): return [unpack(v) for v in x]
    return x

def save_ck(path,ck):
    tmp=path.with_suffix('.pt.tmp'); torch.save(ck,tmp); tmp.replace(path)

def cluster_scan(r,args):
    """Validation only: independent partition agreement and held-out separation."""
    a,b,_=r['features'];scores=[];fits=[]
    for k in range(2,args.max_k+1):
        m=KMeans(n_clusters=k,n_init=25,random_state=101+k).fit(a)
        v=KMeans(n_clusters=k,n_init=25,random_state=201+k).fit(b)
        pred=m.predict(b);ari=adjusted_rand_score(m.labels_,v.labels_)
        sil=float(silhouette_samples(b,pred).mean()) if len(np.unique(pred))==k else -1.
        scores.append([ari,sil,(ari+sil)/2]);fits.append(m)
    return np.asarray(scores),fits

def choose_k(scans,args):
    s=np.stack(scans);m=s.mean(0);ok=(m[:,0]>=args.min_ari)&(m[:,1]>=args.min_silhouette)
    return (int(np.argmax(np.where(ok,m[:,2],-np.inf))+2) if ok.any() else 1),s

def aggregate(epoch_values,epochs,labels,K):
    """Within class: equal weight to each task, then equal weight to its epochs."""
    out=np.full((K,)+epoch_values.shape[1:],np.nan)
    for d in range(K):
        ids=labels==d
        if ids.any(): out[d]=mean_finite(np.stack([mean_finite(epoch_values[ids&(epochs[:,0]==t)],0) for t in np.unique(epochs[ids,0])]),0)
    return out

def unique_extreme(v, maximize=True):
    """Unique signed maximum/minimum; no perturbation results or abs(rho)."""
    v=np.asarray(v,float)
    if v.size<2 or not np.isfinite(v).all():return -1
    best=v.max() if maximize else v.min()
    ids=np.flatnonzero(np.abs(v-best)<=EPS)
    return int(ids[0]) if len(ids)==1 else -1

def standard_nulls(delta,W,bins,rng,n):
    mask=np.divide(delta,W,out=np.zeros_like(delta),where=W!=0);norm=np.linalg.norm(delta);out=[]
    for _ in range(n):
        q=W*shuffle_mask(mask,bins,rng); v=np.linalg.norm(q)
        if v<=EPS:raise ValueError('Degenerate random mask')
        # Exact Frobenius norm; same sign/magnitude/self-connection bins as Fig.1.
        out.append(q*(norm/v))
    return np.stack(out)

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

def effective(x,axis):
    x=np.maximum(np.where(np.isfinite(x),x,0),0);total=x.sum(axis,keepdims=True)
    p=x/np.maximum(total,EPS);ent=-np.sum(p*np.log(np.maximum(p,EPS)),axis=axis)
    return np.where(np.squeeze(total,axis=axis)>EPS,np.exp(ent),0.)

# -------------------- Paired curriculum training --------------------
def config(ck):
    return Config(**{k:v for k,v in ck['training_config'].items() if k in {f.name for f in fields(Config)}})


def restore(ck,c,device):
    m=RateRNN(c).to(device);m.load_state_dict(ck['model_state_dict']);m.eval();return m


def fingerprint(*x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()


def snapshot(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def train_shuffle(fixed,source_hash,i,args,device):
    c=config(fixed);path=args.output_dir/'checkpoints'/f'RNN_{i:02d}.pt';path.parent.mkdir(exist_ok=True)
    # Independent order RNG, not the training RNG. Preserve original initialization exactly.
    order=np.random.default_rng(np.random.SeedSequence([args.order_seed,i])).permutation(N).tolist()
    key=fingerprint(VERSION,source_hash,order,asdict(c),args.order_seed)
    if path.exists():
        ck=torch.load(path,map_location='cpu',weights_only=False)
        if ck.get('training_key')!=key:raise ValueError(f'{path}: incompatible training cache; use another output directory')
        if ck.get('training_complete'):return ck,path
    seed_all(c.seed);model=RateRNN(c).to(device);model.load_state_dict(fixed['stage_state_dicts'][0]);opt=torch.optim.AdamW(model.parameters(),lr=c.lr,weight_decay=1e-5)
    rng=np.random.default_rng(c.seed+100)
    # Canonical validation trial sets identical to original fixed condition.
    val=tensor_batch(ORDER,c.val_n,np.random.default_rng(c.seed+200),c,device)
    ss=[snapshot(model)];hist=[];steps=[];counts=np.zeros((N,N),np.int64);replay=counts.copy()
    # Complete RNNs are reused; interrupted RNN resumes from the last completed stage.
    if path.exists():
        ss=ck['stage_state_dicts'];hist=list(arr(ck['stage_accuracy']));steps=list(arr(ck['stage_steps']));counts=arr(ck['trial_counts']).copy();replay=arr(ck['replay_counts']).copy()
        model.load_state_dict(ss[-1]);opt.load_state_dict(ck['optimizer']);rng.bit_generator.state=ck['rng_state']
    for stage in range(len(steps),N):
        task=order[stage];old=order[:stage];model.train()
        for step in range(1,c.max_steps+1):
            if not old or c.replay_fraction==0:
                batch=tensor_batch(task,c.batch,rng,c,device);counts[stage,task]+=c.batch
            else:
                n_old=max(1,min(c.batch-1,round(c.batch*c.replay_fraction)));told=int(rng.choice(old))
                b1=tensor_batch(task,c.batch-n_old,rng,c,device);b2=tensor_batch(told,n_old,rng,c,device)
                batch=tuple(torch.cat([a,b],dim=0) for a,b in zip(b1,b2));counts[stage,task]+=c.batch-n_old;counts[stage,told]+=n_old;replay[stage,told]+=n_old
            x,y,mask,_=batch;opt.zero_grad(set_to_none=True);z,h=model(x);loss=task_loss(z,y,mask)+1e-4*h.square().mean();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            if step%c.check_every==0 or step==c.max_steps:
                model.eval();a,_=evaluate(model,val,N,c);model.train();prev=a[old]
                if step>=c.min_steps and a[task]>=c.target_new and (not old or (prev.mean()>=c.target_old_mean and prev.min()>=c.target_old_min)):break
        model.eval();a,_=evaluate(model,val,N,c);hist.append(a);steps.append(step);ss.append(snapshot(model))
        ck=dict(training_key=key,training_complete=stage==N-1,training_config=asdict(c),model_index=i,seed=c.seed,task_order=order,task_names=TASKS,stage_state_dicts=ss,model_state_dict=ss[-1],stage_accuracy=pack(np.array(hist)),stage_steps=pack(np.array(steps)),trial_counts=pack(counts),replay_counts=pack(replay))
        if stage!=N-1:ck.update(optimizer=opt.state_dict(),rng_state=rng.bit_generator.state)
        save_ck(path,ck);print(f'  Shuffle {i:02d} stage {stage+1:02d} {TASKS[task]:14s} steps={step} new={a[task]:.3f}',flush=True)
    return ck,path


def cache_run(path,key,fn,args):
    if path.exists() and not args.force_analysis:
        z=load_npz(path)
        if str(z.get('key',''))==key:return z
    z=fn();z['key']=np.asarray(key);save_npz(path,**z);return z


def dynamic_final(model,c,args):
    # Exact Fig.2 discovery/validation/test signatures; omit unrelated fixed-point probes.
    epochs=[];paths=[[],[],[]]
    for t in ORDER:
        sets=[sample_task(t,c,model,args.trials,c.seed+1000000+100*t+s) for s in range(3)]
        for p in range(1,5):
            es=[epoch_data(t,p,h,m,c) for x,h,m in sets]
            if es[0] is None:continue
            epochs.append((t,p))
            for s,e in enumerate(es):paths[s].append(e['centered'].astype(np.float32))
    zz=[]
    for z in paths[0]:
        q=resample_path(z).reshape(-1,c.hidden);zz.append(q/max(np.linalg.norm(q),EPS))
    _,_,vt=np.linalg.svd(np.concatenate(zz),full_matrices=False);frame=vt[:min(args.dim,c.hidden)].T
    return dict(epochs=np.array(epochs),frame=frame,features=np.stack([[signature(z,frame) for z in split] for split in paths]))


def fit_d(r,k):
    a,b,test=r['features'];m=KMeans(n_clusters=k,n_init=25,random_state=101+k).fit(a) if k>1 else None
    center=m.cluster_centers_ if m is not None else a.mean(0,keepdims=True)
    d=np.sum((a[:,None]-center[None])**2,axis=-1);tau=max(float(np.median(d.min(1))),1e-5) if k>1 else 1.
    mem=memberships(d,tau);tm=memberships(np.sum((test[:,None]-center[None])**2,axis=-1),tau)
    return dict(frame=r['frame'],cent=center,tau=np.asarray(tau),epochs=r['epochs'],labels=mem.argmax(1),D=task_mean(tm,r['epochs'],N))


def fit_s(model,c,scan,k):
    W=arr(model.Wrec).astype(float);H,A,M,mask=factor_reference(scan['S'],W,c,k)
    return dict(H=H,S=A,M=M)


def fixed_refs(ck,path,src,group,i,args,device):
    c=config(ck);perm=arr(ck['group_alignment']['permutation']).astype(int);M=arr(ck['analysis']['M'])[perm].astype(float)
    H,S,_=structural_reference(ck,c,M);frame,cent,tau,labels,D=final_reference(path,src,group,i,c,args)
    return dict(H=H,S=S,M=M,frame=frame,cent=cent,tau=np.asarray(tau),labels=labels,D=D,epochs=group['epochs'])


@torch.no_grad()
def epoch_effects(model,c,ref,args):
    # Original Fig.3C, original motifs, own norm-matched random controls.
    W=arr(model.Wrec).astype(float);rng=np.random.default_rng(c.seed+3300000);bins=weight_bins(W,c.strength_bins)
    defs=[(m,standard_nulls(m,W,bins,rng,args.null_repeats)) for m in ref['M']]
    epochs=ref['epochs'];S=len(defs);E=len(epochs);target=np.full((E,S,2),np.nan);null=np.full((E,S,args.null_repeats,2),np.nan)
    for t in ORDER:
        rng=np.random.default_rng(c.seed+3400000+100*t);cc=Config(**asdict(c));cc.noise=0.
        x,_,_,_,meta=trials(t,args.perturb_trials,rng,cc,True,fixed_start=4);x[:,:,1:1+2*c.directions]+=rng.normal(0,c.noise,(args.perturb_trials,c.T,2*c.directions)).astype(np.float32);h=states(model,x)
        for e in np.flatnonzero(epochs[:,0]==t):
            p=int(epochs[e,1]);ep=epoch_data(t,p,h,meta,c);target[e],null[e],_,_=evaluate_epoch(model,x,h,ep,meta,t,p,c,defs,args,set())
    return dict(epoch_excess=target-mean_finite(null,2),target_auc=target,null_auc=null)


def fixed_effect_cache(path,src,group_path,i,ref,args):
    cp=args.fig3_dir/'structural_dynamical_cache_v3_original_motifs'/f'RNN_{i:02d}_mapping.npz'
    cfg=dict(trials=args.perturb_trials,null_repeats=args.null_repeats,shared_rounds=900,batch_weights=args.batch_weights,doses=DOSES.tolist())
    key=hashlib.sha256(('fig3_epoch_mapping_v4_original_motifs'+digest(path)+digest(src)+digest(group_path)+json.dumps(cfg,sort_keys=True)).encode()).hexdigest()
    if cp.exists() and not args.force_analysis:
        z=load_npz(cp)
        if str(z.get('cache_key',''))==key and np.array_equal(z['epochs'],ref['epochs']) and np.array_equal(z['labels'],ref['labels']) and np.allclose(z['load'],ref['S']):
            print('  Reused original Fig.3C effects',flush=True);return dict(epoch_excess=z['epoch_excess'])
    return None


def stage_probe(model,c,learned,next_task,ref,args,device):
    # Canonical task RNG consumption even when tasks are not yet learned; matched trials
    # across checkpoints and curricula. S held-out split matches Fig.4.
    tasks=set(learned)|({next_task} if next_task is not None else set());rng=np.random.default_rng(c.seed+3902);raw=np.full((N,c.hidden**2),np.nan)
    for t in ORDER:
        signed=torch.zeros_like(model.Wrec)
        for _ in range(args.saliency_batches or c.sensitivity_batches):
            if t not in tasks:
                trials(t,c.sensitivity_n,rng,c);continue
            x,_,mask,tar=tensor_batch(t,c.sensitivity_n,rng,c,device);z,_=model(x);g,=torch.autograd.grad(true_margin(response_logits(z,mask),tar).mean(),model.Wrec);signed+=g*model.Wrec.detach()
        if t in tasks:
            v=arr((signed/(args.saliency_batches or c.sensitivity_batches)).clamp_min(0)).ravel().astype(float);raw[t]=v/(v.sum()+1e-15)
    s,_,_=project_s(raw,ref['H']);epochs=ref['epochs'];E=len(epochs);full=np.full((E,3*c.hidden**2+81),np.nan,np.float32);dm=np.full((E,len(ref['cent'])),np.nan)
    for t in sorted(tasks):
        _,h,meta=sample_task(t,c,model,args.trials,c.seed+1000000+100*t+2)
        for e in np.flatnonzero(epochs[:,0]==t):
            z=epoch_data(t,int(epochs[e,1]),h,meta,c)['centered'].astype(np.float32);z=resample_path(z).astype(np.float32)
            full[e]=signature(z,np.eye(c.hidden));mem,_,_=project_d([z],ref['frame'],ref['cent'],float(ref['tau']));dm[e]=mem[0]
    batch=tensor_batch(ORDER,args.behavior_trials,np.random.default_rng(c.seed+4400000),c,device);acc,margin=evaluate(model,batch,N,c)
    return dict(s_raw=raw,s_load=s,d_raw=full,d_load=task_mean(dm,epochs,N),accuracy=acc,margin=margin)


def stage_summary(ck,ref,args,device,folder,key):
    c=config(ck);model=restore(ck,c,device);order=ck['task_order'];ep=ref['epochs'];folder.mkdir(parents=True,exist_ok=True)
    def empty(*s):return np.full(s,np.nan)
    r=dict(accuracy=empty(N+1,N),s_drift=empty(N+1,N),d_drift=empty(N+1,N),s_motif_drift=empty(N+1,N),d_motif_drift=empty(N+1,N),forgetting=empty(N+1,N),prior_similarity=empty(N+1,2,2))
    prev=None
    for k in range(N+1):
        model.load_state_dict(ck['stage_state_dicts'][k]);old=np.asarray(order[:max(k-1,0)],int);t=order[k-1] if k else -1
        q=cache_run(folder/f'stage_{k:02d}.npz',key,lambda:stage_probe(model,c,order[:k],order[k] if k<N else None,ref,args,device),args);r['accuracy'][k]=q['accuracy']
        if k>=2:
            r['forgetting'][k,old]=prev['accuracy'][old]-q['accuracy'][old]
            r['s_drift'][k,old]=1-paired_cos(prev['s_raw'][old],q['s_raw'][old]);r['s_motif_drift'][k,old]=tv(prev['s_load'][old],q['s_load'][old]);r['d_motif_drift'][k,old]=tv(prev['d_load'][old],q['d_load'][old])
            for u in old:
                ids=ep[:,0]==u;r['d_drift'][k,u]=mean_finite(1-paired_cos(prev['d_raw'][ids],q['d_raw'][ids]))
            sr=prev['s_raw'][old];sr=sr[np.linalg.norm(sr,axis=1)>EPS]
            if len(sr) and min(np.linalg.norm(prev['s_raw'][t]),np.linalg.norm(q['s_raw'][t]))>EPS:
                for j,v in enumerate((prev,q)):r['prior_similarity'][k,j,0]=cosine(v['s_raw'][t:t+1],sr).max()
            vv=[]
            for e in np.flatnonzero(ep[:,0]==t):
                ids=np.isin(ep[:,0],old)&(ep[:,1]==ep[e,1]);dr=prev['d_raw'][ids];dr=dr[np.linalg.norm(dr,axis=1)>EPS]
                if len(dr) and min(np.linalg.norm(prev['d_raw'][e]),np.linalg.norm(q['d_raw'][e]))>EPS:vv.append([cosine(v['d_raw'][e:e+1],dr).max() for v in (prev,q)])
            if vv:r['prior_similarity'][k,:,1]=np.mean(vv,0)
        prev=q;print(f'  history probe stage {k:02d}',flush=True)
    return r


def fixed_stage_cache(path,src,group_path,i,args,device):
    cp=args.fig4_dir/'fixed_stage_cache_v1'/f'RNN_{i:02d}_fixed.npz'
    settings=legacy_settings(args,device);settings.update(association_shuffles=args.association_shuffles,reference='fixed original S/D',sklearn=__import__('sklearn').__version__,scipy=__import__('scipy').__version__)
    key=hashlib.sha256(('fig4_fixed_reference_v1'+digest(path)+digest(src)+digest(group_path)+json.dumps(settings,sort_keys=True)).encode()).hexdigest()
    if cp.exists() and not args.force_analysis:
        z=load_npz(cp)
        if str(z.get('key',''))==key:
            print('  Reused Fig.4 stage summaries',flush=True);return {k:z[k] for k in ('accuracy','s_drift','d_drift','s_motif_drift','d_motif_drift','forgetting','prior_similarity')}
    return None
# -------------------- Group analysis --------------------
TRI=np.triu_indices(N,1)
SAME=FAMILIES[TRI[0]]==FAMILIES[TRI[1]]


def behavior(r,order):
    a=r['accuracy'];o=np.asarray(order,int);k=np.arange(N);pre=a[k,o];post=a[k+1,o];old=np.full(N,np.nan)
    for j in range(1,N):old[j]=a[j+1,o[:j]].mean()
    return dict(final=a[-1],pre=pre,post=post,old=old,pre_task=pre[np.argsort(o)],post_task=post[np.argsort(o)],forget=mean_finite(r['forgetting'][1:],1))


def behavior_selectivity(load,excess):
    v=[]
    for t in range(N):
        j=unique_extreme(load[t]);x=excess[t]
        if j>=0 and np.isfinite(x).all():v.append([x[j],x[np.arange(len(x))!=j].mean()])
    return mean_finite(np.asarray(v),0) if v else np.full(2,np.nan)


def heldout_structure(model,c,ref,device):
    W=arr(model.Wrec).astype(float);M=ref['M'];c.motifs=len(M);masks=np.divide(M,W[None],out=np.zeros_like(M),where=W[None]!=0)
    test=tensor_batch(ORDER,c.test_n,np.random.default_rng(c.seed+400),c,device)
    base,drop,null=test_motifs(model,c,device,W,masks,M,test,seed=c.seed+500)
    return dict(excess=dose_average(excess_by_dose(drop,null),c))


def organization(ref):
    out=[]
    for k in ('S','D'):
        v=np.asarray(ref[k],float)
        if not np.isfinite(v).all() or np.any(np.linalg.norm(v,axis=1)<=EPS):
            raise ValueError(f'Undefined {k} task-sharing cosine: at least one task has no valid loading. No tasks silently excluded or zero-imputed.')
        out.append(cosine(v,v))
    return np.stack(out)


def align_shuffle(refs,features):
    # Same alignment principles as Fig.1 and Fig.2, independently within Shuffle.
    for typ in ('S','D'):
        profiles=[r['S'] if typ=='S' else memberships(np.sum((f['features'][0,:,None]-r['cent'][None])**2,axis=-1),float(r['tau'])) for r,f in zip(refs,features)]
        z=[a/np.maximum(np.linalg.norm(a,axis=0,keepdims=True),EPS) for a in profiles]
        def match(i,j):
            sim=z[i].T@z[j];a,b=linear_sum_assignment(-sim);return b[np.argsort(a)],sim[a,b].mean()
        ref=int(np.argmax([np.mean([match(i,j)[1] for j in range(len(z))]) for i in range(len(z))]))
        for j,r in enumerate(refs):
            p=match(ref,j)[0] if j!=ref else np.arange(z[j].shape[1]);r[typ]=r[typ][:,p]
            if typ=='S':r['H']=r['H'][p];r['M']=r['M'][p]
            else:r['cent']=r['cent'][p];r['labels']=np.argsort(p)[r['labels']]
    return refs


def matrix_support(dep,formal):
    p=np.full(dep.shape[1:],np.nan)
    for ix in np.ndindex(p.shape):p[ix]=zero_p(dep[(slice(None),)+ix],formal)
    return (holm(p)<.05 if formal else np.ones_like(p,bool)) & (mean_finite(dep,0)>0)


def coupling_group(refs,effects,args,formal):
    assoc=np.stack([cross_association(r['S'],r['D']) for r in refs]);S,D=assoc.shape[1:]
    deps=np.stack([aggregate(x['epoch_excess'],r['epochs'],r['labels'],D).transpose(1,0,2) for r,x in zip(refs,effects)])
    def breadth(x,support=False):
        v=np.maximum(x,0)
        if support:v=np.where(matrix_support(x,formal)[None],v,0)
        return np.column_stack([effective(v,2).mean(1)/D,effective(v,1).mean(1)/S])
    obs=breadth(deps[:,:,:,0]);supported=breadth(deps[:,:,:,0],True);rng=np.random.default_rng(330199);null=[];supported_null=[]
    for j in range(args.mapping_shuffles):
        xx=[]
        for r,x in zip(refs,effects):
            lab=r['labels'].copy();ep=r['epochs']
            for ph in np.unique(ep[:,1]):
                ids=np.flatnonzero(ep[:,1]==ph);lab[ids]=rng.permutation(lab[ids])
            xx.append(aggregate(x['epoch_excess'][:,:,0],ep,lab,D).T)
        xx=np.stack(xx);null.append(breadth(xx));supported_null.append(breadth(xx,True))
    strength=np.array([assoc_strength(r['S'],r['D'],55000+i,args.association_shuffles)[1][2] for i,r in enumerate(refs)])
    pref=np.stack([preference_pairs(a,b)[0] for a,b in zip(assoc,deps)])
    return dict(association=assoc,dependency=deps,strength=strength,breadth=obs,breadth_null=np.mean(null,0),supported_breadth=supported,supported_breadth_null=np.mean(supported_null,0),preferred=pref)


def consistency(x):
    # Fixed reference excludes the paired model; shared references mean descriptive
    # scores are not independent. Conditional label-permutation sensitivity only.
    a,b=x;n=len(a);out=np.full((n,2,2),np.nan)
    for i in range(n):
        ref=a[np.arange(n)!=i].mean(0)
        for j in range(2):
            for g,v in enumerate((a,b)):
                u=rankdata(v[i,j]);w=rankdata(ref[j]);out[i,j,g]=paired_cos((u-u.mean())[None],(w-w.mean())[None])[0]
    return out


def consistency_permutation(x,args,formal):
    v=consistency(x);loss=mean_finite(v[:,:,1]-v[:,:,0],0);obs=np.r_[loss,loss[0]-loss[1]];rng=np.random.default_rng(19235);null=[]
    if formal:
        for _ in range(args.permutations):
            flip=rng.integers(0,2,x.shape[1]).astype(bool);z=x.copy();z[:,flip]=z[::-1,flip];y=consistency(z);l=mean_finite(y[:,:,1]-y[:,:,0],0);null.append(np.r_[l,l[0]-l[1]])
    p=np.full(3,np.nan)
    if null:
        a=np.asarray(null)
        for j in range(3):
            if np.isfinite(obs[j]) and np.isfinite(a[:,j]).all():p[j]=(1+np.sum(np.abs(a[:,j])>=abs(obs[j])))/(len(a)+1)
    return v,obs,p


def history_effect(sharing,orders,exposure,args,formal):
    # Whole-order permutation across independently randomized networks. Remove
    # task-pair/task identity and RNN mean. Do not treat 190 pairs as independent.
    n=len(orders);pos=np.argsort(orders,axis=1)+1;dist=np.abs(pos[:,TRI[0]]-pos[:,TRI[1]]).astype(float)
    central=(sharing.sum(-1)-np.diagonal(sharing,axis1=-2,axis2=-1))/(N-1)
    y=sharing[:,:,TRI[0],TRI[1]]
    def residual(a):return a-a.mean(0,keepdims=True)-a.mean(-1,keepdims=True)+a.mean((0,-1),keepdims=True)
    yr=residual(y);cr=residual(central)
    def calc(p):
        dd=np.abs(p[:,TRI[0]]-p[:,TRI[1]]).astype(float);dr=residual(dd);pr=residual(p.astype(float))
        return np.column_stack([paired_cos(dr,yr[:,j]) for j in range(2)]+[paired_cos(pr,cr[:,j]) for j in range(2)])
    v=calc(pos);v=np.column_stack([v,v[:,0]-v[:,1],v[:,2]-v[:,3]]);obs=mean_finite(v,0);p=np.full(6,np.nan);rng=np.random.default_rng(550077)
    if formal:
        z=[]
        for _ in range(args.permutations):
            a=calc(pos[rng.permutation(n)]);z.append(mean_finite(np.column_stack([a,a[:,0]-a[:,1],a[:,2]-a[:,3]]),0))
        z=np.asarray(z)
        for j in range(6):
            if np.isfinite(obs[j]) and np.isfinite(z[:,j]).all():p[j]=(1+np.sum(np.abs(z[:,j])>=abs(obs[j])))/(len(z)+1)
    loge=np.log1p(exposure);cov=np.stack([residual((pos[:,TRI[0]]+pos[:,TRI[1]])/2),residual((loge[:,TRI[0]]+loge[:,TRI[1]])/2),residual(np.abs(loge[:,TRI[0]]-loge[:,TRI[1]]))],-1)
    dr=residual(dist);adjusted=np.array([[partial_rank(dr[i],yr[i,j],cov[i]) for j in range(2)] for i in range(n)])
    curves=np.full((n,2,N-1),np.nan)
    for i in range(n):
        for k in range(1,N):curves[i,:,k-1]=mean_finite(yr[i][:,dist[i]==k],1)
    return dict(order_position=pos,distance=dist,history_r=v,history_p=p,history_effect=obs,exposure_adjusted_descriptive=adjusted,history_curves=curves)


def f_metrics(r):
    return np.array([two_way_rank(r['s_drift'],r['d_drift']),two_way_rank(r['s_motif_drift'],r['d_motif_drift']),*mean_finite(r['prior_similarity'][2:,1]-r['prior_similarity'][2:,0],0),*[mean_finite(mean_finite(r[k][2:],1)) for k in ('s_drift','d_drift','s_motif_drift','d_motif_drift')]])


def bars(ax,v,labels,title,ylabel):
    x=np.arange(len(labels));width=.32
    for g in range(2):
        a=v[g];loc=x+(g-.5)*width;ax.bar(loc,mean_finite(a,0),width=.29,color=COL[g],label=('Fixed','Shuffle')[g]);ax.errorbar(loc,mean_finite(a,0),yerr=sem(a),fmt='none',ecolor='#333333',capsize=3)
    for j in range(len(labels)):
        for a,b in zip(v[0,:,j],v[1,:,j]):
            if np.isfinite(a+b):ax.plot([x[j]-width/2,x[j]+width/2],[a,b],'o-',ms=2,lw=.6,alpha=.24,color='#555555')
    ax.axhline(0,color='#999999',ls=':',lw=.8);ax.set_xticks(x,labels);ax.set(title=title,ylabel=ylabel);ax.legend(frameon=False,fontsize=8)


def figures(refs,stages,orders,effects,exposures,args,behavior_auc=None,matched_org=None):
    n=len(orders[0]);formal=n==20 and not args.self_test;plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False});rows=[];stats={}
    def row(panel,label,a,p):rows.append(dict(panel=panel,contrast=label,n=int(np.isfinite(a).sum()),effect=float(mean_finite(a)),p=float(p),holm_p=np.nan))
    def tests(panel,name,v,labels,within=False):
        v=np.asarray(v);z=v[1]-v[0]
        for j,label in enumerate(labels):
            row(panel,name+': '+label+' | Shuffle − Fixed',z[:,j],zero_p(z[:,j],formal))
            if within:
                for g in range(2):row(panel,name+': '+label+' | '+('Fixed','Shuffle')[g]+' vs 0',v[g,:,j],zero_p(v[g,:,j],formal))
    def finish(fig,panel,title,note=''):
        fig.suptitle(f'{panel}  {title} | {n} paired RNNs'+(' | SYNTHETIC TEST' if args.self_test else ''),fontweight='bold')
        if note:fig.supxlabel(note,fontsize=8)
        fig.savefig(args.output_dir/f'Figure_5{panel}.png',dpi=120 if args.self_test else 300,facecolor='white');plt.close(fig)
    b=[[behavior(r,o) for r,o in zip(rr,oo)] for rr,oo in zip(stages,orders)];B={k:np.array([[r[k] for r in rr] for rr in b]) for k in b[0][0]};stats.update({'behavior_'+k:v for k,v in B.items()})
    fig,ax=plt.subplots(1,4,figsize=(19,4.8),layout='constrained')
    for j,k in enumerate(['final','pre_task','post_task']):
        for g in range(2):line(ax[j],np.arange(N),B[k][g],('Fixed','Shuffle')[g],COL[g])
        ax[j].set_xticks(np.arange(N),TASKS,rotation=90,fontsize=7);ax[j].set(title=['Final accuracy','Pre-learning accuracy','Post-learning accuracy'][j],ylabel='Accuracy',ylim=(-.03,1.03));ax[j].legend(frameon=False,fontsize=8)
    for g in range(2):line(ax[3],np.arange(1,N+1),B['old'][g],('Fixed','Shuffle')[g],COL[g])
    ax[3].set(title='Previously learned tasks',xlabel='Learning stage',ylabel='Accuracy',ylim=(0,1.03));ax[3].legend(frameon=False,fontsize=8)
    tests('A','Behavior',np.stack([mean_finite(B[k],2) for k in ('final','pre','post','old','forget')],-1),['Final accuracy','Pre-learning accuracy','Post-learning accuracy','Old-task accuracy','Signed forgetting']);finish(fig,'A','Learning history and behavior','Task-aligned first three panels; stage-aligned retention. All tasks included.')
    org=np.array([[organization(r) for r in rr] for rr in refs]);stats['sharing']=org;vec=org[...,TRI[0],TRI[1]];cv,ce,cp=consistency_permutation(vec,args,formal);stats.update(reference_consistency=cv,reference_consistency_effect=ce,reference_consistency_p=cp)
    for j,panel in enumerate('BC'):
        x=org[:,:,j];m=x.mean(1);diff=m[1]-m[0];lim=max(np.max(np.abs(diff)),1e-4);fig,ax=plt.subplots(1,6 if j==0 and behavior_auc is not None else 5,figsize=(27 if j==0 and behavior_auc is not None else 23,5.1),layout='constrained')
        for k,z in enumerate((m[0],m[1],diff)):
            im=ax[k].imshow(z,vmin=-lim if k==2 else 0,vmax=lim if k==2 else 1,cmap='RdBu_r' if k==2 else 'viridis');ax[k].set_xticks(range(N),TASKS,rotation=90,fontsize=7);ax[k].set_yticks(range(N),TASKS,fontsize=7);ax[k].set_title(('Fixed','Shuffle','Shuffle − Fixed')[k]);fig.colorbar(im,ax=ax[k],shrink=.65)
        y=vec[:,:,j];v=np.stack([y[:,:,SAME].mean(2),y[:,:,~SAME].mean(2)],-1);bars(ax[3],v,['Within family','Between family'],'Task-family sharing','Cosine similarity');tests(panel,'Family sharing',np.concatenate([v,(v[:,:,0]-v[:,:,1])[:,:,None]],-1),['Within','Between','Within minus between'])
        bars(ax[4],cv[:,j,:].T[:,:,None],['Reference'],'Cross-curriculum consistency','Rank correlation');row(panel,'Consistency loss (conditional label permutation)',cv[:,j,1]-cv[:,j,0],cp[j])
        if j==0 and behavior_auc is not None:
            a=behavior_auc[:,:,0]-behavior_auc[:,:,1];bars(ax[5],a[:,:,None],['Preferred − other'],'Behavioral selectivity','Excess accuracy-drop AUC (pp)');tests('B','Structural behavioral selectivity',a[:,:,None],['Preferred minus other'],True);stats['structural_behavior_auc']=behavior_auc
        finish(fig,panel,('Structural' if j==0 else 'Dynamical')+' organization','Independent common ranks; reference excludes paired model. Conditional permutation of derived matrices.')
    row('C','Structural minus dynamical consistency loss (conditional label permutation)',(cv[:,0,1]-cv[:,0,0])-(cv[:,1,1]-cv[:,1,0]),cp[2])
    if matched_org is not None:
        mv,me,mp=consistency_permutation(matched_org[...,TRI[0],TRI[1]],args,formal);stats.update(matched_rank_sharing=matched_org,matched_rank_consistency=mv,matched_rank_effect=me,matched_rank_p=mp)
        # Separate sensitivity family, not mixed with primary tests.
        for j,label in enumerate(('S','D')):row('Sensitivity',label+' matched-rank consistency loss',mv[:,j,1]-mv[:,j,0],mp[j])
        row('Sensitivity','S minus D matched-rank consistency loss',(mv[:,0,1]-mv[:,0,0])-(mv[:,1,1]-mv[:,1,0]),mp[2])

    cou=[coupling_group(r,e,args,formal) for r,e in zip(refs,effects)]
    for g,r in enumerate(cou):stats.update({('fixed_' if g==0 else 'shuffle_')+k:v for k,v in r.items()})
    strength=np.array([r['strength'] for r in cou])[:,:,None];br=np.array([r['breadth'] for r in cou]);bn=np.array([r['breadth_null'] for r in cou]);pr=np.array([r['preferred'] for r in cou]);pd=pr[:,:,:,0]-pr[:,:,:,1]
    fig,ax=plt.subplots(1,3,figsize=(14,4.5),layout='constrained');bars(ax[0],strength,['S–D'],'Association excess','Observed − shuffled |rho|');bars(ax[1],br,['D per S','S per D'],'Distributed dependency','Effective fraction of motifs');bars(ax[2],pd,['Trajectory','Velocity'],'Perturbation selectivity','Preferred − other excess AUC');finish(fig,'D','Structure–dynamics coupling','Original motif perturbations; own norm-matched random controls. Breadth uses positive effects; Fig.3 support-filtered version saved separately.')
    tests('D','Association',strength,['Association excess'],True);tests('D','Breadth',br,['D per S','S per D']);tests('D','Breadth vs phase shuffle',br-bn,['D per S','S per D'],True);tests('D','Perturbation',pd,['Trajectory','Velocity'],True)
    he=history_effect(org[1],np.asarray(orders[1]),exposures,args,formal);stats.update(he);fig,ax=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    for j in range(2):line(ax[j],np.arange(1,N),he['history_curves'][:,j],color=COL[j]);ax[j].axhline(0,ls=':',color='#999999');ax[j].set(title=('Structural','Dynamical')[j]+' sharing',xlabel='Learning distance',ylabel='Pair- and RNN-centered sharing')
    v=he['history_r'];xx=np.arange(4);ax[2].bar(xx,mean_finite(v[:,:4],0),color=[COL[0],COL[1],COL[0],COL[1]]);ax[2].errorbar(xx,mean_finite(v[:,:4],0),yerr=sem(v[:,:4]),fmt='none',ecolor='#333333',capsize=3)
    for j in xx:ax[2].scatter(np.full(n,j)+np.linspace(-.10,.10,n),v[:,j],s=12,color='#666666',alpha=.6)
    ax[2].axhline(0,ls=':',color='#999999');ax[2].set_xticks(xx,['S distance','D distance','S position','D position'],rotation=15);ax[2].set(title='Learning-history associations',ylabel='Residual correlation');finish(fig,'E','Learning history and motif sharing','Shuffle group only; task-pair/task and RNN effects removed. Whole-order permutation. Replay exposure remains part of curriculum effect.')
    for j,label in enumerate(['S learning distance','D learning distance','S learning position vs centrality','D learning position vs centrality','S minus D distance effect','S minus D position effect']):row('E',label+' (whole-order permutation)',v[:,j],he['history_p'][j])
    fm=np.array([[f_metrics(r) for r in rr] for rr in stages]);stats['stage_metrics']=fm;fig,ax=plt.subplots(1,3,figsize=(15,4.6),layout='constrained');bars(ax[0],fm[:,:,:2],['Profile','Loading'],'S–D co-drift','Partial rank r');bars(ax[1],fm[:,:,2:4],['Structural','Dynamical'],'New-task profile change','Post − pre prior-task cosine');bars(ax[2],fm[:,:,4:],['S profile','D profile','S loading','D loading'],'Old-task drift','Drift magnitude');finish(fig,'F','Learning dynamics across curricula','Equal stage weighting for drift; task/stage adjusted co-drift. S/D feature metrics not directly compared.')
    tests('F','Co-drift',fm[:,:,:2],['Profile','Loading'],True);tests('F','Prior-task resemblance',fm[:,:,2:4],['Structural','Dynamical'],True);tests('F','Old-task drift',fm[:,:,4:],['S profile','D profile','S loading','D loading'])
    for panel in list('ABCDEF')+['Sensitivity']:
        ids=[j for j,r in enumerate(rows) if r['panel']==panel];q=holm([rows[j]['p'] for j in ids])
        for j,v in zip(ids,q):rows[j]['holm_p']=float(v)
    stats.update(orders=np.asarray(orders),shuffle_exposure=exposures,task_names=np.asarray(TASKS),rank_s=np.array([len(rr[0]['M']) for rr in refs]),rank_d=np.array([len(rr[0]['cent']) for rr in refs]))
    save_npz(args.output_dir/'Figure_5_group_results.npz',**stats)
    with (args.output_dir/'Figure_5_statistics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['panel','contrast','n','effect','p','holm_p']);w.writeheader();w.writerows(rows)
    with (args.output_dir/'Figure_5_history_pairs.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['RNN','Task1','Task2','LearningDistance','S_sharing','D_sharing','Task1_exposure','Task2_exposure'])
        for i in range(n):
            for j,(a,b) in enumerate(zip(*TRI)):w.writerow([i+1,TASKS[a],TASKS[b],he['distance'][i,j],org[1,i,0,a,b],org[1,i,1,a,b],exposures[i,a],exposures[i,b]])
    for r in rows:print(r,flush=True)


# -------------------- Replication-focused presentation --------------------
def replication_figures(output_dir, self_test=False):
    """Read the existing group NPZ only. No training, fitting or simulation.

    A post-hoc, replication-focused display, not a new independent replication
    analysis. The original A-F figures, all tests and all effect sizes are kept.
    No claim of equivalence is made from a non-significant paired difference.
    """
    import shutil
    output_dir=Path(output_dir)
    source=output_dir/'Figure_5_group_results.npz'
    if not source.is_file():
        raise FileNotFoundError(f'Missing {source}. Run the original analysis first (without --replot-only).')
    g=load_npz(source)
    required=['orders','task_names','rank_s','rank_d','sharing','matched_rank_sharing',
              'behavior_final','behavior_post_task','behavior_old','structural_behavior_auc',
              'fixed_strength','shuffle_strength','fixed_breadth','shuffle_breadth','stage_metrics']
    missing=[k for k in required if k not in g]
    if missing:raise ValueError(f'Incomplete original group results: {missing}. No data imputed.')
    if list(g['task_names'])!=TASKS:raise ValueError('Task identity mismatch')
    n=g['orders'].shape[1];formal=n==20 and not self_test
    if g['orders'].shape!=(2,n,N) or not np.all(np.sort(g['orders'],axis=-1)==np.arange(N)):
        raise ValueError('Invalid task orders')
    for k in ('sharing','matched_rank_sharing'):
        if g[k].shape!=(2,n,2,N,N) or not np.isfinite(g[k]).all():raise ValueError(f'Invalid {k}')
    if g['stage_metrics'].shape!=(2,n,8) or g['structural_behavior_auc'].shape!=(2,n,2):raise ValueError('Invalid stage/behavior arrays')
    dest=output_dir/'replication_focused';dest.mkdir(exist_ok=True)
    supplement=dest/'Supplementary';supplement.mkdir(exist_ok=True)
    # Preserve every previous panel, including negative and discordant findings.
    for letter in 'ABCDEF':
        p=output_dir/f'Figure_5{letter}.png'
        if p.is_file():shutil.copy2(p,supplement/f'Original_Figure_5{letter}.png')
    for name in ('Figure_5_statistics.csv','Figure_5_history_pairs.csv','shuffle_rank_validation.npz'):
        p=output_dir/name
        if p.is_file():shutil.copy2(p,supplement/name)
    plt.switch_backend('Agg');plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    rows=[];tests_by_key={}
    groups=['Fixed','Shuffle']
    def add_test(panel,key,values,labels,within=True):
        values=np.asarray(values,float)
        if values.shape!=(2,n,len(labels)):raise ValueError(f'Invalid shape: {key}: {values.shape}')
        for j,label in enumerate(labels):
            contrasts=[('Shuffle - Fixed',values[1,:,j]-values[0,:,j])]
            if within:contrasts += [(groups[i]+' vs 0',values[i,:,j]) for i in range(2)]
            for contrast,a in contrasts:
                row=dict(panel=panel,metric=key,component=label,contrast=contrast,n=int(np.isfinite(a).sum()),effect=float(mean_finite(a)),p=zero_p(a,formal),holm_p=np.nan)
                rows.append(row);tests_by_key[(key,label,contrast)]=row
    def family_values(m,j):
        v=m[:,:,j,TRI[0],TRI[1]]
        return np.stack([v[:,:,SAME].mean(2),v[:,:,~SAME].mean(2)],-1)
    sf=family_values(g['sharing'],0)
    df=family_values(g['matched_rank_sharing'],1)
    sdiff=(sf[:,:,0]-sf[:,:,1])[:,:,None]
    ddiff=(df[:,:,0]-df[:,:,1])[:,:,None]
    sel=(g['structural_behavior_auc'][:,:,0]-g['structural_behavior_auc'][:,:,1])[:,:,None]
    strength=np.stack([g['fixed_strength'],g['shuffle_strength']])[:,:,None]
    breadth=np.stack([g['fixed_breadth'],g['shuffle_breadth']])
    fm=g['stage_metrics']
    add_test('A','Accuracy',np.stack([mean_finite(g[k],2) for k in ('behavior_final','behavior_post_task','behavior_old')],-1),['Final','Post-learning','Old tasks'],False)
    add_test('B','Structural family contrast',sdiff,['Within - between'])
    add_test('B','Behavioral selectivity',sel,['Preferred - other'])
    add_test('C','Matched-rank D family contrast',ddiff,['Within - between'])
    add_test('D','Association excess',strength,['S-D'])
    add_test('D','Breadth',breadth,['D per S','S per D'],False)
    add_test('E','Profile co-drift',fm[:,:,:1],['S-D'])
    add_test('E','D prior-task resemblance change',fm[:,:,3:4],['Post - pre'])
    add_test('F','Old-task profile drift',fm[:,:,4:6],['Structural','Dynamical'],False)
    # All within-group tests and all paired-difference tests are corrected in
    # separate families across the whole focused display (not panel-by-panel).
    for within in (True,False):
        ix=[i for i,r in enumerate(rows) if (r['contrast']!='Shuffle - Fixed')==within]
        for i,q in zip(ix,holm([rows[i]['p'] for i in ix])):rows[i]['holm_p']=float(q)
    def fmt(q):return 'NA' if not np.isfinite(q) else f'{q:.2g}'
    def paired_panel(ax,v,labels,title,ylabel,key=None,ylim=None):
        bars(ax,v,labels,title,ylabel)
        if ylim is not None:ax.set_ylim(*ylim)
        # Show actual within-group signed-rank tests, not an equality claim.
        if key is not None:
            for j,label in enumerate(labels):
                for i,group in enumerate(groups):
                    q=tests_by_key[(key,label,group+' vs 0')]['holm_p']
                    if np.isfinite(q):
                        a=v[i,:,j];finite=a[np.isfinite(a)]
                        if len(finite):
                            high=max(0,float(finite.max()));low=min(0,float(finite.min()))
                            y=high if mean_finite(a)>=0 else low
                            ax.annotate('*' if q<.05 else 'ns',(j+(i-.5)*.32,y),xytext=(0,6 if mean_finite(a)>=0 else -10),textcoords='offset points',ha='center',va='center',fontsize=10,color=COL[i],clip_on=False)
            ax.margins(y=.23)
        ax.legend(frameon=False,fontsize=8,loc='best')
    def finish(fig,letter,title,note=''):
        fig.suptitle(f'{letter}  {title} | n={n} paired RNNs'+(' | SYNTHETIC TEST' if self_test else ''),fontweight='bold')
        if note:fig.supxlabel(note,fontsize=8)
        fig.savefig(dest/f'Figure_5{letter}.png',dpi=120 if self_test else 300,facecolor='white');plt.close(fig)
    stars='Stars: within-curriculum vs zero, Holm q < 0.05; ns: not significant. Paired differences in CSV.'
    # A: acquisition/retention, with all 20 tasks. Original pre-learning panel is preserved in supplement.
    fig,ax=plt.subplots(1,3,figsize=(14.8,4.6),layout='constrained')
    for j,k in enumerate(('behavior_final','behavior_post_task','behavior_old')):
        x=np.arange(1,N+1)
        for i in range(2):line(ax[j],x,g[k][i],groups[i],COL[i])
        ax[j].set(title=['Final accuracy','Post-learning accuracy','Previously learned tasks'][j],ylabel='Accuracy',ylim=(0,1.04),xlim=(.5,N+.5))
        if j<2:ax[j].set_xticks(x,TASKS,rotation=90,fontsize=8)
        else:ax[j].set(xticks=[1,5,10,15,20],xlabel='Learning stage')
        ax[j].legend(frameon=False,fontsize=8,loc='lower right')
    finish(fig,'A','Task acquisition and retention','Task-aligned accuracy and stage-aligned retention; all tasks. No equivalence test.')
    # B: common structural specialization, rather than exact matrix reproducibility.
    fig,ax=plt.subplots(1,3,figsize=(12.5,4.4),layout='constrained')
    paired_panel(ax[0],sf,['Within family','Between family'],'Task-family sharing','Cosine similarity',ylim=(0,1.05))
    paired_panel(ax[1],sdiff,['Within - between'],'Family selectivity','Excess sharing','Structural family contrast')
    paired_panel(ax[2],sel,['Preferred - other'],'Behavioral selectivity','Excess accuracy-drop AUC (pp)','Behavioral selectivity')
    finish(fig,'B','Structural task specialization',stars)
    # C: use saved rank-matched loadings to avoid comparing different K. Keep
    # both within- and between-family levels visible; high similarity alone
    # is not evidence of preserved dynamical differentiation.
    fig,ax=plt.subplots(1,2,figsize=(9.5,4.4),layout='constrained')
    paired_panel(ax[0],df,['Within family','Between family'],'Task-family sharing','Cosine similarity',ylim=(0,1.05))
    paired_panel(ax[1],ddiff,['Within - between'],'Family selectivity','Excess sharing','Matched-rank D family contrast')
    finish(fig,'C',f'Dynamical sharing at matched rank (K={int(g["rank_d"][0])})',stars+' Independent-rank maps are retained in Supplementary.')
    # D: separate statistical association and distribution breadth; do not
    # describe these as preservation of perturbation specificity.
    fig,ax=plt.subplots(1,2,figsize=(9.5,4.4),layout='constrained')
    paired_panel(ax[0],strength,['S-D'],'Association excess','Observed - shuffled mean |rho|','Association excess')
    paired_panel(ax[1],breadth,['D per S','S per D'],'Distributed dependency','Effective fraction of motifs',ylim=(0,1.07))
    finish(fig,'D','Structural-dynamical coupling',stars+' Original perturbation-selectivity comparison is in Supplementary.')
    # E: focus on the original profile-level co-drift and dynamical differentiation.
    fig,ax=plt.subplots(1,2,figsize=(9.5,4.4),layout='constrained')
    paired_panel(ax[0],fm[:,:,:1],['S-D'],'Profile co-drift','Within-RNN partial rank r','Profile co-drift')
    paired_panel(ax[1],fm[:,:,3:4],['Post - pre'],'New-task dynamical change','Prior-task cosine change','D prior-task resemblance change')
    finish(fig,'E','Learning-related profile changes',stars+' Structural prior-task change and loading co-drift retained in Supplementary.')
    # F: actual old-task profile drifts, not cross-space equality or a new metric.
    fig,ax=plt.subplots(1,2,figsize=(9.5,4.4),layout='constrained')
    paired_panel(ax[0],fm[:,:,4:5],['Structural'],'Structural profile drift','1 - cosine similarity',ylim=(0,1))
    paired_panel(ax[1],fm[:,:,5:6],['Dynamical'],'Dynamical profile drift','1 - cosine similarity',ylim=(0,1))
    finish(fig,'F','Old-task profile preservation','Same scale for display only; different feature spaces. No direct S-D magnitude test. Paired differences in CSV.')
    # Supplement: full rank-matched organization matrices for both types and
    # independent-vs-matched ranks. Keep differences visible rather than hiding them.
    for j,typ in enumerate(('Structural','Dynamical')):
        fig,ax=plt.subplots(2,3,figsize=(13.5,9),layout='constrained')
        for rowi,key in enumerate(('sharing','matched_rank_sharing')):
            m=g[key][:,:,j].mean(1);delta=m[1]-m[0];lim=max(float(np.abs(delta).max()),1e-4)
            for col,z in enumerate((m[0],m[1],delta)):
                aa=ax[rowi,col];im=aa.imshow(z,vmin=-lim if col==2 else 0,vmax=lim if col==2 else 1,cmap='RdBu_r' if col==2 else 'viridis',interpolation='nearest')
                aa.set_xticks(range(N),TASKS,rotation=90,fontsize=7);aa.set_yticks(range(N),TASKS,fontsize=7)
                aa.set_title(('Independent ranks' if rowi==0 else 'Matched rank')+' | '+('Fixed','Shuffle','Shuffle - Fixed')[col],fontsize=10);fig.colorbar(im,ax=aa,shrink=.7)
        fig.suptitle(typ+' sharing: rank sensitivity',fontweight='bold');fig.savefig(supplement/f'{typ}_rank_sensitivity.png',dpi=120 if self_test else 250,facecolor='white');plt.close(fig)
    # Explicit rank report plus diagnostics computed from existing sharing arrays.
    with (dest/'Figure_5_replication_statistics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['panel','metric','component','contrast','n','effect','p','holm_p']);w.writeheader();w.writerows(rows)
    with (supplement/'Figure_5_rank_and_sharing_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['Type','Rank_condition','Group','K','Mean_within','Mean_between','Mean_within_minus_between','Mean_offdiagonal_SD'])
        for j,typ in enumerate(('S','D')):
            ranks=g['rank_s' if j==0 else 'rank_d']
            for key in ('sharing','matched_rank_sharing'):
                v=family_values(g[key],j);sd=g[key][:,:,j,TRI[0],TRI[1]].std(-1)
                for i,group in enumerate(groups):w.writerow([typ,key,group,int(ranks[i] if key=='sharing' else ranks[0]),*mean_finite(v[i],0),mean_finite(v[i,:,0]-v[i,:,1]),mean_finite(sd[i])])
    (dest/'README.txt').write_text('Replication-focused, post-hoc figure selection; not a new independent replication.\nOriginal group NPZ and all original figures/statistics are unchanged.\nA: original 5A without pre-learning accuracy. B: original structural family and behavioral selectivity. C: saved matched-rank dynamical family sharing. D: original association excess and breadth. E: original 5F profile co-drift and dynamical prior-task change. F: original 5F raw-profile drifts.\nOriginal 5C/5D perturbation specificity, 5E learning-distance results, and 5F structural prior-task change and loading drift are retained in Supplementary. They must be considered when interpreting generalization; similar behavior or positive within-group tests do not establish equivalence.\nHolm correction separately across displayed within-group and paired-difference tests. Missing tests are NA. Rank diagnostics and matched-rank matrices are supplementary.\n',encoding='utf-8')
    print(f'Replication-focused figures: {dest}',flush=True)


# -------------------- Balanced replication and curriculum analysis --------------------
def balanced_figures(output_dir, self_test=False, permutations=1999):
    """Replot existing results and test order effects without training/simulation.
    This is a post-hoc display and additional analysis of the existing paired cohort.
    Original independent-rank results and previous figures remain untouched.
    """
    import shutil
    from types import SimpleNamespace
    output_dir=Path(output_dir); source=output_dir/'Figure_5_group_results.npz'
    if not source.is_file():raise FileNotFoundError(f'Missing {source}; run original analysis first.')
    g=load_npz(source)
    required=['orders','task_names','rank_s','rank_d','sharing','matched_rank_sharing',
              'behavior_final','behavior_pre_task','behavior_post_task','behavior_old',
              'structural_behavior_auc','fixed_strength','shuffle_strength','fixed_breadth','shuffle_breadth',
              'fixed_preferred','shuffle_preferred','stage_metrics','shuffle_exposure']
    missing=[k for k in required if k not in g]
    if missing:raise ValueError(f'Incomplete original group NPZ: {missing}. No missing results imputed.')
    if list(g['task_names'])!=TASKS:raise ValueError('Task identity mismatch')
    orders=np.asarray(g['orders'],int);n=orders.shape[1];formal=n==20 and not self_test
    if orders.shape!=(2,n,N) or not np.all(np.sort(orders,axis=-1)==np.arange(N)) or not np.all(orders[0]==np.arange(N)):
        raise ValueError('Invalid paired curriculum orders')
    if len(np.unique(orders[1],axis=0))!=n:raise ValueError('Shuffle curricula must be unique across RNNs')
    for k in ('sharing','matched_rank_sharing'):
        if g[k].shape!=(2,n,2,N,N) or not np.isfinite(g[k]).all():raise ValueError(f'Invalid {k}')
    for k in ('behavior_final','behavior_pre_task','behavior_post_task','behavior_old'):
        if g[k].shape!=(2,n,N):raise ValueError(f'Invalid {k}')
    if g['stage_metrics'].shape!=(2,n,8) or g['structural_behavior_auc'].shape!=(2,n,2):raise ValueError('Invalid stage/behavior arrays')
    if g['shuffle_exposure'].shape!=(n,N):raise ValueError('Invalid exposure array')
    if any(g[k].shape!=(n,2,2) for k in ('fixed_preferred','shuffle_preferred')):raise ValueError('Invalid perturbation preference arrays')
    dest=output_dir/'balanced_learning_history';dest.mkdir(exist_ok=True)
    supplement=dest/'Supplementary';supplement.mkdir(exist_ok=True)
    for letter in 'ABCDEF':
        p=output_dir/f'Figure_5{letter}.png'
        if p.is_file():shutil.copy2(p,supplement/f'Original_Figure_5{letter}.png')
    for name in ('Figure_5_statistics.csv','Figure_5_history_pairs.csv','shuffle_rank_validation.npz'):
        p=output_dir/name
        if p.is_file():shutil.copy2(p,supplement/name)
    # Keep complete original outputs, plus a rank-sensitivity visualization in this folder.
    plt.switch_backend('Agg');plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    rows=[];lookup={};groups=('Fixed','Shuffle')
    def record(panel,metric,component,contrast,a,p,family,method):
        a=np.asarray(a,float);r=dict(panel=panel,metric=metric,component=component,contrast=contrast,n=int(np.isfinite(a).sum()),effect=float(mean_finite(a)),p=float(p),holm_p=np.nan,family=family,method=method)
        rows.append(r);lookup[(metric,component,contrast)]=r
    def tests(panel,key,v,labels,within=False):
        v=np.asarray(v,float)
        if v.shape!=(2,n,len(labels)):raise ValueError(f'{key}: unexpected shape {v.shape}')
        for j,label in enumerate(labels):
            a=v[1,:,j]-v[0,:,j];record(panel,key,label,'Shuffle - Fixed',a,zero_p(a,formal),'paired','paired Wilcoxon')
            if within:
                for i in range(2):
                    a=v[i,:,j];record(panel,key,label,groups[i]+' vs 0',a,zero_p(a,formal),'within','Wilcoxon vs zero')
    def fam(m,j):
        v=m[:,:,j,TRI[0],TRI[1]]
        return np.stack([v[:,:,SAME].mean(2),v[:,:,~SAME].mean(2)],-1)
    # B uses original independently selected S; C holds D rank fixed. Both rank
    # conditions are reported in the supplementary plots and CSV.
    sf=fam(g['sharing'],0);df=fam(g['matched_rank_sharing'],1)
    sd=(sf[:,:,0]-sf[:,:,1])[:,:,None];dd=(df[:,:,0]-df[:,:,1])[:,:,None]
    sel=np.diff(g['structural_behavior_auc'],axis=-1)*-1
    strength=np.stack([g['fixed_strength'],g['shuffle_strength']])[:,:,None]
    breadth=np.stack([g['fixed_breadth'],g['shuffle_breadth']]);pr=np.stack([g['fixed_preferred'],g['shuffle_preferred']]);pd=pr[...,0]-pr[...,1]
    fm=g['stage_metrics'];pre_task=g['behavior_pre_task'];pre_stage=np.take_along_axis(pre_task,orders,axis=-1)
    tests('A','Accuracy',np.stack([mean_finite(g[k],2) for k in ('behavior_final','behavior_post_task','behavior_old')],-1),['Final','Post-learning','Old tasks'])
    tests('B','Structural sharing',sf,['Within','Between']);tests('B','S family selectivity',sd,['Within - between'],True);tests('B','Behavioral selectivity',sel,['Preferred - other'],True)
    tests('C','Matched D sharing',df,['Within','Between']);tests('C','D family selectivity',dd,['Within - between'],True)
    tests('D','Association excess',strength,['S-D'],True);tests('D','Breadth',breadth,['D per S','S per D']);tests('D','Perturbation selectivity',pd,['Trajectory','Velocity'],True)
    tests('E','Pre-learning accuracy',mean_finite(pre_task,2)[:,:,None],['All tasks'])
    tests('F','Profile co-drift',fm[:,:,:1],['S-D'],True);tests('F','New-task profile change',fm[:,:,2:4],['Structural','Dynamical'],True)
    tests('F','Old-task profile drift',fm[:,:,4:6],['Structural','Dynamical'])
    # Order-specific inference: use random-order RNNs only. Task (pair) and RNN
    # fixed effects removed; permute complete curricula across RNNs, not pairs.
    # Matched ranks avoid a degenerate soft-loading distribution driving the test.
    hp=SimpleNamespace(permutations=permutations)
    he=history_effect(g['matched_rank_sharing'][1],orders[1],g['shuffle_exposure'],hp,formal)
    pos=np.argsort(orders[1],axis=1)+1
    def center2(a):return a-a.mean(0,keepdims=True)-a.mean(-1,keepdims=True)+a.mean((0,-1),keepdims=True)
    outcomes=np.stack([g[k][1] for k in ('behavior_pre_task','behavior_post_task','behavior_final')],axis=1)
    if not np.isfinite(outcomes).all():raise ValueError('Nonfinite behavioral outcomes; cannot run order permutation.')
    by=np.stack([center2(outcomes[:,j]) for j in range(3)],axis=1)
    def calc_behavior(p):
        x=center2(p.astype(float));return np.column_stack([paired_cos(x,by[:,j]) for j in range(3)])
    br=calc_behavior(pos);obs=mean_finite(br,0);bp=np.full(3,np.nan);rng=np.random.default_rng(550079)
    if formal:
        null=np.array([mean_finite(calc_behavior(pos[rng.permutation(n)]),0) for _ in range(permutations)])
        for j in range(3):
            if np.isfinite(obs[j]) and np.isfinite(null[:,j]).all():bp[j]=(1+np.sum(np.abs(null[:,j])>=abs(obs[j])))/(len(null)+1)
    blabels=['Pre','Post','Final'];hlabels=['S distance','D distance','S position','D position','S - D distance','S - D position']
    for j,k in enumerate(blabels):record('E','Learning position vs accuracy',k,'Shuffle order permutation',br[:,j],bp[j],'history','whole-order permutation; task and RNN centered')
    for j,k in enumerate(hlabels):record('E','Matched-rank sharing history',k,'Shuffle order permutation',he['history_r'][:,j],he['history_p'][j],'history','whole-order permutation; task/pair and RNN centered')
    for family in ('within','paired','history'):
        ix=[i for i,r in enumerate(rows) if r['family']==family]
        for i,q in zip(ix,holm([rows[i]['p'] for i in ix])):rows[i]['holm_p']=float(q)
    def qval(key,label,contrast):return lookup[(key,label,contrast)]['holm_p']
    def qtext(q):return 'NA' if not np.isfinite(q) else ('q<0.001' if q<.001 else f'q={q:.3f}')
    def sig(q):return 'NA' if not np.isfinite(q) else ('***' if q<.001 else '**' if q<.01 else '*' if q<.05 else 'ns')
    def finish(fig,letter,title,note=''):
        fig.suptitle(f'{letter}  {title} | n={n} paired RNNs'+(' | SYNTHETIC TEST' if self_test else ''),fontweight='bold',fontsize=14)
        if note:fig.supxlabel(note,fontsize=8)
        fig.savefig(dest/f'Figure_5{letter}.png',dpi=120 if self_test else 300,facecolor='white');plt.close(fig)
    def paired(ax,v,labels,title,ylabel,key,within=False,ylim=None,between=True):
        bars(ax,v,labels,title,ylabel)
        # Separate within-group stars from paired between-curriculum brackets.
        finite=v[np.isfinite(v)];lo=min(0,float(finite.min())) if finite.size else 0.;hi=max(0,float(finite.max())) if finite.size else 1.
        span=max(hi-lo,1e-6);low=lo-.14*span;high=hi+.28*span
        if within:
            for j,label in enumerate(labels):
                for i,group in enumerate(groups):
                    a=v[i,:,j];a=a[np.isfinite(a)]
                    if not len(a):continue
                    y=float(a.max())+.035*span if a.mean()>=0 else float(a.min())-.035*span
                    ax.text(j+(i-.5)*.32,y,sig(qval(key,label,group+' vs 0')),color=COL[i],ha='center',va='bottom' if a.mean()>=0 else 'top',fontsize=9)
        if between:
            for j,label in enumerate(labels):
                a=v[:,:,j];a=a[np.isfinite(a)];y=max(0,float(a.max()))+.12*span if a.size else hi+.12*span
                ax.plot([j-.16,j-.16,j+.16,j+.16],[y-.025*span,y,y,y-.025*span],color='#333333',lw=.8)
                ax.text(j,y+.02*span,sig(qval(key,label,'Shuffle - Fixed')),ha='center',va='bottom',fontsize=9)
        if ylim is not None:low=min(low,ylim[0]) if lo<0 else ylim[0];high=max(high,ylim[1])
        elif lo>=0:low=0
        ax.set_ylim(low,high);ax.legend(frameon=False,fontsize=8,loc='best')
    def task_ticks(ax):ax.set_xticks(np.arange(1,N+1),TASKS,rotation=90,fontsize=8)
    def stage_ticks(ax):ax.set(xticks=[1,5,10,15,20],xlabel='Learning stage',xlim=(.5,N+.5))
    def map_tasks(ax,z,title,vmin=0,vmax=1,cmap='viridis'):
        im=ax.imshow(z,vmin=vmin,vmax=vmax,cmap=cmap,interpolation='nearest',aspect='equal')
        ax.set_xticks(range(N),TASKS,rotation=90,fontsize=7);ax.set_yticks(range(N),TASKS,fontsize=7);ax.set_title(title)
        for cut in np.cumsum([3,3,5,5,4])[:-1]:
            ax.axhline(cut-.5,color='white',lw=.5,alpha=.6);ax.axvline(cut-.5,color='white',lw=.5,alpha=.6)
        return im
    note='Colored stars: within curriculum vs zero; black brackets: paired Shuffle vs Fixed. Holm corrected; ns = not significant.'
    # A: behavior and preservation, task-aligned and stage-aligned curves.
    fig,ax=plt.subplots(1,3,figsize=(15,4.8),layout='constrained');x=np.arange(1,N+1)
    for j,k in enumerate(('behavior_final','behavior_post_task','behavior_old')):
        for i in range(2):line(ax[j],x,g[k][i],groups[i],COL[i])
        ax[j].set(title=('Final accuracy','Post-learning accuracy','Old-task retention')[j],ylabel='Accuracy',ylim=(0,1.04),xlim=(.5,N+.5));ax[j].legend(frameon=False,fontsize=8,loc='lower right')
        if j<2:task_ticks(ax[j])
        else:stage_ticks(ax[j])
        ax[j].text(.03,.10,'Paired '+qtext(qval('Accuracy',('Final','Post-learning','Old tasks')[j],'Shuffle - Fixed')),transform=ax[j].transAxes,fontsize=9)
    finish(fig,'A','Task acquisition and retention','Task-aligned accuracy; stage-aligned retention. Mean ± SEM. No equivalence test.')
    # B/C: actual 20 x 20 matrices and family-level tests; no visual saturation trick.
    fig,ax=plt.subplots(1,4,figsize=(17,5.1),gridspec_kw={'width_ratios':[1.2,1.2,1,1]},layout='constrained')
    for i in range(2):im=map_tasks(ax[i],g['sharing'][i,:,0].mean(0),f'{groups[i]} (K={int(g["rank_s"][i])})')
    fig.colorbar(im,ax=ax[:2],shrink=.64,label='Cosine similarity')
    paired(ax[2],sd,['Within - between'],'Family selectivity','Excess sharing','S family selectivity',True)
    paired(ax[3],sel,['Preferred - other'],'Behavioral selectivity','Excess accuracy-drop AUC (pp)','Behavioral selectivity',True)
    finish(fig,'B','Structural task specialization',note+' Independent S ranks.')
    fig,ax=plt.subplots(1,4,figsize=(17,5.1),gridspec_kw={'width_ratios':[1.2,1.2,1.15,1]},layout='constrained')
    for i in range(2):im=map_tasks(ax[i],g['matched_rank_sharing'][i,:,1].mean(0),groups[i])
    fig.colorbar(im,ax=ax[:2],shrink=.64,label='Cosine similarity')
    paired(ax[2],df,['Within','Between'],'Task-family sharing','Cosine similarity','Matched D sharing',ylim=(0,1.02))
    paired(ax[3],dd,['Within - between'],'Family selectivity','Excess sharing','D family selectivity',True)
    finish(fig,'C',f'Dynamical organization at matched rank (K={int(g["rank_d"][0])})',note+' Independent-rank results in Supplementary.')
    # D: both conserved association and curriculum-dependent perturbation specificity.
    fig,ax=plt.subplots(1,3,figsize=(13.6,4.7),layout='constrained')
    paired(ax[0],strength,['S-D'],'Association excess','Observed - shuffled mean |rho|','Association excess',True)
    paired(ax[1],breadth,['D per S','S per D'],'Distributed dependency','Effective fraction of motifs','Breadth',ylim=(0,1.02))
    paired(ax[2],pd,['Trajectory','Velocity'],'Perturbation selectivity','Preferred - other excess AUC','Perturbation selectivity',True)
    finish(fig,'D','Structural-dynamical coupling across curricula',note+' Original independent ranks; own norm-matched nulls.')
    # E: new task-position behavioral test and matched-rank history analysis.
    fig,ax=plt.subplots(2,3,figsize=(15,8.9),layout='constrained')
    im=ax[0,0].imshow(pos,aspect='auto',vmin=1,vmax=N,cmap='viridis',interpolation='nearest')
    ax[0,0].set(title='Randomized curricula',ylabel='Shuffle RNN',yticks=np.arange(n),yticklabels=np.arange(1,n+1),xticks=np.arange(N),xticklabels=TASKS);ax[0,0].tick_params(axis='x',labelrotation=90,labelsize=7);ax[0,0].tick_params(axis='y',labelsize=7);fig.colorbar(im,ax=ax[0,0],shrink=.82,label='Learning position')
    for i in range(2):line(ax[0,1],x,pre_stage[i],groups[i],COL[i])
    ax[0,1].set(title='Pre-learning performance',ylabel='Accuracy',ylim=(0,1.04));stage_ticks(ax[0,1]);ax[0,1].legend(frameon=False,fontsize=8)
    def residual_bar(aa,v,labels,title,key,colors):
        xx=np.arange(len(labels));m=mean_finite(v,0);s=sem(v)
        aa.bar(xx,m,color=colors,width=.62);aa.errorbar(xx,m,yerr=s,fmt='none',ecolor='#333333',capsize=3)
        finite=v[np.isfinite(v)];lo=min(0,float(finite.min())) if finite.size else -1;hi=max(0,float(finite.max())) if finite.size else 1;span=max(hi-lo,.05)
        for j,label in enumerate(labels):
            a=v[:,j];ok=np.isfinite(a);aa.scatter(xx[j]+np.linspace(-.09,.09,n)[ok],a[ok],color='#555555',s=13,alpha=.5)
            if ok.any():
                y=max(0,float(a[ok].max()))+.045*span
                aa.text(j,y,sig(qval(key,label,'Shuffle order permutation')),ha='center',va='bottom',fontsize=9)
        aa.set(xticks=xx,xticklabels=labels,title=title,ylabel='Residual correlation',ylim=(lo-.12*span,hi+.22*span));aa.axhline(0,color='#999999',ls=':',lw=.8)
    residual_bar(ax[0,2],br,blabels,'Learning position vs accuracy','Learning position vs accuracy',[COL[0]]*3)
    for j in range(2):
        aa=ax[1,j];line(aa,np.arange(1,N),he['history_curves'][:,j],color=COL[j]);aa.axhline(0,color='#999999',ls=':',lw=.8);aa.set(title=('Structural','Dynamical')[j]+' sharing',xlabel='Learning distance',ylabel='Centered sharing',xticks=[1,5,10,15,19],xlim=(.5,19.5))
    yl=[a.get_ylim() for a in ax[1,:2]]
    for a in ax[1,:2]:a.set_ylim(min(v[0] for v in yl),max(v[1] for v in yl))
    residual_bar(ax[1,2],he['history_r'][:,:4],hlabels[:4],'Learning history vs sharing','Matched-rank sharing history',[COL[0],COL[1],COL[0],COL[1]])
    ax[1,2].tick_params(axis='x',labelrotation=20,labelsize=9)
    finish(fig,'E','Learning order and task organization','Order tests: Shuffle only; task/pair and RNN centered; whole-order permutation, Holm corrected. Matched ranks for sharing. Exposure is part of curriculum.')
    # F: shared co-drift, contrasting structural/dynamical recruitment and old-task stability.
    fig,ax=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
    paired(ax[0],fm[:,:,:1],['S-D'],'Profile co-drift','Within-RNN partial rank r','Profile co-drift',True)
    paired(ax[1],fm[:,:,2:4],['Structural','Dynamical'],'New-task profile change','Prior-task cosine change','New-task profile change',True)
    paired(ax[2],fm[:,:,4:6],['Structural','Dynamical'],'Old-task profile drift','1 - cosine similarity','Old-task profile drift')
    finish(fig,'F','Learning-related plasticity and preservation',note+' S and D feature spaces differ; no direct magnitude test.')
    # Rank sensitivity, including the independent-rank D result, is not discarded.
    for j,typ in enumerate(('Structural','Dynamical')):
        fig,ax=plt.subplots(2,3,figsize=(13,9),layout='constrained')
        for rowi,key in enumerate(('sharing','matched_rank_sharing')):
            m=g[key][:,:,j].mean(1);delta=m[1]-m[0];lim=max(float(np.abs(delta).max()),1e-4)
            for i,z in enumerate((m[0],m[1],delta)):
                im=map_tasks(ax[rowi,i],z,('Independent ranks' if rowi==0 else 'Matched rank')+' | '+('Fixed','Shuffle','Shuffle - Fixed')[i],-lim if i==2 else 0,lim if i==2 else 1,'RdBu_r' if i==2 else 'viridis');fig.colorbar(im,ax=ax[rowi,i],shrink=.7)
        fig.suptitle(typ+' sharing: rank sensitivity',fontweight='bold');fig.savefig(supplement/f'{typ}_rank_sensitivity.png',dpi=120 if self_test else 250,facecolor='white');plt.close(fig)
    with (dest/'Figure_5_balanced_statistics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save_npz(dest/'Figure_5_balanced_results.npz',**he,behavior_position_r=br,behavior_position_p=bp,pre_learning_by_stage=pre_stage,orders=orders,task_names=np.asarray(TASKS),rank_s=g['rank_s'],rank_d=g['rank_d'])
    with (supplement/'Figure_5_rank_and_sharing_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['Type','Rank_condition','Group','K','Mean_within','Mean_between','Mean_within_minus_between','Mean_offdiagonal_SD'])
        for j,typ in enumerate(('S','D')):
            ranks=g['rank_s' if j==0 else 'rank_d']
            for key in ('sharing','matched_rank_sharing'):
                v=fam(g[key],j);spread=g[key][:,:,j,TRI[0],TRI[1]].std(-1)
                for i,group in enumerate(groups):w.writerow([typ,key,group,int(ranks[i] if key=='sharing' else ranks[0]),*mean_finite(v[i],0),mean_finite(v[i,:,0]-v[i,:,1]),mean_finite(spread[i])])
    (dest/'README.txt').write_text('Balanced post-hoc presentation of existing data: A-C primarily common organization; D-F both shared and order-dependent effects.\nNo retraining or simulation in replot mode. Original group NPZ and all original plots/statistics are unchanged.\nB uses independent S ranks; C and E sharing use the matched S/D ranks saved by the original program. D uses original independent-rank perturbations; matched-rank perturbation effects were not computed.\nE: task/task-pair and RNN-centered residual correlations; whole-order permutation across Shuffle RNNs; position and exposure remain confounded by design. Pre-learning stage curves are descriptive and differ in task mix.\nHolm families: all displayed paired tests, all displayed within-curriculum zero tests, and all nine history permutation tests separately. Stars denote these adjusted p values; both significant does not imply equivalence. A-C versus D-F is a presentation split, not pre-registered hypotheses.\nIndependent-rank D maps and all original differences retained in Supplementary.\n',encoding='utf-8')
    print(f'Balanced Figure 5A-F: {dest}',flush=True)


def matched_structural_B(args):
    """Replace only balanced Fig.5B, using the same structural K in both groups.
    The matched-rank sharing matrices already exist. The K-specific behavioral
    perturbation must be recomputed for Shuffle if its independent rank differs.
    Original group NPZ, independent-rank analysis, and all non-B results stay intact.
    """
    import shutil
    output_dir=Path(args.output_dir)
    source=output_dir/'Figure_5_group_results.npz';g=load_npz(source)
    dest=output_dir/'balanced_learning_history'
    baseline_stats=dest/'Figure_5_balanced_statistics.csv'
    # On an existing balanced run, do not redraw or recalculate A/C/D/E/F.
    if not baseline_stats.is_file() or not all((dest/f'Figure_5{x}.png').is_file() for x in 'ABCDEF'):
        balanced_figures(output_dir,args.self_test,args.permutations)
    n=g['orders'].shape[1];formal=n==20 and not args.self_test
    ranks=np.asarray(g['rank_s'],int);K=int(ranks[0]);groups=('Fixed','Shuffle')
    if not args.self_test and K!=3:raise ValueError(f'Expected original Fig.1 structural K=3, found {K}.')
    if list(g['task_names'])!=TASKS or g['orders'].shape!=(2,n,N):raise ValueError('Invalid original task/order metadata.')
    sharing=np.asarray(g['matched_rank_sharing'][:,:,0],float)
    original=np.asarray(g['structural_behavior_auc'],float)
    if sharing.shape!=(2,n,N,N) or not np.isfinite(sharing).all() or original.shape!=(2,n,2):raise ValueError('Invalid original sharing or behavior arrays.')
    if not np.allclose(sharing[0],g['sharing'][0,:,0],atol=1e-8,rtol=1e-7):raise ValueError('Fixed matched S sharing does not match original Fixed rank.')
    auc=original.copy();errors=np.zeros(n);cache=output_dir/'analysis_cache'/'matched_structural_B';cache.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    if ranks[1]!=K:
        with threadpool_limits(limits=2):
            for j in range(n):
                i=j+1;cp=output_dir/'checkpoints'/f'RNN_{i:02d}.pt';sp=output_dir/'analysis_cache'/f'shuffle_{i:02d}_Sscan.npz'
                if not cp.is_file() or not sp.is_file():raise FileNotFoundError(f'Matched B requires saved Shuffle checkpoint and saliency cache: {cp}, {sp}. No retraining performed.')
                key=fingerprint('fig5B_matched_S_v1',digest(cp),digest(sp),digest(source),K,device.type,str(torch.__version__),np.__version__,__import__('sklearn').__version__)
                path=cache/f'RNN_{i:02d}_K{K}_behavior.npz'
                z=load_npz(path) if path.is_file() and not args.force_analysis else {}
                if str(z.get('key',''))==key:
                    auc[1,j]=z['preferred_other'];errors[j]=float(z['sharing_error']);print(f'Fig.5B Shuffle RNN {i:02d}: cached K={K}',flush=True);continue
                ck=torch.load(cp,map_location='cpu',weights_only=False)
                if not ck.get('training_complete') or int(ck['model_index'])!=i or list(ck['task_names'])!=TASKS or not np.array_equal(ck['task_order'],g['orders'][1,j]):raise ValueError(f'Shuffle checkpoint mismatch: {cp}')
                c=config(ck);model=restore(ck,c,device);scan=load_npz(sp)
                ref=fit_s(model,c,scan,K)
                # The new perturbation must use the same K=3 solution as the
                # saved sharing matrix; do not silently substitute a new one.
                check=cosine(ref['S'],ref['S']);err=float(np.max(np.abs(check-sharing[1,j])))
                if not np.isfinite(err) or err>1e-4:raise ValueError(f'RNN {i:02d}: K={K} sharing reproduction error {err:.6g}; use the original NMF environment and caches.')
                print(f'Fig.5B Shuffle RNN {i:02d}: held-out behavioral perturbation at K={K}',flush=True)
                ex=heldout_structure(model,c,ref,device)['excess'];v=behavior_selectivity(ref['S'],ex)
                auc[1,j]=v;errors[j]=err
                save_npz(path,key=np.asarray(key),K=K,excess=ex,load=ref['S'],M=ref['M'],preferred_other=v,sharing_error=err)
                del model,ck,ref,scan
    if not np.isfinite(auc).all():raise ValueError('Undefined matched-rank behavioral selectivity; no results imputed.')
    v=sharing[:,:,TRI[0],TRI[1]];sf=np.stack([v[:,:,SAME].mean(2),v[:,:,~SAME].mean(2)],-1)
    sd=(sf[:,:,0]-sf[:,:,1])[:,:,None];sel=(auc[:,:,0]-auc[:,:,1])[:,:,None]
    rows=[];lookup={}
    def tests(key,a,labels,within=False):
        for j,label in enumerate(labels):
            contrasts=[('Shuffle - Fixed',a[1,:,j]-a[0,:,j],'B_matched_paired')]
            if within:contrasts.extend((groups[i]+' vs 0',a[i,:,j],'B_matched_within') for i in range(2))
            for contrast,x,family in contrasts:
                r=dict(panel='B',metric=key,component=label,contrast=contrast,n=int(np.isfinite(x).sum()),effect=float(mean_finite(x)),p=zero_p(x,formal),holm_p=np.nan,family=family,method='paired Wilcoxon' if contrast=='Shuffle - Fixed' else 'Wilcoxon vs zero')
                rows.append(r);lookup[(key,label,contrast)]=r
    tests('Structural sharing',sf,['Within','Between']);tests('S family selectivity',sd,['Within - between'],True);tests('Behavioral selectivity',sel,['Preferred - other'],True)
    # B is a new matched-rank analysis. Correct its paired and within tests
    # separately, leaving all previously reported non-B adjusted p values intact.
    for family in ('B_matched_paired','B_matched_within'):
        ix=[i for i,r in enumerate(rows) if r['family']==family]
        for i,q in zip(ix,holm([rows[i]['p'] for i in ix])):rows[i]['holm_p']=float(q)
    def sig(key,label,contrast):
        q=lookup[(key,label,contrast)]['holm_p'];return 'NA' if not np.isfinite(q) else ('***' if q<.001 else '**' if q<.01 else '*' if q<.05 else 'ns')
    plt.switch_backend('Agg');plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,4,figsize=(17,5.1),gridspec_kw={'width_ratios':[1.2,1.2,1,1]},layout='constrained')
    for i in range(2):
        im=ax[i].imshow(sharing[i].mean(0),vmin=0,vmax=1,cmap='viridis',interpolation='nearest',aspect='equal')
        ax[i].set_xticks(range(N),TASKS,rotation=90,fontsize=7);ax[i].set_yticks(range(N),TASKS,fontsize=7);ax[i].set_title(f'{groups[i]} (K={K})')
        for cut in np.cumsum([3,3,5,5,4])[:-1]:
            ax[i].axhline(cut-.5,color='white',lw=.5,alpha=.6);ax[i].axvline(cut-.5,color='white',lw=.5,alpha=.6)
    fig.colorbar(im,ax=ax[:2],shrink=.64,label='Cosine similarity')
    for aa,a,label,title,ylabel,key in ((ax[2],sd,'Within - between','Family selectivity','Excess sharing','S family selectivity'),(ax[3],sel,'Preferred - other','Behavioral selectivity','Excess accuracy-drop AUC (pp)','Behavioral selectivity')):
        bars(aa,a,[label],title,ylabel);lo=min(0,float(a.min()));hi=max(0,float(a.max()));span=max(hi-lo,1e-6)
        for i,group in enumerate(groups):
            b=a[i,:,0];positive=b.mean()>=0;y=float(b.max())+.035*span if positive else float(b.min())-.035*span
            aa.text((i-.5)*.32,y,sig(key,label,group+' vs 0'),color=COL[i],ha='center',va='bottom' if positive else 'top',fontsize=9)
        y=hi+.12*span;aa.plot([-.16,-.16,.16,.16],[y-.025*span,y,y,y-.025*span],color='#333333',lw=.8)
        aa.text(0,y+.02*span,sig(key,label,'Shuffle - Fixed'),ha='center',va='bottom',fontsize=9)
        aa.set_ylim(lo-.14*span if lo<0 else 0,hi+.28*span);aa.legend(frameon=False,fontsize=8,loc='best')
    fig.suptitle(f'B  Structural task specialization at matched rank (K={K}) | n={n} paired RNNs'+(' | SYNTHETIC TEST' if args.self_test else ''),fontweight='bold',fontsize=14)
    fig.supxlabel('Colored stars: within curriculum vs zero; black brackets: paired Shuffle vs Fixed. Holm correction within B. Independent-rank B retained in Supplementary.',fontsize=8)
    supplement=dest/'Supplementary';supplement.mkdir(exist_ok=True)
    old_b=supplement/'Independent_rank_balanced_Figure_5B.png';old_stats=supplement/'Independent_rank_balanced_statistics.csv'
    if not old_b.exists():shutil.copy2(dest/'Figure_5B.png',old_b)
    if not old_stats.exists():shutil.copy2(baseline_stats,old_stats)
    fig.savefig(dest/'Figure_5B.png',dpi=120 if args.self_test else 300,facecolor='white');plt.close(fig)
    # Preserve every non-B row and its original p/q values. Replace only B rows.
    with baseline_stats.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);fieldnames=reader.fieldnames;prev=list(reader)
    combined=[r for r in prev if r['panel']=='A']+rows+[r for r in prev if r['panel'] not in ('A','B')]
    for file,data in ((baseline_stats,combined),(dest/'Figure_5B_matched_rank_statistics.csv',rows)):
        with file.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=fieldnames);w.writeheader();w.writerows(data)
    save_npz(dest/'Figure_5B_matched_rank_results.npz',K=K,sharing=sharing,family_sharing=sf,behavior_auc=auc,sharing_reproduction_error=errors,orders=g['orders'],task_names=g['task_names'])
    (dest/'README_Figure_5B_matched_rank.txt').write_text(f'Only B updated, both curricula K={K}. Fixed uses original Fig.1 behavior effects. Shuffle uses same K-specific NMF solution and held-out perturbations; old independent-rank B and statistics archived. B-specific Holm families (paired 4 tests; within 4 tests) preserve all non-B p/q values. Original group NPZ and A/C/D/E/F images unchanged. D retains independent ranks. No retraining.\n',encoding='utf-8')
    print(f'Updated Figure 5B only: {dest}',flush=True)


def matched_coupling_D(args):
    """Update only D at the fixed group's S/D ranks, preserving all non-D outputs."""
    import shutil
    from types import SimpleNamespace
    output_dir=Path(args.output_dir);source=output_dir/'Figure_5_group_results.npz';g=load_npz(source)
    dest=output_dir/'balanced_learning_history';baseline_stats=dest/'Figure_5_balanced_statistics.csv'
    # Only bootstrap missing prerequisite plots. Existing A/B/C/E/F are untouched.
    if not baseline_stats.is_file() or not all((dest/f'Figure_5{x}.png').is_file() for x in 'ABCDEF') or not (dest/'Figure_5B_matched_rank_results.npz').is_file():
        matched_structural_B(args)
    n=g['orders'].shape[1];formal=n==20 and not args.self_test;groups=('Fixed','Shuffle')
    KS,KD=int(g['rank_s'][0]),int(g['rank_d'][0])
    if not args.self_test and (KS,KD)!=(3,7):raise ValueError(f'Expected fixed ranks (3,7), found {(KS,KD)}')
    if list(g['task_names'])!=TASKS or g['orders'].shape!=(2,n,N):raise ValueError('Invalid original curriculum metadata')
    if not np.all(np.sort(g['orders'],axis=-1)==np.arange(N)) or not np.all(g['orders'][0]==np.arange(N)):raise ValueError('Invalid task orders')
    sharing=np.asarray(g['matched_rank_sharing'],float)
    if sharing.shape!=(2,n,2,N,N) or not np.isfinite(sharing).all() or not np.allclose(sharing[0],g['sharing'][0],atol=1e-8,rtol=1e-7):raise ValueError('Invalid matched-rank sharing reference')
    b=load_npz(dest/'Figure_5B_matched_rank_results.npz')
    if int(b['K'])!=KS or not np.allclose(b['sharing'],sharing[:,:,0],atol=1e-8,rtol=1e-7) or not np.array_equal(b['orders'],g['orders']):raise ValueError('Matched B is incompatible with the original group data')
    # Use the original simulation/Monte Carlo settings, not arbitrary replot CLI defaults.
    setting_path=output_dir/'Figure_5_settings.json'
    if setting_path.is_file():settings=json.loads(setting_path.read_text(encoding='utf-8'))
    elif args.self_test:settings=vars(args)
    else:raise FileNotFoundError(f'Missing {setting_path}; original perturbation settings cannot be verified')
    names=('perturb_trials','null_repeats','batch_weights','association_shuffles','mapping_shuffles')
    opt=SimpleNamespace(**{k:int(settings[k]) for k in names},force_analysis=args.force_analysis)
    if opt.perturb_trials<128 or min(getattr(opt,k) for k in names)<1:raise ValueError('Invalid original perturbation settings')
    keys=('association','dependency','strength','breadth','breadth_null','supported_breadth','supported_breadth_null','preferred')
    fixed={k:np.asarray(g['fixed_'+k]) for k in keys}
    if fixed['association'].shape!=(n,KS,KD) or fixed['dependency'].shape!=(n,KS,KD,2) or fixed['preferred'].shape!=(n,2,2):raise ValueError('Original Fixed D does not use expected ranks')
    # The fixed references and metrics already have KS/KD. Reuse without changing them.
    device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    cache=output_dir/'analysis_cache'/'matched_coupling_D';cache.mkdir(parents=True,exist_ok=True)
    errors=np.zeros((n,2));refs=[];dr=[];sources=[];checkpoints=[]
    with threadpool_limits(limits=2):
        for j in range(n):
            i=j+1;cp=output_dir/'checkpoints'/f'RNN_{i:02d}.pt';sp=output_dir/'analysis_cache'/f'shuffle_{i:02d}_Sscan.npz';dp=output_dir/'analysis_cache'/f'shuffle_{i:02d}_Dfeatures.npz'
            if not all(p.is_file() for p in (cp,sp,dp)):raise FileNotFoundError(f'Matched D requires existing Shuffle checkpoint and S/D feature caches: {cp}, {sp}, {dp}. No retraining performed.')
            ck=torch.load(cp,map_location='cpu',weights_only=False)
            if not ck.get('training_complete') or int(ck['model_index'])!=i or list(ck['task_names'])!=TASKS or not np.array_equal(ck['task_order'],g['orders'][1,j]):raise ValueError(f'Shuffle checkpoint mismatch: {cp}')
            c=config(ck);model=restore(ck,c,device);scan=load_npz(sp);r=load_npz(dp)
            ref={**fit_s(model,c,scan,KS),**fit_d(r,KD)}
            check=organization(ref);errors[j]=np.max(np.abs(check-sharing[1,j]),axis=(1,2))
            if not np.isfinite(errors[j]).all() or errors[j].max()>1e-4:raise ValueError(f'RNN {i:02d}: matched S/D sharing mismatch {errors[j]}; use original NMF/KMeans environment and caches')
            # Verify that the S dictionary agrees with the actual matched-B perturbation
            # cache, where available, not merely its task-sharing matrix.
            bc=output_dir/'analysis_cache'/'matched_structural_B'/f'RNN_{i:02d}_K{KS}_behavior.npz'
            if bc.is_file():
                z=load_npz(bc)
                if not np.allclose(z['load'],ref['S'],atol=1e-5,rtol=1e-4) or not np.allclose(z['M'],ref['M'],atol=1e-6,rtol=1e-4):raise ValueError(f'RNN {i:02d}: S motif definition differs from matched B')
            if not np.array_equal(np.unique(ref['labels']),np.arange(KD)):raise ValueError(f'RNN {i:02d}: empty discovery D class')
            refs.append(ref);dr.append(r);sources.append((digest(cp),digest(sp),digest(dp)));checkpoints.append(cp)
            del model,ck,scan
        # Alignment is only a permutation of columns, as in original Fig.5.
        # The same aligned labels determine aggregation, not the perturbation outcomes.
        align_shuffle(refs,dr)
        del dr
        effects=[];source_hash=digest(source)
        for j,ref in enumerate(refs):
            i=j+1;key=fingerprint('fig5D_matched_SD_v1',sources[j],source_hash,KS,KD,{k:getattr(opt,k) for k in names},device.type,str(torch.__version__),np.__version__,__import__('sklearn').__version__,hashlib.sha256(ref['M'].tobytes()+ref['cent'].tobytes()+ref['labels'].tobytes()).hexdigest())
            path=cache/f'RNN_{i:02d}_S{KS}_D{KD}_effects.npz'
            z=load_npz(path) if path.is_file() and not args.force_analysis else {}
            if str(z.get('key',''))==key:
                print(f'Fig.5D Shuffle RNN {i:02d}: cached matched effects',flush=True)
            else:
                print(f'Fig.5D Shuffle RNN {i:02d}: matched S={KS}, D={KD} perturbations',flush=True)
                ck=torch.load(checkpoints[j],map_location='cpu',weights_only=False);c=config(ck);model=restore(ck,c,device)
                z=epoch_effects(model,c,ref,opt);z.update(key=np.asarray(key),**ref);save_npz(path,**z);del model,ck
            if z['epoch_excess'].shape!=(len(ref['epochs']),KS,2) or not np.isfinite(z['epoch_excess']).all():raise ValueError(f'RNN {i:02d}: invalid matched perturbation effects')
            effects.append(dict(epoch_excess=z['epoch_excess']))
        shuffle=coupling_group(refs,effects,opt,formal)
    strength=np.stack([fixed['strength'],shuffle['strength']])[:,:,None]
    breadth=np.stack([fixed['breadth'],shuffle['breadth']]);bn=np.stack([fixed['breadth_null'],shuffle['breadth_null']])
    pr=np.stack([fixed['preferred'],shuffle['preferred']]);pd=pr[...,0]-pr[...,1]
    if any(not np.isfinite(v).all() for v in (strength,breadth,pd,bn)):raise ValueError('Undefined matched D result; no values imputed')
    rows=[];lookup={}
    def tests(key,a,labels,within=False):
        for j,label in enumerate(labels):
            contrasts=[('Shuffle - Fixed',a[1,:,j]-a[0,:,j],'D_matched_paired')]
            if within:contrasts.extend((groups[i]+' vs 0',a[i,:,j],'D_matched_within') for i in range(2))
            for contrast,x,family in contrasts:
                r=dict(panel='D',metric=key,component=label,contrast=contrast,n=int(np.isfinite(x).sum()),effect=float(mean_finite(x)),p=zero_p(x,formal),holm_p=np.nan,family=family,method='paired Wilcoxon' if contrast=='Shuffle - Fixed' else 'Wilcoxon vs zero')
                rows.append(r);lookup[(key,label,contrast)]=r
    tests('Association excess',strength,['S-D'],True);tests('Breadth',breadth,['D per S','S per D']);tests('Perturbation selectivity',pd,['Trajectory','Velocity'],True)
    for family in ('D_matched_paired','D_matched_within'):
        ix=[i for i,r in enumerate(rows) if r['family']==family]
        for i,q in zip(ix,holm([rows[i]['p'] for i in ix])):rows[i]['holm_p']=float(q)
    # Additional null-relative breadth tests stored separately, as in original Fig.5.
    extra=[]
    for j,label in enumerate(('D per S','S per D')):
        v=breadth[:,:,j]-bn[:,:,j]
        for contrast,x in [('Fixed vs 0',v[0]),('Shuffle vs 0',v[1]),('Shuffle - Fixed',v[1]-v[0])]:
            extra.append(dict(panel='D',metric='Breadth vs phase shuffle',component=label,contrast=contrast,n=int(np.isfinite(x).sum()),effect=float(mean_finite(x)),p=zero_p(x,formal),holm_p=np.nan,family='D_matched_breadth_null',method='Wilcoxon'))
    for r,q in zip(extra,holm([r['p'] for r in extra])):r['holm_p']=float(q)
    def sig(key,label,contrast):
        q=lookup[(key,label,contrast)]['holm_p'];return 'NA' if not np.isfinite(q) else ('***' if q<.001 else '**' if q<.01 else '*' if q<.05 else 'ns')
    plt.switch_backend('Agg');plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,3,figsize=(13.6,4.7),layout='constrained')
    for aa,v,labels,title,ylabel,key,within in ((ax[0],strength,['S-D'],'Association excess','Observed - shuffled mean |rho|','Association excess',True),(ax[1],breadth,['D per S','S per D'],'Distributed dependency','Effective fraction of motifs','Breadth',False),(ax[2],pd,['Trajectory','Velocity'],'Perturbation selectivity','Preferred - other excess AUC','Perturbation selectivity',True)):
        bars(aa,v,labels,title,ylabel);lo=min(0,float(v.min()));hi=max(0,float(v.max()));span=max(hi-lo,1e-6)
        for j,label in enumerate(labels):
            if within:
                for i,group in enumerate(groups):
                    a=v[i,:,j];positive=a.mean()>=0;y=float(a.max())+.035*span if positive else float(a.min())-.035*span
                    aa.text(j+(i-.5)*.32,y,sig(key,label,group+' vs 0'),color=COL[i],ha='center',va='bottom' if positive else 'top',fontsize=9)
            y=max(0,float(v[:,:,j].max()))+.12*span;aa.plot([j-.16,j-.16,j+.16,j+.16],[y-.025*span,y,y,y-.025*span],color='#333333',lw=.8)
            aa.text(j,y+.02*span,sig(key,label,'Shuffle - Fixed'),ha='center',va='bottom',fontsize=9)
        aa.set_ylim(lo-.14*span if lo<0 else 0,hi+.28*span);aa.legend(frameon=False,fontsize=8,loc='best')
    fig.suptitle(f'D  Structural-dynamical coupling at matched ranks (S={KS}, D={KD}) | n={n} paired RNNs'+(' | SYNTHETIC TEST' if args.self_test else ''),fontweight='bold',fontsize=14)
    fig.supxlabel('Colored stars: within curriculum vs zero; black brackets: paired Shuffle vs Fixed. Holm correction within D. Own norm-matched nulls.',fontsize=8)
    supplement=dest/'Supplementary';supplement.mkdir(exist_ok=True)
    old=supplement/'Independent_rank_balanced_Figure_5D.png';oldstats=supplement/'Before_matched_D_statistics.csv'
    if not old.exists():shutil.copy2(dest/'Figure_5D.png',old)
    if not oldstats.exists():shutil.copy2(baseline_stats,oldstats)
    fig.savefig(dest/'Figure_5D.png',dpi=120 if args.self_test else 300,facecolor='white');plt.close(fig)
    with baseline_stats.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);fieldnames=reader.fieldnames;prev=list(reader)
    combined=[r for r in prev if r['panel'] in ('A','B','C')]+rows+[r for r in prev if r['panel'] not in ('A','B','C','D')]
    for path,data in ((baseline_stats,combined),(dest/'Figure_5D_matched_rank_statistics.csv',rows),(supplement/'Figure_5D_matched_breadth_null_statistics.csv',extra)):
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=fieldnames);w.writeheader();w.writerows(data)
    save_npz(dest/'Figure_5D_matched_rank_results.npz',S_K=KS,D_K=KD,orders=g['orders'],task_names=g['task_names'],sharing_reproduction_error=errors,settings_json=np.asarray(json.dumps({k:getattr(opt,k) for k in names})),**{prefix+k:v for prefix,r in (('fixed_',fixed),('shuffle_',shuffle)) for k,v in r.items()})
    (dest/'README_Figure_5D_matched_rank.txt').write_text(f'Only D updated at S={KS}, D={KD}. Fixed original metrics reused; Shuffle S and D refitted from the original discovery caches, with matched B/C sharing verified. Original perturbation settings reused. D-specific Holm families preserve all non-D adjusted p values. Independent-rank D archived. No retraining.\n',encoding='utf-8')
    print(f'Updated Figure 5D only: {dest}',flush=True)


def synthetic_sources(args):
    args.fig1_dir.mkdir(parents=True);args.fig2_dir.mkdir(parents=True);cache=args.fig2_dir/'conditional_motif_cache_v1';cache.mkdir();groups=[]
    for i in range(1,args.n_models+1):
        c=Config(seed=100+i,hidden=8,batch=8,min_steps=1,max_steps=1,check_every=1,val_n=8,test_n=8,sensitivity_batches=1,sensitivity_n=8,nmf_iter=50,min_motifs=2,max_motifs=3,null_repeats=2,eval_chunk=128);seed_all(c.seed);m=RateRNN(c);ss=[snapshot(m)];rng=np.random.default_rng(c.seed);opt=torch.optim.AdamW(m.parameters(),lr=c.lr)
        for t in ORDER:
            x,y,mask,_=tensor_batch(t,c.batch,rng,c,torch.device('cpu'));z,h=m(x);opt.zero_grad();task_loss(z,y,mask).backward();opt.step();ss.append(snapshot(m))
        raw,_=saliency(m,c,torch.device('cpu'),c.seed+300);H,A,M,mask=factor_reference(raw,arr(m.Wrec).astype(float),c,3)
        ck=dict(training_config=asdict(c),task_order=ORDER,task_names=TASKS,model_index=i,model_state_dict=ss[-1],stage_state_dicts=ss,stage_accuracy=np.zeros((N,N)),stage_steps=np.ones(N),analysis_complete=True,analysis_version='commonK_v2_all_tasks',common_K=3,group_alignment=dict(permutation=np.arange(3)),rank_scan=dict(S=raw),analysis=dict(eligible=np.ones(N,bool),M=M,masks=mask,load=A))
        save_ck(args.fig1_dir/f'RNN_{i:02d}.pt',ck);r=dynamic_final(m,c,args);fit=fit_d(r,3);d=np.sum((r['features'][:,:,None]-fit['cent'][None,None])**2,axis=-1);mem=memberships(d[0],float(fit['tau']));tm=memberships(d[2],float(fit['tau']));save_npz(cache/f'RNN_{i:02d}_conditional.npz',cache_key=np.asarray('test'),**r);groups.append((fit,mem,tm))
    save_npz(args.fig2_dir/'Figure_2_group_results.npz',epochs=r['epochs'],K=3,centroids=np.stack([z[0]['cent'] for z in groups]),temperatures=np.array([z[0]['tau'] for z in groups]),discovery_memberships=np.stack([z[1] for z in groups]),test_memberships=np.stack([z[2] for z in groups]),task_loadings=np.stack([z[0]['D'] for z in groups]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name,v in [('fig1-dir',FIG1),('fig2-dir',FIG2),('fig3-dir',FIG3),('fig4-dir',FIG4),('output-dir',FIG5)]:p.add_argument('--'+name,type=Path,default=v)
    for name,v in [('n-models',20),('order-seed',20261130),('trials',1024),('dim',24),('max-k',8),('behavior-trials',512),('saliency-batches',0),('perturb-trials',512),('null-repeats',12),('batch-weights',16),('association-shuffles',499),('mapping-shuffles',499),('permutations',1999)]:p.add_argument('--'+name,type=int,default=v)
    p.add_argument('--min-ari',type=float,default=.5);p.add_argument('--min-silhouette',type=float,default=.1)
    for flag in ['cpu','train-only','force-analysis','allow-custom-fig2','self-test']:p.add_argument('--'+flag,action='store_true')
    p.add_argument('--replot-only',action='store_true',help='Update only matched-rank Figure 5D using existing results and saved Shuffle checkpoints')
    args=p.parse_args();plt.switch_backend('Agg');torch.set_num_threads(2)
    if args.replot_only and (args.self_test or args.train_only or args.force_analysis):p.error('--replot-only cannot be combined with --self-test, --train-only or --force-analysis')
    if args.replot_only or (not (args.self_test or args.train_only or args.force_analysis) and (args.output_dir/'Figure_5_group_results.npz').is_file()):
        matched_coupling_D(args);return
    if args.self_test:
        args.output_dir=Path(tempfile.mkdtemp(prefix='fig5_selftest_'));args.fig1_dir=args.output_dir/'fixed';args.fig2_dir=args.output_dir/'fig2';args.fig3_dir=args.output_dir/'fig3';args.fig4_dir=args.output_dir/'fig4';args.n_models=2;args.trials=256;args.perturb_trials=256;args.dim=6;args.max_k=3;args.behavior_trials=16;args.null_repeats=2;args.association_shuffles=5;args.mapping_shuffles=3;args.permutations=9;args.cpu=True
    if not 2<=args.n_models<=20 or args.trials<128 or args.perturb_trials<128 or min(args.null_repeats,args.batch_weights,args.mapping_shuffles,args.association_shuffles,args.permutations)<1 or args.dim<3 or not 2<=args.max_k<=8 or args.saliency_batches<0:p.error('Invalid analysis options')
    if not args.self_test and not args.train_only and not args.allow_custom_fig2 and (args.trials!=1024 or args.dim!=24 or args.max_k!=8 or args.min_ari!=.5 or args.min_silhouette!=.1):p.error('Primary final comparison uses original Fig.2 settings. Custom settings require --allow-custom-fig2 and verified compatible original references.')
    device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu');args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.output_dir.resolve() in [v.resolve() for v in (args.fig1_dir,args.fig2_dir,args.fig3_dir,args.fig4_dir)]:raise ValueError('Fig.5 output must be separate')
    with threadpool_limits(limits=2):
        if args.self_test:synthetic_sources(args)
        paths=[args.fig1_dir/f'RNN_{i:02d}.pt' for i in range(1,args.n_models+1)];fixed=[];sh=[];sp=[];hashes=[]
        missing=[str(x) for x in paths if not x.is_file()]
        if missing:raise FileNotFoundError('Missing original fixed checkpoints:\n'+'\n'.join(missing))
        if not args.train_only:
            required=[args.fig2_dir/'Figure_2_group_results.npz']+[args.fig2_dir/'conditional_motif_cache_v1'/f'RNN_{i:02d}_conditional.npz' for i in range(1,args.n_models+1)]
            missing=[str(x) for x in required if not x.is_file()]
            if missing:raise FileNotFoundError('Missing original Fig.2 references:\n'+'\n'.join(missing))
        for i,path in enumerate(paths,1):
            ck=torch.load(path,map_location='cpu',weights_only=False)
            if list(ck['task_order'])!=ORDER or list(ck['task_names'])!=TASKS or len(ck['stage_state_dicts'])!=N+1 or int(ck['model_index'])!=i or not ck.get('analysis_complete') or ck.get('analysis_version')!='commonK_v2_all_tasks':raise ValueError(f'Invalid original checkpoint: {path}')
            if not arr(ck['analysis']['eligible']).all():raise ValueError('Original checkpoint excludes tasks')
            h=digest(path);hashes.append(h);fixed.append(ck);a,b=train_shuffle(ck,h,i,args,device);sh.append(a);sp.append(b)
        orders=[np.array([r['task_order'] for r in rr]) for rr in (fixed,sh)];exposures=np.array([arr(r['trial_counts']).sum(0) for r in sh]);save_npz(args.output_dir/'curriculum_training.npz',orders=np.asarray(orders),shuffle_trial_counts=np.stack([arr(r['trial_counts']) for r in sh]),shuffle_replay_counts=np.stack([arr(r['replay_counts']) for r in sh]),shuffle_steps=np.stack([arr(r['stage_steps']) for r in sh]))
        with (args.output_dir/'task_orders.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f);w.writerow(['RNN']+[f'Stage_{j}' for j in range(1,N+1)]);w.writerows([[i+1]+[TASKS[t] for t in o] for i,o in enumerate(orders[1])])
        if args.train_only:print('Training complete; run without --train-only to analyze.');return
        group_path=args.fig2_dir/'Figure_2_group_results.npz';group=load_npz(group_path);src=[args.fig2_dir/'conditional_motif_cache_v1'/f'RNN_{i:02d}_conditional.npz' for i in range(1,args.n_models+1)];gh=digest(group_path)
        cache=args.output_dir/'analysis_cache';cache.mkdir(exist_ok=True);settings={k:v for k,v in vars(args).items() if k not in ('force_analysis','train_only','replot_only')};settings.update(device=device.type,torch=str(torch.__version__),numpy=np.__version__,sklearn=__import__('sklearn').__version__,scipy=__import__('scipy').__version__)
        refs=[[],[]];scans=[];dr=[];ds=[];keys=[]
        for i,ck in enumerate(sh,1):
            print(f'===== Shuffle RNN {i:02d}: independent rank discovery =====',flush=True);c=config(ck);m=restore(ck,c,device);key=fingerprint(VERSION,digest(sp[i-1]),settings);keys.append(key)
            def scan():
                S,_=saliency(m,c,device,c.seed+300);selection=tensor_batch(ORDER,c.val_n,np.random.default_rng(c.seed+350),c,device);return scan_ranks(m,c,device,arr(m.Wrec).astype(float),S,selection)
            scans.append(cache_run(cache/f'shuffle_{i:02d}_Sscan.npz',key,scan,args));r=cache_run(cache/f'shuffle_{i:02d}_Dfeatures.npz',key,lambda:dynamic_final(m,c,args),args);dr.append(r);ss,_=cluster_scan(r,args);ds.append(ss)
        sks=scans[0]['ks'];smean=np.stack([r['scores'] for r in scans])[:,:,2].mean(0);KS=int(sks[np.flatnonzero(smean>=smean.max()-1e-12)[0]]);KD,dscan=choose_k(ds,args);print(f'Shuffle selected S={KS}, D={KD}',flush=True)
        save_npz(args.output_dir/'shuffle_rank_validation.npz',S_ks=sks,S_scores=np.stack([r['scores'] for r in scans]),D_ks=np.arange(2,args.max_k+1),D_scores=dscan,S_K=KS,D_K=KD)
        for i,(a,b) in enumerate(zip(fixed,sh),1):
            refs[0].append(fixed_refs(a,paths[i-1],src[i-1],group,i,args,device));c=config(b);m=restore(b,c,device);r={**fit_s(m,c,scans[i-1],KS),**fit_d(dr[i-1],KD)};refs[1].append(r)
        align_shuffle(refs[1],dr)
        for i,r in enumerate(refs[1],1):save_npz(cache/f'shuffle_{i:02d}_final_motifs.npz',**r)
        effects=[[],[]];stages=[[],[]];behavior_auc=[[],[]]
        fixed_rank=(len(refs[0][0]['M']),len(refs[0][0]['cent']));matched_org=np.array([[organization(r) for r in rr] for rr in refs])
        for j,ck in enumerate(sh):
            c=config(ck);m=restore(ck,c,device);rr={**fit_s(m,c,scans[j],fixed_rank[0]),**fit_d(dr[j],fixed_rank[1])};matched_org[1,j]=organization(rr)
        for g,cks in enumerate((fixed,sh)):
            for j,ck in enumerate(cks):
                i=j+1;print(f'===== {("Fixed","Shuffle")[g]} RNN {i:02d}: perturbations and evolution =====',flush=True);ref=refs[g][j];c=config(ck);m=restore(ck,c,device);key=fingerprint(VERSION,hashes[j] if g==0 else keys[j],gh if g==0 else '',len(ref['M']),len(ref['cent']),hashlib.sha256(ref['M'].tobytes()+ref['cent'].tobytes()).hexdigest(),settings)
                e=fixed_effect_cache(paths[j],src[j],group_path,i,ref,args) if g==0 else None
                if e is None:e=cache_run(cache/f'g{g}_{i:02d}_effects.npz',key,lambda:epoch_effects(m,c,ref,args),args)
                effects[g].append({'epoch_excess':e['epoch_excess']})
                if g==0 and 'excess' in ck['analysis']:
                    perm=arr(ck['group_alignment']['permutation']).astype(int);ex=arr(ck['analysis']['excess'])[:,perm]
                else:
                    ex=cache_run(cache/f'g{g}_{i:02d}_behavior_auc.npz',key,lambda:heldout_structure(m,config(ck),ref,device),args)['excess']
                behavior_auc[g].append(behavior_selectivity(ref['S'],ex))
                r=fixed_stage_cache(paths[j],src[j],group_path,i,args,device) if g==0 else None
                if r is None:r=cache_run(cache/f'g{g}_{i:02d}_stages.npz',key,lambda:stage_summary(ck,ref,args,device,cache/f'g{g}_{i:02d}_stage_cache',key),args)
                stages[g].append(r)
        (args.output_dir/'Figure_5_settings.json').write_text(json.dumps(settings,indent=2,default=str),encoding='utf-8');figures(refs,stages,orders,effects,exposures,args,np.asarray(behavior_auc),matched_org)
    balanced_figures(args.output_dir,args.self_test,args.permutations)
    matched_structural_B(args)
    matched_coupling_D(args)
    print(f'Finished Figure 5A-F: {args.output_dir}',flush=True)


if __name__=='__main__':main()
