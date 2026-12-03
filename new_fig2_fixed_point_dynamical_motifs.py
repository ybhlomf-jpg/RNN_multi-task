"""Figure 2A-G: conditional neural manifolds and reusable dynamical motifs.
Standalone PyTorch analysis of 20 existing Fig.1 checkpoints; no retraining.
Empirical classes of condition-dependent trajectories, not assumed attractors.
Independent discovery/validation/test trials. Cue shown separately as preparation.
Run: python fig2_conditional_dynamical_motifs.py
Optional: --no-show --cpu --force; --self-test (synthetic models only).
Dependencies: torch numpy scipy scikit-learn matplotlib threadpoolctl.
Only load trusted local checkpoints.
"""
import argparse
import random
import hashlib
import csv
import json
import warnings
from dataclasses import dataclass, fields
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import rankdata, wilcoxon
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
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


ROOT=Path(r'D:\vscode_python\RNN_multitask_modelling_NMI')
FIG1=ROOT/'new_fig1_structural_motifs'
FIG2=ROOT/'new_fig2_structural_dynamical_motifs_correlation'
PHASES=['Cue','Stimulus 1','Delay','Stimulus 2','Response']
VERSION='conditional_manifold_v1'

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


def residual(h,u,W,alpha):
    z=F.linear(h,W)+u; return alpha*(torch.tanh(z)-h)


def solve_fixed_points(model,c,device,inputs,starts,args):
    """Optimize actual discrete-time fixed-point residual, then damped Newton.
    Multiple seeds per identical frozen input. Only verified roots retained.
    Float64 is used for Newton and residual checks, not for RNN training.
    """
    W=model.Wrec.detach().to(dtype=torch.float64); inp=model.inp
    with torch.no_grad():
        u=F.linear(torch.as_tensor(inputs,device=device,dtype=torch.float64),inp.weight.detach().double(),inp.bias.detach().double())+model.brec.detach().double()
        W32=W.float()
    results=[]; errors=[]
    # Batch chunks avoid a large [n,N,N] solve on a laptop GPU.
    for first in range(0,len(starts),args.fp_chunk):
        uu=u[first:first+args.fp_chunk]; uf=uu.float(); h=torch.as_tensor(starts[first:first+args.fp_chunk],device=device,dtype=torch.float32).clone().requires_grad_(True)
        opt=torch.optim.Adam([h],lr=.025)
        best=h.detach().clone(); besterr=torch.full((len(h),),float('inf'),device=device,dtype=torch.float32)
        for step in range(args.fp_steps):
            opt.zero_grad(set_to_none=True); res=residual(h,uf,W32,c.alpha); err=res.square().mean(1)
            with torch.no_grad():
                good=err<besterr; best[good]=h[good]; besterr[good]=err[good]
            # sum independent objectives, no coupling of candidate states
            err.sum().backward(); opt.step()
        with torch.no_grad():
            err=residual(h,uf,W32,c.alpha).square().mean(1); good=err<besterr; best[good]=h[good]
            h=best.double(); I=torch.eye(c.hidden,device=device,dtype=W.dtype)
            for _ in range(args.fp_newton):
                rr=residual(h,uu,W,c.alpha); rms=rr.square().mean(1).sqrt(); ids=torch.nonzero(rms>args.fp_tol).flatten()
                if not len(ids): break
                z=F.linear(h[ids],W)+uu[ids]; g=1-torch.tanh(z).square()
                jac=c.alpha*(g[:,:,None]*W[None]-I)
                step,info=torch.linalg.solve_ex(jac,rr[ids,:,None]); step=step[:,:,0]
                ok=(info==0)&torch.isfinite(step).all(1)
                if not ok.any(): break
                ids=ids[ok]; step=step[ok]; old=h[ids].clone(); olderr=rms[ids]; accepted=torch.zeros(len(ids),device=device,dtype=torch.bool)
                # Bounded Newton step and residual-decreasing line search.
                step=step/torch.maximum(step.norm(dim=1,keepdim=True)/np.sqrt(c.hidden),torch.ones_like(step[:,:1]))
                for factor in (1.,.5,.25,.125,.0625):
                    cand=old-factor*step; newerr=residual(cand,uu[ids],W,c.alpha).square().mean(1).sqrt()
                    good=(newerr<olderr)&~accepted; h[ids[good]]=cand[good]; accepted|=good
            rms=residual(h,uu,W,c.alpha).square().mean(1).sqrt()
            results.append(h.cpu().numpy()); errors.append(rms.cpu().numpy())
    return np.concatenate(results),np.concatenate(errors),u.cpu().numpy()


def rms(x,axis=-1):
    return np.sqrt(np.mean(np.asarray(x,dtype=float)**2,axis=axis))


class RootSearch:
    """Identical inputs share one root catalog within each experiment.
    Roots deduplicated in full state space; slow candidates never called roots.
    Relevant roots chosen by endpoint proximity, not by desired stability.
    """
    def __init__(self,model,c,W,args):
        self.model=model; self.c=c; self.W=W; self.args=args
        self.device=model.Wrec.device; self.rng=np.random.default_rng(c.seed+72100)
        self.win=arr(model.inp.weight).astype(float); self.bias=arr(model.inp.bias+model.brec).astype(float)
        self.I=np.eye(c.hidden); self.empty=np.empty((0,c.hidden))
    def jac(self,h,u):
        g=1-np.tanh(h@self.W.T+u@self.win.T+self.bias)**2
        return (1-self.c.alpha)*self.I+self.c.alpha*g[:,None]*self.W
    def info(self,h,u):
        j=self.jac(h,u); ev=np.linalg.eigvals(j)
        return float(np.max(np.abs(ev))),float(np.min(np.abs(ev-1))),int(np.sum(np.abs(ev)>1+self.args.stability_band))
    def solve(self,queries,extra=None):
        # queries = list of (exact frozen input, seed matrix), return shared catalogs.
        groups={}; keys=[]
        for u,seed in queries:
            u=np.asarray(u,np.float32); key=u.tobytes(); keys.append(key)
            if key not in groups: groups[key]=[u,[]]
            groups[key][1].extend(np.asarray(seed,float).reshape(-1,self.c.hidden))
        if extra:
            for u,seed in extra:
                key=np.asarray(u,np.float32).tobytes()
                if key in groups: groups[key][1].extend(np.asarray(seed).reshape(-1,self.c.hidden))
        uu=[]; hh=[]; slices={}
        for key,(u,seed) in groups.items():
            a=np.asarray(seed,float); a=np.unique(a,axis=0)
            if len(a)>self.args.max_seeds:
                # deterministic farthest-point seeding (not conditioned on root outcomes)
                ids=[int(np.argmin(np.linalg.norm(a-a.mean(0),axis=1)))]; dist=np.linalg.norm(a-a[ids[0]],axis=1)
                for _ in range(self.args.max_seeds-1):
                    j=int(np.argmax(dist)); ids.append(j); dist=np.minimum(dist,np.linalg.norm(a-a[j],axis=1))
                a=a[ids]
            noisy=a+self.rng.normal(0,.035,a.shape)
            a=np.concatenate([a,noisy[:max(1,len(a)//3)],np.zeros((1,self.c.hidden))],0)
            slices[key]=slice(len(hh),len(hh)+len(a)); hh.extend(a); uu.extend(np.repeat(u[None],len(a),0))
        hs,err,_=solve_fixed_points(self.model,self.c,self.device,np.asarray(uu),np.asarray(hh),self.args)
        out={}
        for key,sl in slices.items():
            h=hs[sl]; e=err[sl]; roots=[]; residuals=[]
            for j in np.argsort(e):
                if not np.isfinite(e[j]) or e[j]>self.args.fp_tol: continue
                if not roots or np.min(rms(np.asarray(roots)-h[j]))>self.args.merge_tol:
                    roots.append(h[j]); residuals.append(e[j])
            r=np.asarray(roots).reshape(-1,self.c.hidden); u=groups[key][0]
            inf=np.array([self.info(z,u) for z in r]).reshape(-1,3)
            best=int(np.nanargmin(e)) if np.isfinite(e).any() else 0
            slow=[]; slowerr=[]
            for j in np.argsort(e):
                if not np.isfinite(e[j]) or e[j]<=self.args.fp_tol or .5*self.c.hidden*e[j]**2>self.args.slow_q: continue
                known=np.concatenate([r,np.asarray(slow).reshape(-1,self.c.hidden)],0)
                if not len(known) or np.min(rms(known-h[j]))>self.args.merge_tol:
                    slow.append(h[j]);slowerr.append(e[j])
            out[key]=dict(roots=r,info=inf,residual=np.asarray(residuals),slow=np.asarray(slow).reshape(-1,self.c.hidden),slow_residual=np.asarray(slowerr),best=h[best],best_err=e[best])
        return [out[k] for k in keys]
    def relevant(self,cat,end):
        if not len(cat['roots']): return np.full(self.c.hidden,np.nan),np.full(3,np.nan),np.nan
        d=rms(cat['roots']-end); j=int(np.argmin(d))
        return cat['roots'][j],cat['info'][j],float(d[j])



from scipy.optimize import linear_sum_assignment
from scipy.stats import friedmanchisquare
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from sklearn.linear_model import RidgeClassifier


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

@torch.no_grad()
def rollout(model,h,x,steps):
    device=model.Wrec.device; h=torch.as_tensor(h,device=device,dtype=torch.float32)
    x=torch.as_tensor(x,device=device,dtype=torch.float32); u=model.inp(x)+model.brec
    for _ in range(steps): h=(1-model.alpha)*h+model.alpha*torch.tanh(F.linear(h,model.Wrec)+u)
    return h.cpu().numpy()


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


def balanced_accuracy(y,pred):
    return float(np.mean([np.mean(pred[y==v]==v) for v in np.unique(y)]))


def persistence(model,x,h,train_h,tr,te,args):
    # Endpoint-trained decoder, independent test data. Remove sensory inputs,
    # retain the rule and fixation at epoch end. Not a task-performance test.
    b=te['b'];y=te['labels'];yt=tr['labels']
    dec=RidgeClassifier(alpha=1.,class_weight='balanced').fit(train_h[:,tr['b']],yt)
    initial=balanced_accuracy(y,dec.predict(h[:,b]));u=x[:,b-1].copy();u[:,1:17]=0
    later=balanced_accuracy(y,dec.predict(rollout(model,h[:,b],u,args.persistence_steps)))
    chance=1/len(np.unique(y));return (later-initial)/(1-chance),(initial-chance)/(1-chance),(later-chance)/(1-chance)


def analyze(path,device,args):
    c,model=checkpoint(path,device);W=arr(model.Wrec).astype(float);search=RootSearch(model,c,W,args)
    epochs=[];paths=[[],[],[]];raws=[];props=[];queries=[];ends=[];tags=[]
    for t in ORDER:
        sets=[sample_task(t,c,model,args.trials,c.seed+1000000+100*t+s) for s in range(3)]
        xx,hh,mt=sets[2];clean_h=states(model,xx)
        for p in range(1,5):
            es=[epoch_data(t,p,h,m,c) for x,h,m in sets]
            if es[0] is None:continue
            tr,va,te=es;a,b=te['a'],te['b'];idx=len(epochs);epochs.append((t,p))
            for s,e in enumerate(es):paths[s].append(e['centered'].astype(np.float32))
            raws.append(te['raw'].astype(np.float32))
            speed=float(np.sqrt(np.mean(np.diff(te['centered'],axis=1)**2)))
            persist,acc0,acc1=persistence(model,xx,hh,sets[0][1],tr,te,args)
            # Actual clean frozen input of individual test conditions; no average input.
            labels=te['labels'];available=np.unique(labels);n=min(args.root_probes,len(available));chosen=available[np.floor(np.arange(n)*len(available)/n).astype(int)];local=[]
            for lab in chosen:
                j=int(np.flatnonzero(labels==lab)[0]);u=xx[j,a].copy()
                if not np.allclose(xx[j,a:b],u,atol=1e-7):raise RuntimeError('Nonconstant clean epoch input')
                z=clean_h[j,a:b+1];queries.append((u,z[[0,len(z)//2,-1]]));ends.append(z[-1]);tags.append(idx)
                for k in sorted(set([0,max(0,(b-a)//2),b-a-1])):local.append(search.info(z[k],u)[0])
            props.append([speed,float(np.mean(local)),np.nan,persist,acc0,acc1])
        print(f'  {TASKS[t]}: independent discovery / validation / test',flush=True)
    zz=[]
    for z in paths[0]:
        q=resample_path(z).reshape(-1,c.hidden);zz.append(q/max(np.linalg.norm(q),1e-12))
    _,_,vt=np.linalg.svd(np.concatenate(zz),full_matrices=False);frame=vt[:min(args.dim,c.hidden)].T
    features=np.stack([[signature(z,frame) for z in split] for split in paths])
    print(f'  Fixed-point search: {len(queries)} actual frozen inputs',flush=True)
    cats=search.solve(queries);dist=[];roots=[];info=[];root_epoch=[];root_cond=[];root_input=[]
    for k,(cat,end,tag) in enumerate(zip(cats,ends,tags)):
        r,i,d=search.relevant(cat,end);dist.append(d)
        for z,f in zip(cat['roots'],cat['info']):roots.append(z);info.append(f);root_epoch.append(tag);root_cond.append(k);root_input.append(queries[k][0])
    props=np.asarray(props);tags=np.asarray(tags);d=np.asarray(dist)
    for j in range(len(epochs)):props[j,2]=mean_finite(d[tags==j])
    C=max(z.shape[0] for z in paths[2]);T=max(z.shape[1] for z in paths[2]);N=c.hidden;E=len(epochs)
    traj=np.full((3,E,C,T,N),np.nan,np.float32);raw=np.full((E,C,T,N),np.nan,np.float32);shape=np.zeros((E,2),int)
    for s in range(3):
        for j,z in enumerate(paths[s]):
            n,m=z.shape[:2];traj[s,j,:n,:m]=z;shape[j]=[n,m]
    for j,z in enumerate(raws):n,m=z.shape[:2];raw[j,:n,:m]=z
    return dict(epochs=np.asarray(epochs),features=features,properties=props,frame=frame,trajectories=traj,raw_test_trajectories=raw,trajectory_shape=shape,roots=np.asarray(roots).reshape(-1,N),root_info=np.asarray(info).reshape(-1,3),root_epoch=np.asarray(root_epoch,int),root_condition=np.asarray(root_cond,int),root_input=np.asarray(root_input).reshape(-1,37),root_probe_epoch=tags,root_probe_distance=d,root_probe_input=np.stack([q[0] for q in queries]),root_probe_endpoint=np.asarray(ends),root_probe_found=np.isfinite(d))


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


def memberships(d,tau):
    z=-(d-d.min(1,keepdims=True))/tau;p=np.exp(z);return p/p.sum(1,keepdims=True)


def group_memberships(records,fits,K):
    # Cross-network matching uses discovery memberships only (no test leakage).
    for r,models in zip(records,fits):
        if K==1:
            r['discovery_membership']=np.ones((len(r['epochs']),1));r['test_membership']=r['discovery_membership'].copy();r['centroids']=r['features'][0].mean(0,keepdims=True);r['temperature']=1.;continue
        m=models[K-2];d=m.transform(r['features'][0])**2;tau=max(float(np.median(d.min(1))),1e-5)
        r['discovery_membership']=memberships(d,tau);r['test_membership']=memberships(m.transform(r['features'][2])**2,tau);r['centroids']=m.cluster_centers_.copy();r['temperature']=tau
    z=[r['discovery_membership']/np.maximum(np.linalg.norm(r['discovery_membership'],axis=0,keepdims=True),1e-12) for r in records]
    def match(i,j):
        sim=z[i].T@z[j];a,b=linear_sum_assignment(-sim);return b[np.argsort(a)],float(sim[a,b].mean())
    ref=int(np.argmax(np.mean([[match(i,j)[1] for j in range(len(z))] for i in range(len(z))],axis=1)));perms=[];scores=[]
    for j,r in enumerate(records):
        q,s=match(ref,j);q=np.arange(K) if j==ref else q;perms.append(q);scores.append(s)
        r['discovery_membership']=r['discovery_membership'][:,q];r['test_membership']=r['test_membership'][:,q];r['centroids']=r['centroids'][q]
    return np.asarray(perms),ref,np.asarray(scores)


def summarize(records,K):
    epoch=records[0]['epochs'];N=len(records);T=np.full((N,N_TASK,K),np.nan);P=np.full((N,K,4),np.nan);C=np.zeros((N,K,4),int);phase=np.full((N,N_TASK,5,K),np.nan)
    for i,r in enumerate(records):
        if not np.array_equal(epoch,r['epochs']):raise ValueError('Epoch grids differ')
        w=r['test_membership'];lab=w.argmax(1)
        for t in ORDER:T[i,t]=w[epoch[:,0]==t].mean(0)
        for j,(t,p) in enumerate(epoch):phase[i,t,p]=w[j]
        # F uses independently assigned test class, no pooling across networks.
        for k in range(K):
            for f in range(4):
                val=r['properties'][:,f];ok=np.isfinite(val)&(lab==k);C[i,k,f]=ok.sum()
                if ok.any():P[i,k,f]=val[ok].mean()
    z=T/np.maximum(T.sum(1,keepdims=True),1e-12);reuse=np.exp(-np.sum(z*np.log(np.maximum(z,1e-12)),axis=1))
    sharing=np.minimum(T[:,:,None,:],T[:,None,:,:]).sum(-1)
    return T,phase,reuse,sharing,P,C


def omnibus(P,selftest):
    rows=[]
    for j,key in enumerate(['State velocity','Local stability','Fixed-point proximity','Information persistence']):
        v=P[:,:,j];good=np.isfinite(v).all(1);n=int(good.sum());p=np.nan
        if not selftest and n==20 and v.shape[1]>=2:
            a=v[good]
            if np.all(np.ptp(a,axis=1)<1e-12):p=1.
            elif v.shape[1]==2:p=float(wilcoxon(a[:,0],a[:,1]).pvalue)
            else:p=float(friedmanchisquare(*a.T).pvalue)
        rows.append(dict(metric=key,n_complete=n,test='Wilcoxon' if v.shape[1]==2 else 'Friedman' if v.shape[1]>2 else 'None',p=p,holm_p=np.nan))
    valid=sorted([i for i,r in enumerate(rows) if np.isfinite(r['p'])],key=lambda i:rows[i]['p']);prev=0.
    for j,i in enumerate(valid):prev=max(prev,min(1.,(len(rows)-j)*rows[i]['p']));rows[i]['holm_p']=prev
    return rows


def get_path(r,s,i):
    a,b=r['trajectory_shape'][i];return r['trajectories'][s,i,:a,:b].astype(float)


def choose_examples(r,k,max_examples=3):
    w=r['discovery_membership'];epochs=r['epochs'];order=np.argsort(-w[:,k],kind='stable');out=[];seen=set();families=set()
    # Prefer different task families if a class occurs across them, then fill
    # with additional distinct tasks. All selection is discovery-only.
    for diverse in (True,False):
        for i in order:
            if np.argmax(w[i])!=k:continue
            task=int(epochs[i,0]);fam=int(FAMILIES[task])
            if task in seen or (diverse and fam in families):continue
            seen.add(task);families.add(fam);out.append(int(i))
            if len(out)==max_examples:return out
    return out


def plot_examples(r,K):
    """One common discovery PCA, one panel per motif, held-out paths.
    Grey: all other member epochs. Colored: discovery-selected representative.
    No averaging across incompatible stimulus/response condition labels.
    """
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    labels=r['discovery_membership'].argmax(1)
    pool=[]
    for i in range(len(labels)):
        z=resample_path(get_path(r,0,i))
        # Equal epoch weights in covariance, including 8/16-condition epochs.
        pool.append(z.reshape(-1,z.shape[-1])/np.sqrt(z.shape[0]*z.shape[1]))
    _,s,vt=np.linalg.svd(np.concatenate(pool),full_matrices=False)
    basis=vt[:3].T;frac=s[:3]**2/max(np.sum(s**2),1e-12)
    paths=[get_path(r,2,i)@basis for i in range(len(labels))]
    span=5
    ncols=min(4,K);nrows=int(np.ceil(K/ncols))
    fig,axs=plt.subplots(nrows,ncols,figsize=(4.2*ncols,4.4*nrows+.6),subplot_kw={'projection':'3d'},squeeze=False)
    cmap=plt.get_cmap('twilight_shifted')
    for k,a in enumerate(axs.ravel()):
        if k>=K:a.remove();continue
        ids=np.flatnonzero(labels==k)
        if len(ids):
            # The actual member nearest the discovery centroid, chosen without test data.
            rep=int(ids[np.argmin(np.linalg.norm(r['features'][0,ids]-r['centroids'][k],axis=1))])
            for i in ids:
                if i==rep:continue
                for row in paths[i]:a.plot(*row.T,color='#808080',lw=.8,alpha=.22)
            q=paths[rep]
            for lab,row in enumerate(q):
                col=cmap((lab%8)/8);ls='--' if len(q)==16 and lab>=8 else '-'
                a.plot(*row.T,color=col,lw=2.4,ls=ls,alpha=.97)
                a.scatter(*row[0],c=[col],s=24,marker='o',depthshade=False)
                a.scatter(*row[-1],c=[col],s=38,marker='^',depthshade=False)
                if len(row)>2:
                    step=(len(row)-2)//2;delta=row[step+1]-row[step]
                    if np.linalg.norm(delta)>1e-10:a.quiver(*row[step],*delta,color=col,arrow_length_ratio=.42,lw=1.2)
        else:a.text2D(.5,.5,'No assigned epoch',transform=a.transAxes,ha='center')
        a.set(xlim=(-span,span),ylim=(-span,span),zlim=(-span,span),xlabel=f'PC1 ({100*frac[0]:.1f}%)',ylabel=f'PC2 ({100*frac[1]:.1f}%)',zlabel=f'PC3 ({100*frac[2]:.1f}%)')
        a.set_box_aspect((1,1,1));a.view_init(elev=23,azim=-58);a.tick_params(labelsize=9,pad=1)
        for axis in (a.xaxis,a.yaxis,a.zaxis):axis.set_major_locator(MaxNLocator(4))
        a.set_title(f'D{k+1}',fontweight='bold',fontsize=15,pad=4)
    fig.suptitle('B  Dynamical motif trajectories | RNN 01',fontsize=17,fontweight='bold',y=.97)
    handles=[Line2D([0],[0],color='#808080',alpha=.5,label='Other epochs in motif'),Line2D([0],[0],color='#6486B1',lw=2.4,label='Representative epoch'),Line2D([0],[0],marker='o',ls='',color='#666666',label='Start'),Line2D([0],[0],marker='^',ls='',color='#666666',label='End')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.055),ncol=4,frameon=False,fontsize=10)
    fig.text(.5,.025,'Held-out condition-centered paths; common discovery PCA and scale; no cross-task trajectory averaging.',ha='center',fontsize=9)
    fig.subplots_adjust(top=.90,bottom=.12,left=.035,right=.96,wspace=.12,hspace=.15)
    return {'B':fig}


SIM_METRICS=['Manifold geometry','Neural subspace','State–velocity direction']


def similarity_descriptors(z):
    """Full neural space; invariant to permutation of condition labels.
    Geometry: condition-covariance eigenvalue spectra at 9 relative times.
    Subspace: up to 3 leading state axes in original neuron coordinates.
    Direction: signed state-to-velocity cross moment over relative time.
    """
    z=resample_path(z,9);C,T,N=z.shape
    if not np.isfinite(z).all() or np.linalg.norm(z)<1e-10:return None
    geom=np.zeros((T,N),float)
    for t in range(T):
        s=np.linalg.svd(z[:,t],compute_uv=False);geom[t,:len(s)]=s*s/C
    _,s,vt=np.linalg.svd(z.reshape(-1,N),full_matrices=False)
    rank=min(3,int(np.sum(s>max(s[0]*1e-6,1e-10))))
    if rank==0:return None
    U=vt[:rank].T
    v=np.diff(z,axis=1);mid=(z[:,1:]+z[:,:-1])/2
    cross=mid.reshape(-1,N).T@v.reshape(-1,N)
    g=geom.ravel();g=g/np.linalg.norm(g);norm=np.linalg.norm(cross)
    return g,U,cross.ravel()/norm if norm>1e-10 else None


def motif_similarity(records,K,selftest=False):
    """Discovery labels fixed before independent test comparison.
    Different-task pairs only. Diagonal = within motif, not self-similarity.
    RNN summaries equally weight matched motif pairs.
    """
    n=len(records);mat=np.full((n,3,K,K),np.nan);counts=np.zeros((n,3,K,K),int)
    comparison=np.full((n,3,2),np.nan);matched_counts=np.zeros((n,3),int)
    for ii,r in enumerate(records):
        labels=r['discovery_membership'].argmax(1);tasks=r['epochs'][:,0]
        desc=[similarity_descriptors(get_path(r,2,j)) for j in range(len(labels))]
        sums=np.zeros((3,K,K),float)
        for i in range(len(labels)):
            if desc[i] is None:continue
            gi,ui,fi=desc[i]
            for j in range(i+1,len(labels)):
                if tasks[i]==tasks[j] or desc[j] is None:continue
                gj,uj,fj=desc[j];a,b=sorted((int(labels[i]),int(labels[j])))
                vals=[float(np.clip(gi@gj,0,1)),float(np.clip(np.sum((ui.T@uj)**2)/max(ui.shape[1],uj.shape[1]),0,1)),float(np.clip(fi@fj,-1,1)) if fi is not None and fj is not None else np.nan]
                for m,v in enumerate(vals):
                    if np.isfinite(v):sums[m,a,b]+=v;counts[ii,m,a,b]+=1
        for a in range(K):
            for b in range(a,K):
                ok=counts[ii,:,a,b]>0
                mat[ii,ok,a,b]=sums[ok,a,b]/counts[ii,ok,a,b]
                if a!=b:mat[ii,:,b,a]=mat[ii,:,a,b];counts[ii,:,b,a]=counts[ii,:,a,b]
        for m in range(3):
            within=[];between=[];q=mat[ii,m]
            for a in range(K):
                for b in range(a+1,K):
                    if np.isfinite([q[a,a],q[b,b],q[a,b]]).all():
                        within.append((q[a,a]+q[b,b])/2);between.append(q[a,b])
            if within:comparison[ii,m]=[np.mean(within),np.mean(between)];matched_counts[ii,m]=len(within)
    # Separate family of 3 new paired tests. Original F tests unchanged.
    rows=[]
    for m,name in enumerate(SIM_METRICS):
        q=comparison[:,m];ok=np.isfinite(q).all(1);nn=int(ok.sum());diff=q[ok,0]-q[ok,1];p=np.nan
        if not selftest and nn==20:
            p=1. if np.all(np.abs(diff)<1e-12) else float(wilcoxon(diff,alternative='two-sided').pvalue)
        rows.append(dict(metric=name,n_complete=nn,within_mean=float(q[ok,0].mean()) if nn else np.nan,between_mean=float(q[ok,1].mean()) if nn else np.nan,mean_difference=float(diff.mean()) if nn else np.nan,test='Paired Wilcoxon (two-sided)',p=p,holm_p=np.nan))
    valid=sorted([i for i,r in enumerate(rows) if np.isfinite(r['p'])],key=lambda i:rows[i]['p']);prev=0.
    for j,i in enumerate(valid):
        prev=max(prev,min(1.,(len(rows)-j)*rows[i]['p']));rows[i]['holm_p']=prev
    return mat,counts,comparison,matched_counts,rows


def plot_similarity(records,K,args):
    mat,counts,comparison,matched_counts,rows=motif_similarity(records,K,args.self_test)
    n=len(records);names=[f'D{k+1}' for k in range(K)];x=np.arange(K)
    fig,axs=plt.subplots(2,3,figsize=(13,8.6),layout='constrained',gridspec_kw={'height_ratios':[1.2,1]})
    for m,name in enumerate(SIM_METRICS):
        a=axs[0,m];v=mean_finite(mat[:,m],0);nn=np.isfinite(mat[:,m]).sum(0)
        cmap=plt.get_cmap('RdBu_r' if m==2 else 'Blues').copy();cmap.set_bad('#E7E7E7')
        im=a.imshow(np.ma.masked_invalid(v),vmin=-1 if m==2 else 0,vmax=1,cmap=cmap)
        fig.colorbar(im,ax=a,shrink=.76,label='Similarity');a.set_xticks(x,names);a.set_yticks(x,names);a.set_title(name)
        for i in range(K):
            for j in range(K):
                val=v[i,j];text='—' if not np.isfinite(val) else f'{val:.2f}'+(f'\n(n={nn[i,j]})' if nn[i,j]<n else '')
                a.text(j,i,text,ha='center',va='center',fontsize=8 if K<=7 else 6.5,color='white' if np.isfinite(val) and (abs(val)>.67 if m==2 else val>.65) else '#222222')
        a=axs[1,m];q=comparison[:,m];q=q[np.isfinite(q).all(1)]
        if len(q):
            means=q.mean(0);se=sem(q);a.bar([0,1],means,color=['#6486B1','#C5CBD2'],alpha=.85,width=.6)
            if np.isfinite(se).all():a.errorbar([0,1],means,yerr=se,fmt='o',color='#333333',capsize=3,ms=5,zorder=4)
            for z in q:a.plot([0,1],z,'-o',color='#666666',alpha=.38,lw=.8,ms=3)
        else:a.text(.5,.5,'No matched motif pairs',transform=a.transAxes,ha='center')
        a.set_xticks([0,1],['Within motif','Between motifs']);a.set_ylabel('Similarity');a.axhline(0,color='#999999',lw=.7,ls=':');a.set_ylim(-1.05 if m==2 else 0,1.10)
        row=rows[m];p=row['holm_p'];effect=row['mean_difference']
        a.set_title(f'n={row["n_complete"]}; Δ={effect:+.3f}\n'+(f'Holm p={p:.3g}' if np.isfinite(p) else 'Descriptive'),fontsize=10)
    fig.suptitle('G  Within- and between-motif similarity',fontweight='bold',fontsize=16)
    fig.supxlabel(f'n = {n} RNNs; discovery labels, independent test paths; different-task pairs only.\nDiagonal = within motif; paired summaries use matched motif pairs; missing values not imputed.',fontsize=9)
    np.savez_compressed(args.output_dir/'Figure_2_motif_similarity.npz',K=K,metrics=np.asarray(SIM_METRICS),similarity=mat,similarity_mean=mean_finite(mat,0),epoch_pair_counts=counts,rnn_counts=np.isfinite(mat).sum(0),within_between=comparison,matched_motif_pair_counts=matched_counts)
    with (args.output_dir/'Figure_2_motif_similarity_statistics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for row in rows:print(row,flush=True)
    return fig



def figures(records,K,scan,perms,ref,sim,args):
    from matplotlib.patches import Rectangle
    from matplotlib.colors import ListedColormap,BoundaryNorm
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110})
    n=len(records);ks=np.arange(2,args.max_k+1);names=[f'D{k+1}' for k in range(K)];palette=plt.get_cmap('tab10')(np.arange(K)%10);figs={};x=np.arange(K)
    T,phase,reuse,share,P,counts=summarize(records,K);stats=omnibus(P,args.self_test)
    fig,a=plt.subplots(figsize=(7,4.1),layout='constrained');figs['A']=fig
    v=scan[:,:,2];m=v.mean(0);e=sem(v);a.plot(ks,m,'-o',color='#333333',ms=5,label='Mean ± SEM');a.fill_between(ks,m-e,m+e,color='#6486B1',alpha=.2)
    if K>1:
        a.axvline(K,color='#999999',ls='--');a.scatter(K,m[K-2],s=100,facecolor='white',edgecolor='#333333',zorder=4);a.annotate(f'K = {K}',(K,m[K-2]),xytext=(8,12),textcoords='offset points')
    else:a.text(.03,.03,'No supported discrete split; K = 1',transform=a.transAxes)
    a.axhline(0,color='#999999',lw=.7);a.set(xlabel='Number of dynamical motifs',ylabel='Validation score',xticks=ks,ylim=(-1,1));a.set_title('A  Dynamical motif identification',loc='left',fontweight='bold');a.legend(frameon=False,fontsize=8);fig.supxlabel(f'n = {n} RNNs; score = mean(ARI, silhouette)',fontsize=8)
    # B: one common PCA plot with K motif panels.
    figs.update(plot_examples(records[0],K))
    # C: all tasks, equal weight per existing computational epoch.
    m=T.mean(0);fig,a=plt.subplots(figsize=(max(5.2,1.0*K+2.7),7),layout='constrained');figs['C']=fig
    im=a.imshow(m,vmin=0,vmax=1,cmap='magma',aspect='auto');fig.colorbar(im,ax=a,label='Relative membership',shrink=.82);a.set_xticks(x,names);a.set_yticks(range(N_TASK),TASKS);a.set_xlabel('Dynamical motif');a.set_title('C  Task–motif loadings',loc='left',fontweight='bold')
    for i in range(N_TASK):
        j=int(np.argmax(m[i]));a.add_patch(Rectangle((j-.48,i-.48),.96,.96,fill=False,edgecolor='white',lw=1.5))
        for j in range(K):a.text(j,i,f'{m[i,j]:.2f}',ha='center',va='center',fontsize=8,color='black' if m[i,j]>.65 else 'white')
    fig.supxlabel(f'n = {n} RNNs; equal epoch weights; boxes = maximum',fontsize=8)
    # D: dominant group membership, not an assertion of exclusive recruitment.
    pmean=mean_finite(phase,0);fig,a=plt.subplots(figsize=(9,7.4),layout='constrained');figs['D']=fig
    color=np.full((N_TASK,5),K+1,int);color[:,0]=K;conf=np.full((N_TASK,5),np.nan)
    for t in ORDER:
        for p in range(1,5):
            if np.isfinite(pmean[t,p]).all():color[t,p]=np.argmax(pmean[t,p]);conf[t,p]=pmean[t,p,color[t,p]]
    cm=ListedColormap(list(palette)+['#B9B9B9','#F0F0F0']);a.imshow(color,cmap=cm,norm=BoundaryNorm(np.arange(-.5,K+2.5),K+2),aspect='auto')
    for t in ORDER:
        for p in range(5):
            v=color[t,p];s='Prep.' if v==K else '—' if v==K+1 else f'D{v+1} ({conf[t,p]:.2f})';a.text(p,t,s,ha='center',va='center',fontsize=8,color='white' if v<K and np.mean(palette[v,:3])<.55 else '#222222')
    a.set_xticks(range(5),PHASES);a.set_yticks(range(N_TASK),TASKS);a.set_title('D  Temporal recruitment of dynamical motifs',loc='left',fontweight='bold');fig.supxlabel(f'n = {n} RNNs; dominant class (mean membership); preparation and absent epochs not classified',fontsize=8)
    # E: display effective task counts only; task-wise sharing remains saved.
    fig,a=plt.subplots(figsize=(6.8,4.8),layout='constrained');figs['E']=fig
    a.bar(x,reuse.mean(0),yerr=sem(reuse),capsize=3,color=palette,alpha=.85)
    for k in range(K):a.scatter(np.full(n,k)+np.linspace(-.09,.09,n),reuse[:,k],s=11,color='#555555',alpha=.5)
    a.set(xticks=x,xticklabels=names,ylabel='Effective number of tasks',ylim=(0,20.8));a.set_title('E  Cross-task reuse',loc='left',fontweight='bold');fig.supxlabel(f'n = {n} RNNs; effective task count',fontsize=8)
    # F: display velocity and persistence only. All four properties, counts,
    # tests, and the original four-metric Holm correction are unchanged.
    fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout='constrained');figs['F']=fig
    ylabels=['Condition-specific RMS / step','Jacobian spectral radius','Nearest verified root RMS','Δ chance-corrected accuracy'];titles=['State velocity','Local stability','Fixed-point proximity','Information persistence']
    for j,a in zip((0,3),axs.ravel()):
        v=P[:,:,j];m=mean_finite(v,0);e=sem(v,0);a.bar(x,m,color=palette,alpha=.8);good=np.isfinite(e)&np.isfinite(m)
        if good.any():a.errorbar(x[good],m[good],yerr=e[good],fmt='none',color='#333333',capsize=3)
        for k in range(K):
            q=v[:,k];ok=np.isfinite(q);a.scatter((np.full(n,k)+np.linspace(-.09,.09,n))[ok],q[ok],s=13,color='#555555',alpha=.48)
        a.set_xticks(x,[f'{s}\nn={np.isfinite(v[:,k]).sum()}' for k,s in enumerate(names)]);a.set_ylabel(ylabels[j]);q=stats[j]['holm_p'];a.set_title(titles[j]+(f' | Holm p={q:.3g}' if np.isfinite(q) else ' | descriptive'))
        if j==3:a.axhline(0,color='#888888',ls='--',lw=.8)
    fig.suptitle('F  Dynamical properties of motifs',fontweight='bold');fig.supxlabel(f'One point per RNN; sensory-free {args.persistence_steps}-step retention',fontsize=8)
    # G: held-out cross-task motif similarity; original F tests unchanged.
    figs['G']=plot_similarity(records,K,args)
    for key,fig in figs.items():
        if args.self_test:fig.text(.99,.995,'Synthetic test',ha='right',va='top',fontsize=7,color='#B76C73')
        fig.savefig(args.output_dir/f'Figure_2{key}.png',dpi=300,facecolor='white')
    np.savez_compressed(args.output_dir/'Figure_2_group_results.npz',K=K,ks=ks,scan=scan,epochs=records[0]['epochs'],task_loadings=T,epoch_loadings=phase,reuse=reuse,sharing=share,properties=P,property_counts=counts,permutations=perms,alignment_reference=ref+1,alignment_cosine=sim,centroids=np.stack([r['centroids'] for r in records]),temperatures=np.array([r['temperature'] for r in records]),discovery_memberships=np.stack([r['discovery_membership'] for r in records]),test_memberships=np.stack([r['test_membership'] for r in records]))
    with (args.output_dir/'Figure_2_statistics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(stats[0]));writer.writeheader();writer.writerows(stats)
    for row in stats:print(row,flush=True)
    print(f'Alignment cosine mean {sim.mean():.3f}; minimum {sim.min():.3f}; reference RNN {ref+1:02d}',flush=True)
    if sim.min()<.5:print('WARNING: weak cross-network alignment; inspect assignments before claiming shared motifs.',flush=True)
    if K==1:print('No supported discrete separation; the single class is a descriptive aggregate, not evidence for one true motif.',flush=True)
    return figs


def cache_key(path,args):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    keys=['trials','dim','persistence_steps','root_probes','fp_steps','fp_newton','fp_chunk','fp_tol','merge_tol','stability_band','slow_q','max_seeds']
    return hashlib.sha256((VERSION+h.hexdigest()+json.dumps({k:getattr(args,k) for k in keys},sort_keys=True)).encode()).hexdigest()


def synthetic_checkpoints(root,n):
    root.mkdir(parents=True,exist_ok=True)
    for i in range(1,n+1):
        c=Config(hidden=12,seed=100+i);seed_all(c.seed);model=RateRNN(c)
        ck=dict(training_config={f.name:getattr(c,f.name) for f in fields(Config)},task_order=ORDER,task_names=TASKS,analysis_complete=True,analysis_version='commonK_v2_all_tasks',model_state_dict=model.state_dict(),analysis=dict(eligible=torch.ones(N_TASK,dtype=torch.bool)))
        path=root/f'RNN_{i:02d}.pt'
        if not path.exists():torch.save(ck,path)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',type=Path,default=FIG1);p.add_argument('--output-dir',type=Path,default=FIG2)
    p.add_argument('--trials',type=int,default=1024,help='Independent trials per task per split');p.add_argument('--dim',type=int,default=24);p.add_argument('--max-k',type=int,default=8);p.add_argument('--min-ari',type=float,default=.5);p.add_argument('--min-silhouette',type=float,default=.1)
    p.add_argument('--persistence-steps',type=int,default=12);p.add_argument('--root-probes',type=int,default=4);p.add_argument('--fp-steps',type=int,default=160);p.add_argument('--fp-newton',type=int,default=18);p.add_argument('--fp-chunk',type=int,default=128);p.add_argument('--fp-tol',type=float,default=1e-6);p.add_argument('--merge-tol',type=float,default=.001);p.add_argument('--stability-band',type=float,default=.01);p.add_argument('--slow-q',type=float,default=1e-3);p.add_argument('--max-seeds',type=int,default=16)
    p.add_argument('--cpu',action='store_true');p.add_argument('--no-show',action='store_true');p.add_argument('--force',action='store_true');p.add_argument('--self-test',action='store_true');args=p.parse_args();n=20
    if args.self_test:
        n=2;args.trials=256;args.dim=8;args.max_k=4;args.root_probes=2;args.fp_steps=8;args.fp_newton=4;args.fp_chunk=96;args.max_seeds=6;args.output_dir=args.output_dir.parent/(args.output_dir.name+'_self_test');args.input_dir=args.output_dir/'synthetic_checkpoints';synthetic_checkpoints(args.input_dir,n)
    if args.trials<128 or args.dim<3 or not 2<=args.max_k<=10 or min(args.root_probes,args.fp_steps,args.fp_newton,args.fp_chunk,args.max_seeds,args.persistence_steps)<1:p.error('Invalid settings')
    paths=[args.input_dir/f'RNN_{i:02d}.pt' for i in range(1,n+1)];missing=[str(x) for x in paths if not x.is_file()]
    if missing:raise FileNotFoundError('Missing checkpoints:\n'+'\n'.join(missing))
    args.output_dir.mkdir(parents=True,exist_ok=True);cache=args.output_dir/'conditional_motif_cache_v1';cache.mkdir(exist_ok=True)
    if args.no_show:plt.switch_backend('Agg')
    device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu');torch.set_num_threads(2);records=[];scores=[];fits=[]
    print(f'{device}; n={n}; output {args.output_dir}; no retraining',flush=True)
    with threadpool_limits(limits=2):
        for i,path in enumerate(paths,1):
            print(f'===== RNN {i:02d}/{n} =====',flush=True);key=cache_key(path,args);cp=cache/f'RNN_{i:02d}_conditional.npz';r=None
            if cp.exists() and not args.force:
                with np.load(cp,allow_pickle=False) as z:
                    if str(z['cache_key'])==key:r={k:z[k] for k in z.files if k!='cache_key'}
            if r is None:
                r=analyze(path,device,args);tmp=cp.with_suffix('.tmp.npz');np.savez_compressed(tmp,cache_key=key,**r);tmp.replace(cp)
            else:print('  Reused conditional motif cache',flush=True)
            s,m=cluster_scan(r,args);scores.append(s);fits.append(m);records.append(r)
            print(f'  root probe coverage {np.mean(r["root_probe_found"]):.3f}',flush=True)
        K,scan=choose_k(scores,args);print(f'Common K = {K}; candidate means [ARI, silhouette, score]:\n{scan.mean(0)}',flush=True)
        perms,ref,sim=group_memberships(records,fits,K);figures(records,K,scan,perms,ref,sim,args)
    print(f'Finished Figure_2A–G (B: {K} motif panels): {args.output_dir}',flush=True)
    if args.no_show:plt.close('all')
    else:plt.show()


if __name__=='__main__':main()
