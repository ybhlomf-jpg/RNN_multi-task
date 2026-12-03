"""Figure 1: 20 independent RNNs, fixed curriculum.
Figure 1A: functional rank selection; 1B: positive-contribution NMF loadings;
1C: dose-integrated excess accuracy drop; 1D: loading–effect association;
1E: preferred versus non-preferred motif perturbation. Figures 1A and
1C–1E use the same 0–100% trapezoidal dose-average metric.
Figures 1F–1H add node/edge overlap and matched recurrent perturbations.
Save model checkpoints and only eight group figures; common validation-selected K.
All 20 tasks enter rank selection and the group B/C/D matrices, regardless of accuracy.
E/G/H use all tasks with a mathematically defined preference contrast, without accuracy filtering.
Run: python fig1_structural_motifs_20_RNNs_commonK.py
Smoke test: python fig1_structural_motifs_20_RNNs_commonK.py --quick --no-show
Dependencies: torch, numpy, scipy, scikit-learn, matplotlib
"""
import argparse
import random
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning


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


def trials(task, n, rng, c):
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
    start = int(rng.integers(3,6))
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


def task_loss(z,y,mask):
    # Equal trial weights; response and pre-response fixation each have separate weights.
    per=F.cross_entropy(z.transpose(1,2),y,reduction='none')
    resp=(per*mask).sum(1)/mask.sum(1).clamp_min(1)
    # exclude transition grace window, where the output is not yet scored
    pre=(~mask)&(y==0)
    fix=(per*pre).sum(1)/pre.sum(1).clamp_min(1)
    return resp.mean()+.25*fix.mean()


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


def train(c,device,capture=None):
    model=RateRNN(c).to(device)
    if capture is not None: capture(model)
    opt=torch.optim.AdamW(model.parameters(),lr=c.lr,weight_decay=1e-5)
    rng=np.random.default_rng(c.seed+100)
    val=tensor_batch(ORDER,c.val_n,np.random.default_rng(c.seed+200),c,device)
    # row=learning stage; column=task. Evaluate every task, even future tasks.
    hist=[]; steps=[]
    for stage,task in enumerate(ORDER):
        model.train()
        for step in range(1,c.max_steps+1):
            if stage==0 or c.replay_fraction==0:
                batch=tensor_batch(task,c.batch,rng,c,device)
            else:
                # replay previous tasks only; no future-task data enter training
                n_old=max(1,min(c.batch-1,round(c.batch*c.replay_fraction)))
                old=int(rng.choice(ORDER[:stage]))
                b1=tensor_batch(task,c.batch-n_old,rng,c,device)
                b2=tensor_batch(old,n_old,rng,c,device)
                batch=tuple(torch.cat([a,b],dim=0) for a,b in zip(b1,b2))
            x,y,mask,_=batch
            opt.zero_grad(set_to_none=True)
            z,h=model(x)
            loss=task_loss(z,y,mask)+1e-4*h.square().mean()
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            if step%c.check_every==0 or step==c.max_steps:
                model.eval(); a,_=evaluate(model,val,N_TASK,c); model.train()
                prev=a[:stage]; old_mean=prev.mean() if stage else 1.; old_min=prev.min() if stage else 1.
                if step>=c.min_steps and a[stage]>=c.target_new and old_mean>=c.target_old_mean and old_min>=c.target_old_min: break
        model.eval(); a,_=evaluate(model,val,N_TASK,c)
        hist.append(a); steps.append(step)
        if capture is not None: capture(model)
        print(f'Stage {stage+1:02d}/20 | {TASKS[task]:14s} | steps {step:4d} | new {a[stage]:.3f} | learned mean {a[:stage+1].mean():.3f}',flush=True)
    return model,np.array(hist),np.array(steps)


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


def normalized_loadings(A):
    """Row-normalized positive-contribution NMF loadings; not causal dependence."""
    return A / (A.sum(axis=1, keepdims=True) + 1e-15)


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


def participation(M):
    a=np.abs(M)
    return np.concatenate([a.sum(axis=2),a.sum(axis=1)],axis=1)


def overlap_matrix(a):
    a=np.abs(a.reshape(len(a),-1))
    a=a/np.maximum(a.sum(1,keepdims=True),1e-15)
    return np.minimum(a[:,None,:],a[None,:,:]).sum(-1)


def analyze_f(c,W,masks,M,record=None):
    rng=np.random.default_rng(c.seed+810); bins=weight_bins(W,c.strength_bins)
    node=overlap_matrix(participation(M)); edge=overlap_matrix(M)
    ns=[]; es=[]
    for _ in range(max(24,c.null_repeats)):
        sh=np.stack([W*shuffle_mask(m,bins,rng) for m in masks])
        ns.append(overlap_matrix(participation(sh))); es.append(overlap_matrix(sh))
    dn=node-np.mean(ns,0); de=edge-np.mean(es,0)
    good=np.linalg.norm(M.reshape(c.motifs,-1),axis=1)>1e-12
    ok=good[:,None]&good[None,:]; labels=[f'S{k+1}' for k in range(c.motifs)]
    off=np.triu(ok,1)
    if record is not None: record.update(F_node=node,F_edge=edge,F_node_delta=dn,F_edge_delta=de,F_valid=off)
    if off.any(): print(f'F | node overlap {node[off].mean():.3f} (vs null {dn[off].mean():+.3f}); edge overlap {edge[off].mean():.3f} (vs null {de[off].mean():+.3f})',flush=True)
    return record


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


def preferred_sets(load,eligible):
    pred=(load>=load.max(1,keepdims=True)-1e-12)&(load.max(1,keepdims=True)>1e-12)
    valid=eligible&(pred.sum(1)==1)
    if not valid.all():
        print('G/H | Undefined unique preferred motif (zero or tied loading): '+
              ', '.join(TASKS[t] for t in np.flatnonzero(~valid)),flush=True)
    return pred&valid[:,None],valid


def matched_downscale(a,b):
    na=np.linalg.norm(a); nb=np.linalg.norm(b); n=min(na,nb)
    if n<=1e-12: return None
    return a*(n/na),b*(n/nb),n


def auc_excess(c,target,null):
    ex=100*(np.mean(null,axis=0)-target)
    return dose_average(np.column_stack([np.zeros(N_TASK),ex]),c)


def excess_for_delta(model,c,W,test,delta,rng,bins):
    n=np.linalg.norm(delta)
    mask=np.divide(delta,W,out=np.zeros_like(delta),where=W!=0)
    target=evaluate_doses(model,test,c,delta); null=[]
    for _ in range(c.null_repeats):
        d=W*shuffle_mask(mask,bins,rng); d*=n/max(np.linalg.norm(d),1e-15)
        null.append(evaluate_doses(model,test,c,d))
    return auc_excess(c,target,null)


def analyze_g(model,c,device,W,M,load,eligible,test,record=None):
    """Same target tasks, recurrent perturbation norm, and test trials.
    Node intervention weakens outgoing recurrent weights of activity clusters only.
    This is NOT complete neuronal silencing; readout and input remain fixed.
    """
    from sklearn.cluster import KMeans
    tv=task_variance(model,c,device)
    group=KMeans(n_clusters=c.motifs,n_init=20,random_state=c.seed+821).fit_predict(tv)
    pred,valid=preferred_sets(load,eligible)
    rng=np.random.default_rng(c.seed+830); bins=weight_bins(W,c.strength_bins)
    pairs=[]; ids=[]
    for k in range(c.motifs):
        target=pred[:,k]; other=valid&~target
        if not target.any() or not other.any(): continue
        # Select node cluster using discovery task variance, never test effects.
        scores=[tv[group==j][:,target].mean() if np.any(group==j) else -np.inf for j in range(c.motifs)]
        j=int(np.argmax(scores)); node=W*(group==j)[None,:]
        matched=matched_downscale(M[k],node)
        if matched is None: continue
        edge,node,n=matched
        e=excess_for_delta(model,c,W,test,edge,rng,bins)
        u=excess_for_delta(model,c,W,test,node,rng,bins)
        pairs.append([[u[target].mean(),u[other].mean()],[e[target].mean(),e[other].mean()]]); ids.append(k)
        print(f'G | S{k+1} vs node cluster {j+1} | {target.sum()} target tasks | norm {n:.4f} | node selectivity {pairs[-1][0][0]-pairs[-1][0][1]:+.2f} pp | edge selectivity {pairs[-1][1][0]-pairs[-1][1][1]:+.2f} pp',flush=True)
    if record is not None: record.update(G_pairs=np.asarray(pairs,dtype=float).reshape(-1,2,2),G_ids=np.asarray(ids,dtype=int))
    return record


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


def shared_excess(model,c,W,test,delta,shared,rng):
    target=evaluate_doses(model,test,c,delta); null=[]; sims=[]; moves=[]
    for _ in range(c.null_repeats):
        d,n,s=node_preserving_null(delta,W,shared,rng)
        if n>0:
            null.append(evaluate_doses(model,test,c,d)); sims.append(s); moves.append(n)
    if not null: return None
    print(f'H | constrained nulls {len(null)}/{c.null_repeats} | mean moves {np.mean(moves):.0f} | mean target/null cosine {np.mean(sims):.3f}',flush=True)
    if np.mean(sims)>.95: print('WARNING: H nulls remain close to target; interpret cautiously.',flush=True)
    return auc_excess(c,target,null)


def analyze_h(model,c,W,M,load,eligible,test,record=None):
    """All eligible unordered pairs; original shared subset, matched norm,
    per-motif node-preserving null and dose AUC. No selection on test effects.
    """
    pred,valid=preferred_sets(load,eligible); N=W.shape[0]; K=c.motifs
    p=participation(M); p=p[:,:N]+p[:,N:]; p=p/np.maximum(p.sum(1,keepdims=True),1e-15)
    total=K*(K-1)//2
    contrasts=np.full((K,K),np.nan); results=[]; skipped=[]
    for a in range(K):
        for b in range(a+1,K):
            name=f'S{a+1}–S{b+1}'; ga,gb=pred[:,a],pred[:,b]
            if not ga.any() or not gb.any():
                skipped.append((name,'No distinct eligible preferred task groups')); continue
            joint=np.minimum(p[a],p[b]); ov=float(joint.sum()); order=np.argsort(-joint,kind='stable')
            shared=order[joint[order]>1e-15][:max(4,N//2)]
            if len(shared)<4:
                skipped.append((name,'Too few shared neurons')); continue
            ix=np.zeros(N,dtype=bool); ix[shared]=True
            inside=ix[:,None]&ix[None,:]&~np.eye(N,dtype=bool)
            matched=matched_downscale(M[a]*inside,M[b]*inside)
            if matched is None:
                skipped.append((name,'No nonzero matched shared-subnetwork perturbation')); continue
            da,db,n=matched
            # Independent reproducible pair seeds; preserve original S1–S2 seed.
            rng=np.random.default_rng(c.seed+840+a*K+b-1)
            print(f'H | {name} | overlap {ov:.3f} | {len(shared)}/{N} shared units | norm {n:.4f}',flush=True)
            ea=shared_excess(model,c,W,test,da,shared,rng)
            eb=shared_excess(model,c,W,test,db,shared,rng)
            if ea is None or eb is None:
                skipped.append((name,'No feasible randomized node-preserving control')); continue
            v=np.array([[ea[ga].mean(),eb[ga].mean()],[ea[gb].mean(),eb[gb].mean()]])
            ca=float(v[0,0]-v[0,1]); cb=float(v[1,1]-v[1,0])
            contrasts[a,b]=ca; contrasts[b,a]=cb; results.append((a,b,ca,cb))
            print(f'H | {name} | n={ga.sum()}/{gb.sum()} tasks | S{a+1}-preferred contrast {ca:+.2f} pp | '
                  f'S{b+1}-preferred contrast {cb:+.2f} pp | interaction {ca+cb:+.2f} pp',flush=True)
    if record is not None: record.update(H_contrasts=contrasts,H_pairs=np.asarray(results,dtype=float).reshape(-1,4),H_total=total,H_skipped=skipped)
    for name,reason in skipped:
        print(f'H | skipped {name}: {reason}',flush=True)
    return record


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


def sem(v):
    v=np.asarray(v,float); return v.std(0,ddof=1)/np.sqrt(len(v)) if len(v)>1 else np.zeros(v.shape[1:])


def paired(ax,v,labels,colors=('#6486B1','#BFC5CC')):
    v=np.asarray(v,float).reshape(-1,2); v=v[np.isfinite(v).all(1)]
    ax.axhline(0,color='#999999',ls=':',lw=.8); ax.set_xticks([0,1],labels); ax.set_xlim(-.55,1.55)
    if not len(v): ax.text(.5,.5,'No eligible networks',ha='center',transform=ax.transAxes); return
    ax.bar([0,1],v.mean(0),width=.55,color=colors,alpha=.8)
    for z in v: ax.plot([0,1],z,'-o',color='#555555',alpha=.35,lw=.8,ms=3)
    ax.errorbar([0,1],v.mean(0),yerr=sem(v),fmt='o',color='#333333',capsize=4,zorder=5); ax.margins(y=.2)


VERSION='commonK_v2_all_tasks'

def config_for(args,i):
    c=Config(seed=args.seed+10000*(i-1))
    if args.quick:
        c.hidden=24;c.batch=16;c.min_steps=2;c.max_steps=2;c.check_every=2;c.val_n=16;c.test_n=16;c.sensitivity_batches=2;c.sensitivity_n=16;c.null_repeats=2;c.motifs=3;c.min_motifs=2;c.max_motifs=4;c.nmf_iter=150
    return c


def load_checkpoint(path,c):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    if ck.get('training_config')!=pack(asdict(c)) or ck.get('task_order')!=ORDER:
        raise RuntimeError(f'Incompatible checkpoint {path}; use --overwrite or another directory.')
    return ck


def restore_model(ck,c,device):
    model=RateRNN(c).to(device); model.load_state_dict(ck['model_state_dict']); model.eval()
    return model


def cleanup(device):
    import gc
    gc.collect()
    if device.type=='cuda': torch.cuda.empty_cache()


def train_and_scan(i,c,device,root,overwrite):
    path=root/f'RNN_{i:02d}.pt'; seed_all(c.seed)
    if path.exists() and not overwrite:
        ck=load_checkpoint(path,c)
        if ck.get('rank_scan_version')==VERSION and 'rank_scan' in ck:
            print(f'RNN {i:02d}: cached validation scan',flush=True)
            return unpack(ck['rank_scan'])['scores']
        model=restore_model(ck,c,device)
    else:
        states=[]
        def capture(model): states.append({k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        model,hist,steps=train(c,device,capture)
        ck=dict(training_config=pack(asdict(c)),task_order=list(ORDER),task_names=list(TASKS),seed=c.seed,model_index=i,model_state_dict=states[-1],stage_state_dicts=states,stage_accuracy=pack(hist),stage_steps=pack(steps),analysis_complete=False)
        save_ck(path,ck); print(f'Saved 21 model states: {path}',flush=True)
    W=model.Wrec.detach().cpu().numpy().astype(np.float64)
    if ck.get('rank_scan_version')=='commonK_v1' and 'S' in ck.get('rank_scan',{}):
        S=unpack(ck['rank_scan']['S'])
        print(f'RNN {i:02d}: reuse discovery saliency; recompute K scores for all tasks',flush=True)
    else:
        S,_=saliency(model,c,device,c.seed+300)
    selection=tensor_batch(ORDER,c.val_n,np.random.default_rng(c.seed+350),c,device)
    scan=scan_ranks(model,c,device,W,S,selection)
    ck['rank_scan']=pack(scan); ck['rank_scan_version']=VERSION; ck['analysis_complete']=False
    save_ck(path,ck); scores=scan['scores']; del model,selection,ck,scan; cleanup(device)
    return scores


def analyze_network(i,c,device,root,K):
    path=root/f'RNN_{i:02d}.pt'; ck=load_checkpoint(path,c)
    if ck.get('analysis_complete') and ck.get('analysis_version')==VERSION and ck.get('common_K')==K:
        print(f'RNN {i:02d}: cached common-K analysis',flush=True); return unpack(ck['analysis'])
    seed_all(c.seed); model=restore_model(ck,c,device); scan=unpack(ck['rank_scan']); c.motifs=int(K)
    W=model.Wrec.detach().cpu().numpy().astype(np.float64)
    A,masks,M,_,_=factor(scan['S'],W,c,c.seed+302); load=normalized_loadings(A)
    test=tensor_batch(ORDER,c.test_n,np.random.default_rng(c.seed+400),c,device)
    base,drop,null_a=test_motifs(model,c,device,W,masks,M,test,seed=c.seed+500)
    excess=dose_average(excess_by_dose(drop,null_a),c); eligible=scan['eligible']
    assert eligible.shape==(N_TASK,) and eligible.all(), 'All-task rank scan required.'
    r={k:v for k,v in scan.items() if k!='S'}
    r.update(index=i,seed=c.seed,K=K,base=base,load=load,masks=masks,M=M,excess=excess,drop=drop,null_drop=null_a,final_agreement=np.asarray(agreement(load,excess,eligible)))
    analyze_f(c,W,masks,M,r); analyze_g(model,c,device,W,M,load,eligible,test,r); analyze_h(model,c,W,M,load,eligible,test,r)
    ck['analysis']=pack(r); ck['analysis_complete']=True; ck['analysis_version']=VERSION; ck['common_K']=K
    save_ck(path,ck); del model,test,ck,scan; cleanup(device)
    return r


def align(records):
    from scipy.optimize import linear_sum_assignment
    L=[r['load']/np.maximum(np.linalg.norm(r['load'],axis=0,keepdims=True),1e-15) for r in records]
    def match(i,j):
        sim=L[i].T@L[j]; a,b=linear_sum_assignment(-sim)
        return b[np.argsort(a)],float(sim[a,b].mean())
    n=len(L); ref=int(np.argmax(np.mean([[match(i,j)[1] for j in range(n)] for i in range(n)],axis=1)))
    p=[]; scores=[]
    for j in range(n):
        q,v=match(ref,j)
        if j==ref: q=np.arange(L[ref].shape[1])
        p.append(q); scores.append(v); print(f'Alignment RNN {j+1:02d}: cosine {v:.3f}, order {q+1}',flush=True)
    return p,ref,scores


def mean_available(v):
    v=np.asarray(v,float); n=np.isfinite(v).sum(0)
    return np.divide(np.nansum(v,axis=0),n,out=np.full(n.shape,np.nan),where=n>0),n


def summaries(records):
    E=[]; G=[]; H=[]; F=[]
    for r in records:
        l=r['load']; x=r['excess']; good=r['eligible']&(l.max(1)>1e-12)
        pr=(l>=l.max(1,keepdims=True)-1e-12)&(l.max(1,keepdims=True)>1e-12); ids=np.flatnonzero(good&pr.any(1)&(~pr).any(1))
        if len(ids)!=N_TASK:
            print(f'E | RNN {r["index"]:02d}: {len(ids)}/{N_TASK} tasks have a defined preferred/other contrast (zero or all-tied loadings excluded only).',flush=True)
        E.append([np.mean([x[i,pr[i]].mean() for i in ids]),np.mean([x[i,~pr[i]].mean() for i in ids])] if len(ids) else [np.nan]*2)
        ok=r['F_valid'].astype(bool); F.append([r['F_node_delta'][ok].mean(),r['F_edge_delta'][ok].mean()] if ok.any() else [np.nan]*2)
        g=r['G_pairs']; G.append(g.mean(0) if len(g) else np.full((2,2),np.nan))
        h=r['H_pairs'][:,2:]; H.append([np.mean((h[:,0]>1e-9)&(h[:,1]>1e-9)),h.sum(1).mean()] if len(h) else [np.nan]*2)
    return tuple(map(np.asarray,(E,F,G,H)))


def group_stats(endpoints,exploratory):
    from scipy.stats import wilcoxon
    stats={}
    for key,v in endpoints.items():
        v=np.asarray(v,float); v=v[np.isfinite(v)]; p=np.nan
        if not exploratory and len(v)>=3: p=1. if np.all(v==0) else float(wilcoxon(v).pvalue)
        stats[key]=[len(v),float(v.mean()) if len(v) else np.nan,p,np.nan]
    order=sorted([k for k,v in stats.items() if np.isfinite(v[2])],key=lambda k:stats[k][2]); prev=0.
    for i,k in enumerate(order):
        prev=max(prev,min(1.,(len(endpoints)-i)*stats[k][2])); stats[k][3]=prev
    for k,v in stats.items(): print(f'Group {k}: n={v[0]} mean={v[1]:+.4f} p={v[2]:.4g} Holm p={v[3]:.4g}',flush=True)
    return stats


def group_figures(records,root,K,quick):
    from matplotlib.patches import Rectangle
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120})
    n=len(records); figs={}; ks=records[0]['ks']; scores=np.array([r['scores'][:,2] for r in records]); exploratory=bool(quick)
    p,ref,sim=align(records)
    L=np.mean([r['load'][:,q] for r,q in zip(records,p)],0); X=np.mean([r['excess'][:,q] for r,q in zip(records,p)],0)
    good=np.ones(N_TASK,dtype=bool)  # all B/C cells enter D, including zero loadings
    pred=(L>=L.max(1,keepdims=True)-1e-12)&(L.max(1,keepdims=True)>1e-12)
    labels=[f'S{k+1}' for k in range(K)]; names=[TASKS[t] for t in ORDER]
    for r,q,v in zip(records,p,sim):
        path=root/f'RNN_{r["index"]:02d}.pt'; ck=torch.load(path,map_location='cpu',weights_only=False)
        ck['group_alignment']=pack(dict(common_K=K,reference_index=records[ref]['index'],permutation=q,cosine=float(v),n_models=n,group_D_eligible=good)); save_ck(path,ck)
    # A: group mean validation score, not the distribution of individual optima.
    fig,a=plt.subplots(figsize=(7,4.2),layout='constrained'); figs['A']=fig
    m=scores.mean(0); err=sem(scores); a.fill_between(ks,m-err,m+err,color='#6486B1',alpha=.23)
    a.plot(ks,m,'-o',color='#333333',lw=2.2,ms=5,label='Mean ± SEM'); chosen=int(np.flatnonzero(ks==K)[0]); a.axvline(K,color='#999999',ls='--',lw=1); a.scatter([K],[m[chosen]],s=95,facecolors='white',edgecolors='#333333',zorder=5); a.annotate(f'K = {K}',(K,m[chosen]),xytext=(7,10),textcoords='offset points'); a.axhline(0,color='#999999',ls=':',lw=.8)
    a.set(xlabel='Number of motifs',ylabel='Mean rank agreement',xticks=ks,ylim=(-1.02,1.02),title='A  Motif number selection'); a.legend(frameon=False); fig.supxlabel(f'n = {n} RNNs',fontsize=9)
    # B and C: exactly the matrices used by D, with common ordering and boxes.
    lim=max(float(np.abs(X).max()),1e-6)
    for panel,v,title,cmap,lo,hi,unit in [('B',L,'Task–motif loadings','magma',0,1,'Relative loading'),('C',X,'Motif perturbation (0–100% AUC)','RdBu_r',-lim,lim,'Mean excess accuracy drop (pp)')]:
        fig,a=plt.subplots(figsize=(6.4,6.7),layout='constrained'); figs[panel]=fig
        im=a.imshow(v,cmap=cmap,vmin=lo,vmax=hi,aspect='auto'); fig.colorbar(im,ax=a,shrink=.85,label=unit)
        a.set_xticks(range(K),labels); a.set_yticks(range(N_TASK),names); a.set_xlabel('Structural motif'); a.set_title(f'{panel}  {title}',loc='left',fontweight='bold')
        for i,j in np.argwhere(pred):
            a.add_patch(Rectangle((j-.48,i-.48),.96,.96,fill=False,edgecolor='white',lw=1.6)); a.add_patch(Rectangle((j-.45,i-.45),.90,.90,fill=False,edgecolor='black',lw=.8))
        fig.supxlabel(f'n = {n} RNNs | Boxes: largest mean loading in B',fontsize=8,color='#555555')
    # D: descriptive correlation of the group matrices, not individual rhos.
    fig,a=plt.subplots(figsize=(5.5,4.6),layout='constrained'); figs['D']=fig
    x=L.ravel(); y=X.ravel(); rho=np.nan
    for k in range(K): a.scatter(L[:,k],X[:,k],s=26,alpha=.68,color=plt.get_cmap('tab20')(k%20),edgecolors='none',label=labels[k])
    if len(x)>1 and np.ptp(x)>1e-12 and np.ptp(y)>1e-12:
        rho=rank_agreement(x,y); xx=np.linspace(x.min(),x.max(),100); slope,intercept=np.polyfit(x,y,1); a.plot(xx,slope*xx+intercept,color='#333333',lw=1.6)
    a.axhline(0,color='#999999',lw=.8,ls=':'); a.set(xlabel='Relative loading',ylabel='Mean excess accuracy drop (pp)',xlim=(-.025,1.025)); a.set_title('D  Loading–perturbation association',loc='left',fontweight='bold')
    a.text(.03,.97,(f'Spearman ρ = {rho:.3f}' if np.isfinite(rho) else 'Spearman ρ undefined')+f'\n{good.sum()} tasks × {K} motifs',transform=a.transAxes,va='top',fontsize=10,bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=2)); a.legend(frameon=False,fontsize=8,ncol=min(3,K),loc='lower right')
    print(f'D | mean B vs mean C: rho={rho:.4f}; {good.sum()} tasks; no cell-level p-value.',flush=True)
    E,F,G,H=summaries(records); gs=G[:,:,0]-G[:,:,1]
    stats=group_stats({'E':E[:,0]-E[:,1],'F_node':F[:,0],'F_edge':F[:,1],'G':gs[:,1]-gs[:,0],'H':H[:,1]},exploratory)
    def stat(key):
        nn,mean,_,q=stats[key]; return f'n = {nn} RNNs; mean = {mean:+.2f}'+(f'\nHolm p = {q:.3g}' if np.isfinite(q) else '\nDescriptive only')
    def annotate(ax,key): ax.text(.03,.97,stat(key),transform=ax.transAxes,va='top',fontsize=9,bbox=dict(facecolor='white',edgecolor='none',alpha=.85))
    # E: one paired line per network.
    fig,a=plt.subplots(figsize=(5.0,4.8),layout='constrained'); figs['E']=fig; paired(a,E,['High loading','Other motifs']); a.set_ylabel('Mean excess accuracy drop (pp)'); a.set_title('E  Preferred motif dependence',loc='left',fontweight='bold'); annotate(a,'E'); fig.supxlabel('Each line: one RNN; mean ± SEM',fontsize=9,color='#555555')
    # F: same alignment on both motif axes.
    mats=[]
    for key in ['F_node','F_edge','F_node_delta','F_edge_delta']:
        values=[]
        for r,q in zip(records,p):
            valid=np.linalg.norm(r['M'].reshape(K,-1),axis=1)>1e-12; ok=valid[:,None]&valid[None,:]; values.append(np.where(ok,r[key],np.nan)[np.ix_(q,q)])
        mats.append(mean_available(values))
    fig,axs=plt.subplots(1,2,figsize=(max(9,1.05*K+4),5.2),layout='constrained'); figs['F']=fig
    for a,(v,counts),(d,_),title in zip(axs,mats[:2],mats[2:],['Neuronal participation','Connection overlap']):
        im=a.imshow(v,vmin=0,vmax=1,cmap='Blues'); a.set_xticks(range(K),labels); a.set_yticks(range(K),labels); a.set_title(title)
        for i,j in np.argwhere(np.isfinite(v)):
            txt=f'{v[i,j]:.2f}' if i==j else f'{v[i,j]:.2f}\n({d[i,j]:+.2f})'
            if counts[i,j]<n: txt+=f'\nn={counts[i,j]}'
            a.text(j,i,txt,ha='center',va='center',fontsize=8 if K<=7 else 6,color='white' if v[i,j]>.65 else '#222222')
    fig.colorbar(im,ax=list(axs),shrink=.75,label='Weighted overlap'); fig.suptitle('F  Neuronal sharing and connectivity differentiation',fontweight='bold'); fig.supxlabel(f'n ≤ {n} RNNs per cell; observed overlap (observed − shuffled mean)\nNode and edge null baselines differ',fontsize=9,color='#555555')
    # G: preserve two panels and the matched recurrent intervention.
    fig,(a,b)=plt.subplots(1,2,figsize=(9,4.7),layout='constrained'); figs['G']=fig; g=G[np.isfinite(G).all((1,2))]; xx=np.array([0.,1.]); width=.30
    if len(g):
        for j,color in enumerate(['#6486B1','#BFC5CC']):
            pos=xx+(j-.5)*width; a.bar(pos,g[:,:,j].mean(0),width=width*.92,color=color,alpha=.8,label=['Preferred tasks','Other tasks'][j]); a.errorbar(pos,g[:,:,j].mean(0),yerr=sem(g[:,:,j]),fmt='none',ecolor='#333333',capsize=3)
            for z in g[:,:,j]: a.plot(pos,z,'-o',color='#555555',alpha=.22,lw=.7,ms=2.5)
        a.legend(frameon=False,fontsize=8)
    else: a.text(.5,.5,'No eligible networks',ha='center',transform=a.transAxes)
    a.axhline(0,color='#999999',ls=':',lw=.8); a.set_xticks([0,1],['Node-based','Edge-based']); a.set(ylabel='Mean excess accuracy drop (pp)',title='Task dependence',xlim=(-.55,1.55))
    paired(b,gs,['Node-based','Edge-based'],('#BFC5CC','#6486B1')); b.set(ylabel='Preferred − other (pp)',title='Computational selectivity'); annotate(b,'G'); fig.suptitle('G  Node- versus edge-level selectivity',fontweight='bold'); fig.supxlabel('Each line: one RNN; matched recurrent norm; 0–100% AUC',fontsize=9)
    # H: retain four-quadrant scatter and directional heatmap of aligned means.
    HC,hn=mean_available([r['H_contrasts'][np.ix_(q,q)] for r,q in zip(records,p)]); assert np.array_equal(hn,hn.T)
    fig,(a,b)=plt.subplots(1,2,figsize=(max(11,6+.60*K),5.7),layout='constrained'); figs['H']=fig
    ij=np.argwhere(np.triu(np.isfinite(HC)&np.isfinite(HC.T),1)); vals=np.array([[HC[i,j],HC[j,i]] for i,j in ij]).reshape(-1,2); lim=max(float(np.abs(vals).max())*1.30,1.) if len(vals) else 1.
    a.fill_between([0,lim],0,lim,color='#55988D',alpha=.09,zorder=0); a.axhline(0,color='#888888',lw=.9,ls='--'); a.axvline(0,color='#888888',lw=.9,ls='--'); both=(vals[:,0]>1e-9)&(vals[:,1]>1e-9); single=(vals[:,0]>1e-9)^(vals[:,1]>1e-9)
    for ok,col,label in [(both,'#55988D','Both positive'),(single,'#6486B1','One positive'),(~(both|single),'#B76C73','Neither positive')]:
        if ok.any(): a.scatter(vals[ok,0],vals[ok,1],s=46,color=col,alpha=.85,edgecolors='white',linewidths=.5,label=f'{label} ({ok.sum()})',zorder=3)
    if len(vals)<=15:
        for (i,j),(x,y) in zip(ij,vals): a.annotate(f'S{i+1}–S{j+1}',(x,y),xytext=(4,5),textcoords='offset points',fontsize=8)
    a.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect='equal',xlabel='Motif i selectivity (pp)',ylabel='Motif j selectivity (pp)',title='Pairwise computational separation')
    if len(vals): a.legend(frameon=False,fontsize=8,loc='lower left')
    hp=H[:,0]; hp=hp[np.isfinite(hp)]; perc=f'{100*hp.mean():.1f}%' if len(hp) else 'NA'; a.text(.03,.98,f'Both positive (mean pairs): {both.sum()}/{len(vals)}\nMean within-RNN both positive: {perc}\nInteraction: {stat("H")}',transform=a.transAxes,va='top',fontsize=8,bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=2))
    cmap=plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#E6E6E6'); finite=np.isfinite(HC); clim=max(float(np.abs(HC[finite]).max()),1e-6) if finite.any() else 1.; im=b.imshow(np.ma.masked_invalid(HC),cmap=cmap,vmin=-clim,vmax=clim,aspect='equal')
    for i,j in np.argwhere(finite):
        v=HC[i,j]; txt=f'{v:+.1f}'+(f'\nn={hn[i,j]}' if hn[i,j]<n else ''); b.text(j,i,txt,ha='center',va='center',fontsize=8 if K<=7 else 6,color='white' if abs(v)>.65*clim else '#222222')
    b.set_xticks(range(K),labels); b.set_yticks(range(K),labels); b.set(xlabel='Comparison motif j',ylabel='Preferred motif i',title='Own − other motif effect'); fig.colorbar(im,ax=b,shrink=.78,label='Selectivity (pp)'); fig.suptitle('H  Selective perturbation within shared neurons',fontweight='bold'); fig.supxlabel(f'n ≤ {n} RNNs per pair; gray = unavailable / diagonal\nSame subset and norm within each pair; per-motif node-energy-matched null; 0–100% AUC',fontsize=9,color='#555555')
    print(f'H | mean both-positive pairs {both.sum()}/{len(vals)}; within-model fraction {perc}; pair counts:\n{hn}',flush=True)
    for key,fig in figs.items():
        if exploratory: fig.text(.99,.995,'Smoke test',ha='right',va='top',fontsize=7,color='#B76C73')
        fig.savefig(root/f'Figure_1{key}.png',dpi=300,facecolor='white')
    return figs


def main():
    p=argparse.ArgumentParser(); p.add_argument('--quick',action='store_true'); p.add_argument('--no-show',action='store_true'); p.add_argument('--seed',type=int,default=42); p.add_argument('--cpu',action='store_true'); p.add_argument('--output-dir',type=Path,default=Path(r'D:\vscode_python\RNN_multitask_modelling_NMI\new_fig1_structural_motifs')); p.add_argument('--n-models',type=int,default=20); p.add_argument('--overwrite',action='store_true'); args=p.parse_args()
    if args.n_models<1: p.error('--n-models must be positive')
    if args.quick and not args.output_dir.name.endswith('_quick'): args.output_dir=args.output_dir.parent/(args.output_dir.name+'_quick')
    args.output_dir.mkdir(parents=True,exist_ok=True); assert ORDER==list(range(N_TASK))
    device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    if device.type=='cpu': torch.set_num_threads(min(4,torch.get_num_threads()))
    if args.no_show: plt.switch_backend('Agg')
    scores=[]
    for i in range(1,args.n_models+1):
        c=config_for(args,i); print(f'\n===== Phase 1 | RNN {i:02d}/{args.n_models} | seed {c.seed} | {device} =====',flush=True); scores.append(train_and_scan(i,c,device,args.output_dir,args.overwrite))
    ks=np.arange(c.min_motifs,c.max_motifs+1); means=np.asarray(scores)[:,:,2].mean(0); K=int(ks[np.flatnonzero(means>=means.max()-1e-12)[0]])
    print(f'\n===== Common K = {K} | group validation agreement {means[ks==K][0]:+.4f} =====',flush=True)
    if means.max()<=0: print('WARNING: no positive group validation agreement.',flush=True)
    records=[]
    for i in range(1,args.n_models+1):
        print(f'\n===== Phase 2 | RNN {i:02d}/{args.n_models} | common K={K} =====',flush=True); records.append(analyze_network(i,config_for(args,i),device,args.output_dir,K))
    group_figures(records,args.output_dir,K,args.quick)
    print(f'Finished: only group Figures 1A–1H and RNN checkpoints saved to {args.output_dir}',flush=True)
    if not args.no_show: plt.show()
    else: plt.close('all')


if __name__=='__main__': main()
