"""A rival with only two position records. Test the actual position jobs
from cutlib on all 210 triples before optimizing. No hidden inputs ranked
third or lower. Prediction: the two-number pointer works for exchanges
but alone wins only 40% of moves. Expect a broad code for the present answer
to resist compression, despite having no list of other values at all.
"""
import itertools,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
m,s,k=np.array(list(itertools.permutations(range(7),3))).T
V=np.stack([np.cos(np.arange(7)*2*np.pi/7),np.sin(np.arange(7)*2*np.pi/7)],1)
eye=np.eye(7)
def state(i,j):
    return np.c_[V[i],eye[j]+.8*eye[i]]
def read(x,after):
    return x[...,2:]+(x[...,:2]@V.T if after else 0)
def check():
    h=state(m,s)
    for label,other,now,then in [('exchange',state(s,m),m,s),
                                 ('move S',state(m,k),k,m),('move M',state(k,s),s,k)]:
        print(label,'A/B/only p/only z: fractions matching B now and then')
        for x in [h,other,np.c_[other[:,:2],h[:,2:]],np.c_[h[:,:2],other[:,2:]]]:
            print(np.round([(read(x,0).argmax(1)==now).mean(),(read(x,1).argmax(1)==then).mean()],4))
    r=json.loads((ROOT/'others/o19_cuts.json').read_text(encoding='utf8'))
    print('Recount. d, number, passed, passed with all regressions within 0.1 of 1,',
          'passed also requiring pointer alone moves maximum, median for that move')
    for d in [2,3,4]:
        rows=[a for a in r if a['net'] and a['demand']==0 and a['dp']==d]
        assert len(set(a['net'] for a in rows))==len(rows)==68
        def ok(a):
            return min(a[t] for t in ['ex_now','ex_then','ru_now','new','xmax'])>=.9 and max(
                a[t] for t in ['ex_now_o','ex_then_o','new_o','xmax_o'])<.1
        passed=[a for a in rows if ok(a)]
        print(d,len(rows),len(passed),sum(max(a['new'],a['xmax'])<=1.1 for a in passed),
              sum(a['max_then_p']>=.9 for a in passed),np.median([a['max_then_p'] for a in rows]))
    print('centered rank of z',np.linalg.matrix_rank(h[:,2:]-h[:,2:].mean(0)))

def fit(d,swap,seed):
    """Allow oblique complementary projections for the two position groups.
    Keep the two value groups fixed (perfect by construction). As in cutlib,
    maximum moves train only the answer now, not the one after an overtake.
    Full-batch, one example for every ordered triple; no sample generalization
    claim. The scale of scores is arbitrary in this constructed example.
    """
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    a=torch.tensor(state(m,s))
    b=torch.tensor(np.stack([state(s,m),state(m,k),state(k,s)]))
    Vt=torch.tensor(V.T)
    now=torch.tensor(np.stack([m,k,s]))
    then=torch.tensor(np.stack([s,m,k]))
    original=torch.tensor(np.stack([s,s,s]))
    prior=torch.tensor(np.stack([m,m,m]))
    G=torch.linalg.qr(torch.randn(9,9,dtype=torch.float64))[0].requires_grad_()
    opt=torch.optim.Adam([G],lr=.035)
    ce=torch.nn.functional.cross_entropy
    def acc(logits,labels):
        return (logits.argmax(-1)==labels).double().mean(-1).detach().numpy()
    for t in range(651):
        if t==500: opt.param_groups[0]['lr']=.006
        p=G[:,:d]@torch.linalg.inv(G)[:d]
        if swap: p=torch.eye(9)-p
        shift=(b-a)@p.T
        ph=a+shift
        zh=b-shift
        pn=ph[...,2:]
        zn=zh[...,2:]
        pt=pn+ph[...,:2]@Vt
        zt=zn+zh[...,:2]@Vt
        loss=sum(ce(logits.flatten(0,1)*12,y.flatten()) for logits,y in
            [(pn,original),(zn,now),(pt[:2],then[:2]),(zt[:2],prior[:2])])
        if t<650:
            opt.zero_grad()
            loss.backward()
            opt.step()
    return np.r_[acc(zn,now)[:2],acc(pt,then)[0],acc(pt,then)[2],acc(pn,now)[0],acc(zt,then)[0]]
if __name__=='__main__':
    check()
    print('d swap seed. z on exchange now, z on S move now, p on exchange then, p on M move then, wrong on exchange now and then')
    for d,swap in [(2,False),(1,False),(2,True),(4,True),(5,True),(6,True)]:
        for seed in [41,42]:
            print(d,swap,seed,fit(d,swap,seed).round(4 if d>=5 else 3))
