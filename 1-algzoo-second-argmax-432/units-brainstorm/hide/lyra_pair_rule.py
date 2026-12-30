"""Two marked positions. One transformation at the second arrival.
Rows of U are indexed by age here. No calls to other experiments.
"""
import numpy as np
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
with np.load(ROOT/'reverse-engineered-networks/1-algzoo-second-argmax-432/code/m16_10_weights.npz') as p:
    w,W,U=[p[k].astype(float).squeeze() for k in ['W_ih','W_hh','W_out']]
U=U[::-1]
C=[1,6,7,8]
P=[4,5,9]
N=np.delete(np.arange(16),P)
B=W.copy()
B[P]=0
lam,vec=np.linalg.eig(B[np.ix_(N,N)].T)
ids=sorted(np.where(lam.imag>=-1e-10)[0],key=lambda k:-abs(lam[k]))
modes=vec[:,ids]
L=vec.T
V=np.linalg.inv(L)
def read5(which):
    row=W[5].copy()
    row[N]=np.real((W[5,N]@V[:,which])@L[which,:])
    return row
short5=read5(ids[:2])
only_level=read5(ids[:1])
bits=(np.arange(1024)[:,None]>>np.arange(10))&1
n=bits.sum(1)
old,new=np.triu_indices(10,1)
d=new-old
a=9-new
ix=(1<<old)+(1<<new)
pos=np.argsort(-bits,1,kind='stable')
pair=(1<<pos[:,0])+(1<<pos[:,1])
later=(np.arange(10)>pos[:,1,None])*bits
later[n<3]=0

def run(x):
    h=np.zeros((len(x),16))
    for v in x.T:
        h=(h@W.T+v[:,None]*w).clip(min=0)
    return h

H=run(bits)
base=H[ix]
lone=H[1<<np.arange(9,-1,-1)]
assert np.allclose(lone[0],w.clip(min=0))
def rule(gates=(),start='exact',second='exact',until=8):
    # Arrival, then one delayed pulse of 5,9, then transport.
    if start=='exact':
        first=lone[d-1]
    else:
        single=[lone[0]]
        for t in range(1,9):
            if t<=int(start):
                single.append(lone[t])
            else:
                single.append(B@single[-1])
        first=np.array(single)[d-1]
    v=first@W.T+w
    h=v.clip(min=0)
    if second=='erase':
        h[:,C]=0
    if second=='stay':
        h[:,C]=(v[:,C]-w[C]).clip(min=0)
    if second=='skip4':
        h[:,4]=0
    if second=='linear':
        h[:,N]=v[:,N]
        h[:,C]=0
    result=h.copy()
    for step in range(1,9):
        u=h@B.T
        if step==1:
            u[:,[5,9]]=(h@W[[5,9]].T).clip(min=0)
        if step<=until:
            u[:,gates]=u[:,gates].clip(min=0)
        h=u
        result[a==step]=h[a==step]
    return result

def modes_left(truth,pred,wt):
    def proj(X):
        return X[:,N]@modes
    t=proj(truth)
    r=proj(pred-truth)
    return (wt@abs(r)**2)/(wt@abs(t-wt@t)**2)

def scores(label,p):
    # Score differences remove the freedom to add a common constant.
    err=(p-base)@U.T
    err-=err.mean(1,keepdims=True)
    margin=err[np.arange(45),9-old]-err[np.arange(45),9-new]
    win=(p@U.T).argmax(1)
    hit=(win==9-old)|(win==9-new)
    modeserr=modes_left(base,p,np.full(45,1/45))
    print(f'{label:19s}', np.round([np.mean(err**2)**.5,np.mean(margin**2)**.5,
          abs(margin).max(),hit.sum(),100*np.max(modeserr[3:7])],3))
def additive():
    mat=np.c_[np.eye(10)[old],np.eye(10)[new]]
    return mat@np.linalg.lstsq(mat,base,rcond=None)[0]

def intervene(second):
    # Alter comparator activity only at the second mark. Use all original
    # weights and ReLUs for every subsequent step, including all pulses.
    z=lone[d-1]@W.T
    h=(z+w).clip(min=0)
    if second=='erase':
        h[:,C]=0
    if second=='stay':
        h[:,C]=z[:,C].clip(min=0)
    result=h.copy()
    for step in range(1,9):
        h=(h@W.T).clip(min=0)
        result[a==step]=h[a==step]
    return result

def at_arrival():
    print('d, four surviving activities, margin, margin if erased, effect of each survivor')
    z=(lone[:9]@W.T+w).clip(min=0)
    m=U[1:]-U[:1]
    actual=np.sum(z*m,1)
    adj=z[:,C]*m[:,C]
    print(np.c_[np.arange(1,10),z[:,C],actual,actual-adj.sum(1),adj].round(3))
    print('margin exactly zero would mean a tie. Actual range over all pairs')
    row=np.arange(45)
    score=base@U.T
    margin=score[row,9-old]-score[row,9-new]
    print(margin.min(),margin.max())
    assert np.allclose(intervene('exact'),base)
    scores('force all off',intervene('erase'))
    scores('keep all as at 0',intervene('stay'))

def sample(seed,count):
    x=np.random.default_rng(seed).standard_normal((count,10))
    order=(-x).argsort(1)
    val=np.take_along_axis(x,order,axis=1).clip(min=0)
    widths=val-np.c_[val[:,1:],np.zeros(count)]
    masks=np.cumsum(1<<order,axis=1)
    target=9-order[:,1]
    kind=np.minimum(9-order[:,0],target)
    kind[val[:,1]==0]=-1
    return widths,masks,run(x),target,kind

def weighted_fit(X,y,wt):
    scale=np.sqrt(wt[:,None])
    return X@np.linalg.lstsq(scale*X,scale*y,rcond=None)[0]

def remainder(pair_pred,wt,extra=True):
    # The contribution of each later mark is fit independently of the
    # fixed prediction for the first two. Later marks have ages 0..7.
    exact_pairs=H[pair]
    tail=weighted_fit(later,(H-exact_pairs)*(n>=3)[:,None],wt) if extra else 0.
    pred=H.copy()
    pred[ix]=pair_pred
    pred[n>2]=pred[pair[n>2]]
    return pred+tail

def reduced(gates=(0,3,15),nine='once',clip=False,erase=False,linear_lone=False,bar='full'):
    """After the second mark, each later 1 adds the same echo.
    Only a few non-pulse neurons clip. 5 can read all of the state or
    just the runner and level modes plus the echo as a control.
    """
    E=w.copy()
    E[P]=0
    h=np.zeros_like(H)
    k=np.zeros(len(h),int)
    just_second=np.zeros(len(h),bool)
    age=np.zeros(len(h),int)
    last_echo=np.zeros(len(h),int)
    for x in bits.T:
        raw=h@W.T
        out=(raw+x[:,None]*w).clip(min=0)
        if linear_lone:
            quiet=(k==1)&(x==0)&(age>=2)
            out[quiet]=h[quiet]@B.T
        if erase:
            out[np.ix_((k==1)&(x==1),C)]=0
        # In the paired state the default step is linear transport, with
        # three scalar floors, a delayed signal and an echo for the new 1.
        q=h@B.T
        q[:,gates]=q[:,gates].clip(min=0)
        q[:,5]=raw[:,5].clip(min=0)
        if bar=='none':
            q[:,5]=0
        if bar=='second only':
            q[:,5]*=just_second
        if bar in ('two','level'):
            row=short5 if bar=='two' else only_level
            approx=h@row+last_echo*((W[5]-row)@E)
            q[~just_second,5]=approx[~just_second].clip(min=0)
        if nine=='once':
            q[:,9]=raw[:,9].clip(min=0)*just_second
        elif nine=='always':
            q[:,9]=raw[:,9].clip(min=0)
        q+=x[:,None]*E
        if clip:
            q=q.clip(min=0)
        out[k>=2]=q[k>=2]
        last_echo=(k>=2)*x
        just_second=(k==1)&(x==1)
        age=np.where(x==1,0,age+1)
        k+=x
        h=out
    return h

def models():
    widths,masks,_,_,_=sample(3017,150_000)
    wt=np.bincount(masks.ravel(),weights=widths.ravel(),minlength=1024)/widths.sum()
    r4=np.c_[n>=2,(n==1)[:,None]*bits,(n>=2)[:,None]*bits]
    r6=np.c_[r4,(n>=2)[:,None]*(pair[:,None]==ix)]
    pred={'R4':weighted_fit(r4,H,wt),'R6':weighted_fit(r6,H,wt),
          'two only':remainder(base,wt,False),'true pairs':remainder(base,wt),
          'fitted additive':remainder(additive(),wt),
          'erase at 2nd':remainder(intervene('erase'),wt),
          'linear after':remainder(rule([]),wt),
          '3,15':remainder(rule([3,15]),wt),
          '0,3,15':remainder(rule([0,3,15]),wt),
          'stop at 2':remainder(rule([0,3,15],until=2),wt),
          'both stop at 2':remainder(rule([0,3,15],start=2,until=2),wt)}
    pred.update({'echo':reduced(),'echo 3,15':reduced([3,15]),'echo no 9':reduced(nine='never'),
                 'echo always 9':reduced(nine='always'),'echo no 5':reduced(bar='none'),
                 'echo erase':reduced(erase=True),'echo clip':reduced(clip=True),
                 'echo 5 once':reduced(bar='second only'),'bar level runner':reduced(bar='two'),
                 'bar level alone':reduced(bar='level'),'bar L R clip':reduced(bar='two',clip=True),
                 'echo lone 2':reduced(linear_lone=True)})
    assert np.allclose(pred['echo'][ix],rule([0,3,15]))
    return pred

def validate(pred,seed):
    widths,masks,h,target,kind=sample(seed,100_000)
    wt=np.bincount(masks.ravel(),weights=widths.ravel(),minlength=1024)/widths.sum()
    ans=(h@U.T).argmax(1)
    groups=[kind>=2,kind==1,kind==0]
    print('test seed',seed,'counts when both inputs old, younger 1, younger 0',
          [g.sum().item() for g in groups])
    print('weighted variance missed h2,alt,h3,short | accuracy/same in each group')
    for key,p in {**pred,'true':H}.items():
        # Preserve real contributions of negative inputs and all conflicts.
        delta=p-H
        new=h.copy()
        for t in range(10):
            new+=widths[:,t,None]*delta[masks[:,t]]
        y=(new@U.T).argmax(1)
        rel=modes_left(H,p,wt)[3:7]
        acc=[np.mean(y[g]==ref[g]) for g in groups for ref in [target,ans]]
        print(f'{key:17s}',rel.round(4),'|',np.round(acc,4))
    print('Same test with no residual restored. Accuracy and agreement by group')
    for key,p in [('exact binary',H),('echo',pred['echo']),('echo clip',pred['echo clip'])]:
        part=np.zeros_like(h)
        for t in range(10):
            part+=widths[:,t,None]*p[masks[:,t]]
        y=(part@U.T).argmax(1)
        print(key,np.round([np.mean(y[g]==ref[g]) for g in groups for ref in [target,ans]],4))

if __name__=='__main__':
    print('All 45. RMS centered score error, RMS and max absolute error on old minus new,',
          'count naming a mark, largest % variance missed in h2,alt,h3,short')
    scores('separate old,new',additive())
    scores('ground truth',base)
    assert np.allclose(rule([0,3,10,11,15]),base,atol=1e-10,rtol=0)
    for g in [[],[0],[3],[15],[3,15],[0,3,15],[0,3,10,11,15]]:
        scores(str(g),rule(g))
    for k in ['linear','stay','erase','skip4']:
        scores(k,rule([0,3,15],second=k))
    for t in range(1,6):
        scores('gate through '+str(t),rule([0,3,15],until=t))
    for t in range(1,6):
        scores('lone exact to '+str(t),rule([0,3,15],start=t))
    at_arrival()
    pred=models()
    print('binary states with negatives out of 1023, most negative, number with top two on marks /45')
    for name in ['echo','echo 3,15','echo clip','bar level runner','true']:
        p=H if name=='true' else pred[name]
        two=np.argsort(-(p[ix]@U.T),axis=1)[:,:2]
        print(name,(p.min(1)<0).sum(),round(p.min(),4),
              np.take_along_axis(bits[ix,::-1],two,axis=1).all(1).sum())
    print('ordinary echo read by 5',W[5,N]@w[N])
    print('effect of a unit pulse of 5 on later preactivations of 5, resting propagation',
          np.round([W[5]@np.linalg.matrix_power(B,k)[:,5] for k in range(8)],4))
    print('k, all marks at least 2 old. mean sd of preactivation of 5 on zero. RMS residual after level + runner + pulse entries')
    for count in range(1,9):
        h=H[(n==count)&(bits[:,8:].sum(1)==0)]
        print(count,np.round([(h@W[5]).mean(),(h@W[5]).std(),
                              np.mean((h@(W[5]-short5))**2)**.5],4))
    validate(pred,3018)
    validate(pred,3019)
