"""The zero-input score proxy, the binary approximation and the ideal equation.
Read the raw archive through lyra_check_units. No fitted networks or constants.
"""
from lyra_check_units import np, run, U, K

def proxy(x):
    z=run(np.c_[x,np.zeros(len(x))])@U.T
    return (z[:,-x.shape[1]-1:-1]-z[:,[-1]])/K

def rms(x):
    return np.mean(x*x)**.5

def binary():
    print('A lone 1: its proxy at ages 1 through 8')
    lone=np.diag(proxy(np.eye(8)))[::-1]
    print(lone.round(5),'mean',lone.mean())
    for x in [[1,1,0],[1,0,1],[0,1,1],[1,1,0,0]]:
        print(x,'scores relative to appended 0',(proxy(np.array([x]))*K).round(3))
    m=[]
    zeros=[]
    for t in range(2,9):
        bits=(np.arange(2**t)[:,None]>>np.arange(t))&1
        bits=bits[bits.sum(1)>=2]
        scores=proxy(bits)
        m.extend(scores[bits==1])
        zeros.extend(scores[bits==0])
    print('All marked entries, lengths 2..8, at least 2 marks; n, mean, sd',
          len(m),np.mean(m),np.std(m))
    print('All old zeros in same; n, mean, sd, mean in score points',
          len(zeros),np.mean(zeros),np.std(zeros),K*np.mean(zeros))
    return lone

def collect(rng,t):
    x=rng.standard_normal((50000,t))
    order=np.argsort(-x,axis=1)
    v=np.take_along_axis(x,order,axis=1)
    keep=v[:,1]>.2*v[:,0]
    x,order,v=x[keep],order[keep],v[keep]
    m=v[:,0]
    i=order[:,0]
    positive=x.clip(min=0)
    s=v[:,1]/m
    # Add binary responses with weights equal to slice widths divided by M.
    table=proxy((np.arange(2**t)[:,None]>>np.arange(t))&1)
    height=v.clip(min=0)/m[:,None]
    codes=(1<<order).cumsum(1)
    widths=height-np.c_[height[:,1:],np.zeros(len(m))]
    binary_sum=sum(table[codes[:,j]]*widths[:,j,None] for j in range(t))
    upper=table[1<<i]*(1-s)[:,None]
    real=proxy(x)/m[:,None]
    pos=proxy(positive)/m[:,None]
    cols=[np.take_along_axis(a,order[:,:3],axis=1)
          for a in (real,binary_sum,upper,pos)]
    return np.c_[s,t-i,height[:,2],*cols]

def validate(seed,lone):
    rng=np.random.default_rng(seed)
    a=np.concatenate([collect(rng,t) for t in range(4,9)])
    s,age,third=a[:,:3].T
    r,b,top,p=np.split(a[:,3:],4,axis=1)
    low=b-top
    theory=s+(1-s)*lone.mean()
    byage=s+(1-s)*lone[age.astype(int)-1]
    print('seed',seed,'n',len(a))
    print('actual vs binary approximation: fit to 1, S/M and rms; M,S,third in descending order')
    for mode in (r,b):
        q=np.c_[np.ones(len(s)),s]
        fit=np.linalg.lstsq(q,mode,rcond=None)[0]
        print(fit.T.round(4),np.mean((q@fit-mode)**2,axis=0)**.5)
    print('M proxy rms error vs exact network, vs binary sum')
    for label,model in [('constant c',theory),('age c',byage),('hold .11 below',s-.11)]:
        print(label,round(rms(model-r[:,0]),5),round(rms(model-b[:,0]),5))
    print('S at S, third at T+, rms error vs network',
          rms(s-r[:,1]),rms(third-r[:,2]))
    print('All values normalized by M. Mean, median, RMS by rank [M,S,T].')
    for name,x in [('above S',top),('below S minus S',low-s[:,None]),
                   ('height interactions',p-b),('negative inputs',r-p),
                   ('all minus binary',r-b)]:
        print(name,np.round(np.stack([x.mean(0),np.median(x,0),np.mean(x*x,0)**.5]),4))
    print('Mean contributions to margin M minus S: above S, below S, interaction, negatives, actual')
    parts=np.stack([h[:,0]-h[:,1] for h in [top,low,p-b,r-p,r]],axis=1)
    assert np.allclose(parts[:,:4].sum(1),parts[:,4])
    for label,ok in [('all',age>0),('age 1',age==1),('age 2+',age>=2),('S>.95 M',s>.95)]:
        print(label,ok.sum(),parts[ok].mean(0).round(5),'rms error in margin, fixed c / binary',
              round(rms((theory-s-parts[:,4])[ok]),5),round(rms((parts[:,2]+parts[:,3])[ok]),5))
    print('median M prediction error divided by M',np.median(theory-r[:,0]))
    print('fraction where max beats S after a zero, network and exact binary sum',
          (r[:,0]>r[:,1]).mean(),(b[:,0]>b[:,1]).mean())

if __name__=='__main__':
    lone=binary()
    validate(3060,lone)
    validate(3061,lone)
