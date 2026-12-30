"""Can one joint step and a simple propagation rule recover the tie-break?
Run with python -B. Outputs use the margin of the larger minus the smaller."""
from lyra_pair_rule import np, W, U, w, N, C, P, H, lone, run, reduced

def rms(x):
    return np.mean(x*x)**.5

def merge(d,age,first,second,gates=(0,3,15),joint=None,more=0,extra5=False):
    # The first input is d steps old when the second arrives. Inputs
    # are positive. Before the second arrival, homogeneity is exact.
    v=lone[d-1]@W.T
    h=(first[:,None]*v+second[:,None]*w).clip(min=0)
    if joint is not None:
        # Leave the two slices separate on all except the designated rows.
        split=(np.minimum(first,second)[:,None]*(v+w).clip(min=0)
               +(first-second).clip(min=0)[:,None]*v.clip(min=0)
               +(second-first).clip(min=0)[:,None]*w.clip(min=0))
        split[:,joint]=h[:,joint]
        h=split
    result=h.copy()
    for t in range(1,int(age.max())+1):
        active=age>=t
        pre=h[active]@W.T
        if t<=more:
            nxt=pre.clip(min=0)
        else:
            nxt=pre.copy()
            nxt[:,P]=0
            if t==1:
                nxt[:,[5,9]]=pre[:,[5,9]].clip(min=0)
            elif extra5:
                nxt[:,5]=pre[:,5].clip(min=0)
            nxt[:,gates]=pre[:,gates].clip(min=0)
        h[active]=nxt
        result[age==t]=h[age==t]
    return result

def two(d,age,first,second):
    x=np.zeros((len(age),10))
    rows=np.arange(len(age))
    i=9-age-d
    j=9-age
    x[rows,i]=first
    x[rows,j]=second
    return run(x)

def pair_sum(d,age,first,second,table=H):
    pos=np.where(first>second,age+d,age)
    pair=(1<<(9-age-d))+(1<<(9-age))
    return (table[pair]*np.minimum(first,second)[:,None]
            +table[1<<(9-pos)]*abs(first-second)[:,None])

wide=[0,3,10,11,15]
common={'extra5':True}
extended={'extra5':True,'gates':wide}
variants={'5 once':{},'common':common,'common +10,11':extended,
          'also clip 6':{'gates':[0,3,6,15]},'also clip 10,11':{'gates':[0,3,10,11,15]},
          'also clip 6,10,11':{'gates':[0,3,6,10,11,15]},
          'one more full step':{'more':1},'two more full steps':{'more':2},
          'all ordinary':{'gates':N},'all ordinary +5':{'gates':N,'extra5':True}}
def grids(label,d,age,ratio):
    first=1/np.maximum(1,ratio)
    second=first*ratio
    read=(U[d+age]-U[age])*np.sign(first-second)[:,None]
    args=(d,age,first,second)
    actual=two(*args)
    target=(actual*read).sum(1)
    print(label,'pairs',len(d),'rms margin',rms(target))
    print('rms margin error, same sign as real, rms by order (smaller later, larger later), rms by distance')
    def score(tag,p):
        pred=(p*read).sum(1)
        res=pred-target
        print(f'{tag:22s}',np.round([rms(res),np.mean(np.sign(pred)==np.sign(target)),
              rms(res[first>second]),rms(res[first<second])],4),
              np.round([rms(res[d==k]) for k in np.unique(d)],3))
    score('sum of heights',pair_sum(*args))
    for key,options in variants.items():
        score(key,merge(*args,**options))
    for j in [[],C,C+[4],list(range(16))]:
        score('rows '+(str(j) if len(j)<16 else 'all'),merge(*args,joint=j,**common))
    assert np.allclose(actual,merge(*args,more=9),atol=1e-10,rtol=0)
    # Which post-arrival signed states are most damaging if left linear?
    print('individual additions to gates 0,3,15; neuron, rms margin error')
    for g in np.setdiff1d(N,[0,3,15]):
        p=merge(*args,gates=[0,3,15,g],**common)
        print(g,round(rms((p*read).sum(1)-target),4))

def natural(seed,count=100000):
    x=np.random.default_rng(seed).standard_normal((count,10))
    indices=(-x).argsort(1)
    top,runner=indices[:,:2].T
    good=(np.maximum(top,runner)<8)&(x[np.arange(count),runner]>0)
    x=x[good]
    order=indices[good]
    i,j=order[:,:2].T
    m,s=np.take_along_axis(x,order[:,:2],axis=1).T
    v=np.take_along_axis(x,order,axis=1).clip(min=0)
    widths=v-np.c_[v[:,1:],np.zeros(len(x))]
    codes=np.cumsum(1<<order,axis=1)
    def slices(table):
        return sum(widths[:,k,None]*table[codes[:,k]] for k in range(10))
    real=run(x)
    ans=(real@U.T).argmax(1)
    read=U[9-i]-U[9-j]
    true=(real*read).sum(1)/m
    print('natural',seed,'n',len(x))
    print('accuracy, agreement, rms margin error / M, mean margin / M, accuracy by order (M first, S first)')
    def score(name,h):
        y=(h@U.T).argmax(1)
        margin=(h*read).sum(1)/m
        hit=y==(9-j)
        print(f'{name:21s}',np.round([hit.mean(),np.mean(y==ans),rms(margin-true),
                                   margin.mean(),hit[i<j].mean(),hit[i>j].mean()],4))
    score('network',real)
    diff=np.abs(j-i)
    age=9-np.maximum(j,i)
    first=np.where(i<j,m,s)
    second=np.where(i<j,s,m)
    args=(diff,age,first,second)
    exact=two(*args)
    sep=pair_sum(*args)
    b=slices(H)
    score('sum',b)
    for key,options in [('common',common),('common +10,11',extended)]:
        pred=merge(*args,**options)
        score(key,b+pred-sep)
    score('exact two',b+exact-sep)
    cheap=reduced()
    z=slices(cheap)
    score('simple sum',z)
    simple=z+merge(*args,**common)-pair_sum(*args,table=cheap)
    score('simple sum + merge',simple)
    wide_table=reduced(gates=wide)
    wide_answer=slices(wide_table)+merge(*args,**extended)-pair_sum(*args,table=wide_table)
    score('simple wide + merge',wide_answer)
    for third in [1,2,3]:
        # Pairing the largest with one of its neighbours in value.
        # Missing positive inputs contribute no correction.
        alt=order[:,third]
        val=v[:,third]
        args2=(abs(i-alt),9-np.maximum(i,alt),np.where(i<alt,m,val),np.where(i<alt,val,m))
        score('exact with rank '+str(third+1),b+two(*args2)-pair_sum(*args2))
    # Telescoping correction for the next largest input. This control uses
    # the real model on the top three, leaving all lower slices separate.
    three=np.zeros_like(x)
    np.put_along_axis(three,order[:,:3],v[:,:3],axis=1)
    sep3=widths[:,0,None]*H[codes[:,0]]+widths[:,1,None]*H[codes[:,1]]+v[:,2,None]*H[codes[:,2]]
    joint3=run(three)
    positive=run(x.clip(min=0))
    score('exact three',b+joint3-sep3)
    score('nonnegative inputs',positive)
    # These use true states for diagnosis only. The four corrections telescope.
    delta_pair=b+exact-sep-simple
    delta_third=joint3-sep3-(exact-sep)
    delta_lower=positive-(b+joint3-sep3)
    delta_neg=real-positive
    assert np.allclose(simple+delta_pair+delta_third+delta_lower+delta_neg,real)
    correct=9-j
    print('endpoint checks, fraction of all cases and fraction conditional on error')
    for name,f in [('simple',simple),('wide',wide_answer)]:
        winner=(f@U.T).argmax(1)
        bad=winner!=correct
        wrong=winner!=ans
        print(name,'count wrong vs task, vs network',bad.sum(),wrong.sum())
        print('ranks selected on task errors 1,3,lower',
              np.round([(winner[bad]==9-i[bad]).mean(),
                        (winner[bad]==9-order[bad,2]).mean(),
                        ((winner[bad]!=9-i[bad])&(winner[bad]!=9-order[bad,2])).mean()],4))
        print('condition, prevalence, task error rate given condition, prevalence among errors')
        for label,sel in [('small M-S',m-s<.1*m),('small S-T',s-v[:,2]<.1*m),
                          ('spacing 3 or 4',(diff==3)|(diff==4)),('M first',i<j)]:
            print(label,np.round([sel.mean(),bad[sel].mean(),sel[bad].mean()],4))
        print('one correction at a time: accuracy, agreement, task errors fixed, new errors,',
              'disagreements fixed, new disagreements')
        for label,change in [('10 and 11',wide_answer-simple),('pair and slices',delta_pair),
                             ('third',delta_third),('fourth and lower',delta_lower),
                             ('negative',delta_neg)]:
            if name=='wide' and label in ('10 and 11','pair and slices'):
                continue
            trial=((f+change)@U.T).argmax(1)
            ok=trial==correct
            same=trial==ans
            print(label,np.round([ok.mean(),same.mean(),ok[bad].mean(),(~ok&~bad).mean(),
                                    same[wrong].mean(),(~same&~wrong).mean()],4))

if __name__=='__main__':
    ratios=np.array([.10,.25,.40,.55,.70,.85,.95,1.05,1.25,1.5,2.])
    ds=np.repeat(np.arange(1,7),len(ratios))
    grids('Runner grid',ds,np.full_like(ds,3),np.tile(ratios,6))
    i,j=np.triu_indices(10,1)
    s=np.arange(.01,1.,.01)
    ratios=np.r_[s,1/s]
    grids('both orders, all ages',np.repeat(j-i,len(ratios)),np.repeat(9-j,len(ratios)),
          np.tile(ratios,len(j)))
    natural(3040)
    natural(3041)
