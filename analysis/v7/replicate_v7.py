"""Extend the two frozen Optuna configurations to five independent training seeds."""
from optuna_confirm import E,D,read,init,data,Validation,train,store,hashlib

from replication_paths import R,ARCHIVE
SEEDS=range(5)
LABELS=('winner','fast')

def folder(label,j):
    trial=read(E/'frozen.json')[label]['trial']
    if j==0:
        return D/trial
    return (E if j<3 else R)/(trial+'_s'+str(j))

def verify(label,j):
    f=folder(label,j)
    if j>=3 and not f.exists():
        f=ARCHIVE/f.name
    meta=read(f/'result.json')
    assert meta['seed']==j and meta['epochs']==20
    assert read(f/'params.json')==read(folder(label,0)/'params.json')
    assert hashlib.sha256((f/'best.pt').read_bytes()).hexdigest()==meta['sha256']
    return f

if __name__=='__main__':
    init()
    sets,val=data('cuda')
    valid=Validation(val)
    for label in LABELS:
        for j in SEEDS:
            f=folder(label,j)
            if j>=3 and not (f/'result.json').exists():
                print('Starting',label,j,flush=True)
                stats=train(read(folder(label,0)/'params.json'),f,j,sets,valid)
                stats['sha256']=hashlib.sha256((f/'best.pt').read_bytes()).hexdigest()
                store(f/'result.json',stats)
                print('Finished',label,j,stats,flush=True)
            verify(label,j)
    print('All ten checkpoints verified')
