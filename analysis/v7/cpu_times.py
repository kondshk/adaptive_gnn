"""Matched CPU timing of native fixed-step decoders with and without preprocessing."""
import platform
import random
import ldpc
from fast import *
from benchmark import hardware


class Server:
    def __init__(self,p,table):
        src=HERE/'timed.cpp'
        lib=BUILD/('timed.dll' if os.name=='nt' else 'timed.so')
        BUILD.mkdir(exist_ok=True,parents=True)
        if not lib.exists() or max(src.stat().st_mtime,(HERE/'flood.cpp').stat().st_mtime)>lib.stat().st_mtime:
            opts=['-static-libgcc','-static-libstdc++'] if os.name=='nt' else ['-fPIC']
            subprocess.run(['g++','-O3','-march=native','-ffp-contract=off','-shared',*opts,
                            str(src),'-o',str(lib)],check=True)
        self.dll=ct.CDLL(str(lib))
        self.serve=self.dll.serve
        self.serve.argtypes=[ct.c_int]+[ct.c_void_p]*5+[ct.c_float,ct.c_void_p,ct.c_void_p,
                             ct.c_int,ct.c_int,ct.c_void_p]
        self.serve.restype=None
        self.maps=edges(HX)+edges(HZ)
        self.adj=[ptr(a) for a in self.maps]
        self.base=float(base_array(np.zeros((1,72)),p)[0,0])
        self.table=np.require(table,dtype='f',requirements=['C'])
        assert self.table.shape==(SIZE,) and np.isfinite(table).all()
        self.lut=ptr(self.table)

    def __call__(self,s,steps,table=False,values=None,shared=False):
        check_input(s)
        if table and s.max()>1:
            raise ValueError('Binary input only')
        if values is not None and (values.dtype!=np.float32 or not values.flags.c_contiguous or values.shape!=s.shape):
            raise ValueError('Bad prior')
        r=np.empty((2,len(s),72),np.float32)
        self.serve(len(s),*self.adj,ptr(s),self.base,self.lut if table else None,
                   ptr(values),shared,steps,ptr(r))
        out=(torch.sigmoid(-torch.from_numpy(r))>.5).byte().numpy()
        return out[0],out[1]


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    p=float(np.float32(.04))
    meta=hardware()
    meta.update(compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip(),
                single_calls=501,batches=41,warmup=5,bias=20,nominal_rate=.04)
    print(meta,flush=True)
    net=model_for('A4')
    a1=model_for('A1')
    orig=model_for('V6_0')
    make_table(net,p)
    times=[]
    for _ in range(11):
        t=time.perf_counter()
        lut=make_table(net,p)
        times.append(time.perf_counter()-t)
    meta.update(table_bytes=lut.nbytes,table_build_s=times,median_table_build_s=float(np.median(times)))
    runner=Server(p,lut)
    base=Native()
    syn,z,x=simulate(.04,20000,77004)
    # Validate optimized service against direct inference before timing.
    saved=np.load(DEST/'fresh_04.npz')
    for name,it in [('BP10',10),('BP24',24),('BP100',100),('LUT',10)]:
        h=runner(syn,it,table=name=='LUT')
        np.testing.assert_array_equal(flags(h,z,x),saved[name])
    for count in (1,7,8,64,137):
        ss=syn[:count]
        for name,m,shared in [('V6',orig,True),('A1',a1,False),('A4',net,False)]:
            chan=model_prior(m,ss,p,name=='A4')
            ref=base.decode(ss,chan,chan if shared else base_array(ss,p))
            out=runner(ss,10,values=chan,shared=shared)
            np.testing.assert_array_equal(out,ref)
    pair=serial(p,100)
    def call(name,s):
        if name=='OSD':
            return decode_serial(pair,s)
        if name.startswith('BP'):
            return runner(s,int(name[2:]))
        if name=='LUT':
            return runner(s,10,table=True)
        model={'V6':orig,'V6_100':orig,'A1':a1,'A4':net}[name]
        return runner(s,100 if name=='V6_100' else 10,
                      values=model_prior(model,s,p,name=='A4'),shared=name.startswith('V6'))
    raw=[]
    summary=[]
    for b,reps in [(1,501),(64,41)]:
        keys=['BP10','BP24','BP100','OSD','A1','A4','LUT','V6','V6_100']
        order=random.Random(346+b)
        ids=np.random.default_rng(221+b).choice(len(syn),size=(reps+5,b),replace=False)
        for i,idx in enumerate(ids):
            s=syn[idx]
            order.shuffle(keys)
            for name in keys:
                start=time.perf_counter_ns()
                r=call(name,s)
                elapsed=(time.perf_counter_ns()-start)*1e-9
                if i>=5:
                    raw.append(dict(batch=b,rep=i-5,decoder=name,seconds=elapsed))
        for name in sorted(keys):
            vals=[r['seconds'] for r in raw if r['decoder']==name and r['batch']==b]
            a,q,c=np.percentile(vals,[25,50,75])
            summary.append(dict(decoder=name,batch=b,repetitions=reps,median_s=q,q25_s=a,q75_s=c,
                                median_s_per_shot=q/b,mean_s=np.mean(vals)))
            print(b,name,round(q,8),flush=True)
    write('latency.csv',summary)
    write('latency_raw.csv',raw)
    (DEST/'hardware.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    run()
