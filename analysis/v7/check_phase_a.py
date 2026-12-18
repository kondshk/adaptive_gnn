"""CPU checks on training inputs, including synthetic stabilizer-equivalent labels."""
from train import (torch,np,CODE,N,MX,CONFIGS,network,forward,graph,llr,objective,
                   decoders,data)
from gnn_pipeline.loss_functions import coset_loss,focal_loss


def check():
    torch.set_num_threads(2)
    train,_=data('cpu')
    s,p,z,x=[t[:64] for t in train]
    hx,hz,lx,lz=[torch.as_tensor(m,dtype=torch.float32) for m in CODE]
    full=graph(s,llr(p))
    sub=graph(s,llr(p),True)
    assert full.x.shape==(64*144,4) and sub.x.shape==(64*108,4)
    assert full.edge_index.shape==(2,64*864) and sub.edge_index.shape==(2,64*432)
    assert (sub.edge_type==0).all()
    assert torch.equal(sub.edge_index[0]//108,sub.edge_index[1]//108)
    assert torch.equal(sub.x.reshape(64,108,4),full.x.reshape(64,144,4)[:,:108])
    # For a Z stabilizer, X checks and X logical parities are unchanged.
    alt=(z+hz[0])%2
    assert torch.equal(z@hx.T%2,alt@hx.T%2) and torch.equal(z@lx.T%2,alt@lx.T%2)
    probs=z*.98+.01
    assert torch.equal(coset_loss(probs,z,s[:,:MX],hx,lx),coset_loss(probs,alt,s[:,:MX],hx,lx))
    assert focal_loss(probs,alt)>focal_loss(probs,z)
    dec=decoders('cpu')
    for name in ['pre_z','post_z','coset_z']:
        cfg=CONFIGS['small_'+name]
        net=network(cfg,0,'cpu')
        org=network(CONFIGS[name],0,'cpu').state_dict()
        for key,v in net.state_dict().items():
            torch.testing.assert_close(v,org[key],rtol=0,atol=0)
        pr=forward(net,cfg,s,p)
        flipped=s.clone()
        flipped[:,MX:]=1-flipped[:,MX:]
        assert torch.equal(forward(net,cfg,flipped,p)[0],pr[0])
        torch.testing.assert_close(pr[1],llr(p).expand(-1,N))
        loss=objective(cfg,dec,s,pr,z,x,(hx,hz,lx,lz))
        loss.backward()
        assert torch.isfinite(loss) and net.readout[-1].weight.grad.norm()>0
    print('PASS graph isolation, tensor shapes, initial weights, fixed X prior, stabilizer parity loss and gradients')


if __name__=='__main__':
    check()
