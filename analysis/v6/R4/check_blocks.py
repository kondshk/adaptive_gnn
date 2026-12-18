"""Replay selected archived blocks with both two- and three-arm implementations."""
from followup import PLAN, paired, repo, paper, np
from confirm_288 import BLOCK, FIRST, NAME, CHECKS

if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Enable assertions")
    base = repo/'results/v6/R4'
    for group in ['common_p','confirm_288']:
        vectors = np.load(base/group/'paired_outcomes.npz')
        for code,(first,total) in (PLAN if group=='common_p' else {NAME:(FIRST,10000000)}).items():
            prefix = code+'_' if group=='common_p' else ''
            archived = np.stack([vectors[prefix+k] for k in ['mean','oracle']])
            assert archived.shape == (2,total)
            for idx in ((0,13) if group=='common_p' else CHECKS):
                two = paired(code,first+idx,BLOCK)
                three = paper._oracle_chunk((code,.04,1.,BLOCK,first+idx,'mean'))
                assert np.array_equal(two,archived[:,idx*BLOCK:(idx+1)*BLOCK])
                assert np.array_equal(two,np.stack([three[k] for k in ['mean','oracle']]))
                print(group,code,first+idx,'matches',flush=True)
