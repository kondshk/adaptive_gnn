"""Regression checks for Appendix A and the separate headline path."""
from types import SimpleNamespace

import numpy as np
import torch
from torch_geometric.loader import DataLoader

import audit_headline_v2 as head
from gnn_pipeline.bp_decoder import MinSumBPDecoder
from gnn_pipeline.dataset import OnlineCodeCapDataset
from gnn_pipeline.gnn_model import TannerGNN
from gnn_pipeline.loss_functions import focal_loss, syndrome_consistency_loss
from gnn_pipeline.train_unified import _make_interleaved_decode, _compute_code_capacity_loss, main


def test_two_corrections():
    torch.manual_seed(3)
    hx, hz, lx, lz = head.build_code()
    n = hx.shape[1]
    # Stress both paths away from sigmoid saturation. The CLI test uses eta=20.
    data = OnlineCodeCapDataset(hx, hz, lx, lz, samples_per_epoch=4, eta=2, p_range=(.2, .3))
    b = next(iter(DataLoader(data, batch_size=4)))
    original = b.x.clone()
    z, x = (v.view(4, n) for v in (b.channel_llr_z, b.channel_llr_x))
    sx, sz = b.target_syndrome.view(4, -1).split([len(hx), len(hz)], dim=1)
    assert (z < x).all()
    g = TannerGNN(node_feat_dim=5, hidden_dim=12, num_mp_layers=2, dropout=0., use_film=True)
    dz, dx = [MinSumBPDecoder(h, max_iter=3, neural_bp=True) for h in (hx, hz)]
    args = SimpleNamespace(two_correction=True, stage1_iters=1, stage2_iters=2)
    decode = _make_interleaved_decode(args, g, dz, dx, n, 'cpu')
    seen, film = [], []
    def save(module, inputs, output):
        output.retain_grad()
        seen.append((inputs[0].x.view(4, -1, 5)[:, :n], output))
    handle = g.register_forward_hook(save)
    g.film_gen.register_forward_pre_hook(lambda m, a: film.append(a[0].flatten()))
    qz, qx, cz, cx = decode(b, 4, z, x, sx, sz)
    handle.remove()
    assert torch.equal(b.x, original) and len(seen) == len(film) == 4
    assert all(torch.equal(rate, b.p_value) for rate in film)
    assert cz.shape == cx.shape == (4,)
    for i, dec, prior, syn, q in [(0, dz, z, sx, qz), (2, dx, x, sz, qx)]:
        first, d1 = seen[i]
        second, d2 = seen[i+1]
        assert torch.equal(first[..., 0], prior) and not first[..., 4].any()
        m, _, _, post = dec(syn, prior+d1.view_as(prior).clamp(-20, 20),
                             max_iter=1, return_llr=True, fixed_steps=True)
        torch.testing.assert_close(second[..., 0], post)
        torch.testing.assert_close(second[..., 4], m)
        expected = dec(syn, post+d2.view_as(post).clamp(-20, 20),
                       max_iter=2, offset=1, fixed_steps=True)[0]
        torch.testing.assert_close(q, expected)
    yz, yx = b.z_error.reshape_as(z), b.x_error.reshape_as(x)
    h, k = torch.tensor(hx).float(), torch.tensor(hz).float()
    def loss(name):
        return _compute_code_capacity_loss(qz, qx, yz, yx, name, sx, sz, h, k, None, None)
    base = focal_loss(qz, yz) + focal_loss(qx, yx)
    penalty = syndrome_consistency_loss(qz, sx, h) + syndrome_consistency_loss(qx, sz, k)
    torch.testing.assert_close(base, loss('focal'))
    total = loss('focal_syndrome')
    torch.testing.assert_close(total, base + .1 * penalty)
    total.backward()
    for _, delta in seen:
        assert delta.grad.isfinite().all() and delta.grad.abs().sum() > 0
    for mod in (g, dz, dx):
        grads = [p.grad for p in mod.parameters() if p.grad is not None]
        assert all(t.isfinite().all() for t in grads) and sum(t.abs().sum() for t in grads) > 0
    with torch.no_grad():
        g.eval()
        for p in g.parameters():
            p.zero_()
        actual = decode(b, 4, z, x, sx, sz)
        for dec, syn, prior, q in [(dz, sx, z, actual[0]), (dx, sz, x, actual[1])]:
            mid = dec(syn, prior, max_iter=1, fixed_steps=True, return_llr=True)[-1]
            torch.testing.assert_close(q, dec(syn, mid, max_iter=2, fixed_steps=True, offset=1)[0])
            assert len(dec(syn, prior)) == 3


def test_appendix_training_and_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    path = tmp_path / 'bb.npz'
    np.savez(path, **dict(zip(('hx', 'hz', 'lx', 'lz'), head.build_code())))
    assert main(['--two_correction', '--online_regen', '--code_npz', str(path),
                 '--samples_per_epoch', '10', '--epochs', '1', '--batch_size', '5',
                 '--stage1_iters', '1', '--stage2_iters', '2', '--hidden_dim', '8',
                 '--out_dir', str(tmp_path), '--scheduler', 'none']) == 0
    model = torch.load(tmp_path / 'best_model.pt', map_location='cpu', weights_only=True)
    assert np.isfinite(model['val_loss']) and model['loss'] == 'focal_syndrome'
    assert model['two_correction'] and model['use_film'] and model['neural_bp']
    assert model['bp_iters'] == 3 and model['p_range'] == [.01, .1]


def test_headline_gradient_and_checkpoint(monkeypatch):
    harness = head.Harness()
    def forbidden(*args, **kwargs):
        raise AssertionError('BP should not participate in the supervised loss')
    monkeypatch.setattr(MinSumBPDecoder, 'forward', forbidden)
    model = TannerGNN(node_feat_dim=4, hidden_dim=32, num_mp_layers=3,
                      use_residual=True, use_layer_norm=True, dropout=0.)
    model.load_state_dict(torch.load(head.OUT_DIR / 'seed0_best.pt', weights_only=True, map_location='cpu'))
    b = next(iter(DataLoader(harness.graphs(harness.splits['train_p02'])[:8], batch_size=8)))
    q = torch.sigmoid(-(b.x[b.node_type == 0, 0] + model(b).view(-1)))
    focal_loss(q, b.y.view(-1)).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
