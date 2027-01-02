"""Batch-one FP32 decoding for the new selector, with original PFH ring buffers."""
from unittest.mock import patch
import torch
from torch.nn import functional as F
from model import DEPTH, R, ref
import decode


def prefill(net, ids):
    x = net.embedding(ids)
    n = x.size(1)
    assert ids.shape[0] == 1 and 1 <= n <= ref.L and net.mode == "learned"
    cache = []
    kv = x.new_zeros(2, 1, 1, ref.L, R)
    for i, cell in enumerate(net.cells):
        lag = 1 << i
        buf = x.new_zeros(1, lag, x.size(-1))
        if n >= lag:
            buf.copy_(x[:, -lag:].roll(n % lag, 1))
        else:
            buf[:, :n].copy_(x)
        cache.append(buf)
        if n > lag:
            x = torch.cat((x[:, :lag], cell(x[:, lag:], x[:, :-lag])), dim=1)
        if i+1 == DEPTH:
            if n == 1:
                _, k, v = net.read(x).unsqueeze(1).chunk(3, -1)
                kv[0, :, :, :1].copy_(k)
                kv[1, :, :, :1].copy_(v)
            else:
                x = net.select(x, cache=kv)
    cache.append(kv)
    return cache, F.linear(x[:, -1:], net.embedding.weight, net.output_bias)


def single(net, cache, tok, n):
    assert 0 < n < ref.L
    x = net.embedding(tok)
    for i, cell in enumerate(net.cells):
        lag = 1 << i
        j = n % lag
        slot = cache[i][:, j:j+1]
        y = cell(x, slot) if n >= lag else x
        slot.copy_(x)
        x = y
        if i+1 == DEPTH:
            q, k, v = net.read(x).unsqueeze(1).chunk(3, -1)
            buf = cache[-1]
            buf[0, :, :, n:n+1].copy_(k)
            buf[1, :, :, n:n+1].copy_(v)
            z = F.scaled_dot_product_attention(q, buf[0, :, :, :n], buf[1, :, :, :n])
            x = x + net.write(z.squeeze(1))
    return F.linear(x, net.embedding.weight, net.output_bias)


@torch.inference_mode()
def measure(net, ids):
    if not hasattr(net, "select"):
        return decode.measure(net, ids)
    net.eval()
    # Also cover short histories when the larger PFH lags are unavailable.
    buf, z = prefill(net, ids[:, :1])
    seq = [z] + [single(net, buf, ids[:, i:i+1], i) for i in range(1, 33)]
    torch.testing.assert_close(torch.cat(seq, 1), net(ids[:, :33]), atol=1e-3, rtol=1e-4)
    with patch.object(decode, "prefill", prefill), patch.object(decode, "single", single):
        return decode.measure(net, ids)
