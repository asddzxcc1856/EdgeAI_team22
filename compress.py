import os
import torch

BITS = (2, 3, 4, 5, 6, 8)


def pack(q, bits):
    if bits == 8:
        return q.contiguous()
    if bits == 4:
        return (q[..., ::2] | (q[..., 1::2] << 4)).contiguous()
    if bits == 2:
        return (q[..., ::4] | (q[..., 1::4] << 2) | (q[..., 2::4] << 4) | (q[..., 3::4] << 6)).contiguous()
    q = q.reshape(*q.shape[:-1], -1, 8).to(torch.int32)
    out = []
    for j in range(bits):
        pos = 8 * j
        i, shift = divmod(pos, bits)
        word = q[..., i] >> shift
        for t in range(i + 1, min(8, (pos + 7) // bits + 1)):
            word = word | (q[..., t] << (t * bits - pos))
        out.append(word.to(torch.uint8))
    return torch.stack(out, -1).flatten(-2).contiguous()


def unpack(p, bits):
    if bits == 8:
        return p
    if bits in (2, 4):
        return torch.stack([(p >> i) & ((1 << bits) - 1) for i in range(0, 8, bits)], -1).flatten(-2)
    p = p.reshape(*p.shape[:-1], -1, bits).to(torch.int32)
    out = []
    for i in range(8):
        j, shift = divmod(i * bits, 8)
        word = p[..., j] >> shift
        if shift + bits > 8:
            word = word | (p[..., j + 1] << (8 - shift))
        out.append((word & ((1 << bits) - 1)).to(torch.uint8))
    return torch.stack(out, -1).flatten(-2)


def rotate(x, r):
    return torch.bmm(x.squeeze(0).to(r.dtype), r).unsqueeze(0)


def encode(x, r, levels, edges, bits):
    y = rotate(x, r).float()
    if bits == 8:
        s = (y.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12).to(torch.bfloat16)
        q = ((y / s.float()).round().clamp(-127, 127) + 127).to(torch.uint8)
    else:
        rms = y.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
        z = y / rms
        q = torch.bucketize(z.contiguous(), edges).to(torch.uint8)
        c = levels[q.long()]
        s = ((y * c).sum(-1, keepdim=True) / c.square().sum(-1, keepdim=True).clamp_min(1e-12)).clamp_min(0).to(torch.bfloat16)
    return pack(q, bits), s.contiguous()


def decode(p, s, r, levels, bits):
    q = unpack(p, bits)
    if bits == 8:
        y = q.float() - 127
    else:
        y = levels[q.long()]
    y = (y * s.float()).to(r.dtype)
    return rotate(y, r.transpose(-1, -2).contiguous()).to(torch.bfloat16)


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets.pt')
        a = torch.load(path, map_location='cpu', weights_only=True)
        device = next(model.parameters()).device if model is not None else torch.device('cpu')
        self.setup(a, device)

    def setup(self, a, device):
        if a['format'] != 1:
            raise ValueError('Unsupported assets format')
        self.bits = a['bits'].tolist()
        self.sink = int(a['sink'])
        self.recent = int(a['recent'])
        self.rot = a['rot'].to(device=device, dtype=torch.bfloat16)
        self.books = {int(b): v.to(device=device, dtype=torch.float32) for b, v in a['books'].items()}
        self.edges = {b: ((v[..., 1:] + v[..., :-1]) * 0.5).contiguous() for b, v in self.books.items()}

    def _encode(self, x, layer, kind):
        b = self.bits[layer][kind]
        n = x.shape[-2]
        if b == 16 or n <= self.sink + self.recent:
            return (x.contiguous().clone(),)
        end = n - self.recent
        p, s = encode(x[..., self.sink:end, :], self.rot[layer, kind], self.books.get(b, self.books[4])[layer, kind], self.edges.get(b, self.edges[4])[layer, kind], b)
        return (x[..., :self.sink, :].contiguous().clone(), p, s, x[..., end:, :].contiguous().clone())

    def _decode(self, x, layer, kind):
        if len(x) == 1:
            return x[0]
        b = self.bits[layer][kind]
        first, p, s, last = x
        middle = decode(p, s, self.rot[layer, kind], self.books.get(b, self.books[4])[layer, kind], b)
        return torch.cat((first, middle, last), dim=-2)

    @torch.no_grad()
    def compress(self, kv, queries, info):
        return [(self._encode(k, i, 0), self._encode(v, i, 1)) for i, (k, v) in enumerate(kv)]

    @torch.no_grad()
    def decompress(self, compressed):
        return [(self._decode(k, i, 0), self._decode(v, i, 1)) for i, (k, v) in enumerate(compressed)]
