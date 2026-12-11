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


def rope(x, inv, start, inverse=False):
    pos=torch.arange(start,start+x.shape[-2],device=x.device,dtype=torch.float32)
    angle=pos[:,None]*inv.to(x.device).float()[None,:]
    c=angle.cos(); s=angle.sin()
    if inverse: s=-s
    a,b=x.float().chunk(2,dim=-1)
    return torch.cat((a*c-b*s,b*c+a*s),-1)


def flatten_group(kv,start,stop,kind,lo,hi,inv):
    device=kv[start][kind].device
    cols=[]
    for i in range(start,stop):
        x=kv[i][kind][...,lo:hi,:].to(device)
        if kind==0: x=rope(x,inv,lo,True)
        cols.append(x[0].transpose(0,1).reshape(hi-lo,-1))
    return torch.cat(cols,-1)


def quant_block(x,b):
    qmax=(1<<b)-1
    lo=x.amin(-1,keepdim=True)
    step=((x.amax(-1,keepdim=True)-lo)/qmax).clamp_min(1e-10)
    lo=lo.to(torch.bfloat16); step=step.to(torch.bfloat16)
    q=((x-lo.float())/step.float()).round().clamp(0,qmax).to(torch.uint8)
    return pack(q,b),lo.contiguous(),step.contiguous()


def dequant_block(p,lo,step,b):
    return unpack(p,b).float()*step.float()+lo.float()


class KVCompressor:
    query_window=1

    def __init__(self,model,tokenizer):
        path=(__file__.rpartition('/')[0] or '.')+'/assets.pt'
        a=torch.load(path,map_location='cpu',weights_only=True)
        self.setup(a)

    def setup(self,a):
        if a['format']!='grouped-kvtc-v1': raise ValueError('Incorrect assets')
        self.groups=a['groups']; self.inv=a['inv_freq']; self.sink=int(a['sink']); self.recent=int(a['recent'])
        self.layers=int(a['layers']); self.heads=int(a['heads']); self.dim=int(a['dim']); self.block=int(a['block'])

    def _enc(self,x,g):
        dev=x.device
        z=(x.float()-g['mean'].to(dev))/g['feature_scale'].to(dev)
        basis=g['basis'].to(dev,dtype=torch.bfloat16)
        z=(z.to(torch.bfloat16)@basis).float()/g['latent_scale'].to(dev)
        bits=g['bits'].tolist(); blk=self.block
        z=z.reshape(z.shape[0],-1,blk)
        out=[]
        for b in BITS:
            ix=[j for j,t in enumerate(bits) if t==b]
            if ix:
                p,lo,step=quant_block(z[:,ix,:],b)
                out.append((b,p,lo,step))
        return out

    def _dec(self,packed,g,l,device):
        bits=g['bits'].tolist(); blk=self.block
        z=torch.zeros(l,len(bits),blk,device=device,dtype=torch.float32)
        for b,p,lo,step in packed:
            ix=[j for j,t in enumerate(bits) if t==b]
            z[:,ix,:]=dequant_block(p.to(device),lo.to(device),step.to(device),b)
        z=z.flatten(1)*g['latent_scale'].to(device)
        basis=g['basis'].to(device,dtype=torch.bfloat16)
        x=(z.to(torch.bfloat16)@basis.T).float()*g['feature_scale'].to(device)+g['mean'].to(device)
        return x

    @torch.no_grad()
    def compress(self,kv,queries,info):
        l=kv[0][0].shape[-2]
        # Generic no-op for non-model-shaped smoke fixtures and very short prompts.
        if len(kv)!=self.layers or any(x.shape!=(1,self.heads,l,self.dim) for pair in kv for x in pair) or l<=self.sink+self.recent:
            return (0,[(k.contiguous().clone(),v.contiguous().clone()) for k,v in kv])
        ends=[tuple((x[...,:self.sink,:].contiguous().clone(),x[...,-self.recent:,:].contiguous().clone()) for x in pair) for pair in kv]
        parts=[]
        for g in self.groups:
            x=flatten_group(kv,g['start'],g['stop'],g['kind'],self.sink,l-self.recent,self.inv)
            parts.append(self._enc(x,g))
        return (1,l,ends,parts)

    @torch.no_grad()
    def decompress(self,compressed):
        if compressed[0]==0: return compressed[1]
        _,l,ends,parts=compressed
        mid=l-self.sink-self.recent
        out=[[None,None] for _ in ends]
        for g,packed in zip(self.groups,parts):
            start,stop,kind=g['start'],g['stop'],g['kind']
            dev=ends[start][kind][0].device
            x=self._dec(packed,g,mid,dev).reshape(mid,stop-start,self.heads,self.dim)
            for j in range(start,stop):
                first,last=ends[j][kind]
                m=x[:,j-start].transpose(0,1).unsqueeze(0)
                if kind==0: m=rope(m,self.inv,self.sink)
                out[j][kind]=torch.cat((first,m.to(first.device,dtype=torch.bfloat16),last),dim=2).contiguous()
        return [tuple(pair) for pair in out]
