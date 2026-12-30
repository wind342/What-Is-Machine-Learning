"""Change only the proportion of informative labels, or the inputs to Q and K."""
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/"output"/HERE.name
OLD=HERE.parent/"indirect_composition_v1"
sys.path.insert(0,str(OLD))
import run as ref
import models
import task

LEVELS=(0,1,4,16,64)  # in sixty-fourths
NAMES=("mlp","reach","transformer","position")
ORDERS=("forward","reverse")
N=task.N
TEST=task.TEST


class Position(models.Transformer):
    """The two blocks retain their own learned Q,K,V matrices, residuals and norms."""
    def routing(self,block):
        m=block.self_attn
        d=m.embed_dim
        p=block.norm1(self.pos)
        q,k=F.linear(p,m.in_proj_weight[:2*d],m.in_proj_bias[:2*d]).chunk(2,dim=-1)
        return q,k

    def forward(self,x):
        h=self.token(x)+self.pos
        for block in self.blocks:
            m=block.self_attn
            d=m.embed_dim
            q,k=self.routing(block)
            v=F.linear(block.norm1(h),m.in_proj_weight[2*d:],m.in_proj_bias[2*d:])
            def heads(t):
                return t.unflatten(-1,(m.num_heads,m.head_dim)).transpose(1,2)
            weights=(heads(q)@heads(k).transpose(-1,-2)*m.head_dim**-0.5).softmax(-1)
            a=(weights@heads(v)).transpose(1,2).reshape_as(h)
            h=h+m.out_proj(a)
            h=h+block.linear2(block.activation(block.linear1(block.norm2(h))))
        return self.read(h[:,-1])


def build(name):
    if name=="position":
        torch.manual_seed(101)
        return Position()
    return models.build(name)


def pool():
    # Use exact arrays from the preceding study, and verify them against the generator.
    arrays=task.make()
    with np.load(task.OUT/"inputs.npz") as stored:
        assert all(np.array_equal(stored[k],x) for k,x in arrays.items())
    return arrays


def levels(arrays):
    # Each aligned block contains one row per distinct (q,F,R) triple off the
    # diagonal, four times, and 28 rows per (q,F,F) on the diagonal.
    def blocks(x,classes):
        f,r=task.answers(x)
        key=64*x[:,-1]+8*f+r
        order=np.argsort(key,kind="stable").reshape(classes,-1)
        assert np.all(key[order]==key[order[:,:1]])
        return order.reshape(classes,64,-1).transpose(1,0,2).reshape(64,-1)
    a=arrays["train_agree"]
    b=arrays["train_conflict"]
    ix=blocks(a,64)
    jx=blocks(b,448)
    rng=np.random.default_rng(939)
    for group in jx:
        rng.shuffle(group)
    x=a.copy()
    prev=0
    for level in LEVELS:
        x[ix[prev:level]]=b[jx[prev:level]]
        if level==64:
            # Use the original order at the endpoint, same row set.
            assert np.array_equal(x[ix],b[jx])
            x=b
        prev=level
        f,r=task.answers(x)
        assert (f!=r).sum()==N*level//64
        counts=np.bincount(64*x[:,-1]+8*f+r,minlength=512).reshape(8,8,8)
        assert np.all(counts==np.where(np.eye(8,dtype=bool),28*(64-level),4*level))
        for v in (x[:,-1],f,r):
            assert np.all(np.bincount(v)==N//8)
        yield level,x.copy()


def train_view(arrays,mode):
    x=arrays["mix"]
    return x,task.answers(x)[int(mode=="reverse")]


def check_model(x):
    torch.backends.mha.set_fastpath_enabled(False)
    dyn=build("transformer").eval()
    pos=build("position").eval()
    assert all(torch.equal(v,pos.state_dict()[k]) for k,v in dyn.state_dict().items())
    assert all(b.dropout.p==0 and b.norm_first for b in pos.blocks)
    with torch.no_grad():
        # Check the position-only implementation against ordinary MultiheadAttention.
        u=torch.tensor(x[:32])
        h=pos.token(u)+pos.pos
        for b in pos.blocks:
            p=b.norm1(pos.pos).expand_as(h)
            h=h+b.self_attn(p,p,b.norm1(h),need_weights=False)[0]
            h=h+b.linear2(b.activation(b.linear1(b.norm2(h))))
        torch.testing.assert_close(pos(u),pos.read(h[:,-1]),atol=2e-6,rtol=2e-5)
        assert not torch.equal(pos(u),dyn(u))


def folder(level):
    return OUT/f"d{level:02}"


def mode_at(level,mode):
    return mode if level else "agree"


def source(name,level):
    return task.OUT if level in (0,64) and name!="position" else folder(level)


def prepare(arrays):
    check_model(arrays["test_conflict"])
    assert ref.EPOCHS==48 and task.BATCH==896 and N==114688
    for level,x in levels(arrays):
        f,r=task.answers(x)
        print(level,"of 64",int((f!=r).sum()),"disambiguating",
              hashlib.sha256(x.tobytes()).hexdigest()[:16],flush=True)
        if level in (0,64):
            for mode in ORDERS:
                xx,y=task.arm(arrays,mode_at(level,mode))
                assert np.array_equal(xx,x) and np.array_equal(y,train_view(dict(mix=x),mode)[1])
    print("Controlled input and position checks passed",flush=True)


def main():
    arrays=pool()
    prepare(arrays)
    if "--check" in sys.argv:
        return
    OUT.mkdir(parents=True,exist_ok=True)
    # Reuse the exact v1 optimizer, test sets, and frozen reference gradient panel.
    # Only the training rows and the additional control class change.
    ref.build=build
    ref.arm=train_view
    torch.backends.cuda.matmul.allow_tf32=False
    all_sets=dict(levels(arrays))
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in NAMES:
            for level in (64,0,1,4,16):
                if source(name,level)==task.OUT:
                    continue
                ref.OUT=folder(level)
                ref.OUT.mkdir(exist_ok=True)
                arrays["mix"]=all_sets[level]
                for mode in (ORDERS if level else ("agree",)):
                    tag=name+"_"+mode
                    log=ref.OUT/(tag+".jsonl")
                    if log.exists() and (ref.OUT/(tag+".npz")).exists():
                        assert json.loads(log.read_text().splitlines()[-1])["steps"]==6144
                        continue
                    print(f"level {level}/64, {tag}",flush=True)
                    with log.with_suffix(".running").open("w") as stream:
                        ref.train(arrays,name,mode,stream)
                    log.with_suffix(".running").replace(log)

if __name__=="__main__":
    main()
