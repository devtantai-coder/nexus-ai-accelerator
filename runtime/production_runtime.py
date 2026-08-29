"""
NEXUS Production Runtime — continuous batching + KV pool (spec §13.5, §20.4)
Thực tế sản phẩm: batch liên tục + paged KV + prefix caching
"""
import math, collections

class KVPool:
    """Paged KV cache: 240MB on-package SRAM (96MB L2 +96MB local) + HBM spill"""
    def __init__(self, capacity_gb=240/1024, page_tokens=128, elem_bytes=0.5):
        self.capacity_bytes = int(capacity_gb*1e9)
        self.page_tokens = page_tokens
        self.elem_bytes = elem_bytes
        self.pages = {}  # seq_id -> list of page addrs
        self.free = collections.deque(range(100000))

    def kv_per_token(self, layers=80, heads=8, d=128):
        return 2*layers*heads*d*self.elem_bytes

    def alloc(self, seq_id, ctx):
        pages_needed = math.ceil(ctx/self.page_tokens)
        # check capacity: INT4 80KB/token vs BF16 320KB → 4× more seq
        total = pages_needed * self.page_tokens * self.kv_per_token()
        if total > self.capacity_bytes:
            return False  # spill to HBM (slower)
        self.pages[seq_id] = [self.free.popleft() for _ in range(pages_needed)]
        return True

    def hit_rate(self, prefix_len, ctx):
        # prefix caching (§13.5): if prefix fits SLC, KV resident
        return prefix_len/ctx if ctx else 0

class ContinuousBatcher:
    """vLLM-style continuous batching: pack decode batch=64-128"""
    def __init__(self, max_batch=128):
        self.max_batch = max_batch
        self.queue = collections.deque()
        self.active = []

    def add(self, req): self.queue.append(req)
    def step(self):
        # fill up to max_batch
        while len(self.active) < self.max_batch and self.queue:
            self.active.append(self.queue.popleft())
        # simulate one decode step: all active generate 1 token
        done = [r for r in self.active if r["remaining"]<=1]
        for r in done: self.active.remove(r)
        for r in self.active: r["remaining"]-=1
        return len(self.active), len(done)

    def throughput(self, tok_s_per_seq=138):
        # agg tok/s = batch * per-seq (roofline)
        return len(self.active)*tok_s_per_seq

if __name__=="__main__":
    pool = KVPool(elem_bytes=0.5)
    print(f"KV INT4 per token {pool.kv_per_token()/1024:.0f}KB capacity {pool.capacity_bytes/1e9:.1f}GB")
    for ctx in [8192,32768,131072]:
        ok = pool.alloc(f"seq{ctx}", ctx)
        print(f"ctx {ctx}: alloc {'SRAM' if ok else 'HBM spill'} hit {pool.hit_rate(2048,ctx)*100:.1f}%")
    batcher = ContinuousBatcher(64)
    for i in range(100): batcher.add({"id":i,"remaining": 512})
    for step in range(5):
        active,done = batcher.step()
        print(f"step {step}: active {active} done {done} thr {batcher.throughput(101):.0f} tok/s")
