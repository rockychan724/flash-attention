import ctypes
import math
import os
import unittest
from time import time

from flash_attn.flash_attention import FlashMHA, FlashAttention
import torch


_cudart = ctypes.CDLL('libcudart.so')

def start():
    # As shown at http://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__PROFILER.html,
    # the return value will unconditionally be 0. This check is just in case it changes in
    # the future.
    ret = _cudart.cudaProfilerStart()
    if ret != 0:
        raise Exception("cudaProfilerStart() returned %d" % ret)

def stop():
    ret = _cudart.cudaProfilerStop()
    if ret != 0:
        raise Exception("cudaProfilerStop() returned %d" % ret)


def test_FlashMHA():
    # Replace this with your correct GPU device
    device = "cuda"

    # Create attention layer. This is similar to torch.nn.MultiheadAttention,
    # and it includes the input and output linear layers
    flash_mha = FlashMHA(
        embed_dim=256, # total channels (= num_heads * head_dim)
        num_heads=8, # number of heads
        device=device,
        dtype=torch.float16,
    )

    # Run forward pass with dummy data
    x = torch.randn(
        (64, 1024, 256), # (batch, seqlen, embed_dim)
        device=device,
        dtype=torch.float16
    )

    output = flash_mha(x)[0]
    print(f"output shape: {output.shape}")


def test_FlashAttention():
    # Replace this with your correct GPU device
    device = "cuda"
    dtype = torch.float16

    # Create attention layer. This is similar to torch.nn.MultiheadAttention,
    # and it includes the input and output linear layers
    flash_mha = FlashMHA(
        embed_dim=256, # total channels (= num_heads * head_dim)
        num_heads=8, # number of heads
        device=device,
        dtype=dtype,
    )

    b = 32
    s = 1024
    h = 8
    d = 64

    q = torch.arange(0, h * d).type(dtype).to(device)
    k = 2 * torch.arange(0, h * d).type(dtype).to(device)
    v = k.clone()
    qkv = torch.stack([q,k,v], 0).unsqueeze(0).unsqueeze(0).repeat(b,s,1,1).view(b,s,3,h,d)

    # qkv = torch.randn(
    #     (b, s, 3, h, d),
    #     device=device,
    #     dtype=dtype
    # )

    flash_attention = FlashAttention()
    output = flash_attention(qkv)[0]
    print(f"output shape: {output.shape}")


class TestL2Attn(unittest.TestCase):

    def py_l2_attn(self, qkv, d):
        q = qkv[:, :, 0, :, :].permute(0,2,1,3)
        k = qkv[:, :, 1, :, :].permute(0,2,1,3)
        v = qkv[:, :, 2, :, :].permute(0,2,1,3)
        p = -torch.cdist(q.float(),k.float(),2)
        p_masked = p / math.sqrt(d) # + (1.0 - amask) * -10000.0
        s = torch.softmax(p_masked, -1).to(qkv.dtype)
        ctx = torch.matmul(s, v)
        ctx = ctx.permute(0,2,1,3).contiguous()
        ctx.retain_grad()
        return ctx, p
    
    def run_acc(self, s, b, h, d):
        print(f'Test s={s}, b={b}, h={h}, d={d}')

        torch.manual_seed(1234)
        torch.cuda.manual_seed(1234)

        device = torch.device('cuda')
        dtype = torch.float16

        # q = torch.arange(0, h * d).type(dtype).to(device)
        # k = 2 * torch.arange(0, h * d).type(dtype).to(device)
        # v = k.clone()
        # qkv = torch.stack([q,k,v], 0).unsqueeze(0).unsqueeze(0).repeat(b,s,1,1).view(b,s,3,h,d)
        qkv = torch.randn(
            (b, s, 3, h, d),
            device=device,
            dtype=dtype
        )
        qkv.requires_grad = True

        flash_attention = FlashAttention()

        # start()
        output = flash_attention(qkv, l2_attn=True)[0]
        # stop()
        output_gt, l2 = self.py_l2_attn(qkv, d)

        # import pdb; pdb.set_trace(); # print(-torch.cdist(qkv[0,0,0,0].unsqueeze(0).float(), qkv[0,0,0,1].unsqueeze(0).float(), 2)/8); # for debug
        self.assertTrue(torch.allclose(output_gt.float(), output.float(), atol=1e-3))
    
    def run_speed(self, s, b, h, d, fun_name: str="fused"):
        print(f'Test s={s}, b={b}, h={h}, d={d}')
        torch.manual_seed(1234)
        torch.cuda.manual_seed(1234)

        dtype = torch.float16
        device = torch.device('cuda')

        # q = torch.arange(0, h * d).type(dtype).to(device)
        # k = 2 * torch.arange(0, h * d).type(dtype).to(device)
        # v = k.clone()
        # qkv = torch.stack([q,k,v], 0).unsqueeze(0).unsqueeze(0).repeat(b,s,1,1).view(b,s,3,h,d)
        qkv = torch.randn(
            (b, s, 3, h, d),
            device=device,
            dtype=dtype
        )
        qkv.requires_grad = True

        flash_attention = FlashAttention()

        def warmup(fun, count=10):
            for i in range(count):
                fun()

        if fun_name == "fused":
            fun = lambda : flash_attention(qkv, l2_attn=True)
        else:
            fun = lambda : self.py_l2_attn(qkv, d)
        warmup(fun)

        torch.cuda.synchronize()
        t0 = time()
        fun()
        torch.cuda.synchronize()
        t1 = time()
        gpu_mem = torch.cuda.memory_reserved(device)
        print(f"{fun_name} cost(ms): {(t1-t0)*1000:.3f}, gpu mem(GB): {gpu_mem/1024/1024/1024:.3f}")
        return t1-t0, gpu_mem

    def test_acc(self):
        dim_list = [64]
        seq_list = [512, 1024, 2048]  #, 4096]
        batch_list = [4, 8, 16]  #,32,64,128]
        for d in dim_list:
            for s in seq_list:
                for b in batch_list:
                    self.run_acc(s, b, 8, d)
    
    # def test_speed(self):
    #     def record(res):
    #         for r in res:
    #             print(f"{r:.3f}\t", end="")
    #         print()
    #     def record_percent(res):
    #         for r in res:
    #             print(f"{r:.2%}\t", end="")
    #         print()
    #     seq_list = [512, 1024, 2048]  #, 4096]
    #     batch_list = [4, 8, 16]  #,32,64,128]
    #     for s in seq_list:
    #         print(f"================================= s={s} ======================")
    #         fused_cost_all, fused_gpumem_all = [], []
    #         baseline_cost_all, baseline_gpumem_all = [], []
    #         for b in batch_list:
    #             print(f"=============== b={b}")
    #             bc, bm = self.run_speed(s, b, 8, 64, "cdist")
    #             baseline_cost_all.append(bc*1000)
    #             baseline_gpumem_all.append(bm/1024/1024/1024)

    #             torch.cuda.empty_cache()
    #             fc, fm = self.run_speed(s, b, 8, 64, "fused")
    #             fused_cost_all.append(fc*1000)
    #             fused_gpumem_all.append(fm/1024/1024/1024)
    #         for b in batch_list:
    #             print(f"{b}\t", end="")
    #         print()
    #         print("GPU mem(GB):")
    #         record(baseline_gpumem_all)
    #         record(fused_gpumem_all)
    #         record_percent([(f-b)/b for b,f in zip(baseline_gpumem_all, fused_gpumem_all)])
    #         print("cost(ms):")
    #         record(baseline_cost_all)
    #         record(fused_cost_all)
    #         record_percent([(b-f)/f for b,f in zip(baseline_cost_all, fused_cost_all)])


if __name__ == "__main__":
    # a = input(f"Current PID is {os.getpid()} . Please enter any key after running gdb attach.")
    # test_FlashMHA()
    # test_FlashAttention()
    unittest.main()
