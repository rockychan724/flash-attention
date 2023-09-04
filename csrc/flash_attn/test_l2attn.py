import ctypes
import math
import os
import unittest
from time import time

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from flash_attn.flash_attention import FlashMHA, FlashAttention
from flash_attn.flash_attn_interface import _flash_attn_forward, _flash_attn_backward, _l2attn_forward, _l2attn_backward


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


def cos_sim(a, b):
    a = a.reshape(1, -1)
    b = b.reshape(1, -1)
    return F.cosine_similarity(a, b).detach().cpu().item()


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


def py_mha(qkv, d):
    q = qkv[:, :, 0, :, :].permute(0,2,1,3)
    k = qkv[:, :, 1, :, :].permute(0,2,1,3)
    v = qkv[:, :, 2, :, :].permute(0,2,1,3)
    # p = torch.matmul(q, k.permute(0,1,3,2)).float()
    p = torch.matmul(q.float(), k.permute(0,1,3,2).float())
    p_masked = p / math.sqrt(d) # + (1.0 - amask) * -10000.0
    s = torch.softmax(p_masked, -1).to(qkv.dtype)
    ctx = torch.matmul(s, v)
    ctx = ctx.permute(0,2,1,3).contiguous()
    ctx.retain_grad()
    return ctx, p

def py_l2_attn(qkv, d):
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


class TestL2AttnFwd(unittest.TestCase):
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
        output = flash_attention(qkv)[0]
        # stop()
        output_ref, l2 = py_l2_attn(qkv, d)

        # import pdb; pdb.set_trace(); # print(-torch.cdist(qkv[0,0,0,0].unsqueeze(0).float(), qkv[0,0,0,1].unsqueeze(0).float(), 2)/8); # for debug
        self.assertTrue(torch.allclose(output_ref.float(), output.float(), atol=1e-3))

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
            fun = lambda : py_l2_attn(qkv, d)
        warmup(fun)

        torch.cuda.synchronize()
        t0 = time()
        fun()
        torch.cuda.synchronize()
        t1 = time()
        gpu_mem = torch.cuda.memory_reserved(device)
        print(f"{fun_name} cost(ms): {(t1-t0)*1000:.3f}, gpu mem(GB): {gpu_mem/1024/1024/1024:.3f}")
        return t1-t0, gpu_mem

    # def test_acc(self):
    #     dim_list = [64]
    #     seq_list = [512, 1024, 2048]  #, 4096]
    #     batch_list = [4, 8, 16]  #,32,64,128]
    #     for d in dim_list:
    #         for s in seq_list:
    #             for b in batch_list:
    #                 self.run_acc(s, b, 8, d)
    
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


def run_op(s, b, h, d, fun_name: str="fused", process: str="fwd"):
    """
        fun_name: {"fused", "cdist"}
        process: {"fwd", "bwd"}
    """
    print(f'Test s={s}, b={b}, h={h}, d={d}')
    torch.manual_seed(1234)
    torch.cuda.manual_seed(1234)

    dtype = torch.float16
    device = torch.device('cuda')

    qkv_raw = torch.randn(
        (b, s, 3, h, d),
        device=device,
        dtype=dtype
    )
    qkv_raw.requires_grad = True

    batch_size = qkv_raw.shape[0]
    seqlen = qkv_raw.shape[1]
    qkv = rearrange(qkv_raw, 'b s ... -> (b s) ...')
    max_s = seqlen
    cu_seqlens = torch.arange(0, (batch_size + 1) * seqlen, step=seqlen, dtype=torch.int32,
                            device=qkv_raw.device)
    softmax_scale = qkv.shape[-1] ** (-0.5)

    def warmup(fun, count=10):
        for i in range(count):
            fun()

    if fun_name == "fused":
        if process == "fwd":
            fun = lambda : _l2attn_forward(
                    qkv[:, 0], qkv[:, 1], qkv[:, 2], torch.empty_like(qkv[:, 0]), cu_seqlens, cu_seqlens,
                    max_s, max_s, 0.0, softmax_scale, causal=False,
                    return_softmax=False, attn_mask=None, attn_bias=None
                )
        else:
            dout = torch.randn_like(qkv[:,0])
            output = torch.randn_like(qkv[:, 0])
            softmax_lse = torch.randn([b, h, max_s]).float().to(device)
            dqkv = torch.empty_like(qkv)
            fun = lambda : _l2attn_backward(
                dout, qkv[:, 0], qkv[:, 1], qkv[:, 2], output, softmax_lse,
                dqkv[:, 0], dqkv[:, 1], dqkv[:, 2], cu_seqlens, cu_seqlens,
                max_s, max_s, 0.0, softmax_scale, False,
                attn_mask=None, attn_bias=None
            )
    else:
        if process == "fwd":
            fun = lambda : py_l2_attn(qkv_raw, d)
        else:
            output_ref, l2 = py_l2_attn(qkv_raw, d)
            labels = torch.randn_like(output_ref.float())
            diff = output_ref.float() - labels
            l = (diff * diff).sum() / b
            fun = lambda : l.backward()
    if fun_name == "fused" or process == "fwd":
        warmup(fun)

    torch.cuda.synchronize()
    t0 = time()
    fun()
    torch.cuda.synchronize()
    t1 = time()
    gpu_mem = torch.cuda.memory_reserved(device)
    print(f"{fun_name}:{process} cost(ms): {(t1-t0)*1000:.3f}, gpu mem(GB): {gpu_mem/1024/1024/1024:.3f}")
    return t1-t0, gpu_mem


def test_op_perf():
    def record(res):
        for r in res:
            print(f"{r:.3f}\t", end="")
        print()
    def record_percent(res):
        for r in res:
            print(f"{r:.2%}\t", end="")
        print()
    seq_list = [256, 512, 1024, 2048]  #, 4096]
    batch_list = [4, 8, 16]  #,32,64,128]
    for s in seq_list:
        print(f"================================= s={s} ======================")
        fused_cost_all, fused_gpumem_all = [], []
        baseline_cost_all, baseline_gpumem_all = [], []
        for b in batch_list:
            print(f"=============== b={b}")
            bc, bm = run_op(s, b, 8, 64, "cdist", "bwd")
            baseline_cost_all.append(bc*1000)
            baseline_gpumem_all.append(bm/1024/1024/1024)

            torch.cuda.empty_cache()
            fc, fm = run_op(s, b, 8, 64, "fused", "bwd")
            fused_cost_all.append(fc*1000)
            fused_gpumem_all.append(fm/1024/1024/1024)
        for b in batch_list:
            print(f"{b}\t", end="")
        print()
        print("GPU mem(GB):")
        record(baseline_gpumem_all)
        record(fused_gpumem_all)
        record_percent([(f-b)/b for b,f in zip(baseline_gpumem_all, fused_gpumem_all)])
        print("cost(ms):")
        record(baseline_cost_all)
        record(fused_cost_all)
        record_percent([(b-f)/f for b,f in zip(baseline_cost_all, fused_cost_all)])


class TestL2AttnBwd(unittest.TestCase):    
    def run_acc(self, s, b, h, d, l2_attn: bool=True):
        print(f'**************************** Test s={s}, b={b}, h={h}, d={d}')

        torch.manual_seed(1234)
        torch.cuda.manual_seed(1234)

        device = torch.device('cuda')
        dtype = torch.float16

        # q = torch.arange(0, h * d).type(dtype).to(device)
        # k = torch.arange(0, h * d).type(dtype).to(device) + 1
        # v = k.clone()
        # qkv_raw = torch.stack([q,k,v], 0).unsqueeze(0).unsqueeze(0).repeat(b,s,1,1).view(b,s,3,h,d)
        qkv_raw = torch.randn(
            (b, s, 3, h, d),
            device=device,
            dtype=dtype
        )
        qkv_raw.requires_grad = True

        batch_size = qkv_raw.shape[0]
        seqlen = qkv_raw.shape[1]
        qkv = rearrange(qkv_raw, 'b s ... -> (b s) ...')
        max_s = seqlen
        cu_seqlens = torch.arange(0, (batch_size + 1) * seqlen, step=seqlen, dtype=torch.int32,
                                device=qkv_raw.device)
        softmax_scale = qkv.shape[-1] ** (-0.5)

        if l2_attn:
            # start()
            output, softmax_lse, S_dmask = _l2attn_forward(
                qkv[:, 0], qkv[:, 1], qkv[:, 2], torch.empty_like(qkv[:, 0]), cu_seqlens, cu_seqlens,
                max_s, max_s, 0.0, softmax_scale, causal=False,
                return_softmax=False, attn_mask=None, attn_bias=None
            )
            # end()
            output_ref, l2 = py_l2_attn(qkv_raw, d)
        else:
            # start()
            output, softmax_lse, S_dmask = _flash_attn_forward(
                qkv[:, 0], qkv[:, 1], qkv[:, 2], torch.empty_like(qkv[:, 0]), cu_seqlens, cu_seqlens,
                max_s, max_s, 0.0, softmax_scale, causal=False,
                return_softmax=False, attn_mask=None, attn_bias=None
            )
            # end()
            output_ref, l2 = py_mha(qkv_raw, d)

        output_eval = rearrange(output, '(b s) ... -> b s ...', b=batch_size)

        print("cos(output_eval, output_ref):", cos_sim(output_eval, output_ref))
        print(f'Output max diff: {(output_eval - output_ref).abs().max().item()}')
        print(f'Output mean diff: {(output_eval - output_ref).abs().mean().item()}')
        # import pdb; pdb.set_trace(); # print(-torch.cdist(qkv[0,0,0,0].unsqueeze(0).float(), qkv[0,0,0,1].unsqueeze(0).float(), 2)/8); # for debug
        self.assertTrue(torch.allclose(output_ref.float(), output_eval.float(), atol=1e-3))

        labels = torch.randn_like(output_ref.float())
        diff = output_ref.float() - labels
        l = (diff * diff).sum() / b
        l.backward()

        dout = output_ref.grad.clone().detach().view(b*s, h, d).contiguous()

        # import pdb; pdb.set_trace();
        dqkv = torch.empty_like(qkv)
        if l2_attn:
            _, _, _, _, dbias = _l2attn_backward(
                dout, qkv[:, 0], qkv[:, 1], qkv[:, 2], output, softmax_lse,
                dqkv[:, 0], dqkv[:, 1], dqkv[:, 2], cu_seqlens, cu_seqlens,
                max_s, max_s, 0.0, softmax_scale, False,
                attn_mask=None, attn_bias=None
            )
        else:
            _, _, _, _, dbias = _flash_attn_backward(
                dout, qkv[:, 0], qkv[:, 1], qkv[:, 2], output, softmax_lse,
                dqkv[:, 0], dqkv[:, 1], dqkv[:, 2], cu_seqlens, cu_seqlens,
                max_s, max_s, 0.0, softmax_scale, False,
                attn_mask=None, attn_bias=None
            )

        dqkv = dqkv.view(b,s,3,h,d)

        print("cos(dQ, dQ_ref):", cos_sim(dqkv[:,:,0,:,:], qkv_raw.grad[:,:,0,:,:]))
        print("cos(dK, dK_ref):", cos_sim(dqkv[:,:,1,:,:], qkv_raw.grad[:,:,1,:,:]))
        print("cos(dV, dV_ref):", cos_sim(dqkv[:,:,2,:,:], qkv_raw.grad[:,:,2,:,:]))
        print(f'dQ max diff: {(dqkv[:,:,0,:,:] - qkv_raw.grad[:,:,0,:,:]).abs().max().item()}')
        print(f'dQ mean diff: {(dqkv[:,:,0,:,:] - qkv_raw.grad[:,:,0,:,:]).abs().mean().item()}')
        print(f'dK max diff: {(dqkv[:,:,1,:,:] - qkv_raw.grad[:,:,1,:,:]).abs().max().item()}')
        print(f'dK mean diff: {(dqkv[:,:,1,:,:] - qkv_raw.grad[:,:,1,:,:]).abs().mean().item()}')
        print(f'dV max diff: {(dqkv[:,:,2,:,:] - qkv_raw.grad[:,:,2,:,:]).abs().max().item()}')
        print(f'dV mean diff: {(dqkv[:,:,2,:,:] - qkv_raw.grad[:,:,2,:,:]).abs().mean().item()}')
        # import pdb; pdb.set_trace()
        self.assertTrue(torch.allclose(qkv_raw.grad.float(), dqkv.float(), atol=1e-3))


    def test_acc(self):
        dim_list = [64]
        seq_list = [128, 256, 512, 1024, 2048]
        batch_list = [4,8]
        for d in dim_list:
            for s in seq_list:
                for b in batch_list:
                    self.run_acc(s, b, 8, d, False)


def test_dQ():
    Q = torch.arange(64).type(torch.float16).unsqueeze(0).repeat(16, 1)
    K = torch.arange(64).type(torch.float16).unsqueeze(0).repeat(256, 1)
    K += 1
    S = torch.empty([16, 256], dtype=torch.float16)
    dS = torch.empty_like(S)
    for i in range(16):
        for j in range(256):
            warp = j % 128
            ii = i % 16
            jj = j % 16
            lane = 4 * (ii if ii < 8 else ii - 8) + (jj if jj < 8 else jj - 8) // 2
            ri = (jj // 8) * 4 + (ii // 8) * 2 + (jj & 0x1)
            S[i,j] = lane * 10 + ri + 1
            dS[i,j] = lane
    
    dQ = torch.zeros([16, 64*8], dtype=Q.dtype)
    for ki in range(2):
        for i in range(16):
            for t in range(64):
                for warp in range(8):
                    for j in range(16):
                        k_row = ki * 128 + warp * 16 + j
                        dQ[i, warp * 64 + t] += (K[k_row,t] - Q[i,t]) * dS[i,k_row]/S[i,k_row]
    for tidx in range(256):
        warp = tidx // 32
        lane = tidx % 32
        for ni in range(4):
            acc_dq = []
            for ri in range(8):
                i = (lane >> 2) + 4 * (ri & 0x2)
                j = lane % 4 * 2 + 2 * (ri & 0x4) + (ri & 0x1)
                acc_dq.append(dQ[i, warp * 64 + ni * 16 + j].item())
            print(f"tidx= {tidx}, acc_dp[0][{ni}]={acc_dq}")
    # for warp in range(8):
    #     print(dQ[:,warp*64:(warp+1)*64])
    # import pdb; pdb.set_trace()


if __name__ == "__main__":
    # a = input(f"Current PID is {os.getpid()} . Please enter any key after running gdb attach.")
    # test_FlashMHA()
    # test_FlashAttention()
    # unittest.main()
    # test_dQ()
    test_op_perf()
