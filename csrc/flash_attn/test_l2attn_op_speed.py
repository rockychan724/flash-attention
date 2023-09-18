import ctypes
import math
import os
import unittest
from time import time, sleep

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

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
    # p.retain_grad()  # for debug
    return ctx, p


def run_op(s, b, h, d, fun_name: str="fused", process: str="fwd", repeat=10):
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

    def warmup(fun, count=5):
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
            output_ref, _ = py_l2_attn(qkv_raw, d)
            grad = torch.randn_like(output_ref)
            fun = lambda : output_ref.backward(grad, retain_graph=True)
    # if fun_name == "fused" or process == "fwd":
    warmup(fun)

    torch.cuda.synchronize()
    t0 = time()
    for _ in range(repeat):
        fun()
    torch.cuda.synchronize()
    t1 = time()
    diff = (t1 - t0) / repeat
    gpu_mem = torch.cuda.memory_reserved(device)
    print(f"{fun_name}:{process} cost(ms): {diff*1000:.3f}, gpu mem(GB): {gpu_mem/1024/1024/1024:.3f}")
    sleep(0.1)
    return diff, gpu_mem


def test_op_perf_raw():
    def record(res):
        for r in res:
            if r == -1:
                print("-\t", end="")
            else:
                print(f"{r:.3f}\t", end="")
        print()
    def record_percent(res):
        for r in res:
            if r == -1:
                print("-\t", end="")
            else:
                print(f"{r:.2%}\t", end="")
        print()
    d = 64
    seq_list = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    batch_list = [1, 8, 16, 64, 128]
    for s in seq_list:
        print(f"================================= s={s}")
        fused_cost_all, fused_gpumem_all = [], []
        baseline_cost_all, baseline_gpumem_all = [], []
        for b in batch_list:
            print(f"************* b={b}")
            try:
                torch.cuda.empty_cache()
                bc, bm = run_op(s, b, 8, d, "cdist", "fwd")
                baseline_cost_all.append(bc*1000)
                baseline_gpumem_all.append(bm/1024/1024/1024)
            except Exception as e:
                print(e)
                baseline_cost_all.append(-1)
                baseline_gpumem_all.append(-1)
            
            try:
                torch.cuda.empty_cache()
                fc, fm = run_op(s, b, 8, d, "fused", "fwd")
                fused_cost_all.append(fc*1000)
                fused_gpumem_all.append(fm/1024/1024/1024)
            except Exception as e:
                print(e)
                baseline_cost_all.append(-1)
                baseline_gpumem_all.append(-1)
        print("GPU mem(GB):")
        for b in batch_list:
            print(f"{b}\t", end="")
        print()
        record(baseline_gpumem_all)
        record(fused_gpumem_all)
        record_percent([(f-b)/b if b!=-1 and f!=-1 else -1 for b,f in zip(baseline_gpumem_all, fused_gpumem_all)])
        print("cost(ms):")
        for b in batch_list:
            print(f"{b}\t", end="")
        print()
        record(baseline_cost_all)
        record(fused_cost_all)
        record_percent([(b-f)/f if b!=-1 and f!=-1 else -1 for b,f in zip(baseline_cost_all, fused_cost_all)])



if __name__ == "__main__":
    # for cuda-gdb
    # a = input(f"Current PID is {os.getpid()} . Please enter any key after running gdb attach.")

    # import sys
    # if len(sys.argv) > 1:
    #     output_file = sys.argv[1]
    #     test_op_perf_raw(output_file)
    # else:
    #     print("Please input output file, for example: \"python test_l2attn_op_speed.py perf_output.txt\"" )
    test_op_perf_raw()

