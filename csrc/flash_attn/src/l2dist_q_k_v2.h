// /***************************************************************************************************
//  * Copyright (c) 2022, Tri Dao.
//  * Copyright (c) 2011-2021, NVIDIA CORPORATION.  All rights reserved.
//  * 
//  * Redistribution and use in source and binary forms, with or without
//  * modification, are permitted provided that the following conditions are met:
//  *     * Redistributions of source code must retain the above copyright
//  *       notice, this list of conditions and the following disclaimer.
//  *     * Redistributions in binary form must reproduce the above copyright
//  *       notice, this list of conditions and the following disclaimer in the
//  *       documentation and/or other materials provided with the distribution.
//  *     * Neither the name of the NVIDIA CORPORATION nor the
//  *       names of its contributors may be used to endorse or promote products
//  *       derived from this software without specific prior written permission.
//  * 
//  * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
//  * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
//  * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
//  * DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE FOR ANY
//  * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
//  * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
//  * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
//  * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
//  * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
//  * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//  *
//  ******************************************************************************/

#pragma once

#include "fmha_kernel.h"
#include <fmha/kernel_traits.h>
#include <fmha/gemm.h>
#include <fmha/utils.h>

namespace fmha {

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Kernel_traits>
struct L2Dist_Q_K_base {
    using Smem_tile_o = typename Kernel_traits::Smem_tile_o;
    using Smem_tile_q = typename Kernel_traits::Smem_tile_q;
    using Smem_tile_k = typename Kernel_traits::Smem_tile_k;
    using Fragment_q = typename Smem_tile_q::Fragment;
    using Fragment_k = typename Smem_tile_k::Fragment;

    // The description of the CTA tile for the 1st batched GEMM.
    using Cta_tile_p = typename Kernel_traits::Cta_tile_p;

    // The MMA tile for the 1st GEMM.
    using Mma_tile_p = fmha::Hmma_tile<Cta_tile_p>;

    static constexpr int SMEM_BYTES_SOFTMAX = Cta_tile_p::M * Cta_tile_p::WARPS_N * sizeof(float) * 2;

    __device__ inline L2Dist_Q_K_base(char * smem_ptr_q, char * smem_ptr_k, const int tidx) 
        : smem_q(smem_ptr_q, tidx)
        , smem_k(smem_ptr_k, tidx) {

    }

    __device__ inline void load_q() {
        smem_q.load(frag_q[0], 0);
    }

    __device__ inline void reload_q() {
        smem_q.load(frag_q[0], 0);
    }

    Fragment_q frag_q[2][Mma_tile_p::MMAS_M];
    Smem_tile_q smem_q;
    Smem_tile_k smem_k;

protected:
    __device__ inline uint16_t sum_of_square(const uint32_t a, const uint32_t b) {
        uint32_t square0 = fmha::hsquare2(a);
        uint32_t square1 = fmha::hsquare2(b);
        uint32_t sum_temp = fmha::hadd2(square0, square1);
        uint16_t *sum_temp_u16 = (uint16_t *)(&sum_temp);
        return fmha::hadd(sum_temp_u16[0], sum_temp_u16[1]);
    }

    __device__ inline uint32_t sum_of_square_float(const uint32_t a, const uint32_t b) {
        float2 a_f32 = fmha::half2_to_float2(a);
        float2 b_f32 = fmha::half2_to_float2(b);
        return a_f32.x * a_f32.x + a_f32.y * a_f32.y + b_f32.x * b_f32.x + b_f32.y * b_f32.y;
    }

    __device__ inline void reduce_sum_in_line(uint16_t &sum_line) {
        sum_line = fmha::hadd(sum_line, __shfl_xor_sync(0xffffffff, sum_line, 2, 4));
        sum_line = fmha::hadd(sum_line, __shfl_xor_sync(0xffffffff, sum_line, 1, 4));
    }

    __device__ inline void reduce_sum_in_line(float &sum_line) {
        sum_line += __shfl_xor_sync(0xffffffff, sum_line, 2, 4);
        sum_line += __shfl_xor_sync(0xffffffff, sum_line, 1, 4);
    }

    __device__ inline void gather_sum_k(uint16_t (&sum_k_line_all)[Mma_tile_p::N_PER_MMA/*16*/], uint16_t sum_k_line0, uint16_t sum_k_line1) {
        #pragma unroll
        for (int j = 0; j < Mma_tile_p::N_PER_MMA/*16*/ / 2; ++j) {
            sum_k_line_all[j] = __shfl_sync(0xffffffff, sum_k_line0, j * 4);
            sum_k_line_all[j + 8] = __shfl_sync(0xffffffff, sum_k_line1, j * 4);
        }
    }

    __device__ inline void gather_sum_k(float (&sum_k_line_all)[Mma_tile_p::N_PER_MMA/*16*/], float sum_k_line0, float sum_k_line1) {
        #pragma unroll
        for (int j = 0; j < Mma_tile_p::N_PER_MMA/*16*/ / 2; ++j) {
            sum_k_line_all[j] = __shfl_sync(0xffffffff, sum_k_line0, j * 4);
            sum_k_line_all[j + 8] = __shfl_sync(0xffffffff, sum_k_line1, j * 4);
        }
    }
};

template<typename Kernel_traits, bool K_in_regs, typename elem_type_=__half>
struct L2Dist_Q_K_V2 : public L2Dist_Q_K_base<Kernel_traits> {

    using Base = L2Dist_Q_K_base<Kernel_traits>;
    using Smem_tile_o = typename Base::Smem_tile_o;
    using Smem_tile_q = typename Base::Smem_tile_q;
    using Smem_tile_k = typename Base::Smem_tile_k;
    using Fragment_k = typename Base::Fragment_k;
    using Cta_tile_p = typename Base::Cta_tile_p;
    using Mma_tile_p = typename Base::Mma_tile_p;
    using elem_type = elem_type_;

    static constexpr int WARP_SIZE = Cta_tile_p::THREADS_PER_WARP;  // 32

    static constexpr bool SHARE_SMEM_FOR_K_AND_V = Kernel_traits::SHARE_SMEM_FOR_K_AND_V;
    // If V is stored in shared memory, we can't load K using the same shared memory.
    static_assert(Kernel_traits::V_IN_REGS);

    static constexpr int SMEM_OFFSET_O = Smem_tile_q::BYTES_PER_TILE;
    static constexpr int SMEM_OFFSET_SOFTMAX = SMEM_OFFSET_O + Smem_tile_o::BYTES_PER_TILE;
    static constexpr int SMEM_OFFSET_V = Smem_tile_q::BYTES_PER_TILE + (SHARE_SMEM_FOR_K_AND_V ? 0 : Smem_tile_k::BYTES_PER_TILE);

    // Q | K / V
    //   | O | SOFTMAX
    static constexpr int SMEM_BYTES = Smem_tile_q::BYTES_PER_TILE 
                                    + std::max((SHARE_SMEM_FOR_K_AND_V ? 1 : 2) * Smem_tile_k::BYTES_PER_TILE,
                                               Smem_tile_o::BYTES_PER_TILE + Base::SMEM_BYTES_SOFTMAX);

    __device__ inline L2Dist_Q_K_V2(char * smem_, const int tidx) 
        : Base(smem_, smem_ + Smem_tile_q::BYTES_PER_TILE, tidx) {
        // if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0 && tidx==0) {
        //     printf("*** smem size: Q=%dKB, K/V=%dKB, O=%dKB, S=%dB, total=%dKB\n", 
        //         Smem_tile_q::BYTES_PER_TILE/1024, (SHARE_SMEM_FOR_K_AND_V ? 1 : 2) * Smem_tile_k::BYTES_PER_TILE / 1024,
        //         Smem_tile_o::BYTES_PER_TILE/1024, Base::SMEM_BYTES_SOFTMAX, SMEM_BYTES/1024
        //     );
        // }
    }

    __device__ inline void load_k(){
        #pragma unroll
        for( int ki = 0; ki < Mma_tile_p::MMAS_K; ++ki ) {
            Base::smem_k.load(frag_k[ki], ki);
        }
    }

    template<typename Acc, int M, int N>
    __device__ inline void cal_l2(Acc (&acc_p)[M][N], int tidx=-1, int loop_step_idx=-1, int l=-1){
        int lane = tidx % WARP_SIZE;

        // Do this part of P = L2(Q, K).
        // P_{ij} = -\sqrt{\sum_{t=0}^{k-1} (Q_{it} - K_{jt})^2},  i\in[0,m),j\in[0,n),t\in[0,k)
        //        = -\sqrt{\sum_{t=0}^{k-1} (Q^2_{it} - 2*Q_{it}*K_{jt} + K^2_{jt})}
        #pragma unroll
        for( int ki = 1; ki <= Mma_tile_p::MMAS_K; ++ki ) {
            // Trigger the load from shared memory for the next series of Q values.
            if (ki < Mma_tile_p::MMAS_K)
                Base::smem_q.load(Base::frag_q[ki & 1], ki);
            // Do the math for the values already in registers.
            // TODO: @jinshi: compare the performance between cutlass and raw PTX's mma.m16n8k16
            fmha::Fragment_accumulator acc_temp[M][N];
            fmha::Clear_accumulator<typename fmha::Accumulator_type, Cta_tile_p::WARPS_K>::apply(acc_temp);
            fmha::gemm_cl<elem_type>(acc_temp, Base::frag_q[(ki - 1) & 1], frag_k[(ki - 1)]);

            #pragma unroll
            for (int mi = 0; mi < M; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < N; ++ni) {
                    // cal sum(Q^2) and sum(K^2)
                    // v2.0
                    // uint16_t sum_q_line0 = Base::sum_of_square(Base::frag_q[(ki-1)&1][mi].reg(0), Base::frag_q[(ki-1)&1][mi].reg(2));
                    // uint16_t sum_q_line1 = Base::sum_of_square(Base::frag_q[(ki-1)&1][mi].reg(1), Base::frag_q[(ki-1)&1][mi].reg(3));
                    // uint16_t sum_k_line0 = Base::sum_of_square(frag_k[ki-1][ni].reg(0), frag_k[ki-1][ni].reg(1));
                    // uint16_t sum_k_line1 = Base::sum_of_square(frag_k[ki-1][ni].reg(2), frag_k[ki-1][ni].reg(3));
                    // v2.1
                    float sum_q_line0 = Base::sum_of_square_float(Base::frag_q[(ki-1)&1][mi].reg(0), Base::frag_q[(ki-1)&1][mi].reg(2));
                    float sum_q_line1 = Base::sum_of_square_float(Base::frag_q[(ki-1)&1][mi].reg(1), Base::frag_q[(ki-1)&1][mi].reg(3));
                    float sum_k_line0 = Base::sum_of_square_float(frag_k[ki-1][ni].reg(0), frag_k[ki-1][ni].reg(1));
                    float sum_k_line1 = Base::sum_of_square_float(frag_k[ki-1][ni].reg(2), frag_k[ki-1][ni].reg(3));

                    // do reduce sum within a line in the warp (16x16)
                    Base::reduce_sum_in_line(sum_q_line0);  // sum_q_line0 = sum of sum_q_line0 in 4 threads within a line.
                    Base::reduce_sum_in_line(sum_q_line1);  // sum_q_line1 = sum of sum_q_line1 in 4 threads within a line.
                    Base::reduce_sum_in_line(sum_k_line0);
                    Base::reduce_sum_in_line(sum_k_line1);

                    // store sum_k_line0 and sum_k_line0 in all threads within a warp
                    float sum_k_line_all[Mma_tile_p::N_PER_MMA/*16*/];
                    Base::gather_sum_k(sum_k_line_all, sum_k_line0, sum_k_line1);

                    /**
                     * Do 
                     * ref: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-fragments-for-mma-m16n8k16-with-floating-point-type
                     * for 0 <= ri < 8:
                     * ri=0: row = lane/4,      col = lane%4*2
                     * ri=1: row = lane/4,      col = lane%4*2 + 1
                     * ri=2: row = lane/4 + 8,  col = lane%4*2
                     * ri=3: row = lane/4 + 8,  col = lane%4*2 + 1
                     * ri=4: row = lane/4,      col = lane%4*2 + 8
                     * ri=5: row = lane/4,      col = lane%4*2 + 8 + 1
                     * ri=6: row = lane/4 + 8,  col = lane%4*2 + 8
                     * ri=7: row = lane/4 + 8,  col = lane%4*2 + 8 + 1
                    */
                    #pragma unroll
                    for (int ri = 0; ri < 8; ++ri) {
                        int row_in_warp = (lane >> 2) + 4 * (ri & 0x2);
                        int col_in_warp = lane % 4 * 2 + 2 * (ri & 0x4) + (ri & 0x1);
                        float sum_q_line = row_in_warp < 8 ? sum_q_line0 : sum_q_line1;
                        float sum_k_line = sum_k_line_all[col_in_warp];
                        // q^2 + k^2 - 2*q*k
                        // v2.0
                        // acc_p[mi][ni].elt(ri) += (fmha::half_to_float(fmha::hadd(sum_q_line, sum_k_line)) - 2 * acc_temp[mi][ni].elt(ri));
                        // v2.1
                        acc_p[mi][ni].elt(ri) += (sum_q_line + sum_k_line - 2 * acc_temp[mi][ni].elt(ri));
                    }
                }
            }

            // if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0 && loop_step_idx==0) {
            //     auto to_float = __half2float;
            //     for (int mi = 0; mi < Mma_tile_p::MMAS_M; ++mi) {
            //         half *temp = (half *)(&Base::frag_q[(ki - 1) & 1][mi].reg(0));
            //         printf("*** l= %d tidx= %d frag_q[%d][%d]={%f,%f,%f,%f,%f,%f,%f,%f}\n", l, tidx, ki-1, mi,
            //             to_float(temp[0]),to_float(temp[1]),to_float(temp[2]),to_float(temp[3]),
            //             to_float(temp[4]),to_float(temp[5]),to_float(temp[6]),to_float(temp[7])
            //         );
            //     }
            //     for (int ni = 0; ni < Mma_tile_p::MMAS_N; ++ni) {
            //         half *temp = (half *)(&frag_k[(ki - 1)][ni].reg(0));
            //         printf("*** l= %d tidx= %d frag_k[%d][%d]={%f,%f,%f,%f,%f,%f,%f,%f}\n", l, tidx, ki-1, ni,
            //             to_float(temp[0]),to_float(temp[1]),to_float(temp[2]),to_float(temp[3]),
            //             to_float(temp[4]),to_float(temp[5]),to_float(temp[6]),to_float(temp[7])
            //         );
            //     }
            // }
        }

        #pragma unroll
        for (int mi = 0; mi < M; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < N; ++ni) {
                #pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    acc_p[mi][ni].elt(ri) = -std::sqrt(acc_p[mi][ni].elt(ri));
                    // asm volatile("sqrt.approx.ftz.f32 %0, %1;" : "=f"(acc_p[mi][ni].elt(ri)), "+f"(acc_p[mi][ni].elt(ri))); // Little acceleration effect
                    // acc_p[mi][ni].elt(ri) = -acc_p[mi][ni].elt(ri);
                }
            }
        }
    }

    __device__ inline void reload_k(){
        // Noop.
    }

    Fragment_k frag_k[Mma_tile_p::MMAS_K][Mma_tile_p::MMAS_N];
};


template<typename Kernel_traits, typename elem_type_>
struct L2Dist_Q_K_V2<Kernel_traits, false, elem_type_> : public L2Dist_Q_K_base<Kernel_traits> {
    using Base = L2Dist_Q_K_base<Kernel_traits>;
    using Smem_tile_o = typename Base::Smem_tile_o;
    using Smem_tile_q = typename Base::Smem_tile_q;
    using Smem_tile_k = typename Base::Smem_tile_k;
    using Smem_tile_v = typename Kernel_traits::Smem_tile_v;
    using Fragment_k = typename Base::Fragment_k;
    using Cta_tile_p = typename Base::Cta_tile_p;
    using Mma_tile_p = typename Base::Mma_tile_p;
    using elem_type = elem_type_;
    Fragment_k frag_k[2][Mma_tile_p::MMAS_N];

    static constexpr int WARP_SIZE = Cta_tile_p::THREADS_PER_WARP;  // 32

    static constexpr bool SHARE_SMEM_FOR_K_AND_V = Kernel_traits::SHARE_SMEM_FOR_K_AND_V;
    static constexpr bool V_IN_REGS = Kernel_traits::V_IN_REGS;
    static_assert(V_IN_REGS || !SHARE_SMEM_FOR_K_AND_V);

    static constexpr int SMEM_OFFSET_V = Smem_tile_q::BYTES_PER_TILE + (SHARE_SMEM_FOR_K_AND_V ? 0 : Smem_tile_k::BYTES_PER_TILE);
    static_assert(Smem_tile_v::BYTES_PER_TILE == (int) Smem_tile_k::BYTES_PER_TILE);
    static constexpr int SMEM_OFFSET_O = SMEM_OFFSET_V + Smem_tile_v::BYTES_PER_TILE;
    static constexpr int SMEM_OFFSET_SOFTMAX = SMEM_OFFSET_O + Smem_tile_o::BYTES_PER_TILE;

    // If V_IN_REGS and SHARE_SMEM_FOR_K_AND_V:      Q | K/V | O | SOFTMAX
    // If !V_IN_REGS (then !SHARE_SMEM_FOR_K_AND_V): Q | K   | V | O | SOFTMAX
    static constexpr int SMEM_BYTES = Smem_tile_q::BYTES_PER_TILE
                                    + (SHARE_SMEM_FOR_K_AND_V ? 1 : 2) * Smem_tile_k::BYTES_PER_TILE 
                                    + Smem_tile_o::BYTES_PER_TILE + Base::SMEM_BYTES_SOFTMAX;

    __device__ inline L2Dist_Q_K_V2(char * smem_, const int tidx) 
      : Base(smem_, smem_ + Smem_tile_q::BYTES_PER_TILE, tidx) {
    }

    __device__ inline void load_k(){
        Base::smem_k.load(frag_k[0], 0);
    }

    template<typename Acc, int M, int N>
    __device__ inline void cal_l2(Acc (&acc_p)[M][N], int tidx=-1, int loop_step_idx=-1, int l=-1){
        int lane = tidx % WARP_SIZE;

        // Do this part of P = L2(Q, K).
        // P_{ij} = -\sqrt{\sum_{t=0}^{k-1} (Q_{it} - K_{jt})^2},  i\in[0,m),j\in[0,n),t\in[0,k)
        //        = -\sqrt{\sum_{t=0}^{k-1} (Q^2_{it} - 2*Q_{it}*K_{jt} + K^2_{jt})}
        #pragma unroll
        for( int ki = 1; ki <= Mma_tile_p::MMAS_K; ++ki ) {
            // Trigger the load from shared memory for the next series of Q values.
            if (ki < Mma_tile_p::MMAS_K) {
                Base::smem_q.load(Base::frag_q[ki & 1], ki);
                Base::smem_k.load(frag_k[ki & 1], ki);
            }
            // Do the math for the values already in registers.
            // TODO: @jinshi: compare the performance between cutlass and raw PTX's mma.m16n8k16
            // TODO: @jinshi: remove acc_temp
            fmha::Fragment_accumulator acc_temp[M][N];
            fmha::Clear_accumulator<typename fmha::Accumulator_type, Cta_tile_p::WARPS_K>::apply(acc_temp);
            fmha::gemm_cl<elem_type>(acc_temp, Base::frag_q[(ki - 1) & 1], frag_k[(ki - 1) & 1]);

            #pragma unroll
            for (int mi = 0; mi < M; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < N; ++ni) {
                    // cal sum(Q^2) and sum(K^2)
                    // v2.0
                    // uint16_t sum_q_line0 = Base::sum_of_square(Base::frag_q[(ki-1)&1][mi].reg(0), Base::frag_q[(ki-1)&1][mi].reg(2));
                    // uint16_t sum_q_line1 = Base::sum_of_square(Base::frag_q[(ki-1)&1][mi].reg(1), Base::frag_q[(ki-1)&1][mi].reg(3));
                    // uint16_t sum_k_line0 = Base::sum_of_square(frag_k[ki-1][ni].reg(0), frag_k[ki-1][ni].reg(1));
                    // uint16_t sum_k_line1 = Base::sum_of_square(frag_k[ki-1][ni].reg(2), frag_k[ki-1][ni].reg(3));
                    // v2.1
                    float sum_q_line0 = Base::sum_of_square_float(Base::frag_q[(ki-1)&1][mi].reg(0), Base::frag_q[(ki-1)&1][mi].reg(2));
                    float sum_q_line1 = Base::sum_of_square_float(Base::frag_q[(ki-1)&1][mi].reg(1), Base::frag_q[(ki-1)&1][mi].reg(3));
                    float sum_k_line0 = Base::sum_of_square_float(frag_k[(ki-1)&1][ni].reg(0), frag_k[(ki-1)&1][ni].reg(1));
                    float sum_k_line1 = Base::sum_of_square_float(frag_k[(ki-1)&1][ni].reg(2), frag_k[(ki-1)&1][ni].reg(3));

                    // do reduce sum within a line in the warp (16x16)
                    Base::reduce_sum_in_line(sum_q_line0);  // sum_q_line0 = sum of sum_q_line0 in 4 threads within a line.
                    Base::reduce_sum_in_line(sum_q_line1);  // sum_q_line1 = sum of sum_q_line1 in 4 threads within a line.
                    Base::reduce_sum_in_line(sum_k_line0);
                    Base::reduce_sum_in_line(sum_k_line1);

                    // store sum_k_line0 and sum_k_line0 in all threads within a warp
                    float sum_k_line_all[Mma_tile_p::N_PER_MMA/*16*/];
                    Base::gather_sum_k(sum_k_line_all, sum_k_line0, sum_k_line1);

                    /**
                     * Do 
                     * ref: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-fragments-for-mma-m16n8k16-with-floating-point-type
                     * for 0 <= ri < 8:
                     * ri=0: row = lane/4,      col = lane%4*2
                     * ri=1: row = lane/4,      col = lane%4*2 + 1
                     * ri=2: row = lane/4 + 8,  col = lane%4*2
                     * ri=3: row = lane/4 + 8,  col = lane%4*2 + 1
                     * ri=4: row = lane/4,      col = lane%4*2 + 8
                     * ri=5: row = lane/4,      col = lane%4*2 + 8 + 1
                     * ri=6: row = lane/4 + 8,  col = lane%4*2 + 8
                     * ri=7: row = lane/4 + 8,  col = lane%4*2 + 8 + 1
                    */
                    #pragma unroll
                    for (int ri = 0; ri < 8; ++ri) {
                        int row_in_warp = (lane >> 2) + 4 * (ri & 0x2);
                        int col_in_warp = lane % 4 * 2 + 2 * (ri & 0x4) + (ri & 0x1);
                        float sum_q_line = row_in_warp < 8 ? sum_q_line0 : sum_q_line1;
                        float sum_k_line = sum_k_line_all[col_in_warp];
                        // q^2 + k^2 - 2*q*k
                        // v2.0
                        // acc_p[mi][ni].elt(ri) += (fmha::half_to_float(fmha::hadd(sum_q_line, sum_k_line)) - 2 * acc_temp[mi][ni].elt(ri));
                        // v2.1
                        acc_p[mi][ni].elt(ri) += (sum_q_line + sum_k_line - 2 * acc_temp[mi][ni].elt(ri));
                    }
                }
            }

            // if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0 && loop_step_idx==0) {
            //     auto to_float = __half2float;
            //     for (int mi = 0; mi < Mma_tile_p::MMAS_M; ++mi) {
            //         half *temp = (half *)(&Base::frag_q[(ki - 1) & 1][mi].reg(0));
            //         printf("*** l= %d tidx= %d frag_q[%d][%d]={%f,%f,%f,%f,%f,%f,%f,%f}\n", l, tidx, ki-1, mi,
            //             to_float(temp[0]),to_float(temp[1]),to_float(temp[2]),to_float(temp[3]),
            //             to_float(temp[4]),to_float(temp[5]),to_float(temp[6]),to_float(temp[7])
            //         );
            //     }
            //     for (int ni = 0; ni < Mma_tile_p::MMAS_N; ++ni) {
            //         half *temp = (half *)(&frag_k[(ki - 1)][ni].reg(0));
            //         printf("*** l= %d tidx= %d frag_k[%d][%d]={%f,%f,%f,%f,%f,%f,%f,%f}\n", l, tidx, ki-1, ni,
            //             to_float(temp[0]),to_float(temp[1]),to_float(temp[2]),to_float(temp[3]),
            //             to_float(temp[4]),to_float(temp[5]),to_float(temp[6]),to_float(temp[7])
            //         );
            //     }
            // }
        }

        #pragma unroll
        for (int mi = 0; mi < M; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < N; ++ni) {
                #pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    acc_p[mi][ni].elt(ri) = -std::sqrt(acc_p[mi][ni].elt(ri));
                    // asm volatile("sqrt.approx.ftz.f32 %0, %1;" : "=f"(acc_p[mi][ni].elt(ri)), "+f"(acc_p[mi][ni].elt(ri))); // Little acceleration effect
                    // acc_p[mi][ni].elt(ri) = -acc_p[mi][ni].elt(ri);
                }
            }
        }
    }

    __device__ inline void reload_k(){
        Base::smem_k.load(frag_k[0], 0);
    }
};

template<typename Kernel_traits>
static constexpr size_t get_dynamic_smem_size_for_l2attn(){
    return L2Dist_Q_K_V2<Kernel_traits, Kernel_traits::K_IN_REGS>::SMEM_BYTES;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace fmha

