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
#include <fmha/utils.h>
#include "fmha/gemm.h"

namespace fmha {

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Kernel_traits, typename elem_type_=__half>
struct L2Dist_dQ_dK_V2 {
    using elem_type = elem_type_;
    
    using Smem_tile_o = typename Kernel_traits::Smem_tile_o;
    using Smem_tile_q = typename Kernel_traits::Smem_tile_q;
    using Smem_tile_k = typename Kernel_traits::Smem_tile_k;
    using Smem_tile_v = typename Kernel_traits::Smem_tile_v;
    // The shared memory tile to swizzle K^T. Treat K^T as V
    using Smem_tile_kt = typename Kernel_traits::Smem_tile_v;

    using Fragment_q = typename Smem_tile_q::Fragment;
    using Fragment_k = typename Smem_tile_k::Fragment;

    using Cta_tile_p = typename Kernel_traits::Cta_tile_p;
    using Cta_tile_dq = typename Kernel_traits::Cta_tile_o;
    using Cta_tile_dkv =
        fmha::Cta_tile_extd<Cta_tile_p::N, Cta_tile_p::K, Cta_tile_p::M, Cta_tile_p::WARPS_N, 1, Cta_tile_p::WARPS_M>;

    static_assert(Cta_tile_dkv::M == 512 ||  Cta_tile_dkv::M == 256 || Cta_tile_dkv::M == 128);
    static_assert(Cta_tile_dkv::N == 16 || Cta_tile_dkv::N == 32 || Cta_tile_dkv::N == 64 || Cta_tile_dkv::N == 128);
    static_assert(Cta_tile_dkv::K == 16);

    using Smem_tile_qt = fmha::Smem_tile_b<Cta_tile_dkv, fmha::Row, Kernel_traits::Gmem_tile_q::BYTES_PER_LDG, 2>;

    using Mma_tile_dq = fmha::Hmma_tile<Cta_tile_dq>;
    using Mma_tile_dkv = fmha::Hmma_tile<Cta_tile_dkv>;

    static constexpr int WARP_SIZE = Cta_tile_dq::THREADS_PER_WARP;  // 32

    template<typename Acc, typename Fragment_a, typename Fragment_b, int M, int N, int K>
    __device__ inline void cal_dq(Acc (&acc_dq)[M][N], const Fragment_a (&frag_p)[K][M], Fragment_b (&frag_kt)[2][N], 
                        Smem_tile_kt &smem_kt, Smem_tile_q &smem_q, int tidx, int loop_step_idx, int l) {
        // Do this part of dQ = (K-Q)*dP/P.
        int warp = tidx / WARP_SIZE;
        int lane = tidx % WARP_SIZE;

        // // for Q
        // int warp_mi = (warp / Cta_tile_dq::WARPS_K) / Cta_tile_dq::WARPS_N;  // 0
        // int warp_ni = warp % Cta_tile_dq::WARPS_N;  // 0

        // assert(warp_mi == 0 && warp_ni == 0);

        // v2.2
        Fragment_q frag_q[N][M];
        smem_q.reset_read_offset_from_init();
        #pragma unroll
        for (int  ni = 0; ni < N; ++ni) {
            smem_q.load(frag_q[ni], ni);
        }

        #pragma unroll
        for( int ki = 1; ki <= Mma_tile_dq::MMAS_K; ++ki ) {
            // Trigger the load from shared memory for the next series of Q values.
            if (ki < Mma_tile_dq::MMAS_K)
                smem_kt.load(frag_kt[ki & 1], ki);
            // Do the math for the values already in registers.
            // TODO: remove acc_temp
            fmha::Fragment_accumulator acc_temp[Mma_tile_dq::MMAS_M][Mma_tile_dq::MMAS_N];
            fmha::Clear_accumulator<typename fmha::Accumulator_type, Cta_tile_dq::WARPS_K>::apply(acc_temp);
            fmha::gemm_cl<elem_type>(acc_temp, frag_p[ki - 1], frag_kt[(ki - 1) & 1]);
            #pragma unroll
            for (int mi = 0; mi < Mma_tile_dq::MMAS_M; ++mi) {
                // v2.0
                // uint16_t sum_p_line0 = sum_frag(frag_p[ki - 1][mi].reg(0), frag_p[ki - 1][mi].reg(2));
                // uint16_t sum_p_line1 = sum_frag(frag_p[ki - 1][mi].reg(1), frag_p[ki - 1][mi].reg(3));
                // v2.1
                float sum_p_line0 = sum_frag_float(frag_p[ki - 1][mi].reg(0), frag_p[ki - 1][mi].reg(2));
                float sum_p_line1 = sum_frag_float(frag_p[ki - 1][mi].reg(1), frag_p[ki - 1][mi].reg(3));
                // do reduce sum to get rowsum of dPdivP
                reduce_sum_in_line(sum_p_line0);
                reduce_sum_in_line(sum_p_line1);

                #pragma unroll
                for (int ni = 0; ni < Mma_tile_dq::MMAS_N; ++ni) {
                    // int q_warp_offset_row = mi * Mma_tile_dq::M_PER_MMA_PER_CTA/*16*/ + warp_mi * Mma_tile_dq::M_PER_MMA/*16*/;
                    // int q_warp_offset_col = ni * Mma_tile_dq::N_PER_MMA_PER_CTA/*16*/ + warp_ni * Mma_tile_dq::N_PER_MMA/*16*/;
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
                        // int col_in_warp = lane % 4 * 2 + 2 * (ri & 0x4) + (ri & 0x1);
                        // int row_in_block = q_warp_offset_row + row_in_warp;
                        // int col_in_block = q_warp_offset_col + col_in_warp;
                        // float q_it = fmha::half_to_float(smem_q.load_without_swizzle(row_in_block, col_in_block));  // get q_it from shared memory
                        /**
                         * frag_q layout:
                         * 0 1      4 5
                         * 2 3      6 7
                         * 
                         * acc_dk layout:
                         * 0 1      4 5
                         * 2 3      6 7
                        */
                        float q_it = fmha::half_to_float(frag_q[ni][mi].elt(ri));  // get q_it from fragment
                        float dPdivP_sum_i = row_in_warp < 8 ? sum_p_line0 : sum_p_line1; // smem_rowsum_dPdivP_[i];  // get rowsum(P')[i]
                        acc_dq[mi][ni].elt(ri) += (q_it * dPdivP_sum_i - acc_temp[mi][ni].elt(ri));
                        // if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0 && loop_step_idx==0 && l==0 && ni==0) {
                        //     auto to_float = __half2float;
                        //     printf("*** tidx= %d lane=%d ki=%d mi=%d ni=%d ri=%d warp_row=%d warp_col=%d q_it[%d][%d]=%f, sumline={%f,%f} dq_in_one_warp=%f-%f=%f\n",
                        //             tidx, lane, ki, mi, ni, ri, row_in_warp, col_in_warp,
                        //             row_in_block, col_in_block, fmha::half_to_float(q_it),
                        //             fmha::half_to_float(sum_p_line0), fmha::half_to_float(sum_p_line1),
                        //             acc_temp[mi][ni].elt(ri), fmha::half_to_float(fmha::hadd(q_it, dPdivP_sum_i)), dq_in_one_warp
                        //     );
                        // }
                    }
                }
            }

            // if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0 && loop_step_idx==0 && l==0) {
            //     auto to_float = __half2float;
            //     for (int mi = 0; mi < Mma_tile_dq::MMAS_M; ++mi) {
            //         half *temp = (half *)(&frag_p[ki - 1][mi].reg(0));
            //         printf("*** tidx= %d l= %d frag_p[%d][%d]={%f,%f,%f,%f,%f,%f,%f,%f}\n", tidx, l, ki-1, mi,
            //             to_float(temp[0]),to_float(temp[1]),to_float(temp[2]),to_float(temp[3]),
            //             to_float(temp[4]),to_float(temp[5]),to_float(temp[6]),to_float(temp[7])
            //         );
            //     }
            //     for (int ni = 0; ni < Mma_tile_dq::MMAS_N; ++ni) {
            //         half *temp = (half *)(&frag_kt[(ki - 1)&1][ni].reg(0));
            //         printf("*** tidx= %d l= %d frag_kt[%d][%d]={%f,%f,%f,%f,%f,%f,%f,%f}\n", tidx, l, ki-1, ni,
            //             to_float(temp[0]),to_float(temp[1]),to_float(temp[2]),to_float(temp[3]),
            //             to_float(temp[4]),to_float(temp[5]),to_float(temp[6]),to_float(temp[7])
            //         );
            //     }
            // }
        }
    }

    template<typename Acc, typename Fragment_a, typename Fragment_b, int M, int N, int K>
    __device__ inline void cal_dk(Acc (&acc_dk)[M][N], const Fragment_a (&frag_dpt)[K][M], Fragment_b (&frag_qt)[2][N], 
                        Smem_tile_qt &smem_qt, Smem_tile_k &smem_k, int tidx, int loop_step_idx, int l) {
        // Do this part of dK = (Q-K)*dP/P.
        int warp = tidx / WARP_SIZE;
        int lane = tidx % WARP_SIZE;

        // // for K
        // int warp_mi = warp / Cta_tile_dkv::WARPS_N;  // 0-7
        // int warp_ni = warp % Cta_tile_dkv::WARPS_N;  // 0

        // v2.2
        Fragment_k frag_k[N][M];
        smem_k.reset_read_offset_from_init();
        #pragma unroll
        for (int ni = 0; ni < N; ++ni) {
            smem_k.load(frag_k[ni], ni);
        }

        #pragma unroll
        for( int ki = 1; ki <= Mma_tile_dkv::MMAS_K; ++ki ) {
            // Trigger the load from shared memory for the next series of Q values.
            if (ki < Mma_tile_dkv::MMAS_K)
                smem_qt.load(frag_qt[ki & 1], ki);
            // Do the math for the values already in registers.
            fmha::Fragment_accumulator acc_temp[Mma_tile_dkv::MMAS_M][Mma_tile_dkv::MMAS_N];
            fmha::Clear_accumulator<fmha::Accumulator_type, Cta_tile_dkv::WARPS_K>::apply(acc_temp);
            fmha::gemm_cl<elem_type>(acc_temp, frag_dpt[(ki - 1)], frag_qt[(ki - 1) & 1]);
            #pragma unroll
            for (int mi = 0; mi < Mma_tile_dkv::MMAS_M; ++mi) {
                // v2.0
                // uint16_t sum_dpt_line0 = sum_frag(frag_dpt[ki - 1][mi].reg(0), frag_dpt[ki - 1][mi].reg(2));
                // uint16_t sum_dpt_line1 = sum_frag(frag_dpt[ki - 1][mi].reg(1), frag_dpt[ki - 1][mi].reg(3));
                // v2.1
                float sum_dpt_line0 = sum_frag_float(frag_dpt[ki - 1][mi].reg(0), frag_dpt[ki - 1][mi].reg(2));
                float sum_dpt_line1 = sum_frag_float(frag_dpt[ki - 1][mi].reg(1), frag_dpt[ki - 1][mi].reg(3));
                // do reduce sum to get rowsum of dPdivP
                reduce_sum_in_line(sum_dpt_line0);
                reduce_sum_in_line(sum_dpt_line1);

                #pragma unroll
                for (int ni = 0; ni < Mma_tile_dkv::MMAS_N; ++ni) {
                    // int k_warp_offset_row = mi * Mma_tile_dkv::M_PER_MMA_PER_CTA/*128*/ + warp_mi * Mma_tile_dkv::M_PER_MMA/*16*/;
                    // int k_warp_offset_col = ni * Mma_tile_dkv::N_PER_MMA_PER_CTA/*16*/ + warp_ni * Mma_tile_dkv::N_PER_MMA/*16*/;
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
                        // int col_in_warp = lane % 4 * 2 + 2 * (ri & 0x4) + (ri & 0x1);
                        // int row_in_block = k_warp_offset_row + row_in_warp;
                        // int col_in_block = k_warp_offset_col + col_in_warp;
                        // float k_jt = fmha::half_to_float(smem_k.load_without_swizzle(row_in_block, col_in_block));  // get k_jt from shared memory
                        /**
                         * frag_k layout:
                         * 0 1      2 3
                         * 4 5      6 7
                         * 
                         * acc_dk layout:
                         * 0 1      4 5
                         * 2 3      6 7
                        */
                        int ri_for_k = (ri<=1 || ri>=6) ? ri : ((ri >= 2 && ri <=3) ? ri + 2 : ri - 2);
                        float k_jt = fmha::half_to_float(frag_k[ni][mi].elt(ri_for_k));  // get k_jt from fragment
                        float dPdivP_sum_j = row_in_warp < 8 ? sum_dpt_line0 : sum_dpt_line1; // smem_rowsum_dPdivP_[i];  // get rowsum(P')[i]
                        acc_dk[mi][ni].elt(ri) += (k_jt * dPdivP_sum_j - acc_temp[mi][ni].elt(ri));
                        // if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0 && loop_step_idx==0 && l==0) {
                        //     auto to_float = __half2float;
                        //     // printf("*** tidx= %d lane=%d ki=%d mi=%d ni=%d ri=%d warp_row=%d warp_col=%d k_jt[%d][%d]=%f, sumline={%f,%f} dk_in_one_warp=%f-%f=%f\n",
                        //     //         tidx, lane, ki, mi, ni, ri, row_in_warp, col_in_warp,
                        //     //         row_in_block, col_in_block, fmha::half_to_float(k_jt),
                        //     //         fmha::half_to_float(sum_dpt_line0), fmha::half_to_float(sum_dpt_line1),
                        //     //         acc_temp[mi][ni].elt(ri), fmha::half_to_float(fmha::hadd(k_jt, dPdivP_sum_j)), dk_in_one_warp
                        //     // );
                        //     printf("*** tidx= %d lane=%d ki=%d mi=%d ni=%d ri=%d k_jt=%f, sumline={%f,%f}\n",
                        //             tidx, lane, ki, mi, ni, ri, k_jt, sum_dpt_line0, sum_dpt_line1
                        //     );
                        // }
                    }
                }
            }

            // if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0 && loop_step_idx==0 && l==0) {
            //     auto to_float = __half2float;
            //     for (int mi = 0; mi < Mma_tile_dkv::MMAS_M; ++mi) {
            //         half *temp = (half *)(&frag_dpt[ki - 1][mi].reg(0));
            //         printf("*** tidx= %d l= %d frag_dpt[%d][%d]={%f,%f,%f,%f,%f,%f,%f,%f}\n", tidx, l, ki-1, mi,
            //             to_float(temp[0]),to_float(temp[1]),to_float(temp[2]),to_float(temp[3]),
            //             to_float(temp[4]),to_float(temp[5]),to_float(temp[6]),to_float(temp[7])
            //         );
            //     }
            //     for (int ni = 0; ni < Mma_tile_dkv::MMAS_N; ++ni) {
            //         half *temp = (half *)(&frag_qt[(ki - 1)&1][ni].reg(0));
            //         printf("*** tidx= %d l= %d frag_qt[%d][%d]={%f,%f,%f,%f,%f,%f,%f,%f}\n", tidx, l, ki-1, ni,
            //             to_float(temp[0]),to_float(temp[1]),to_float(temp[2]),to_float(temp[3]),
            //             to_float(temp[4]),to_float(temp[5]),to_float(temp[6]),to_float(temp[7])
            //         );
            //     }
            // }
        }
    }

protected:
    __device__ inline uint16_t sum_frag(const uint32_t &a, const uint32_t &b) {
        uint32_t sum_temp = fmha::hadd2(a, b);
        uint16_t *sum_temp_u16 = (uint16_t *)(&sum_temp);
        return fmha::hadd(sum_temp_u16[0], sum_temp_u16[1]);
    }

    __device__ inline float sum_frag_float(const uint32_t &a, const uint32_t &b) {
        float2 a_f32 = fmha::half2_to_float2(a);
        float2 b_f32 = fmha::half2_to_float2(b);
        return a_f32.x + a_f32.y + b_f32.x + b_f32.y;
    }

    // do reduce sum to get rowsum of dPdivP
    __device__ inline void reduce_sum_in_line(uint16_t &sum_line) {
        sum_line = fmha::hadd(sum_line, __shfl_xor_sync(0xffffffff, sum_line, 2, 4));
        sum_line = fmha::hadd(sum_line, __shfl_xor_sync(0xffffffff, sum_line, 1, 4));
    }

    __device__ inline void reduce_sum_in_line(float &sum_line) {
        sum_line += __shfl_xor_sync(0xffffffff, sum_line, 2, 4);
        sum_line += __shfl_xor_sync(0xffffffff, sum_line, 1, 4);
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace fmha

