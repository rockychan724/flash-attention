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

namespace fmha {

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Kernel_traits, typename elem_type_=__half>
struct L2Dist_dQ_dK {
    // using elem_type = elem_type_;
    using elem_type = __half;
    
    using Smem_tile_o = typename Kernel_traits::Smem_tile_o;
    using Smem_tile_q = typename Kernel_traits::Smem_tile_q;
    using Smem_tile_k = typename Kernel_traits::Smem_tile_k;
    using Smem_tile_v = typename Kernel_traits::Smem_tile_v;

    // The description of the CTA tile for the 1st batched GEMM.
    using Cta_tile_dq = typename Kernel_traits::Cta_tile_o;

    // The MMA tile for the 1st GEMM.
    using Mma_tile_dq = fmha::Hmma_tile<Cta_tile_dq>;

    static constexpr int WARP_SIZE = Cta_tile_dq::THREADS_PER_WARP;  // 32

    static constexpr int ELTS_PER_ROW_S = Cta_tile_dq::K;  // 256

    static constexpr int ELTS_PER_WARP_ROW_S = ELTS_PER_ROW_S * Mma_tile_dq::M_PER_MMA;  // 256*16 = 4096

    static constexpr int ELTS_PER_CTA_ROW_S = ELTS_PER_WARP_ROW_S * Cta_tile_dq::WARPS_M;  // 4096*1 = 4096

    static constexpr int ELTS_PER_ROW_K = Cta_tile_dq::N;  // 64

    static constexpr int ELTS_PER_WARP_ROW_K = ELTS_PER_ROW_K * Mma_tile_dq::K_PER_MMA;  // 64*16 = 1024

    static constexpr int ELTS_PER_CTA_ROW_K = ELTS_PER_WARP_ROW_K * Cta_tile_dq::WARPS_K;  // 1024*8 = 8192

    static constexpr int ELTS_PER_ROW_Q = Cta_tile_dq::N;  // 64

    static constexpr int ELTS_PER_WARP_ROW_Q = ELTS_PER_ROW_Q * Mma_tile_dq::M_PER_MMA;  // 64*16 = 1024
    
    static constexpr int ELTS_PER_CTA_ROW_Q = ELTS_PER_WARP_ROW_Q * Cta_tile_dq::WARPS_M;  // 1024*1 = 1024

    __device__ inline L2Dist_dQ_dK(char *smem_q_ptr, char *smem_k_ptr, char *smem_S_ptr, char *smem_dS_ptr, const int tidx) {
        smem_q_ptr_ = (elem_type *)smem_q_ptr;
        smem_k_ptr_ = (elem_type *)smem_k_ptr;
        smem_S_ptr_ = (elem_type *)smem_S_ptr;
        smem_dS_ptr_ = (elem_type *)smem_dS_ptr;

// #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
//         if (std::is_same<elem_type, __nv_bfloat16>::value) {
//             to_float_func_ = [](const __nv_bfloat16& a) { return __bfloat162float(a); };
//         } else {
//             to_float_func_ = [](const __half& a) { return __half2float(a); };
//         }
// #else
//         assert((std::is_same<elem_type, __half>::value));
//         to_float_func_ = [](const __half& a) { return __half2float(a); };
// #endif
        assert((std::is_same<elem_type, __half>::value));
        to_float_func_ = [](const __half& a) { return __half2float(a); };
    }

    template<typename Acc, int M, int N>
    __device__ inline void cal_dq(Acc (&acc_p)[M][N], int tidx, int loop_step_idx, int l) {
        // Do this part of dQ = (K-Q)*dS/S.
        int warp = tidx / WARP_SIZE;
        int lane = tidx % WARP_SIZE;
        // int warp_mi = warp / Cta_tile_dq::WARPS_N;  // warp_mi = 1
        // int warp_ni = warp % Cta_tile_dq::WARPS_N;

        // elem_type *warp_row_base_s = smem_S_ptr_;
        // elem_type *warp_row_base_ds = smem_dS_ptr_;
        // elem_type *warp_row_base_k = smem_k_ptr_ + warp * ELTS_PER_WARP_ROW_K/*1024*/;
        // elem_type *warp_row_base_q = smem_q_ptr_;

        #pragma unroll
        for( int ki = 0; ki < Mma_tile_dq::MMAS_K; ++ki ) {  // K=2
            #pragma unroll
            for (int mi = 0; mi < M; ++mi) {  // M=1
                elem_type *this_warp_s = smem_S_ptr_ + mi * ELTS_PER_CTA_ROW_S/*4096*/
                                        + ki * (Cta_tile_dq::WARPS_K/*8*/ * Mma_tile_dq::K_PER_MMA/*16*/);
                elem_type *this_warp_ds = smem_dS_ptr_ + mi * ELTS_PER_CTA_ROW_S/*4096*/
                                        + ki * (Cta_tile_dq::WARPS_K/*8*/ * Mma_tile_dq::K_PER_MMA/*16*/);
                #pragma unroll
                for (int ni = 0; ni < N; ++ni) {  // N=4
                    elem_type *this_warp_q = smem_q_ptr_ + mi * ELTS_PER_CTA_ROW_Q/*1024*/
                                            + ni * (Cta_tile_dq::WARPS_N/*1*/ * Mma_tile_dq::N_PER_MMA/*16*/);
                    elem_type *this_warp_k = smem_k_ptr_ + warp * ELTS_PER_WARP_ROW_K/*1024*/
                                            + ki * ELTS_PER_CTA_ROW_K/*8192*/
                                            + ni * (Cta_tile_dq::WARPS_N/*1*/ * Mma_tile_dq::N_PER_MMA/*16*/);
                    /**
                     * cal dQ:
                     * for Cta_tile_dq:
                     * dQ_{it} = \sum_{j=0}^{15} \frac{K_{jt}-Q_{it}}{S_{ij}}*dS_{ij}, i \in [0,16), t \in [0,64), j \in [0,256)
                     * 
                     * 
                     * ref: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-fragments-for-mma-m16n8k16-with-floating-point-type
                     * for 0 <= di < 8:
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
                        int row_in_warp = (lane >> 2) + 4 * (ri & 0x2);  // i
                        int col_in_warp = lane % 4 * 2 + 2 * (ri & 0x4) + (ri & 0x1);  // t
                        const elem_type *s_row = this_warp_s + row_in_warp * ELTS_PER_ROW_S/*256*/;
                        const elem_type *ds_row = this_warp_ds + row_in_warp * ELTS_PER_ROW_S/*256*/;
                        // Attention: we use K^T to calculate, so the column `col_in_warp` is needed
                        const elem_type *k_col = this_warp_k + col_in_warp;
                        const elem_type &q_it = *(this_warp_q + row_in_warp * ELTS_PER_ROW_Q/*64*/ + col_in_warp);
                        float *dQ = &acc_p[mi][ni].elt(ri);
                        cal_dQ_it(dQ, s_row, ds_row, k_col, q_it, loop_step_idx, l);
                        // if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0 && loop_step_idx==0 && l==0) {
                        //     printf("*** tidx= %d warp= %d,lane= %d,ki= %d,i=%d,t=%d, acc_dq[%d][%d].elt(%d)=%.3f, "\
                        //         "s_row[%d]={%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f}, "\
                        //         "ds_row[%d]={%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f}, "\
                        //         "k_col[%d]={%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f}\n",
                        //         tidx,warp,lane,ki,row_in_warp,col_in_warp,mi,ni,ri,*dQ,row_in_warp,
                        //         __half2float(s_row[0]),__half2float(s_row[1]),__half2float(s_row[2]),__half2float(s_row[3]),
                        //         __half2float(s_row[12]),__half2float(s_row[13]),__half2float(s_row[14]),__half2float(s_row[15]),row_in_warp,
                        //         __half2float(ds_row[0]),__half2float(ds_row[1]),__half2float(ds_row[2]),__half2float(ds_row[3]),
                        //         __half2float(ds_row[12]),__half2float(ds_row[13]),__half2float(ds_row[14]),__half2float(ds_row[15]),col_in_warp,
                        //         __half2float(k_col[0]),__half2float(k_col[1]),__half2float(k_col[2]),__half2float(k_col[3]),
                        //         __half2float(k_col[12]),__half2float(k_col[13]),__half2float(k_col[14]),__half2float(k_col[15])
                        //         // __half2float(k_col[0*ELTS_PER_ROW_K]),__half2float(k_col[1*ELTS_PER_ROW_K]),__half2float(k_col[2*ELTS_PER_ROW_K]),__half2float(k_col[3*ELTS_PER_ROW_K]),
                        //         // __half2float(k_col[12*ELTS_PER_ROW_K]),__half2float(k_col[13*ELTS_PER_ROW_K]),__half2float(k_col[14*ELTS_PER_ROW_K]),__half2float(k_col[15*ELTS_PER_ROW_K])
                        //     );
                        // }
                    }
                }
            }
        }
    }

    elem_type *smem_q_ptr_, *smem_k_ptr_;
    elem_type *smem_S_ptr_, *smem_dS_ptr_;

private:
    __device__ inline void cal_dQ_it(float *dQ_it, const elem_type *s_row, const elem_type *ds_row, 
                                                        const elem_type *k_col, const elem_type &q_it, int loop_step_idx, int l) {
        float q_it_f32 = to_float_func_(q_it);
        #pragma unroll
        for (int j = 0; j < Mma_tile_dq::K_PER_MMA/*16*/; ++j) {
            // TODO: don't use float
            float s_ij = to_float_func_(s_row[j]);
            float ds_ij = to_float_func_(ds_row[j]);
            float k_jt = to_float_func_(k_col[j * ELTS_PER_ROW_K]);
            *dQ_it += (k_jt - q_it_f32) * ds_ij / s_ij;  // TODO: assert(s_ij != 0)
            // if (blockIdx.x==0 && blockIdx.y==0 && blockIdx.z==0 && loop_step_idx==0 && l==0) {
            //     printf("*** tidx= %d j=%d, s_ij=%.3f, ds_ij=%.3f, k_ij=%.3f, dQ_it=%.3f\n",
            //         threadIdx.x,j,s_ij,ds_ij,k_jt,*dQ_it
            //     );
            // }
        }
    }

    float(* to_float_func_)(const elem_type&);
};

////////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace fmha

