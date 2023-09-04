set -e
# build
# python setup.py build
# # update so
# cp /home/jinshi.cl/Projects/flash-attention_for_torch2/build/lib.linux-x86_64-cpython-38/flash_attn_cuda.cpython-38-x86_64-linux-gnu.so \
#     /home/jinshi.cl/anaconda3/envs/torch2/lib/python3.8/site-packages/flash_attn-0.2.6.post2-py3.8-linux-x86_64.egg

# install
eval "MAX_JOBS=48 python setup.py install"

# # build flash_attn_cuda.cpython-38-x86_64-linux-gnu.so
# /home/jinshi.cl/anaconda3/envs/torch2/bin/x86_64-conda-linux-gnu-c++ -shared -Wl,-O2 -Wl,--sort-common -Wl,--as-needed -Wl,-z,relro -Wl,-z,now -Wl,-rpath,/home/jinshi.cl/anaconda3/envs/torch2/lib -L/home/jinshi.cl/anaconda3/envs/torch2/lib -Wl,-O2 -Wl,--sort-common -Wl,--as-needed -Wl,-z,relro -Wl,-z,now -Wl,-rpath,/home/jinshi.cl/anaconda3/envs/torch2/lib -L/home/jinshi.cl/anaconda3/envs/torch2/lib -Wl,-O2 -Wl,--sort-common -Wl,--as-needed -Wl,-z,relro -Wl,-z,now -Wl,--disable-new-dtags -Wl,--gc-sections -Wl,-rpath,/home/jinshi.cl/anaconda3/envs/torch2/lib -Wl,-rpath-link,/home/jinshi.cl/anaconda3/envs/torch2/lib -L/home/jinshi.cl/anaconda3/envs/torch2/lib -march=nocona -mtune=haswell -ftree-vectorize \
#     -fPIC -fstack-protector-strong -fno-plt -O2 -ffunction-sections -pipe \
#     -isystem /home/jinshi.cl/anaconda3/envs/torch2/include -DNDEBUG -D_FORTIFY_SOURCE=2 -O2 \
#     -isystem /home/jinshi.cl/anaconda3/envs/torch2/include \
#     /home/jinshi.cl/Projects/flash-attention_for_torch2/build/temp.linux-x86_64-cpython-38/csrc/flash_attn/fmha_api.o /home/jinshi.cl/Projects/flash-attention_for_torch2/build/temp.linux-x86_64-cpython-38/csrc/flash_attn/src/fmha_block_dgrad_fp16_kernel_loop.sm80.o /home/jinshi.cl/Projects/flash-attention_for_torch2/build/temp.linux-x86_64-cpython-38/csrc/flash_attn/src/fmha_block_fprop_fp16_kernel.sm80.o /home/jinshi.cl/Projects/flash-attention_for_torch2/build/temp.linux-x86_64-cpython-38/csrc/flash_attn/src/fmha_bwd_hdim128.o /home/jinshi.cl/Projects/flash-attention_for_torch2/build/temp.linux-x86_64-cpython-38/csrc/flash_attn/src/fmha_bwd_hdim32.o /home/jinshi.cl/Projects/flash-attention_for_torch2/build/temp.linux-x86_64-cpython-38/csrc/flash_attn/src/fmha_bwd_hdim64.o /home/jinshi.cl/Projects/flash-attention_for_torch2/build/temp.linux-x86_64-cpython-38/csrc/flash_attn/src/fmha_fwd_hdim128.o /home/jinshi.cl/Projects/flash-attention_for_torch2/build/temp.linux-x86_64-cpython-38/csrc/flash_attn/src/fmha_fwd_hdim32.o /home/jinshi.cl/Projects/flash-attention_for_torch2/build/temp.linux-x86_64-cpython-38/csrc/flash_attn/src/fmha_fwd_hdim64.o \
#     -L/home/jinshi.cl/anaconda3/envs/torch2/lib/python3.8/site-packages/torch/lib -L/usr/local/cuda/lib64 -lc10 -ltorch -ltorch_cpu -ltorch_python -lcudart -lc10_cuda -ltorch_cuda \
#     -o build/lib.linux-x86_64-cpython-38/flash_attn_cuda.cpython-38-x86_64-linux-gnu.so

# # build with cmake
# DEBUG=1 python setup.py bdist_wheel
# pip uninstall flash-attn
# pip install dist/flash_attn-0.2.6.post2-cp38-cp38-linux_x86_64.whl
