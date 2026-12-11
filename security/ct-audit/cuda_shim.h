#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __constant__ __attribute__((constant))
#define __shared__ __attribute__((shared))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
struct __attribute__((aligned(8))) uint2 { unsigned int x, y; };
#define blockIdx_x __nvvm_read_ptx_sreg_ctaid_x()
#define blockDim_x __nvvm_read_ptx_sreg_ntid_x()
#define threadIdx_x __nvvm_read_ptx_sreg_tid_x()
#define gridDim_x __nvvm_read_ptx_sreg_nctaid_x()
#define __syncthreads() __nvvm_bar_sync(0)
__device__ static inline unsigned int atomicAdd(unsigned int* p, unsigned int v) { return __nvvm_atom_add_gen_i((int*)p, (int)v); }
__device__ static inline unsigned int __shfl_down_sync(unsigned int m, unsigned int v, unsigned int d) { return __nvvm_shfl_sync_down_i32(m, v, d, 0x1f); }
__device__ static inline unsigned int __clz(unsigned int x) { return x == 0 ? 32 : __builtin_clz(x); }
__device__ static inline unsigned int __brev(unsigned int x) { return __builtin_bitreverse32(x); }
