// The few Metal Shading Language words the two ceremony_secret.metal and their preludes
// use, as C++17, so that clang can lower the kernels to LLVM IR without Apple's Metal toolchain.
// Address-space qualifiers and attributes carry no control flow and are dropped.
#define kernel
#define device
#define constant const
#define thread
typedef unsigned int uint;
typedef unsigned long long ulong;
// metal::select(a, b, c): b where c.
template <typename T> static inline T select(T a, T b, bool c) { return c ? b : a; }
// metal::clz, which msm.metal's pt_mul_small calls and the secret ladder does not.
static inline uint clz(uint x) { return x ? (uint)__builtin_clz(x) : 32u; }
