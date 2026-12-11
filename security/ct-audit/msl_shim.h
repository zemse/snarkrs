// The few Metal Shading Language words ceremony_secret.metal and its emitted prelude use,
// as C++17, so that clang can lower the kernels to LLVM IR without Apple's Metal toolchain.
// Address-space qualifiers and attributes carry no control flow and are dropped.
#define kernel
#define device
#define constant const
#define thread
typedef unsigned int uint;
typedef unsigned long long ulong;
// metal::select(a, b, c): b where c.
template <typename T> static inline T select(T a, T b, bool c) { return c ? b : a; }
