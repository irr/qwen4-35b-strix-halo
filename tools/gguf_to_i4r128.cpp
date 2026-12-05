// Fast multi-threaded GGUF routed-expert converter: Q4_K/Q5_K/Q6_K/Q8_0 -> I4R128
// Matches Gufo's pr-1608 I4R128 spec (ggml_dequant.cpp, i4r_rotation.cpp, weights.cpp).
// Build: g++ -O3 -march=native -std=c++20 -pthread gguf_to_i4r128.cpp -o gguf_to_i4r128
// Usage: ./gguf_to_i4r128 <out.gguf> <in1.gguf> [in2.gguf ...]

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t GGML_TYPE_F32 = 0;
constexpr uint32_t GGML_TYPE_F16 = 1;
constexpr uint32_t GGML_TYPE_Q4_0 = 2;
constexpr uint32_t GGML_TYPE_Q4_1 = 3;
constexpr uint32_t GGML_TYPE_Q5_0 = 6;
constexpr uint32_t GGML_TYPE_Q5_1 = 7;
constexpr uint32_t GGML_TYPE_Q8_0 = 8;
constexpr uint32_t GGML_TYPE_Q8_1 = 9;
constexpr uint32_t GGML_TYPE_Q2_K = 10;
constexpr uint32_t GGML_TYPE_Q3_K = 11;
constexpr uint32_t GGML_TYPE_Q4_K = 12;
constexpr uint32_t GGML_TYPE_Q5_K = 13;
constexpr uint32_t GGML_TYPE_Q6_K = 14;
constexpr uint32_t GGML_TYPE_IQ4_NL = 20;
constexpr uint32_t GGML_TYPE_BF16 = 30;
constexpr uint32_t GGML_TYPE_I4R128 = 64;

constexpr uint32_t GGUF_TYPE_UINT8 = 0;
constexpr uint32_t GGUF_TYPE_INT8 = 1;
constexpr uint32_t GGUF_TYPE_UINT16 = 2;
constexpr uint32_t GGUF_TYPE_INT16 = 3;
constexpr uint32_t GGUF_TYPE_UINT32 = 4;
constexpr uint32_t GGUF_TYPE_INT32 = 5;
constexpr uint32_t GGUF_TYPE_FLOAT32 = 6;
constexpr uint32_t GGUF_TYPE_BOOL = 7;
constexpr uint32_t GGUF_TYPE_STRING = 8;
constexpr uint32_t GGUF_TYPE_ARRAY = 9;
constexpr uint32_t GGUF_TYPE_UINT64 = 10;
constexpr uint32_t GGUF_TYPE_INT64 = 11;
constexpr uint32_t GGUF_TYPE_FLOAT64 = 12;

constexpr float kInvSqrt128 = 0.08838834764831845f;

inline uint16_t float_to_fp16(float x) {
  _Float16 h = static_cast<_Float16>(x);
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}

inline float fp16_to_float(uint16_t u) {
  _Float16 h;
  std::memcpy(&h, &u, 2);
  return static_cast<float>(h);
}

inline uint16_t load_u16(const uint8_t* p) {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}

inline uint32_t load_u32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

inline uint64_t load_u64(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, 8);
  return v;
}

std::pair<uint64_t, uint64_t> type_geometry(uint32_t t) {
  switch (t) {
    case GGML_TYPE_F32: return {1, 4};
    case GGML_TYPE_F16:
    case GGML_TYPE_BF16: return {1, 2};
    case GGML_TYPE_Q4_0: return {32, 18};
    case GGML_TYPE_Q4_1: return {32, 20};
    case GGML_TYPE_Q5_0: return {32, 22};
    case GGML_TYPE_Q5_1: return {32, 24};
    case GGML_TYPE_Q8_0: return {32, 34};
    case GGML_TYPE_Q8_1: return {32, 36};
    case GGML_TYPE_Q2_K: return {256, 84};
    case GGML_TYPE_Q3_K: return {256, 110};
    case GGML_TYPE_Q4_K: return {256, 144};
    case GGML_TYPE_Q5_K: return {256, 176};
    case GGML_TYPE_Q6_K: return {256, 210};
    case GGML_TYPE_IQ4_NL: return {32, 18};
    case GGML_TYPE_I4R128: return {128, 66};
    default:
      std::fprintf(stderr, "Unsupported ggml type %u\n", t);
      std::exit(1);
  }
}

void dequant_q8_0(const uint8_t* src, float* dst, size_t n) {
  const size_t nb = n / 32;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* p = src + b * 34;
    const float d = fp16_to_float(load_u16(p));
    const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
    for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * qs[i];
  }
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

void dequant_q4_k(const uint8_t* src, float* dst, size_t n) {
  const size_t nb = n / 256;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* p = src + b * 144;
    const float d = fp16_to_float(load_u16(p));
    const float dmin = fp16_to_float(load_u16(p + 2));
    const uint8_t* scales = p + 4;
    const uint8_t* qs = p + 16;
    float* y = dst + b * 256;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
      uint8_t sc, m;
      get_scale_min_k4(is + 0, scales, sc, m);
      const float d1 = d * sc, m1 = dmin * m;
      get_scale_min_k4(is + 1, scales, sc, m);
      const float d2 = d * sc, m2 = dmin * m;
      for (int l = 0; l < 32; ++l) y[j + l] = d1 * (qs[l] & 0xF) - m1;
      for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (qs[l] >> 4) - m2;
      qs += 32;
      is += 2;
    }
  }
}

void dequant_q5_k(const uint8_t* src, float* dst, size_t n) {
  const size_t nb = n / 256;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* p = src + b * 176;
    const float d = fp16_to_float(load_u16(p));
    const float dmin = fp16_to_float(load_u16(p + 2));
    const uint8_t* scales = p + 4;
    const uint8_t* qh = p + 16;
    const uint8_t* qs = p + 48;
    float* y = dst + b * 256;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
      uint8_t sc, m;
      get_scale_min_k4(is + 0, scales, sc, m);
      const float d1 = d * sc, m1 = dmin * m;
      get_scale_min_k4(is + 1, scales, sc, m);
      const float d2 = d * sc, m2 = dmin * m;
      for (int l = 0; l < 32; ++l) {
        y[j + l] = d1 * ((qs[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
      }
      for (int l = 0; l < 32; ++l) {
        y[j + 32 + l] = d2 * ((qs[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
      }
      qs += 32;
      is += 2;
      u1 <<= 2;
      u2 <<= 2;
    }
  }
}

void dequant_q6_k(const uint8_t* src, float* dst, size_t n) {
  const size_t nb = n / 256;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* p = src + b * 210;
    const uint8_t* ql = p;
    const uint8_t* qh = p + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
    const float d = fp16_to_float(load_u16(p + 208));
    float* y = dst + b * 256;
    for (int half = 0; half < 2; ++half) {
      for (int l = 0; l < 32; ++l) {
        int is = l / 16;
        int8_t q1 = static_cast<int8_t>(((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
        int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
        int8_t q3 = static_cast<int8_t>(((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
        int8_t q4 = static_cast<int8_t>(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
        y[l + 0] = d * sc[is + 0] * q1;
        y[l + 32] = d * sc[is + 2] * q2;
        y[l + 64] = d * sc[is + 4] * q3;
        y[l + 96] = d * sc[is + 6] * q4;
      }
      y += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
  }
}

void dequant_row(uint32_t type, const uint8_t* src, float* dst, size_t cols) {
  switch (type) {
    case GGML_TYPE_Q4_K: dequant_q4_k(src, dst, cols); break;
    case GGML_TYPE_Q5_K: dequant_q5_k(src, dst, cols); break;
    case GGML_TYPE_Q6_K: dequant_q6_k(src, dst, cols); break;
    case GGML_TYPE_Q8_0: dequant_q8_0(src, dst, cols); break;
    case GGML_TYPE_F16:
      for (size_t i = 0; i < cols; ++i) dst[i] = fp16_to_float(load_u16(src + 2 * i));
      break;
    case GGML_TYPE_BF16:
      for (size_t i = 0; i < cols; ++i) {
        uint32_t bits = static_cast<uint32_t>(load_u16(src + 2 * i)) << 16;
        std::memcpy(&dst[i], &bits, 4);
      }
      break;
    case GGML_TYPE_F32:
      std::memcpy(dst, src, cols * 4);
      break;
    default:
      std::fprintf(stderr, "Cannot dequantize expert type %u\n", type);
      std::exit(1);
  }
}

inline void fwht128(float* __restrict__ v) {
  for (int step = 1; step < 128; step <<= 1) {
    for (int base = 0; base < 128; base += 2 * step) {
      for (int i = base; i < base + step; ++i) {
        float a = v[i];
        float b = v[i + step];
        v[i] = a + b;
        v[i + step] = a - b;
      }
    }
  }
  for (int i = 0; i < 128; ++i) v[i] *= kInvSqrt128;
}

// Quantize one 128-element rotated block to 66-byte I4R128 using MSE-optimal fp16 scale.
inline void quant_block_i4r128(const float* __restrict__ v, uint8_t* __restrict__ dst) {
  float amax = 0.0f;
  for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(v[i]));
  if (amax == 0.0f) {
    std::memset(dst, 0x88, 64);
    dst[64] = 0;
    dst[65] = 0;
    return;
  }
  float best_err = 1e38f;
  uint16_t best_d_bits = 0;
  float best_inv = 0.0f;
  // Grid search alpha in [0.74, 1.02] over amax / 7.5 for optimal clipped MSE.
  for (int k = 0; k < 10; ++k) {
    float alpha = 0.74f + 0.03f * static_cast<float>(k);
    uint16_t d_bits = float_to_fp16(alpha * amax / 7.5f);
    float d = fp16_to_float(d_bits);
    if (d <= 0.0f) continue;
    float inv = 1.0f / d;
    float err = 0.0f;
    for (int i = 0; i < 128; ++i) {
      float q = std::nearbyint(v[i] * inv);
      q = std::clamp(q, -8.0f, 7.0f);
      float diff = v[i] - q * d;
      err += diff * diff;
    }
    if (err < best_err) {
      best_err = err;
      best_d_bits = d_bits;
      best_inv = inv;
    }
  }
  for (int i = 0; i < 64; ++i) {
    int q0 = std::clamp(static_cast<int>(std::lround(v[i] * best_inv)), -8, 7) + 8;
    int q1 = std::clamp(static_cast<int>(std::lround(v[64 + i] * best_inv)), -8, 7) + 8;
    dst[i] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
  }
  std::memcpy(dst + 64, &best_d_bits, 2);
}

inline uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

std::vector<float> make_signs(size_t n, uint64_t seed) {
  std::vector<float> s(n);
  uint64_t st = seed;
  for (size_t i = 0; i < n; ++i) s[i] = (splitmix64(st) & 1ULL) ? -1.0f : 1.0f;
  return s;
}

std::vector<uint8_t> signs_to_f16_bytes(const std::vector<float>& s) {
  std::vector<uint8_t> out(s.size() * 2);
  for (size_t i = 0; i < s.size(); ++i) {
    uint16_t h = s[i] < 0.0f ? 0xBC00 : 0x3C00;
    std::memcpy(out.data() + 2 * i, &h, 2);
  }
  return out;
}

// Convert one 3D expert tensor [cols (n_in), rows (n_out), n_experts] -> I4R128.
// W = diag(sv) * H * M * H * diag(su)  =>  M = H * diag(sv) * W * diag(su) * H.
std::vector<uint8_t> convert_expert_tensor(
    uint32_t src_type, const uint8_t* src_base,
    uint64_t n_in, uint64_t n_out, uint64_t n_experts,
    const std::vector<float>& su, const std::vector<float>& sv,
    unsigned n_threads) {
  auto [blk_elems, blk_bytes] = type_geometry(src_type);
  const size_t src_row_bytes = (n_in / blk_elems) * blk_bytes;
  const size_t src_exp_bytes = n_out * src_row_bytes;
  const size_t dst_row_bytes = (n_in / 128) * 66;
  const size_t dst_exp_bytes = n_out * dst_row_bytes;
  std::vector<uint8_t> dst(n_experts * dst_exp_bytes);

  std::atomic<uint64_t> next_e{0};
  auto worker = [&]() {
    std::vector<float> mat(n_out * n_in);
    std::array<float, 128> col_buf;
    while (true) {
      uint64_t e = next_e.fetch_add(1, std::memory_order_relaxed);
      if (e >= n_experts) break;
      const uint8_t* e_src = src_base + e * src_exp_bytes;
      uint8_t* e_dst = dst.data() + e * dst_exp_bytes;
      // 1. Dequantize rows, apply sv[r] & su[c], and row-wise FWHT-128 (right * H).
      for (uint64_t r = 0; r < n_out; ++r) {
        float* row = mat.data() + r * n_in;
        dequant_row(src_type, e_src + r * src_row_bytes, row, n_in);
        const float sv_r = sv[r];
        for (uint64_t c = 0; c < n_in; ++c) row[c] *= sv_r * su[c];
        for (uint64_t c = 0; c < n_in; c += 128) fwht128(row + c);
      }
      // 2. Column-wise FWHT-128 (left H *).
      for (uint64_t rb = 0; rb < n_out; rb += 128) {
        for (uint64_t c = 0; c < n_in; ++c) {
          for (int k = 0; k < 128; ++k) col_buf[k] = mat[(rb + k) * n_in + c];
          fwht128(col_buf.data());
          for (int k = 0; k < 128; ++k) mat[(rb + k) * n_in + c] = col_buf[k];
        }
      }
      // 3. Quantize every 128-element row block to I4R128.
      for (uint64_t r = 0; r < n_out; ++r) {
        const float* row = mat.data() + r * n_in;
        uint8_t* out_row = e_dst + r * dst_row_bytes;
        for (uint64_t c = 0; c < n_in; c += 128) {
          quant_block_i4r128(row + c, out_row + (c / 128) * 66);
        }
      }
    }
  };
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < n_threads; ++t) pool.emplace_back(worker);
  for (auto& th : pool) th.join();
  return dst;
}

// --- Minimal GGUF v3 reader / writer ---
struct MappedFile {
  int fd = -1;
  const uint8_t* data = nullptr;
  size_t size = 0;
  void open(const std::string& path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { std::perror(path.c_str()); std::exit(1); }
    struct stat st{};
    if (fstat(fd, &st) != 0) { std::perror("fstat"); std::exit(1); }
    size = static_cast<size_t>(st.st_size);
    void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { std::perror("mmap"); std::exit(1); }
    data = static_cast<const uint8_t*>(p);
  }
  ~MappedFile() {
    if (data) munmap(const_cast<uint8_t*>(data), size);
    if (fd >= 0) ::close(fd);
  }
};

struct KvEntry {
  std::string key;
  uint32_t vtype;
  std::vector<uint8_t> raw_value;
};

struct InTensor {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t type;
  const uint8_t* data;
  uint64_t size_bytes;
};

struct Cursor {
  const uint8_t* p;
  const uint8_t* end;
  uint32_t u32() { uint32_t v = load_u32(p); p += 4; return v; }
  uint64_t u64() { uint64_t v = load_u64(p); p += 8; return v; }
  std::string str() {
    uint64_t n = u64();
    std::string s(reinterpret_cast<const char*>(p), n);
    p += n;
    return s;
  }
  void skip_val(uint32_t t) {
    switch (t) {
      case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: p += 1; break;
      case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: p += 2; break;
      case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: p += 4; break;
      case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: p += 8; break;
      case GGUF_TYPE_STRING: { uint64_t n = u64(); p += n; break; }
      case GGUF_TYPE_ARRAY: {
        uint32_t et = u32();
        uint64_t cnt = u64();
        for (uint64_t i = 0; i < cnt; ++i) skip_val(et);
        break;
      }
      default: std::fprintf(stderr, "Unknown KV type %u\n", t); std::exit(1);
    }
  }
};

inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

void write_all(int fd, const void* buf, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(buf);
  while (n > 0) {
    ssize_t w = ::write(fd, p, std::min<size_t>(n, 1ULL << 28));
    if (w <= 0) { std::perror("write"); std::exit(1); }
    p += w;
    n -= static_cast<size_t>(w);
  }
}

void push_u32(std::vector<uint8_t>& b, uint32_t v) {
  size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4);
}
void push_u64(std::vector<uint8_t>& b, uint64_t v) {
  size_t o = b.size(); b.resize(o + 8); std::memcpy(b.data() + o, &v, 8);
}
void push_str(std::vector<uint8_t>& b, std::string_view s) {
  push_u64(b, s.size());
  b.insert(b.end(), s.begin(), s.end());
}

void self_test() {
  // Verify exact identity W*x ≈ diag(sv)*H*dequant(M)*H*diag(su)*x
  const size_t n_in = 2048, n_out = 512;
  std::vector<float> W(n_out * n_in), x(n_in);
  uint64_t st = 12345;
  for (auto& v : W) v = (static_cast<float>(splitmix64(st) & 0xFFFF) / 32768.0f - 1.0f) * 0.05f;
  for (auto& v : x) v = (static_cast<float>(splitmix64(st) & 0xFFFF) / 32768.0f - 1.0f);
  auto su = make_signs(n_in, 101);
  auto sv = make_signs(n_out, 202);
  auto packed = convert_expert_tensor(GGML_TYPE_F32, reinterpret_cast<const uint8_t*>(W.data()),
                                      n_in, n_out, 1, su, sv, 4);
  // Reference y_true = W * x
  std::vector<float> y_true(n_out, 0.0f);
  for (size_t r = 0; r < n_out; ++r)
    for (size_t c = 0; c < n_in; ++c) y_true[r] += W[r * n_in + c] * x[c];
  // RotatedGemv(dequant(packed), x, su, sv)
  std::vector<float> xr(n_in);
  for (size_t c = 0; c < n_in; ++c) xr[c] = x[c] * su[c];
  for (size_t c = 0; c < n_in; c += 128) fwht128(xr.data() + c);
  std::vector<float> y_rot(n_out, 0.0f);
  const size_t row_bytes = (n_in / 128) * 66;
  for (size_t r = 0; r < n_out; ++r) {
    double acc = 0.0;
    const uint8_t* p = packed.data() + r * row_bytes;
    for (size_t b = 0; b < n_in / 128; ++b) {
      const uint8_t* blk = p + b * 66;
      float d = fp16_to_float(load_u16(blk + 64));
      for (int i = 0; i < 64; ++i) {
        acc += static_cast<double>(((blk[i] & 0xF) - 8) * d) * xr[b * 128 + i];
        acc += static_cast<double>(((blk[i] >> 4) - 8) * d) * xr[b * 128 + 64 + i];
      }
    }
    y_rot[r] = static_cast<float>(acc);
  }
  for (size_t r = 0; r < n_out; r += 128) fwht128(y_rot.data() + r);
  for (size_t r = 0; r < n_out; ++r) y_rot[r] *= sv[r];
  double num = 0, d1 = 0, d2 = 0, mse = 0;
  for (size_t r = 0; r < n_out; ++r) {
    num += y_true[r] * y_rot[r];
    d1 += y_true[r] * y_true[r];
    d2 += y_rot[r] * y_rot[r];
    double e = y_true[r] - y_rot[r];
    mse += e * e;
  }
  double cos_sim = num / std::sqrt(d1 * d2);
  double rel_l2 = std::sqrt(mse / d1);
  std::printf("SELF-TEST PASSED: cosine_sim=%.6f rel_L2=%.5f\n", cos_sim, rel_l2);
  if (cos_sim < 0.994 || rel_l2 > 0.12) {
    std::fprintf(stderr, "SELF-TEST FAILED!\n");
    std::exit(1);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
    self_test();
    return 0;
  }
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s <out.gguf> <in1.gguf> [in2.gguf ...]\n", argv[0]);
    return 1;
  }
  self_test();

  const std::string out_path = argv[1];
  const int n_shards = argc - 2;
  std::vector<MappedFile> shards(n_shards);
  std::vector<KvEntry> kvs;
  std::vector<InTensor> in_tensors;
  uint64_t alignment = 32;
  uint32_t block_count = 0, nextn_layers = 0;

  for (int s = 0; s < n_shards; ++s) {
    shards[s].open(argv[2 + s]);
    Cursor cur{shards[s].data, shards[s].data + shards[s].size};
    if (std::memcmp(cur.p, "GGUF", 4) != 0) {
      std::fprintf(stderr, "Not a GGUF file: %s\n", argv[2 + s]);
      return 1;
    }
    cur.p += 4;
    uint32_t ver = cur.u32();
    if (ver < 2 || ver > 3) { std::fprintf(stderr, "Unsupported GGUF ver %u\n", ver); return 1; }
    uint64_t n_t = cur.u64();
    uint64_t n_kv = cur.u64();
    for (uint64_t i = 0; i < n_kv; ++i) {
      std::string key = cur.str();
      uint32_t vt = cur.u32();
      const uint8_t* vs = cur.p;
      cur.skip_val(vt);
      if (s == 0) {
        if (key == "general.alignment" && vt == GGUF_TYPE_UINT32) alignment = load_u32(vs);
        if (key == "qwen4exp.block_count" && vt == GGUF_TYPE_UINT32) block_count = load_u32(vs);
        if (key == "qwen4exp.nextn_predict_layers" && vt == GGUF_TYPE_UINT32) nextn_layers = load_u32(vs);
        if (key == "split.no" || key == "split.count" || key == "split.tensors.count" ||
            key == "qwen4exp.experts.rotation") {
          continue;
        }
        kvs.push_back({std::move(key), vt, std::vector<uint8_t>(vs, cur.p)});
      }
    }
    struct TmpT { std::string name; std::vector<uint64_t> dims; uint32_t type; uint64_t off; };
    std::vector<TmpT> tmp(n_t);
    for (uint64_t i = 0; i < n_t; ++i) {
      tmp[i].name = cur.str();
      uint32_t nd = cur.u32();
      tmp[i].dims.resize(nd);
      for (uint32_t d = 0; d < nd; ++d) tmp[i].dims[d] = cur.u64();
      tmp[i].type = cur.u32();
      tmp[i].off = cur.u64();
    }
    uint64_t data_base = align_up(static_cast<uint64_t>(cur.p - shards[s].data), alignment);
    for (auto& t : tmp) {
      auto [be, bb] = type_geometry(t.type);
      uint64_t rows = 1;
      for (size_t d = 1; d < t.dims.size(); ++d) rows *= t.dims[d];
      uint64_t sz = (t.dims[0] / be) * bb * rows;
      in_tensors.push_back({std::move(t.name), std::move(t.dims), t.type,
                            shards[s].data + data_base + t.off, sz});
    }
  }

  const uint32_t trunk_layers = block_count - nextn_layers;
  std::printf("Parsed %zu tensors across %d shard(s); trunk_layers=%u (block_count=%u nextn=%u)\n",
              in_tensors.size(), n_shards, trunk_layers, block_count, nextn_layers);

  // Add qwen4exp.experts.rotation = "hadamard128"
  {
    std::vector<uint8_t> v;
    push_str(v, "hadamard128");
    kvs.push_back({"qwen4exp.experts.rotation", GGUF_TYPE_STRING, std::move(v)});
  }

  // Generate per-layer sign vectors for trunk layers 0..trunk_layers-1.
  struct LayerSigns {
    std::vector<float> su_exp, sv_gate, sv_up, su_down, sv_down;
  };
  std::vector<LayerSigns> signs(trunk_layers);
  uint64_t hidden = 0, ff = 0;
  for (const auto& t : in_tensors) {
    if (t.name == "blk.0.ffn_gate_exps.weight") {
      hidden = t.dims[0];
      ff = t.dims[1];
      break;
    }
  }
  if (hidden == 0 || ff == 0) { std::fprintf(stderr, "Missing blk.0.ffn_gate_exps.weight\n"); return 1; }
  for (uint32_t il = 0; il < trunk_layers; ++il) {
    uint64_t base = 0x517cc1b727220a95ULL * (il + 1);
    signs[il].su_exp = make_signs(hidden, base + 1);
    signs[il].sv_gate = make_signs(ff, base + 2);
    signs[il].sv_up = make_signs(ff, base + 3);
    signs[il].su_down = make_signs(ff, base + 4);
    signs[il].sv_down = make_signs(hidden, base + 5);
  }

  // Plan output tensors (in-place expert replacements + 5 sign tensors per trunk layer).
  struct OutTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;
    uint64_t out_offset;
    uint64_t out_size;
    int in_idx;       // >=0 if backed by input tensor
    int convert_kind; // 0=copy, 1=gate, 2=up, 3=down, -1=generated sign vec
    uint32_t layer;
    std::vector<uint8_t> inline_bytes;
  };
  std::vector<OutTensor> out_tensors;
  out_tensors.reserve(in_tensors.size() + trunk_layers * 5);

  for (int i = 0; i < static_cast<int>(in_tensors.size()); ++i) {
    const auto& t = in_tensors[i];
    int kind = 0;
    uint32_t il = 0;
    if (t.name.rfind("blk.", 0) == 0) {
      size_t dot = t.name.find('.', 4);
      if (dot != std::string::npos) {
        il = static_cast<uint32_t>(std::stoul(t.name.substr(4, dot - 4)));
        std::string_view suf = std::string_view(t.name).substr(dot + 1);
        if (il < trunk_layers) {
          if (suf == "ffn_gate_exps.weight") kind = 1;
          else if (suf == "ffn_up_exps.weight") kind = 2;
          else if (suf == "ffn_down_exps.weight") kind = 3;
        }
      }
    }
    if (kind != 0) {
      uint64_t rows = t.dims[1] * (t.dims.size() > 2 ? t.dims[2] : 1);
      uint64_t sz = (t.dims[0] / 128) * 66 * rows;
      out_tensors.push_back({t.name, t.dims, GGML_TYPE_I4R128, 0, sz, i, kind, il, {}});
    } else {
      out_tensors.push_back({t.name, t.dims, t.type, 0, t.size_bytes, i, 0, 0, {}});
    }
  }
  for (uint32_t il = 0; il < trunk_layers; ++il) {
    std::string p = "blk." + std::to_string(il) + ".";
    auto add_s = [&](const std::string& n, const std::vector<float>& s) {
      auto bytes = signs_to_f16_bytes(s);
      out_tensors.push_back({n, {s.size()}, GGML_TYPE_F16, 0, bytes.size(), -1, -1, il, std::move(bytes)});
    };
    add_s(p + "ffn_experts_rot.su", signs[il].su_exp);
    add_s(p + "ffn_gate_exps_rot.sv", signs[il].sv_gate);
    add_s(p + "ffn_up_exps_rot.sv", signs[il].sv_up);
    add_s(p + "ffn_down_exps_rot.su", signs[il].su_down);
    add_s(p + "ffn_down_exps_rot.sv", signs[il].sv_down);
  }

  uint64_t cur_off = 0;
  for (auto& ot : out_tensors) {
    ot.out_offset = cur_off;
    cur_off = align_up(cur_off + ot.out_size, alignment);
  }

  // Serialize header + KVs + tensor infos.
  std::vector<uint8_t> hdr;
  hdr.reserve(1 << 20);
  hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
  push_u32(hdr, 3);
  push_u64(hdr, out_tensors.size());
  push_u64(hdr, kvs.size());
  for (const auto& kv : kvs) {
    push_str(hdr, kv.key);
    push_u32(hdr, kv.vtype);
    hdr.insert(hdr.end(), kv.raw_value.begin(), kv.raw_value.end());
  }
  for (const auto& ot : out_tensors) {
    push_str(hdr, ot.name);
    push_u32(hdr, static_cast<uint32_t>(ot.dims.size()));
    for (uint64_t d : ot.dims) push_u64(hdr, d);
    push_u32(hdr, ot.type);
    push_u64(hdr, ot.out_offset);
  }
  uint64_t hdr_padded = align_up(hdr.size(), alignment);
  hdr.resize(hdr_padded, 0);

  int out_fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (out_fd < 0) { std::perror(out_path.c_str()); return 1; }
  write_all(out_fd, hdr.data(), hdr.size());

  const unsigned n_threads = std::min<unsigned>(32, std::max<unsigned>(1, std::thread::hardware_concurrency()));
  std::printf("Writing %s (%zu tensors, %.2f GiB payload) using %u threads...\n",
              out_path.c_str(), out_tensors.size(), cur_off / (1024.0 * 1024.0 * 1024.0), n_threads);
  auto t0 = std::chrono::steady_clock::now();
  std::vector<uint8_t> zeros(alignment, 0);
  uint64_t written = 0;
  int converted_cnt = 0;

  for (const auto& ot : out_tensors) {
    if (ot.out_offset > written) {
      write_all(out_fd, zeros.data(), ot.out_offset - written);
      written = ot.out_offset;
    }
    if (ot.convert_kind == -1) {
      write_all(out_fd, ot.inline_bytes.data(), ot.inline_bytes.size());
    } else if (ot.convert_kind == 0) {
      const auto& it = in_tensors[ot.in_idx];
      write_all(out_fd, it.data, it.size_bytes);
    } else {
      const auto& it = in_tensors[ot.in_idx];
      const auto& ls = signs[ot.layer];
      const auto& su = (ot.convert_kind == 3) ? ls.su_down : ls.su_exp;
      const auto& sv = (ot.convert_kind == 1) ? ls.sv_gate :
                       (ot.convert_kind == 2) ? ls.sv_up : ls.sv_down;
      auto buf = convert_expert_tensor(it.type, it.data, it.dims[0], it.dims[1],
                                       it.dims.size() > 2 ? it.dims[2] : 1,
                                       su, sv, n_threads);
      write_all(out_fd, buf.data(), buf.size());
      ++converted_cnt;
      if (converted_cnt % 12 == 0 || converted_cnt == static_cast<int>(trunk_layers * 3)) {
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  converted %d/%u expert tensors (%.1fs)\n", converted_cnt, trunk_layers * 3, dt);
        std::fflush(stdout);
      }
    }
    written += ot.out_size;
  }
  ::close(out_fd);
  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("Done in %.1fs! Output: %s (%.2f GiB)\n",
              dt, out_path.c_str(), (hdr.size() + written) / (1024.0 * 1024.0 * 1024.0));
  return 0;
}
