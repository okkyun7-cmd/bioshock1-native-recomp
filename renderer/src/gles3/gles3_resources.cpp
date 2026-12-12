#include "gles3_resources.h"

#include <EGL/egl.h>
#include <android/log.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string_view>

#include "bs1_filelog.h"
#define GLESLOG(...) BS1_GLES_LOG_IMPL(ANDROID_LOG_INFO, __VA_ARGS__)

namespace bs1::renderer::gles3 {

namespace {

// Standard GLES extension enums (supported natively on Adreno 710).
constexpr GLenum kGlCompressedRgbaS3tcDxt1 = 0x83F1;
constexpr GLenum kGlCompressedRgbaS3tcDxt3 = 0x83F2;
constexpr GLenum kGlCompressedRgbaS3tcDxt5 = 0x83F3;
constexpr GLenum kGlCompressedSrgbAlphaS3tcDxt1 = 0x8C4D;
constexpr GLenum kGlCompressedSrgbAlphaS3tcDxt3 = 0x8C4E;
constexpr GLenum kGlCompressedSrgbAlphaS3tcDxt5 = 0x8C4F;
constexpr GLenum kGlCompressedRedRgtc1 = 0x8DBB;
constexpr GLenum kGlCompressedRgRgtc2 = 0x8DBD;
constexpr GLenum kGlTextureMaxAnisotropy = 0x84FE;
constexpr GLenum kGlMaxTextureMaxAnisotropy = 0x84FF;
constexpr GLenum kGlClampToBorder = 0x812D;
constexpr GLenum kGlMirrorClampToEdge = 0x8743;
constexpr GLenum kGlR16 = 0x822A;
constexpr GLenum kGlRg16 = 0x822C;
constexpr GLenum kGlRgba16 = 0x805B;

constexpr uint32_t kPhysicalMask = 0x1FFFFFFFu;

inline uint32_t ByteSwap32(uint32_t v) { return __builtin_bswap32(v); }
inline uint16_t ByteSwap16(uint16_t v) { return static_cast<uint16_t>((v << 8) | (v >> 8)); }

inline uint32_t ApplyEndian32(uint32_t word, uint32_t endian) {
  switch (endian) {
    case 1: return ((word & 0xFF00FF00u) >> 8) | ((word & 0x00FF00FFu) << 8);
    case 2: return ByteSwap32(word);
    case 3: return (word >> 16) | (word << 16);
    default: return word;
  }
}

uint64_t Fingerprint(const uint8_t* data, size_t bytes) {
  if (!data || bytes == 0) return 0;
  constexpr uint64_t kFnv = 1099511628211ULL;
  uint64_t hash = 1469598103934665603ULL ^ bytes;
  if (bytes <= 16384) {
    size_t at = 0;
    for (; at + 8 <= bytes; at += 8) {
      uint64_t w = 0;
      std::memcpy(&w, data + at, 8);
      hash = (hash ^ w) * kFnv;
    }
    if (at < bytes) {
      uint64_t w = 0;
      std::memcpy(&w, data + at, bytes - at);
      hash = (hash ^ w) * kFnv;
    }
    return hash;
  }
  const size_t step = std::max<size_t>(bytes / 4096, 16);
  for (size_t at = 0; at + 8 <= bytes; at += step) {
    uint64_t w = 0;
    std::memcpy(&w, data + at, 8);
    hash = (hash ^ w) * kFnv;
  }
  uint64_t tail = 0;
  std::memcpy(&tail, data + bytes - 8, 8);
  return (hash ^ tail) * kFnv;
}

inline uint32_t TiledOffset2D(uint32_t x, uint32_t y, uint32_t pitchAligned, uint32_t bpbLog2) {
  const uint32_t macro = ((x >> 5) + (y >> 5) * (pitchAligned >> 5)) << (bpbLog2 + 7);
  const uint32_t micro = ((x & 7u) + ((y & 0xEu) << 2)) << bpbLog2;
  const uint32_t offset = macro + ((micro & ~0xFu) << 1) + (micro & 0xFu) + ((y & 1u) << 4);
  return ((offset & ~0x1FFu) << 3) + ((y & 16u) << 7) + ((offset & 0x1C0u) << 2) +
         (((((y & 8u) >> 2) + (x >> 3)) & 3u) << 6) + (offset & 0x3Fu);
}

inline void Swap16Bytes8(uint8_t* dst, const uint8_t* src) {
  uint64_t v = 0;
  std::memcpy(&v, src, 8);
  v = ((v & 0x00FF00FF00FF00FFULL) << 8) | ((v >> 8) & 0x00FF00FF00FF00FFULL);
  std::memcpy(dst, &v, 8);
}

void PackedBaseOffset(bool packed, uint32_t width, uint32_t height, uint32_t& x, uint32_t& y) {
  x = 0;
  y = 0;
  if (!packed) return;
  uint32_t log2W = 0;
  uint32_t log2H = 0;
  while ((1u << log2W) < width) ++log2W;
  while ((1u << log2H) < height) ++log2H;
  if (std::min(log2W, log2H) > 4) return;
  if (log2W > log2H) {
    y = 16;
  } else {
    x = 16;
  }
}

struct GlTexFmt {
  GLenum internalFormat = GL_RGBA8;
  GLenum format = GL_RGBA;
  GLenum type = GL_UNSIGNED_BYTE;
  uint32_t blockBytes = 4;
  bool compressed = false;
  bool hwSrgb = false;
  bool expand565 = false;
  bool expand4444 = false;
  bool expand1555 = false;
  bool expand16ToFloat = false;
  uint8_t dxtMode = 0;  // 0=none, 1=DXT1, 2=DXT3, 3=DXT5, 4=BC4(R8), 5=BC5(RG8)
  bool supported = false;
};

GlTexFmt DescribeGlFormat(uint32_t fmt, bool hasS3tc, bool hasS3tcSrgb, bool hasRgtc, bool hasNorm16,
                          bool wantSrgb) {
  GlTexFmt d{};
  switch (fmt) {
    case 2:   // k_8
    case 8:   // k_8_A
    case 9:   // k_8_B
      d.internalFormat = GL_R8;
      d.format = GL_RED;
      d.type = GL_UNSIGNED_BYTE;
      d.blockBytes = 1;
      d.supported = true;
      break;
    case 3:  // k_1_5_5_5
      d.internalFormat = wantSrgb ? GL_SRGB8_ALPHA8 : GL_RGBA8;
      d.hwSrgb = wantSrgb;
      d.format = GL_RGBA;
      d.type = GL_UNSIGNED_BYTE;
      d.blockBytes = 2;
      d.expand1555 = true;
      d.supported = true;
      break;
    case 4:  // k_5_6_5
      d.internalFormat = wantSrgb ? GL_SRGB8_ALPHA8 : GL_RGBA8;
      d.hwSrgb = wantSrgb;
      d.format = GL_RGBA;
      d.type = GL_UNSIGNED_BYTE;
      d.blockBytes = 2;
      d.expand565 = true;
      d.supported = true;
      break;
    case 6:   // k_8_8_8_8
    case 14:  // k_8_8_8_8_A
    case 50:
    case 62:
      d.internalFormat = wantSrgb ? GL_SRGB8_ALPHA8 : GL_RGBA8;
      d.hwSrgb = wantSrgb;
      d.format = GL_RGBA;
      d.type = GL_UNSIGNED_BYTE;
      d.blockBytes = 4;
      d.supported = true;
      break;
    case 7:   // k_2_10_10_10
    case 54:
      d.internalFormat = GL_RGB10_A2;
      d.format = GL_RGBA;
      d.type = GL_UNSIGNED_INT_2_10_10_10_REV;
      d.blockBytes = 4;
      d.supported = true;
      break;
    case 10:  // k_8_8
      d.internalFormat = GL_RG8;
      d.format = GL_RG;
      d.type = GL_UNSIGNED_BYTE;
      d.blockBytes = 2;
      d.supported = true;
      break;
    case 15:  // k_4_4_4_4
      d.internalFormat = wantSrgb ? GL_SRGB8_ALPHA8 : GL_RGBA8;
      d.hwSrgb = wantSrgb;
      d.format = GL_RGBA;
      d.type = GL_UNSIGNED_BYTE;
      d.blockBytes = 2;
      d.expand4444 = true;
      d.supported = true;
      break;
    case 18:  // DXT1
    case 51:
      d.blockBytes = 8;
      d.compressed = true;
      d.supported = true;
      if (hasS3tc) {
        if (wantSrgb && hasS3tcSrgb) {
          d.internalFormat = kGlCompressedSrgbAlphaS3tcDxt1;
          d.hwSrgb = true;
        } else {
          d.internalFormat = kGlCompressedRgbaS3tcDxt1;
        }
      } else {
        d.internalFormat = wantSrgb ? GL_SRGB8_ALPHA8 : GL_RGBA8;
        d.hwSrgb = wantSrgb;
        d.dxtMode = 1;
      }
      break;
    case 19:  // DXT2/3
    case 52:
      d.blockBytes = 16;
      d.compressed = true;
      d.supported = true;
      if (hasS3tc) {
        if (wantSrgb && hasS3tcSrgb) {
          d.internalFormat = kGlCompressedSrgbAlphaS3tcDxt3;
          d.hwSrgb = true;
        } else {
          d.internalFormat = kGlCompressedRgbaS3tcDxt3;
        }
      } else {
        d.internalFormat = wantSrgb ? GL_SRGB8_ALPHA8 : GL_RGBA8;
        d.hwSrgb = wantSrgb;
        d.dxtMode = 2;
      }
      break;
    case 20:  // DXT4/5
    case 53:
      d.blockBytes = 16;
      d.compressed = true;
      d.supported = true;
      if (hasS3tc) {
        if (wantSrgb && hasS3tcSrgb) {
          d.internalFormat = kGlCompressedSrgbAlphaS3tcDxt5;
          d.hwSrgb = true;
        } else {
          d.internalFormat = kGlCompressedRgbaS3tcDxt5;
        }
      } else {
        d.internalFormat = wantSrgb ? GL_SRGB8_ALPHA8 : GL_RGBA8;
        d.hwSrgb = wantSrgb;
        d.dxtMode = 3;
      }
      break;
    case 24:  // k_16
      d.internalFormat = hasNorm16 ? kGlR16 : GL_R16F;
      d.format = GL_RED;
      d.type = hasNorm16 ? GL_UNSIGNED_SHORT : GL_FLOAT;
      d.blockBytes = 2;
      d.expand16ToFloat = !hasNorm16;
      d.supported = true;
      break;
    case 25:  // k_16_16
      d.internalFormat = hasNorm16 ? kGlRg16 : GL_RG16F;
      d.format = GL_RG;
      d.type = hasNorm16 ? GL_UNSIGNED_SHORT : GL_FLOAT;
      d.blockBytes = 4;
      d.expand16ToFloat = !hasNorm16;
      d.supported = true;
      break;
    case 26:  // k_16_16_16_16
      d.internalFormat = hasNorm16 ? kGlRgba16 : GL_RGBA16F;
      d.format = GL_RGBA;
      d.type = hasNorm16 ? GL_UNSIGNED_SHORT : GL_FLOAT;
      d.blockBytes = 8;
      d.expand16ToFloat = !hasNorm16;
      d.supported = true;
      break;
    case 27:  // k_16_FLOAT
    case 30:
      d.internalFormat = GL_R16F;
      d.format = GL_RED;
      d.type = GL_HALF_FLOAT;
      d.blockBytes = 2;
      d.supported = true;
      break;
    case 28:  // k_16_16_FLOAT
    case 31:
      d.internalFormat = GL_RG16F;
      d.format = GL_RG;
      d.type = GL_HALF_FLOAT;
      d.blockBytes = 4;
      d.supported = true;
      break;
    case 29:  // k_16_16_16_16_FLOAT
    case 32:
      d.internalFormat = GL_RGBA16F;
      d.format = GL_RGBA;
      d.type = GL_HALF_FLOAT;
      d.blockBytes = 8;
      d.supported = true;
      break;
    case 36:  // k_32_FLOAT
      d.internalFormat = GL_R32F;
      d.format = GL_RED;
      d.type = GL_FLOAT;
      d.blockBytes = 4;
      d.supported = true;
      break;
    case 37:  // k_32_32_FLOAT
      d.internalFormat = GL_RG32F;
      d.format = GL_RG;
      d.type = GL_FLOAT;
      d.blockBytes = 8;
      d.supported = true;
      break;
    case 38:  // k_32_32_32_32_FLOAT
      d.internalFormat = GL_RGBA32F;
      d.format = GL_RGBA;
      d.type = GL_FLOAT;
      d.blockBytes = 16;
      d.supported = true;
      break;
    case 49:  // k_DXN (BC5 — normal maps)
      d.blockBytes = 16;
      d.compressed = true;
      d.supported = true;
      if (hasRgtc) {
        d.internalFormat = kGlCompressedRgRgtc2;
      } else {
        d.internalFormat = GL_RG8;
        d.format = GL_RG;
        d.type = GL_UNSIGNED_BYTE;
        d.dxtMode = 5;
      }
      break;
    case 59:  // k_DXT5A (BC4 — single-channel specular/light masks)
      d.blockBytes = 8;
      d.compressed = true;
      d.supported = true;
      if (hasRgtc) {
        d.internalFormat = kGlCompressedRedRgtc1;
      } else {
        d.internalFormat = GL_R8;
        d.format = GL_RED;
        d.type = GL_UNSIGNED_BYTE;
        d.dxtMode = 4;
      }
      break;
    default:
      break;
  }
  return d;
}

bool HasExtension(const char* extList, const char* name) {
  if (!extList || !name) return false;
  const std::string_view all(extList);
  const std::string_view needle(name);
  size_t pos = 0;
  while ((pos = all.find(needle, pos)) != std::string_view::npos) {
    const bool startOk = (pos == 0 || all[pos - 1] == ' ');
    const size_t end = pos + needle.size();
    const bool endOk = (end == all.size() || all[end] == ' ');
    if (startOk && endOk) return true;
    pos = end;
  }
  return false;
}

// CPU DXT1/3/5 decoder for GPUs without S3TC (e.g. Mali). Produces RGBA8.
static void DecodeDxtBlock(const uint8_t* s, uint8_t mode, uint8_t* dst, uint32_t bw,
                           uint32_t bh, uint32_t stride) {
  const uint8_t* cd = s;  // color block (8 bytes)
  // DXT3 has one 4-bit alpha per pixel (16 pixels in a 4x4 block); alpha[8]
  // used to overflow here. DXT5 has 8 interpolated alpha values + 3-bit indices.
  uint8_t alpha[16] = {255, 255, 255, 255, 255, 255, 255, 255,
                       255, 255, 255, 255, 255, 255, 255, 255};
  uint64_t aIndices = 0;
  if (mode == 2) {  // DXT3: 4-bit alpha per pixel
    // Each byte holds two pixels: low nibble first pixel, high nibble second.
    for (int row = 0; row < 4; ++row) {
      for (int i = 0; i < 2; ++i) {
        alpha[row * 4 + i * 2 + 0] = static_cast<uint8_t>((s[row * 2 + i] & 0x0F) * 17);
        alpha[row * 4 + i * 2 + 1] = static_cast<uint8_t>((s[row * 2 + i] >> 4) * 17);
      }
    }
    cd = s + 8;
  } else if (mode == 3) {  // DXT5: interpolated alpha
    const uint8_t a0 = s[0], a1 = s[1];
    alpha[0] = a0; alpha[1] = a1;
    if (a0 > a1) {
      for (int i = 0; i < 6; ++i)
        alpha[2 + i] = static_cast<uint8_t>(((6 - i) * a0 + (1 + i) * a1) / 7);
    } else {
      for (int i = 0; i < 4; ++i)
        alpha[2 + i] = static_cast<uint8_t>(((4 - i) * a0 + (1 + i) * a1) / 5);
      alpha[6] = 0; alpha[7] = 255;
    }
    for (int b = 0; b < 6; ++b) aIndices |= static_cast<uint64_t>(s[2 + b]) << (b * 8);
    cd = s + 8;
  }

  const uint16_t c0 = static_cast<uint16_t>(cd[0] | (cd[1] << 8));
  const uint16_t c1 = static_cast<uint16_t>(cd[2] | (cd[3] << 8));
  const uint32_t idx = static_cast<uint32_t>(cd[4]) | (static_cast<uint32_t>(cd[5]) << 8) |
                       (static_cast<uint32_t>(cd[6]) << 16) | (static_cast<uint32_t>(cd[7]) << 24);
  auto unpack = [](uint16_t c, uint8_t& r, uint8_t& g, uint8_t& b) {
    uint32_t r5 = (c >> 11) & 0x1F, g6 = (c >> 5) & 0x3F, b5 = c & 0x1F;
    r = static_cast<uint8_t>((r5 * 255 + 15) / 31);
    g = static_cast<uint8_t>((g6 * 255 + 31) / 63);
    b = static_cast<uint8_t>((b5 * 255 + 15) / 31);
  };
  uint8_t r0, g0, b0, r1, g1, b1;
  unpack(c0, r0, g0, b0);
  unpack(c1, r1, g1, b1);
  const bool fourColor = (c0 > c1) || mode >= 2;
  uint8_t cr[4], cg[4], cb[4];
  cr[0] = r0; cg[0] = g0; cb[0] = b0;
  cr[1] = r1; cg[1] = g1; cb[1] = b1;
  if (fourColor) {
    cr[2] = static_cast<uint8_t>((2 * r0 + r1) / 3);
    cg[2] = static_cast<uint8_t>((2 * g0 + g1) / 3);
    cb[2] = static_cast<uint8_t>((2 * b0 + b1) / 3);
    cr[3] = static_cast<uint8_t>((r0 + 2 * r1) / 3);
    cg[3] = static_cast<uint8_t>((g0 + 2 * g1) / 3);
    cb[3] = static_cast<uint8_t>((b0 + 2 * b1) / 3);
  } else {
    cr[2] = static_cast<uint8_t>((r0 + r1) / 2);
    cg[2] = static_cast<uint8_t>((g0 + g1) / 2);
    cb[2] = static_cast<uint8_t>((b0 + b1) / 2);
    cr[3] = cg[3] = cb[3] = 0;
  }
  for (uint32_t y = 0; y < bh; ++y) {
    for (uint32_t x = 0; x < bw; ++x) {
      const uint32_t p = y * 4u + x;
      const uint32_t ci = (idx >> (p * 2u)) & 3u;
      // DXT3 alpha is per-pixel (index p); DXT5 uses the 3-bit alpha index;
      // DXT1 is opaque except the 3-color transparent-black case.
      const uint8_t ai = (mode == 3) ? alpha[(aIndices >> (p * 3u)) & 7u]
                         : (mode == 2) ? alpha[p]
                         : ((mode == 1 && !fourColor && ci == 3) ? 0 : 255);
      uint8_t* d = dst + (y * stride + x * 4u);
      d[0] = cr[ci]; d[1] = cg[ci]; d[2] = cb[ci]; d[3] = ai;
    }
  }
}



// CPU BC4 single-channel block decoder (used for BC4/DXT5A -> R8 and BC5/DXN -> RG8 on Mali).
static void DecodeBc4Channel(const uint8_t* s, uint8_t* dst, uint32_t bw, uint32_t bh,
                             uint32_t stride, uint32_t pixelStep) {
  const uint8_t a0 = s[0], a1 = s[1];
  uint8_t lut[8];
  lut[0] = a0;
  lut[1] = a1;
  if (a0 > a1) {
    for (int i = 0; i < 6; ++i) {
      lut[2 + i] = static_cast<uint8_t>(((6 - i) * a0 + (1 + i) * a1 + 3) / 7);
    }
  } else {
    for (int i = 0; i < 4; ++i) {
      lut[2 + i] = static_cast<uint8_t>(((4 - i) * a0 + (1 + i) * a1 + 2) / 5);
    }
    lut[6] = 0;
    lut[7] = 255;
  }
  uint64_t indices = 0;
  for (int b = 0; b < 6; ++b) {
    indices |= static_cast<uint64_t>(s[2 + b]) << (b * 8);
  }
  for (uint32_t y = 0; y < bh; ++y) {
    uint8_t* row = dst + static_cast<size_t>(y) * stride;
    for (uint32_t x = 0; x < bw; ++x) {
      const uint32_t p = y * 4u + x;
      row[x * pixelStep] = lut[(indices >> (p * 3u)) & 7u];
    }
  }
}

size_t LinearizeLevel(const uint8_t* src, size_t maxBytes, const GlTexFmt& fmt, uint32_t endian,
                      uint32_t width, uint32_t height, uint32_t pitchTexels, bool tiled,
                      uint32_t x0, uint32_t y0, std::vector<uint8_t>& out) {
  if (fmt.compressed) {
    const uint32_t bw = (width + 3u) / 4u;
    const uint32_t bh = (height + 3u) / 4u;
    if (fmt.dxtMode) {
      const uint32_t outBpp = (fmt.dxtMode == 4u) ? 1u : (fmt.dxtMode == 5u) ? 2u : 4u;
      const uint32_t outStride = width * outBpp;
      out.resize(static_cast<size_t>(outStride) * height);
      std::memset(out.data(), 0, out.size());
      const uint32_t pb = std::max(pitchTexels / 4u, 1u);
      const uint32_t pa = (pb + 31u) & ~31u;
      const uint32_t bpbLog2 = fmt.blockBytes == 8u ? 3u : 4u;
      // PackedBaseOffset() returns an offset in *texels*, but here we index
      // compressed 4x4 blocks — divide by 4 (as the non-DXT path does).
      const uint32_t bx0 = x0 / 4u;
      const uint32_t by0 = y0 / 4u;
      for (uint32_t by = 0; by < bh; ++by) {
        for (uint32_t bx = 0; bx < bw; ++bx) {
          size_t off = tiled ? TiledOffset2D(bx + bx0, by + by0, pa, bpbLog2)
                             : (static_cast<size_t>(by + by0) * pb + bx + bx0) * fmt.blockBytes;
          if (off + fmt.blockBytes > maxBytes) continue;
          const uint32_t cw = std::min(4u, width - bx * 4u);
          const uint32_t ch = std::min(4u, height - by * 4u);
          uint8_t block[16];
          // Match the working D3D11 path: Xenos DXT/BC4/BC5 blocks are ALWAYS stored
          // 16-bit byte-swapped regardless of the declared texture endian.
          Swap16Bytes8(block, src + off);
          if (fmt.blockBytes == 16u) Swap16Bytes8(block + 8, src + off + 8);
          uint8_t* dstPx =
              out.data() + static_cast<size_t>(by * 4u) * outStride + bx * 4u * outBpp;
          if (fmt.dxtMode == 4u) {
            DecodeBc4Channel(block, dstPx, cw, ch, outStride, 1u);
          } else if (fmt.dxtMode == 5u) {
            DecodeBc4Channel(block, dstPx, cw, ch, outStride, 2u);
            DecodeBc4Channel(block + 8, dstPx + 1, cw, ch, outStride, 2u);
          } else {
            DecodeDxtBlock(block, fmt.dxtMode, dstPx, cw, ch, outStride);
          }
        }
      }
      return out.size();
    }
    const uint32_t pitchBlocks = std::max(pitchTexels / 4u, 1u);
    const uint32_t pitchAligned = (pitchBlocks + 31u) & ~31u;
    const uint32_t bpbLog2 = fmt.blockBytes == 8u ? 3u : 4u;
    const uint32_t bx0 = x0 / 4u;
    const uint32_t by0 = y0 / 4u;
    const uint32_t rowBytes = bw * fmt.blockBytes;
    const size_t totalBytes = static_cast<size_t>(rowBytes) * bh;
    out.resize(totalBytes);
    uint8_t* dst = out.data();
    if (!tiled) {
      for (uint32_t by = 0; by < bh; ++by) {
        const size_t rowSrcOff = static_cast<size_t>((by + by0) * pitchBlocks + bx0) * fmt.blockBytes;
        uint8_t* rowDst = dst + static_cast<size_t>(by) * rowBytes;
        for (uint32_t bx = 0; bx < bw; ++bx) {
          const size_t off = rowSrcOff + static_cast<size_t>(bx) * fmt.blockBytes;
          uint8_t* d = rowDst + static_cast<size_t>(bx) * fmt.blockBytes;
          if (off + fmt.blockBytes > maxBytes) {
            std::memset(d, 0, fmt.blockBytes);
            continue;
          }
          const uint8_t* s = src + off;
          // Match the working D3D11 path: Xenos DXT/BC4/BC5 blocks are ALWAYS stored
          // 16-bit byte-swapped regardless of the declared texture endian.
          Swap16Bytes8(d, s);
          if (fmt.blockBytes == 16u) Swap16Bytes8(d + 8, s + 8);
        }
      }
      return totalBytes;
    }
    for (uint32_t by = 0; by < bh; ++by) {
      uint8_t* rowDst = dst + static_cast<size_t>(by) * rowBytes;
      for (uint32_t bx = 0; bx < bw; ++bx) {
        const size_t off = TiledOffset2D(bx + bx0, by + by0, pitchAligned, bpbLog2);
        uint8_t* d = rowDst + static_cast<size_t>(bx) * fmt.blockBytes;
        if (off + fmt.blockBytes > maxBytes) {
          std::memset(d, 0, fmt.blockBytes);
          continue;
        }
        const uint8_t* s = src + off;
        // Match the working D3D11 path: Xenos DXT/BC4/BC5 blocks are ALWAYS stored
        // 16-bit byte-swapped regardless of the declared texture endian.
        Swap16Bytes8(d, s);
        if (fmt.blockBytes == 16u) Swap16Bytes8(d + 8, s + 8);
      }
    }
    return totalBytes;
  }

  const bool expand32 = fmt.expand565 || fmt.expand4444 || fmt.expand1555;
  const uint32_t outBpp = expand32 ? 4u : (fmt.expand16ToFloat ? fmt.blockBytes * 2u : fmt.blockBytes);
  const uint32_t rowBytes = width * outBpp;
  const size_t totalBytes = static_cast<size_t>(rowBytes) * height;
  out.resize(totalBytes);
  uint8_t* dst = out.data();
  const uint32_t pitchAligned = (std::max(pitchTexels, 1u) + 31u) & ~31u;
  uint32_t bppLog2 = 0;
  if (fmt.blockBytes == 2u) bppLog2 = 1u;
  else if (fmt.blockBytes == 4u) bppLog2 = 2u;
  else if (fmt.blockBytes == 8u) bppLog2 = 3u;
  else if (fmt.blockBytes == 16u) bppLog2 = 4u;

  // Fast path: untiled, non-expanded, no-endian-swap (e.g. 1280x720 Bink video Y/Cr/Cb planes).
  // Uses row memcpy instead of a 921,600-iteration per-pixel scalar loop!
  if (!tiled && !expand32 && !fmt.expand16ToFloat && (fmt.blockBytes == 1u || endian == 0u)) {
    const size_t srcStride = static_cast<size_t>(pitchTexels) * fmt.blockBytes;
    const size_t srcXOff = static_cast<size_t>(x0) * fmt.blockBytes;
    for (uint32_t y = 0; y < height; ++y) {
      const size_t rowSrcOff = static_cast<size_t>(y + y0) * srcStride + srcXOff;
      uint8_t* rowDst = dst + static_cast<size_t>(y) * rowBytes;
      if (rowSrcOff + rowBytes <= maxBytes) {
        std::memcpy(rowDst, src + rowSrcOff, rowBytes);
      } else if (rowSrcOff < maxBytes) {
        const size_t avail = maxBytes - rowSrcOff;
        std::memcpy(rowDst, src + rowSrcOff, avail);
        std::memset(rowDst + avail, 0, rowBytes - avail);
      } else {
        std::memset(rowDst, 0, rowBytes);
      }
    }
    return totalBytes;
  }

  for (uint32_t y = 0; y < height; ++y) {
    uint8_t* rowDst = dst + static_cast<size_t>(y) * rowBytes;
    for (uint32_t x = 0; x < width; ++x) {
      const size_t off = tiled
                             ? TiledOffset2D(x + x0, y + y0, pitchAligned, bppLog2)
                             : static_cast<size_t>((y + y0) * pitchTexels + (x + x0)) * fmt.blockBytes;
      uint8_t* d = rowDst + static_cast<size_t>(x) * outBpp;
      if (off + fmt.blockBytes > maxBytes) {
        std::memset(d, 0, outBpp);
        continue;
      }
      const uint8_t* s = src + off;
      if (expand32) {
        uint16_t raw = 0;
        std::memcpy(&raw, s, 2);
        if (endian == 1u || endian == 2u) raw = ByteSwap16(raw);
        uint8_t rgba[4] = {0, 0, 0, 255};
        if (fmt.expand565) {
          rgba[0] = static_cast<uint8_t>((((raw >> 11) & 0x1Fu) * 255u + 15u) / 31u);
          rgba[1] = static_cast<uint8_t>((((raw >> 5) & 0x3Fu) * 255u + 31u) / 63u);
          rgba[2] = static_cast<uint8_t>(((raw & 0x1Fu) * 255u + 15u) / 31u);
        } else if (fmt.expand4444) {
          rgba[0] = static_cast<uint8_t>(((raw >> 8) & 0xFu) * 17u);
          rgba[1] = static_cast<uint8_t>(((raw >> 4) & 0xFu) * 17u);
          rgba[2] = static_cast<uint8_t>((raw & 0xFu) * 17u);
          rgba[3] = static_cast<uint8_t>(((raw >> 12) & 0xFu) * 17u);
        } else if (fmt.expand1555) {
          rgba[0] = static_cast<uint8_t>((((raw >> 10) & 0x1Fu) * 255u + 15u) / 31u);
          rgba[1] = static_cast<uint8_t>((((raw >> 5) & 0x1Fu) * 255u + 15u) / 31u);
          rgba[2] = static_cast<uint8_t>(((raw & 0x1Fu) * 255u + 15u) / 31u);
          rgba[3] = (raw & 0x8000u) ? 255u : 0u;
        }
        std::memcpy(d, rgba, 4);
      } else if (fmt.expand16ToFloat) {
        const uint32_t comps = fmt.blockBytes / 2u;
        for (uint32_t c = 0; c < comps; ++c) {
          uint16_t raw = 0;
          std::memcpy(&raw, s + c * 2u, 2);
          if (endian == 1u || endian == 2u) raw = ByteSwap16(raw);
          const float f = static_cast<float>(raw) / 65535.0f;
          std::memcpy(d + c * 4u, &f, 4);
        }
      } else if (fmt.blockBytes == 1u) {
        *d = *s;
      } else if (fmt.blockBytes == 2u) {
        uint16_t raw = 0;
        std::memcpy(&raw, s, 2);
        if (endian == 1u || endian == 2u) raw = ByteSwap16(raw);
        std::memcpy(d, &raw, 2);
      } else {
        const uint32_t words = fmt.blockBytes / 4u;
        for (uint32_t w = 0; w < words; ++w) {
          uint32_t val = 0;
          std::memcpy(&val, s + w * 4u, 4);
          val = ApplyEndian32(val, endian);
          std::memcpy(d + w * 4u, &val, 4);
        }
      }
    }
  }
  return totalBytes;
}

GLenum WrapMode(uint32_t clamp) {
  switch (clamp) {
    case 0: return GL_REPEAT;
    case 1: return GL_MIRRORED_REPEAT;
    case 2: return GL_CLAMP_TO_EDGE;
    case 3: return kGlMirrorClampToEdge;
    case 4: return GL_CLAMP_TO_EDGE;
    case 5: return kGlMirrorClampToEdge;
    default: return kGlClampToBorder;
  }
}

}  // namespace

GLenum Gles3Resources::GlColorFormat(uint32_t format, uint32_t& bytesPerSample) {
  bytesPerSample = 4;
  switch (format) {
    case 0:
    case 1: return GL_RGBA8;
    case 2:
    case 10: return GL_RGB10_A2;
    case 3:
    case 12: return GL_RGBA16F;
    case 4:
    case 6: return GL_RG16F;
    case 5:
    case 7:
      bytesPerSample = 8;
      return GL_RGBA16F;
    case 14: return GL_R32F;
    case 15:
      bytesPerSample = 8;
      return GL_RG32F;
    default: return GL_RGBA8;
  }
}

void Gles3Resources::Initialize(rex::IPhysicalMemory* memory, rex::IPhysicalWriteWatch* watch) {
  Shutdown();
  memory_ = memory;
  watch_ = watch;
  physBase_ = nullptr;
  physSize_ = 0;
  if (memory_) {
    if (auto span = memory_->GetReadOnlyPhysicalSpan({0, 512u << 20})) {
      physBase_ = reinterpret_cast<const uint8_t*>(span->data());
      physSize_ = span->size();
    }
  }
  pageSeq_ = std::make_unique<std::atomic<uint32_t>[]>(kPhysPages);
  chunkSeq_ = std::make_unique<std::atomic<uint32_t>[]>(kPhysChunks);
  writeSeq_.store(1u, std::memory_order_release);
  if (watch_) {
    watchGuard_ = watch_->AddWriteListener(*this);
  }

  const char* exts = reinterpret_cast<const char*>(glGetString(GL_EXTENSIONS));
  hasS3tc_ = HasExtension(exts, "GL_EXT_texture_compression_s3tc");
  hasS3tcSrgb_ = HasExtension(exts, "GL_EXT_texture_compression_s3tc_srgb");
  hasRgtc_ = HasExtension(exts, "GL_EXT_texture_compression_rgtc");
  hasNorm16_ = HasExtension(exts, "GL_EXT_texture_norm16");
  hasBorderClamp_ = HasExtension(exts, "GL_EXT_texture_border_clamp");
  hasMirrorClamp_ = HasExtension(exts, "GL_EXT_texture_mirror_clamp_to_edge");
  hasFloatLinear_ = HasExtension(exts, "GL_OES_texture_float_linear");
  if (HasExtension(exts, "GL_EXT_texture_filter_anisotropic")) {
    glGetFloatv(kGlMaxTextureMaxAnisotropy, &maxDeviceAniso_);
  } else {
    maxDeviceAniso_ = 1.0f;
  }

  // Fallback 1x1 white 2D and Cube textures.
  const uint32_t white = 0xFFFFFFFFu;
  glGenTextures(1, &whiteTex2D_);
  glBindTexture(GL_TEXTURE_2D, whiteTex2D_);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1);
  glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &white);

  glGenTextures(1, &whiteTexCube_);
  glBindTexture(GL_TEXTURE_CUBE_MAP, whiteTexCube_);
  glTexStorage2D(GL_TEXTURE_CUBE_MAP, 1, GL_RGBA8, 1, 1);
  for (int face = 0; face < 6; ++face) {
    glTexSubImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, 0, 0, 0, 1, 1, GL_RGBA,
                    GL_UNSIGNED_BYTE, &white);
  }
  glBindTexture(GL_TEXTURE_2D, 0);
  glBindTexture(GL_TEXTURE_CUBE_MAP, 0);

  glGenSamplers(1, &linearClampSampler_);
  glSamplerParameteri(linearClampSampler_, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glSamplerParameteri(linearClampSampler_, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glSamplerParameteri(linearClampSampler_, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glSamplerParameteri(linearClampSampler_, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

  glGenSamplers(1, &nearestClampSampler_);
  glSamplerParameteri(nearestClampSampler_, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glSamplerParameteri(nearestClampSampler_, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glSamplerParameteri(nearestClampSampler_, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glSamplerParameteri(nearestClampSampler_, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

  glGenTextures(1, &gammaTex_);
  glBindTexture(GL_TEXTURE_2D, gammaTex_);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA16F, 256, 1);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glBindTexture(GL_TEXTURE_2D, 0);
  glGenFramebuffers(1, &clearFbo_);

  GLint ssboAlign = 64;
  glGetIntegerv(GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &ssboAlign);
  ssboAlign_ = std::max<size_t>(static_cast<size_t>(ssboAlign), 16u);
  using BufferStorageExtFn = void (*)(GLenum target, GLsizeiptr size, const void* data,
                                      GLbitfield flags);
  auto glBufferStorageExt =
      reinterpret_cast<BufferStorageExtFn>(eglGetProcAddress("glBufferStorageEXT"));
  if (glBufferStorageExt && HasExtension(exts, "GL_EXT_buffer_storage")) {
    size_t ringBytes = 32u * 1024u * 1024u;
    if (useVertexTextureBuffers_) {
      GLint maxTboTexels = 0;
      glGetIntegerv(GL_MAX_TEXTURE_BUFFER_SIZE, &maxTboTexels);
      if (maxTboTexels > 0) {
        const size_t maxBytes = (static_cast<size_t>(maxTboTexels) * 4u) & ~4095u;
        ringBytes = std::min(ringBytes, maxBytes);
      }
      ssboAlign_ = 16u;  // 4-word aligned texel offsets for R32UI TBO
    }
    vbRingSize_ = ringBytes;
    const GLenum ringTarget =
        useVertexTextureBuffers_ ? GL_TEXTURE_BUFFER : GL_SHADER_STORAGE_BUFFER;
    constexpr GLbitfield kPersist = GL_MAP_WRITE_BIT | 0x0040u | 0x0080u;
    glGenBuffers(1, &vbRing_);
    glBindBuffer(ringTarget, vbRing_);
    glBufferStorageExt(ringTarget, static_cast<GLsizeiptr>(vbRingSize_), nullptr, kPersist);
    vbRingPtr_ = static_cast<uint8_t*>(
        glMapBufferRange(ringTarget, 0, static_cast<GLsizeiptr>(vbRingSize_), kPersist));
    glBindBuffer(ringTarget, 0);
    if (!vbRingPtr_) {
      glDeleteBuffers(1, &vbRing_);
      vbRing_ = 0;
    } else if (useVertexTextureBuffers_) {
      glGenTextures(1, &vbRingTbo_);
      glActiveTexture(GL_TEXTURE31);
      glBindTexture(GL_TEXTURE_BUFFER, vbRingTbo_);
      glTexBuffer(GL_TEXTURE_BUFFER, GL_R32UI, vbRing_);
      glBindTexture(GL_TEXTURE_BUFFER, 0);
    }
  }
  vbRingOffset_ = 0;
  vbHalf_ = 0;

  GLESLOG("Gles3Resources initialized (s3tc=%d s3tcSrgb=%d rgtc=%d norm16=%d maxAniso=%.1f vbRing=%d vbRingTbo=%u sz=%zuMB)",
          hasS3tc_, hasS3tcSrgb_, hasRgtc_, hasNorm16_, maxDeviceAniso_, vbRingPtr_ ? 1 : 0, vbRingTbo_,
          vbRingSize_ >> 20);
}

void Gles3Resources::DestroyScaledTargets() {
  ClearTargetL1();
  for (auto& [k, ct] : colorTargets_) {
    if (ct.tex) glDeleteTextures(1, &ct.tex);
  }
  colorTargets_.clear();
  for (auto& [k, dt] : depthTargets_) {
    if (dt.tex) glDeleteTextures(1, &dt.tex);
  }
  depthTargets_.clear();
  for (auto& [k, r] : resolved_) {
    if (r.tex) glDeleteTextures(1, &r.tex);
  }
  resolved_.clear();
  resolvedBloomMask_ = 0;
  resolvedDepthCount_ = 0;
  lastFrontbuffer_ = nullptr;
}

void Gles3Resources::RebuildResolvedDepthList() {
  resolvedBloomMask_ = 0;
  resolvedDepthCount_ = 0;
  for (const auto& [addr, r] : resolved_) {
    resolvedBloomMask_ |= ResolvedBloomBits(addr);
    if (r.isDepth && r.tex && resolvedDepthCount_ < 16u) {
      resolvedDepthAddrs_[resolvedDepthCount_++] = addr;
    }
  }
}

void Gles3Resources::ClearColorTextureZero(GLuint tex) {
  if (!tex || !clearFbo_) return;
  GLint prevFbo = 0;
  glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevFbo);
  GLboolean prevScissor = glIsEnabled(GL_SCISSOR_TEST);
  GLboolean prevMask[4] = {GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE};
  glGetBooleanv(GL_COLOR_WRITEMASK, prevMask);
  if (prevScissor) glDisable(GL_SCISSOR_TEST);
  glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, clearFbo_);
  glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
  const GLenum db = GL_COLOR_ATTACHMENT0;
  glDrawBuffers(1, &db);
  const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  glClearBufferfv(GL_COLOR, 0, zero);
  glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, static_cast<GLuint>(prevFbo));
  glColorMaski(0, prevMask[0], prevMask[1], prevMask[2], prevMask[3]);
  if (prevScissor) glEnable(GL_SCISSOR_TEST);
}

void Gles3Resources::ClearDepthTextureOne(GLuint tex) {
  if (!tex || !clearFbo_) return;
  GLint prevFbo = 0;
  glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevFbo);
  GLboolean prevScissor = glIsEnabled(GL_SCISSOR_TEST);
  GLboolean prevDepthMask = GL_TRUE;
  glGetBooleanv(GL_DEPTH_WRITEMASK, &prevDepthMask);
  GLint prevStencilMask = 0xFF;
  glGetIntegerv(GL_STENCIL_WRITEMASK, &prevStencilMask);
  if (prevScissor) glDisable(GL_SCISSOR_TEST);
  glDepthMask(GL_TRUE);
  glStencilMask(0xFFu);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, clearFbo_);
  glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
  glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, tex, 0);
  const GLenum db = GL_NONE;
  glDrawBuffers(1, &db);
  glClearBufferfi(GL_DEPTH_STENCIL, 0, 1.0f, 0);
  glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, 0, 0);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, static_cast<GLuint>(prevFbo));
  glDepthMask(prevDepthMask);
  glStencilMask(static_cast<GLuint>(prevStencilMask));
  if (prevScissor) glEnable(GL_SCISSOR_TEST);
}

void Gles3Resources::Shutdown() {
  DestroyScaledTargets();
  ClearTexL1();
  ClearSamplerL1();
  for (auto& [k, t] : textures_) {
    if (t.tex) glDeleteTextures(1, &t.tex);
  }
  textures_.clear();
  ClearVbL1();
  ClearIbL1();
  for (auto& [k, vb] : vertexBuffers_) {
    DeleteVertexBufferGl(vb);
  }
  vertexBuffers_.clear();
  for (const auto& r : retiredTbos_) {
    if (r.tbo) glDeleteTextures(1, &r.tbo);
    if (r.buf) glDeleteBuffers(1, &r.buf);
  }
  retiredTbos_.clear();
  for (auto& [sz, vec] : freeTboPool_) {
    for (const auto& p : vec) {
      if (p.tbo) glDeleteTextures(1, &p.tbo);
      if (p.buf) glDeleteBuffers(1, &p.buf);
    }
  }
  freeTboPool_.clear();
  freeTboPoolCount_ = 0;
  for (auto& [k, ib] : indexBuffers_) {
    if (ib.ebo) glDeleteBuffers(1, &ib.ebo);
  }
  indexBuffers_.clear();
  for (auto& [k, s] : samplers_) {
    if (s) glDeleteSamplers(1, &s);
  }
  samplers_.clear();
  classRows_.clear();

  if (whiteTex2D_) { glDeleteTextures(1, &whiteTex2D_); whiteTex2D_ = 0; }
  if (whiteTexCube_) { glDeleteTextures(1, &whiteTexCube_); whiteTexCube_ = 0; }
  if (linearClampSampler_) { glDeleteSamplers(1, &linearClampSampler_); linearClampSampler_ = 0; }
  if (nearestClampSampler_) { glDeleteSamplers(1, &nearestClampSampler_); nearestClampSampler_ = 0; }
  if (gammaTex_) { glDeleteTextures(1, &gammaTex_); gammaTex_ = 0; }
  if (clearFbo_) { glDeleteFramebuffers(1, &clearFbo_); clearFbo_ = 0; }
  for (int i = 0; i < 2; ++i) {
    if (vbHalfFence_[i]) { glDeleteSync(vbHalfFence_[i]); vbHalfFence_[i] = nullptr; }
  }
  if (vbRingTbo_) { glDeleteTextures(1, &vbRingTbo_); vbRingTbo_ = 0; }
  if (vbRing_) {
    if (vbRingPtr_) {
      const GLenum ringTarget =
          useVertexTextureBuffers_ ? GL_TEXTURE_BUFFER : GL_SHADER_STORAGE_BUFFER;
      glBindBuffer(ringTarget, vbRing_);
      glUnmapBuffer(ringTarget);
      glBindBuffer(ringTarget, 0);
      vbRingPtr_ = nullptr;
    }
    glDeleteBuffers(1, &vbRing_);
    vbRing_ = 0;
  }
  vbRingOffset_ = 0;
  vbHalf_ = 0;
  gammaValid_ = false;
  gammaVersion_ = 0;
  watchGuard_ = rex::ScopeGuard();
  pageSeq_.reset();
  chunkSeq_.reset();
  memory_ = nullptr;
  watch_ = nullptr;
  physBase_ = nullptr;
  physSize_ = 0;
}

rex::PhysicalRange Gles3Resources::OnPhysicalWrite(rex::PhysicalRange range, bool /*exact*/) {
  const uint32_t seq = writeSeq_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
  if (pageSeq_ && chunkSeq_ && range.length > 0 && range.address < (512u << 20)) {
    const uint32_t start = range.address;
    const uint32_t end =
        std::min<uint32_t>(start + std::min<uint32_t>(range.length, (512u << 20) - start),
                           512u << 20);
    if (end > start) {
      const uint32_t p0 = start >> 12;
      const uint32_t p1 = (end - 1u) >> 12;
      for (uint32_t p = p0; p <= p1 && p < kPhysPages; ++p) {
        uint32_t prev = pageSeq_[p].load(std::memory_order_relaxed);
        while (seq > prev && !pageSeq_[p].compare_exchange_weak(prev, seq, std::memory_order_release,
                                                                 std::memory_order_relaxed)) {
        }
      }
      const uint32_t c0 = start >> 16;
      const uint32_t c1 = (end - 1u) >> 16;
      for (uint32_t c = c0; c <= c1 && c < kPhysChunks; ++c) {
        uint32_t prev = chunkSeq_[c].load(std::memory_order_relaxed);
        while (seq > prev && !chunkSeq_[c].compare_exchange_weak(prev, seq, std::memory_order_release,
                                                                 std::memory_order_relaxed)) {
        }
      }
    }
  }
  return range;
}

bool Gles3Resources::RangeDirtiedSince(uint32_t start, uint32_t end, uint32_t afterSeq) const {
  if (!pageSeq_ || !chunkSeq_ || end <= start || start >= (512u << 20)) return false;
  const uint32_t clampedEnd = std::min<uint32_t>(end, 512u << 20);
  const uint32_t c0 = start >> 16;
  const uint32_t c1 = (clampedEnd - 1u) >> 16;
  for (uint32_t c = c0; c <= c1; ++c) {
    if (chunkSeq_[c].load(std::memory_order_relaxed) <= afterSeq) continue;
    const uint32_t p0 = std::max(start, c << 16) >> 12;
    const uint32_t p1 = (std::min(clampedEnd, (c + 1u) << 16) - 1u) >> 12;
    for (uint32_t p = p0; p <= p1; ++p) {
      if (pageSeq_[p].load(std::memory_order_relaxed) > afterSeq) return true;
    }
  }
  return false;
}

bool Gles3Resources::NeedsRefresh(uint32_t physStart, uint32_t physEnd, uint32_t& uploadSeq,
                                  uint64_t prevUsedFrame, uint64_t volatileUntilFrame,
                                  bool& watchArmed, bool& watchHitOut, uint32_t curWriteSeq) const {
  const uint32_t curSeq =
      (curWriteSeq != 0u) ? curWriteSeq : writeSeq_.load(std::memory_order_acquire);
  if (uploadSeq == curSeq && watchArmed) {
    watchHitOut = false;
    return false;
  }
  watchHitOut = (uploadSeq != curSeq) && RangeDirtiedSince(physStart, physEnd, uploadSeq);
  if (watchHitOut) {
    watchArmed = false;
    uploadSeq = curSeq;
    return true;
  }
  uploadSeq = curSeq;
  if (!watchArmed) {
    return (frame_ <= volatileUntilFrame) || (prevUsedFrame != frame_);
  }
  return false;
}

void Gles3Resources::FinishRefresh(uint32_t addr, uint32_t size, bool changed, bool watchHit,
                                   uint64_t prevUsedFrame, uint32_t& rewriteStreak,
                                   uint64_t& volatileUntilFrame, bool& watchArmed) {
  if (!changed) {
    if (watchHit || (!watchArmed && frame_ >= volatileUntilFrame && prevUsedFrame != frame_)) {
      rewriteStreak = 0;
      ArmWatch(addr, size);
      watchArmed = true;
    }
    return;
  }
  if (rewriteStreak < 100u) ++rewriteStreak;
  if (rewriteStreak >= 3u) {
    volatileUntilFrame = frame_ + 60u;
    watchArmed = false;
  } else {
    ArmWatch(addr, size);
    watchArmed = true;
  }
}

bool Gles3Resources::CheckRangeClean(uint32_t physAddr, uint32_t bytes, uint32_t& lastSeq,
                                     bool& watchArmed) {
  if (!watch_) return false;
  const uint32_t phys = physAddr & kPhysicalMask;
  const uint32_t curSeq = writeSeq_.load(std::memory_order_acquire);
  if (watchArmed) {
    if (lastSeq == curSeq) return true;
    if (!RangeDirtiedSince(phys, phys + bytes, lastSeq)) {
      lastSeq = curSeq;
      return true;
    }
    watchArmed = false;
  }
  ArmWatch(phys, bytes);
  watchArmed = true;
  lastSeq = writeSeq_.load(std::memory_order_acquire);
  return false;
}

void Gles3Resources::ArmWatch(uint32_t start, uint32_t size) {
  if (watch_ && size > 0) {
    watch_->WatchPhysicalWrites({start & kPhysicalMask, size});
  }
}

const uint8_t* Gles3Resources::PhysicalPtr(uint32_t physAddr, size_t size) const {
  const uint32_t addr = physAddr & kPhysicalMask;
  if (!physBase_ || static_cast<size_t>(addr) + size > physSize_) return nullptr;
  return physBase_ + addr;
}

void Gles3Resources::RequestScale(float scale) {
  requestedScale_ = std::clamp(scale, 0.25f, 4.0f);
}

void Gles3Resources::SetAnisotropy(uint32_t aniso) {
  const uint32_t clamped = std::clamp(aniso, 1u, 16u);
  if (clamped == anisotropy_) return;
  anisotropy_ = clamped;
  for (auto& [k, s] : samplers_) {
    if (s) glDeleteSamplers(1, &s);
  }
  samplers_.clear();
  ClearSamplerL1();
}

bool Gles3Resources::BeginFrame(uint64_t frame) {
  frame_ = frame;
  // Periodically evict stale one-shot ring vertex buffers & unused textures so we never accumulate
  // thousands of Adreno kgsl mmap VMAs (Linux vm.max_map_count = 65530).
  if (useVertexTextureBuffers_) {
    // Move retired buffers that are 6+ full frames old into freeTboPool_ (100% GPU-idle).
    if (!retiredTbos_.empty()) {
      size_t writeIdx = 0;
      for (size_t i = 0; i < retiredTbos_.size(); ++i) {
        const RetiredTbo& r = retiredTbos_[i];
        if (frame_ >= r.retiredFrame + 6u) {
          if (r.size > 0 && r.size <= 262144u && freeTboPoolCount_ < 2048u) {
            freeTboPool_[r.size].push_back(TboPair{r.buf, r.tbo});
            ++freeTboPoolCount_;
          } else {
            if (r.tbo) glDeleteTextures(1, &r.tbo);
            if (r.buf) glDeleteBuffers(1, &r.buf);
          }
        } else {
          retiredTbos_[writeIdx++] = r;
        }
      }
      retiredTbos_.resize(writeIdx);
    }
    if ((frame_ & 7u) == 0u && vertexBuffers_.size() > 512u) {
      // Reclaim 16+ frame-old small sliding ring VBs into freeTboPool_ every 8th frame.
      bool erasedAny = false;
      for (auto it = vertexBuffers_.begin(); it != vertexBuffers_.end();) {
        const uint64_t ageLimit = (it->second.bytes <= 65536u) ? 16u : 300u;
        if (frame_ > it->second.lastFrame + ageLimit) {
          RecycleVertexBufferGl(it->second, true);
          it = vertexBuffers_.erase(it);
          erasedAny = true;
        } else {
          ++it;
        }
      }
      if (erasedAny) ClearVbL1();
    }
  } else if ((frame_ & 15u) == 0u && vertexBuffers_.size() > 512u) {
    bool erasedAny = false;
    uint32_t ssboEvicted = 0;
    for (auto it = vertexBuffers_.begin(); it != vertexBuffers_.end();) {
      if (it->second.ssbo == 0u && frame_ > it->second.lastFrame + 2u) {
        it = vertexBuffers_.erase(it);
        erasedAny = true;
      } else if (it->second.ssbo != 0u && ssboEvicted < 8u && frame_ > it->second.lastFrame + 300u) {
        DeleteVertexBufferGl(it->second);
        it = vertexBuffers_.erase(it);
        ++ssboEvicted;
        erasedAny = true;
      } else {
        ++it;
      }
    }
    if (erasedAny) ClearVbL1();
  }
  if ((frame_ & 7u) == 0u && indexBuffers_.size() > 512u) {
    // Reclaim transient unpromoted probe entries (ebo == 0, unused for >2 frames) every 8 frames
    // so dynamic camera-sorted index draws never bloat indexBuffers_ past 4096 and cause O(N^2)
    // eviction sweeps! Also evict old unused static EBOs (>180 frames) gently.
    bool erasedAny = false;
    uint32_t eboEvicted = 0;
    for (auto it = indexBuffers_.begin(); it != indexBuffers_.end();) {
      if (it->second.ebo == 0u && frame_ > it->second.lastFrame + 2u) {
        it = indexBuffers_.erase(it);
        erasedAny = true;
      } else if (it->second.ebo != 0u && eboEvicted < 8u && frame_ > it->second.lastFrame + 180u) {
        glDeleteBuffers(1, &it->second.ebo);
        it = indexBuffers_.erase(it);
        ++eboEvicted;
        erasedAny = true;
      } else {
        ++it;
      }
    }
    if (erasedAny) ClearIbL1();
  }
  if ((frame_ & 127u) == 0u) {
    if (textures_.size() > 256u) {
      uint32_t evicted = 0;
      for (auto it = textures_.begin(); it != textures_.end() && evicted < 4u;) {
        if (frame_ > it->second.lastFrame + 900u) {
          if (it->second.tex) glDeleteTextures(1, &it->second.tex);
          it = textures_.erase(it);
          ++evicted;
        } else {
          ++it;
        }
      }
      if (evicted > 0u) ClearTexL1();
    }
    // Evict dead menu/loading-screen resolved targets not written for 300+ frames so stale
    // resolves can never shadow newly loaded level textures if guest physical memory is reused.
    bool evictedResolved = false;
    for (auto it = resolved_.begin(); it != resolved_.end();) {
      if (frame_ > it->second.lastFrame + 300u && &it->second != lastFrontbuffer_) {
        evictedResolved = true;
        if (it->second.tex) glDeleteTextures(1, &it->second.tex);
        it = resolved_.erase(it);
      } else {
        ++it;
      }
    }
    if (evictedResolved) RebuildResolvedDepthList();
  }
  if (std::fabs(requestedScale_ - scale_) > 0.01f) {
    scale_ = requestedScale_;
    DestroyScaledTargets();
    GLESLOG("live internal render scale updated -> %.3fx (no restart)", scale_);
    return true;
  }
  return false;
}

uint32_t Gles3Resources::RowsForClass(uint32_t pitch, uint32_t cls) const {
  if (pitch == 0) return 0;
  uint32_t rows = pitch >= 1024u ? 720u : (pitch <= 160u ? 128u : (pitch <= 320u ? 192u : pitch));
  const uint64_t key = (static_cast<uint64_t>(pitch) << 2) | (cls & 3u);
  if (auto it = classRows_.find(key); it != classRows_.end()) {
    rows = std::max(rows, it->second);
  }
  const uint32_t maxRows = (10u << 20) / (pitch * 4u);
  return std::min(rows, std::min(maxRows, 1440u));
}

bool Gles3Resources::EnsureRows(uint32_t surfaceInfo, uint32_t rows) {
  const uint32_t pitch = surfaceInfo & 0x3FFFu;
  if (pitch == 0 || rows == 0 || rows > 4096u) return false;
  const uint32_t defaultRows =
      pitch >= 1024u ? 720u : (pitch <= 160u ? 128u : (pitch <= 320u ? 192u : pitch));
  if (rows <= defaultRows) return false;
  const uint32_t cls = ((surfaceInfo >> 16) & 3u) != 0 ? 1u : 0u;
  rows = std::min(rows, 1440u);
  if (rows <= RowsForClass(pitch, cls)) return false;
  const uint32_t aligned = std::min((rows + 63u) & ~63u, 1440u);
  const uint64_t key = (static_cast<uint64_t>(pitch) << 2) | cls;
  auto it = classRows_.find(key);
  if (it != classRows_.end() && it->second >= aligned) return false;
  classRows_[key] = aligned;

  bool invalidated = false;
  for (auto ct = colorTargets_.begin(); ct != colorTargets_.end();) {
    if (ct->second.pitch == pitch && ((ct->second.msaa != 0 ? 1u : 0u) == cls) &&
        ct->second.rows < aligned) {
      if (ct->second.tex) glDeleteTextures(1, &ct->second.tex);
      ct = colorTargets_.erase(ct);
      invalidated = true;
    } else {
      ++ct;
    }
  }
  for (auto dt = depthTargets_.begin(); dt != depthTargets_.end();) {
    if (dt->second.pitch == pitch && ((dt->second.msaa != 0 ? 1u : 0u) == cls) &&
        dt->second.rows < aligned) {
      if (dt->second.tex) glDeleteTextures(1, &dt->second.tex);
      dt = depthTargets_.erase(dt);
      invalidated = true;
    } else {
      ++dt;
    }
  }
  if (invalidated) ClearTargetL1();
  return invalidated;
}

void Gles3Resources::TargetSize(uint32_t surfaceInfo, uint32_t /*bytesPerSample*/,
                                uint32_t& widthOut, uint32_t& heightOut, float& scaleXOut,
                                float& scaleYOut) const {
  const uint32_t pitch = std::max<uint32_t>(1u, surfaceInfo & 0x3FFFu);
  const uint32_t cls = ((surfaceInfo >> 16) & 3u) != 0 ? 1u : 0u;
  const uint32_t rows = RowsForClass(pitch, cls);
  widthOut = std::clamp<uint32_t>(static_cast<uint32_t>(std::lround(pitch * scale_)), 1u, 4096u);
  heightOut = std::clamp<uint32_t>(static_cast<uint32_t>(std::lround(rows * scale_)), 1u, 4096u);
  // Adreno 6xx/7xx UBWC / LRZ / GMEM binning hits a >2x GPU cliff when large render-target
  // dimensions are not multiples of 16 (e.g. 960x540 -> 540 % 16 == 12 ran 2.16x slower than
  // 1280x720 on Adreno 710). Align >=64px target dimensions up to multiples of 16.
  if (widthOut >= 64u) widthOut = std::min<uint32_t>((widthOut + 15u) & ~15u, 4096u);
  if (heightOut >= 64u) heightOut = std::min<uint32_t>((heightOut + 15u) & ~15u, 4096u);
  scaleXOut = static_cast<float>(widthOut) / static_cast<float>(pitch);
  scaleYOut = static_cast<float>(heightOut) / static_cast<float>(rows);
}

const Gles3Resources::ColorTarget* Gles3Resources::ColorTargetFor(uint32_t colorInfo,
                                                                  uint32_t surfaceInfo) {
  const uint32_t base = colorInfo & 0xFFFu;
  const uint32_t rawFmt = (colorInfo >> 16) & 0xFu;
  const uint32_t canonFmt =
      (rawFmt == 12u) ? 3u : (rawFmt == 10u) ? 2u : (rawFmt == 1u) ? 0u : rawFmt;
  const uint32_t pitch = surfaceInfo & 0x3FFFu;
  const uint32_t msaa = (surfaceInfo >> 16) & 3u;
  const uint32_t cls = msaa != 0 ? 1u : 0u;
  if (pitch == 0) return nullptr;

  const uint64_t key = (static_cast<uint64_t>(base) << 32) | (static_cast<uint64_t>(pitch) << 12) |
                       (static_cast<uint64_t>(canonFmt) << 4) | cls;
  if (lastColorPtr_ && lastColorKey_ == key) {
    lastColorPtr_->lastFrame = frame_;
    return lastColorPtr_;
  }
  auto it = colorTargets_.find(key);
  if (it != colorTargets_.end()) {
    it->second.lastFrame = frame_;
    lastColorKey_ = key;
    lastColorPtr_ = &it->second;
    return &it->second;
  }

  uint32_t bps = 4;
  const GLenum glFmt = GlColorFormat(canonFmt, bps);
  uint32_t w = 0, h = 0;
  float sx = 1.0f, sy = 1.0f;
  TargetSize(surfaceInfo, bps, w, h, sx, sy);

  ColorTarget ct{};
  ct.internalFormat = glFmt;
  ct.width = w;
  ct.height = h;
  ct.edramBase = base;
  ct.pitch = pitch;
  ct.rows = RowsForClass(pitch, cls);
  ct.msaa = msaa;
  ct.format = canonFmt;
  ct.lastFrame = frame_;

  glActiveTexture(GL_TEXTURE31);
  glGenTextures(1, &ct.tex);
  glBindTexture(GL_TEXTURE_2D, ct.tex);
  glTexStorage2D(GL_TEXTURE_2D, 1, glFmt, static_cast<GLsizei>(w), static_cast<GLsizei>(h));
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glBindTexture(GL_TEXTURE_2D, 0);
  ClearColorTextureZero(ct.tex);

  auto [ins, _] = colorTargets_.emplace(key, ct);
  return &ins->second;
}

const Gles3Resources::ColorTarget* Gles3Resources::PrimaryColorTargetAt(uint32_t colorInfo,
                                                                        uint32_t pitch,
                                                                        uint32_t msaa) const {
  // Only Xenos D3D9 MSAA fast-clear aliases (msaa == 2 -> half-pitch 4x alias, msaa == 1 -> 2x
  // alias) redirect to an existing non-MSAA target at the same EDRAM base. Direct msaa == 0 clears
  // always target their exact (edramBase, pitch, msaa=0) surface.
  if (msaa == 0u || pitch == 0u) return nullptr;
  const uint32_t expectedPitch = (msaa == 2u) ? (pitch * 2u) : pitch;
  const uint32_t base = colorInfo & 0xFFFu;
  const uint32_t rawFmt = (colorInfo >> 16) & 0xFu;
  const uint32_t canonFmt =
      (rawFmt == 12u) ? 3u : (rawFmt == 10u) ? 2u : (rawFmt == 1u) ? 0u : rawFmt;
  const ColorTarget* best = nullptr;
  int bestScore = -1;
  for (const auto& [k, ct] : colorTargets_) {
    if (ct.edramBase != base || !ct.tex) continue;
    if (ct.msaa != 0u || ct.pitch != expectedPitch) continue;
    const int score = (ct.format == canonFmt) ? 2 : 0;
    if (score > bestScore) {
      bestScore = score;
      best = &ct;
    }
  }
  return best;
}

const Gles3Resources::ColorTarget* Gles3Resources::LatestColorTargetAt(uint32_t colorInfo) const {
  const uint32_t base = colorInfo & 0xFFFu;
  const uint32_t rawFmt = (colorInfo >> 16) & 0xFu;
  const uint32_t canonFmt =
      (rawFmt == 12u) ? 3u : (rawFmt == 10u) ? 2u : (rawFmt == 1u) ? 0u : rawFmt;
  const ColorTarget* best = nullptr;
  for (const auto& [k, ct] : colorTargets_) {
    if (ct.edramBase != base || !ct.tex || ct.drawGen == 0) continue;
    if (!best || ct.lastFrame > best->lastFrame ||
        (ct.lastFrame == best->lastFrame &&
         ((ct.format == canonFmt) > (best->format == canonFmt) ||
          ((ct.format == canonFmt) == (best->format == canonFmt) && ct.drawGen > best->drawGen)))) {
      best = &ct;
    }
  }
  return best;
}

const Gles3Resources::DepthTarget* Gles3Resources::DepthTargetFor(uint32_t depthInfo,
                                                                  uint32_t surfaceInfo) {
  const uint32_t base = depthInfo & 0xFFFu;
  const uint32_t pitch = surfaceInfo & 0x3FFFu;
  const uint32_t msaa = (surfaceInfo >> 16) & 3u;
  const uint32_t cls = msaa != 0 ? 1u : 0u;
  if (pitch == 0) return nullptr;

  const uint64_t key = (static_cast<uint64_t>(base) << 32) | (static_cast<uint64_t>(pitch) << 12) | cls;
  if (lastDepthPtr_ && lastDepthKey_ == key) {
    lastDepthPtr_->lastFrame = frame_;
    return lastDepthPtr_;
  }
  auto it = depthTargets_.find(key);
  if (it != depthTargets_.end()) {
    it->second.lastFrame = frame_;
    lastDepthKey_ = key;
    lastDepthPtr_ = &it->second;
    return &it->second;
  }

  uint32_t w = 0, h = 0;
  float sx = 1.0f, sy = 1.0f;
  TargetSize(surfaceInfo, 4, w, h, sx, sy);

  DepthTarget dt{};
  dt.width = w;
  dt.height = h;
  dt.edramBase = base;
  dt.pitch = pitch;
  dt.rows = RowsForClass(pitch, cls);
  dt.msaa = msaa;
  dt.lastFrame = frame_;

  glActiveTexture(GL_TEXTURE31);
  glGenTextures(1, &dt.tex);
  glBindTexture(GL_TEXTURE_2D, dt.tex);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH24_STENCIL8, static_cast<GLsizei>(w),
                 static_cast<GLsizei>(h));
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_DEPTH_STENCIL_TEXTURE_MODE, GL_DEPTH_COMPONENT);
  glBindTexture(GL_TEXTURE_2D, 0);
  ClearDepthTextureOne(dt.tex);

  auto [ins, _] = depthTargets_.emplace(key, dt);
  return &ins->second;
}

const Gles3Resources::DepthTarget* Gles3Resources::PrimaryDepthTargetAt(uint32_t depthInfo,
                                                                        uint32_t pitch,
                                                                        uint32_t msaa) const {
  // Only Xenos D3D9 MSAA fast-clear aliases (msaa == 2 -> half-pitch 4x alias, e.g. p=640->1280,
  // p=280->560, p=80->160; msaa == 1 -> 2x alias) redirect to an existing non-MSAA target at the
  // same EDRAM base. Direct msaa == 0 clears must NEVER be stolen by a wider target sharing the
  // same EDRAM base (fixes missing dynamic shadow clears at ed=0x5a0/0x5b0).
  if (msaa == 0u || pitch == 0u) return nullptr;
  const uint32_t expectedPitch = (msaa == 2u) ? (pitch * 2u) : pitch;
  const uint32_t base = depthInfo & 0xFFFu;
  for (const auto& [k, dt] : depthTargets_) {
    if (dt.edramBase != base || !dt.tex) continue;
    if (dt.msaa == 0u && dt.pitch == expectedPitch) return &dt;
  }
  return nullptr;
}

const Gles3Resources::DepthTarget* Gles3Resources::LatestDepthTargetAt(uint32_t depthInfo) const {
  const uint32_t base = depthInfo & 0xFFFu;
  const DepthTarget* best = nullptr;
  for (const auto& [k, dt] : depthTargets_) {
    if (dt.edramBase != base || !dt.tex || dt.drawGen == 0) continue;
    if (!best || dt.lastFrame > best->lastFrame ||
        (dt.lastFrame == best->lastFrame && dt.drawGen > best->drawGen)) {
      best = &dt;
    }
  }
  return best;
}

uint32_t Gles3Resources::ClearAliasedColorTargetsAt(uint32_t edramBase, uint32_t expectedPitch,
                                                    GLuint excludeTex, bool onlyRgba8,
                                                    GLuint* clearedOut, uint32_t maxOut) {
  if (expectedPitch == 0u) return 0u;
  const uint32_t base = edramBase & 0xFFFu;
  uint32_t count = 0u;
  for (auto& [k, ct] : colorTargets_) {
    if (!ct.tex || ct.tex == excludeTex) continue;
    if (ct.edramBase != base || ct.msaa != 0u || ct.pitch != expectedPitch) continue;
    if (onlyRgba8 && ct.internalFormat != GL_RGBA8) continue;
    ClearColorTextureZero(ct.tex);
    ++ct.drawGen;
    if (clearedOut && count < maxOut) clearedOut[count] = ct.tex;
    ++count;
  }
  return count;
}

Gles3Resources::Resolved* Gles3Resources::ResolvedFor(uint32_t base, uint32_t width,
                                                      uint32_t height, GLenum internalFormat,
                                                      bool isDepth) {
  const uint32_t addr = base & 0x1FFFF000u;
  uint32_t allocW = width;
  uint32_t allocH = height;
  auto it = resolved_.find(addr);
  if (it != resolved_.end()) {
    Resolved& r = it->second;
    if (r.width >= width && r.height >= height && r.internalFormat == internalFormat &&
        r.isDepth == isDepth && r.tex != 0) {
      r.lastFrame = frame_;
      if (watch_) {
        const uint32_t curSeq = writeSeq_.load(std::memory_order_acquire);
        if (!r.watchArmed ||
            (r.lastWriteSeq != curSeq && RangeDirtiedSince(addr, addr + 4096u, r.lastWriteSeq))) {
          ArmWatch(addr, 4096u);
          r.watchArmed = true;
        }
      }
      return &r;
    }
    if (r.internalFormat == internalFormat && r.isDepth == isDepth) {
      allocW = std::max(r.width, width);
      allocH = std::max(r.height, height);
    }
    if (r.tex) glDeleteTextures(1, &r.tex);
    if (lastFrontbuffer_ == &r) lastFrontbuffer_ = nullptr;
  }

  Resolved r{};
  r.internalFormat = internalFormat;
  r.width = allocW;
  r.height = allocH;
  r.base = addr;
  r.isDepth = isDepth;
  r.lastFrame = frame_;

  glActiveTexture(GL_TEXTURE31);
  glGenTextures(1, &r.tex);
  glBindTexture(GL_TEXTURE_2D, r.tex);
  glTexStorage2D(GL_TEXTURE_2D, 1, internalFormat, static_cast<GLsizei>(allocW),
                 static_cast<GLsizei>(allocH));
  const GLenum filt = (internalFormat == GL_DEPTH24_STENCIL8) ? GL_NEAREST : GL_LINEAR;
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, static_cast<GLint>(filt));
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, static_cast<GLint>(filt));
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  if (internalFormat == GL_DEPTH24_STENCIL8) {
    glTexParameteri(GL_TEXTURE_2D, GL_DEPTH_STENCIL_TEXTURE_MODE, GL_DEPTH_COMPONENT);
  }
  glBindTexture(GL_TEXTURE_2D, 0);
  if (internalFormat == GL_DEPTH24_STENCIL8) {
    ClearDepthTextureOne(r.tex);
  } else if (!isDepth) {
    ClearColorTextureZero(r.tex);
  }
  if (watch_) {
    ArmWatch(addr, 4096u);
    r.watchArmed = true;
  }

  auto [ins, _] = resolved_.insert_or_assign(addr, r);
  RebuildResolvedDepthList();
  return &ins->second;
}

const Gles3Resources::Resolved* Gles3Resources::ResolvedAtSlow(uint32_t addr) const {
  auto it = resolved_.find(addr);
  return it != resolved_.end() ? &it->second : nullptr;
}

void Gles3Resources::UploadTextureData(GuestTexture& tex, const uint32_t words[6], bool wantSrgb) {
  const uint32_t fmtId = words[1] & 0x3Fu;
  const GlTexFmt fmt = DescribeGlFormat(fmtId, hasS3tc_, hasS3tcSrgb_, hasRgtc_, hasNorm16_, wantSrgb);
  if (!fmt.supported) {
    static std::atomic<uint64_t> s_warnedFmt{0};
    const uint64_t bit = 1ULL << (fmtId & 63u);
    if ((s_warnedFmt.fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
      GLESLOG("TEX-UNSUP unsupported texture fmt=%u (%ux%u dim=%u)", fmtId,
              (words[2] & 0x1FFFu) + 1u, ((words[2] >> 13) & 0x1FFFu) + 1u,
              (words[5] >> 9) & 3u);
    }
    return;
  }

  const uint32_t dimension = (words[5] >> 9) & 3u;
  const bool isCube = (dimension == 3u);
  const uint32_t endian = (words[1] >> 6) & 3u;
  const bool tiled = ((words[0] >> 31) & 1u) != 0;
  const bool packedMips = ((words[5] >> 11) & 1u) != 0;
  const uint32_t pitchTexels = std::max<uint32_t>(((words[0] >> 22) & 0x1FFu) * 32u, 32u);
  const uint32_t width = (words[2] & 0x1FFFu) + 1u;
  const uint32_t height = ((words[2] >> 13) & 0x1FFFu) + 1u;
  const uint32_t baseAddr = (words[1] & 0xFFFFF000u) & kPhysicalMask;
  const uint32_t mipAddr = (words[5] & 0xFFFFF000u) & kPhysicalMask;
  const uint32_t maxMip = std::min<uint32_t>((words[4] >> 6) & 0xFu, 12u);

  const uint8_t* physBase = physBase_;
  const size_t totalMem = physSize_;
  if (!physBase || baseAddr >= totalMem) return;

  uint32_t mipCount = 1;
  const bool pow2 = (width & (width - 1u)) == 0u && (height & (height - 1u)) == 0u;
  if (!isCube && mipAddr != 0 && maxMip > 0 && pow2) {
    uint32_t mw = width, mh = height;
    while (mipCount <= maxMip && mw > 16u && mh > 16u) {
      mw = std::max(1u, mw >> 1);
      mh = std::max(1u, mh >> 1);
      ++mipCount;
    }
  }

  const uint32_t blockDiv = fmt.compressed ? 4u : 1u;
  uint32_t mipOffsets[16] = {};
  uint32_t mipBytes[16] = {};
  uint32_t mipPitchTexels[16] = {};
  uint32_t mipOffset = 0;
  for (uint32_t level = 1; level < mipCount && level < 16u; ++level) {
    const uint32_t w = std::max(width >> level, 1u);
    const uint32_t h = std::max(height >> level, 1u);
    const uint32_t bw = (w + blockDiv - 1u) / blockDiv;
    const uint32_t bh = (h + blockDiv - 1u) / blockDiv;
    const uint32_t pb = (bw + 31u) & ~31u;
    const uint32_t rb = (bh + 31u) & ~31u;
    const uint32_t levelBytes = pb * rb * fmt.blockBytes;
    if (static_cast<size_t>(mipAddr) + mipOffset + levelBytes > totalMem) {
      mipCount = level;
      break;
    }
    mipOffsets[level] = mipOffset;
    mipBytes[level] = levelBytes;
    mipPitchTexels[level] = pb * blockDiv;
    mipOffset += levelBytes;
  }

  const uint32_t texW = (fmt.compressed && !fmt.dxtMode) ? ((width + 3u) & ~3u) : width;
  const uint32_t texH = (fmt.compressed && !fmt.dxtMode) ? ((height + 3u) & ~3u) : height;
  const GLenum target = isCube ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;
  const bool needAlloc = (tex.tex == 0 || tex.target != target || tex.width != texW ||
                          tex.height != texH || tex.mipLevels != mipCount);
  glActiveTexture(GL_TEXTURE31);
  if (needAlloc) {
    if (tex.tex) glDeleteTextures(1, &tex.tex);
    glGenTextures(1, &tex.tex);
    glBindTexture(target, tex.tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexStorage2D(target, static_cast<GLsizei>(mipCount), fmt.internalFormat,
                   static_cast<GLsizei>(texW), static_cast<GLsizei>(texH));
    tex.hwSwizzle = 0x688u;
  } else {
    glBindTexture(target, tex.tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  }

  const uint32_t faces = isCube ? 6u : 1u;
  const uint32_t baseBlocksWide = (width + blockDiv - 1u) / blockDiv;
  const uint32_t baseBlocksHigh = (height + blockDiv - 1u) / blockDiv;
  const uint32_t pitchBlocks = std::max(pitchTexels / blockDiv, 1u);
  const uint32_t pitchBlocksAligned =
      tiled ? ((std::max(pitchBlocks, baseBlocksWide) + 31u) & ~31u) : std::max(pitchBlocks, baseBlocksWide);
  const uint32_t rowsBlocksAligned = tiled ? ((baseBlocksHigh + 31u) & ~31u) : baseBlocksHigh;
  const size_t rawFaceBytes =
      static_cast<size_t>(pitchBlocksAligned) * rowsBlocksAligned * fmt.blockBytes;
  const size_t faceBytes = isCube ? ((rawFaceBytes + 4095u) & ~size_t{4095u}) : rawFaceBytes;

  uint32_t x0 = 0, y0 = 0;
  PackedBaseOffset(packedMips, width, height, x0, y0);

  for (uint32_t face = 0; face < faces; ++face) {
    const GLenum uploadTarget = isCube ? (GL_TEXTURE_CUBE_MAP_POSITIVE_X + face) : GL_TEXTURE_2D;
    const size_t fOff = static_cast<size_t>(baseAddr) + face * faceBytes;
    if (fOff < totalMem) {
      const size_t bytes =
          LinearizeLevel(physBase + fOff, totalMem - fOff, fmt, endian, width, height,
                         pitchTexels, tiled, x0, y0, texScratch_);
      if (fmt.compressed && !fmt.dxtMode) {
        glCompressedTexSubImage2D(uploadTarget, 0, 0, 0, static_cast<GLsizei>(texW),
                                  static_cast<GLsizei>(texH), fmt.internalFormat,
                                  static_cast<GLsizei>(bytes), texScratch_.data());
      } else {
        const GLenum ifmt = (fmt.dxtMode >= 1u && fmt.dxtMode <= 3u) ? GL_RGBA : fmt.format;
        const GLenum type = fmt.dxtMode ? GL_UNSIGNED_BYTE : fmt.type;
        glTexSubImage2D(uploadTarget, 0, 0, 0, static_cast<GLsizei>(width),
                        static_cast<GLsizei>(height), ifmt, type, texScratch_.data());
      }
    }
  }

  for (uint32_t level = 1; level < mipCount && level < 16u; ++level) {
    const uint32_t w = std::max(width >> level, 1u);
    const uint32_t h = std::max(height >> level, 1u);
    const uint32_t lw = (fmt.compressed && !fmt.dxtMode) ? ((w + 3u) & ~3u) : w;
    const uint32_t lh = (fmt.compressed && !fmt.dxtMode) ? ((h + 3u) & ~3u) : h;
    const size_t mOff = static_cast<size_t>(mipAddr) + mipOffsets[level];
    if (mOff + mipBytes[level] <= totalMem) {
      uint32_t mx0 = 0, my0 = 0;
      PackedBaseOffset(packedMips, w, h, mx0, my0);
      const size_t bytes =
          LinearizeLevel(physBase + mOff, mipBytes[level], fmt, endian, w, h,
                         mipPitchTexels[level], tiled, mx0, my0, texScratch_);
      if (fmt.compressed && !fmt.dxtMode) {
        glCompressedTexSubImage2D(GL_TEXTURE_2D, static_cast<GLint>(level), 0, 0,
                                  static_cast<GLsizei>(lw), static_cast<GLsizei>(lh),
                                  fmt.internalFormat, static_cast<GLsizei>(bytes),
                                  texScratch_.data());
      } else {
        const GLenum ifmt = (fmt.dxtMode >= 1u && fmt.dxtMode <= 3u) ? GL_RGBA : fmt.format;
        const GLenum type = fmt.dxtMode ? GL_UNSIGNED_BYTE : fmt.type;
        glTexSubImage2D(GL_TEXTURE_2D, static_cast<GLint>(level), 0, 0,
                        static_cast<GLsizei>(w), static_cast<GLsizei>(h), ifmt, type,
                        texScratch_.data());
      }
    }
  }

  glTexParameteri(target, GL_TEXTURE_BASE_LEVEL, 0);
  glTexParameteri(target, GL_TEXTURE_MAX_LEVEL, static_cast<GLint>(mipCount - 1));
  glBindTexture(target, 0);

  tex.target = target;
  tex.width = texW;
  tex.height = texH;
  tex.mipLevels = mipCount;
  tex.address = baseAddr;
  tex.compressed = fmt.compressed;
  tex.hwSrgb = fmt.hwSrgb;
  tex.byteSize = static_cast<uint32_t>(std::min<size_t>(faceBytes * faces, totalMem - baseAddr));
  tex.fingerprint = Fingerprint(physBase + baseAddr, tex.byteSize);
  tex.lastCheckedFrame = frame_;
}

GLuint Gles3Resources::TextureFor(const uint32_t words[6], uint32_t& widthOut, uint32_t& heightOut,
                                  bool& isCubeOut, const Resolved*& resolvedOut,
                                  bool* hwSrgbOut, uint32_t** hwSwizzlePtrOut,
                                  uint32_t curWriteSeq, TexWatchMeta* watchMetaOut) {
  resolvedOut = nullptr;
  if (hwSrgbOut) *hwSrgbOut = false;
  if (hwSwizzlePtrOut) *hwSwizzlePtrOut = nullptr;
  if (watchMetaOut) *watchMetaOut = TexWatchMeta{};
  const uint32_t fmtId = words[1] & 0x3Fu;
  const uint32_t baseAddr = (words[1] & 0xFFFFF000u) & kPhysicalMask;
  const uint32_t dimension = (words[5] >> 9) & 3u;
  isCubeOut = (dimension == 3u);
  widthOut = (words[2] & 0x1FFFu) + 1u;
  heightOut = ((words[2] >> 13) & 0x1FFFu) + 1u;

  if ((words[0] & 3u) != 2u || baseAddr == 0 || widthOut > 8192u || heightOut > 8192u ||
      dimension == 2u) {
    if (dimension == 2u && (words[0] & 3u) == 2u && baseAddr != 0) {
      static std::atomic<uint32_t> s_dim2Logs{0};
      if (s_dim2Logs.fetch_add(1, std::memory_order_relaxed) < 8u) {
        GLESLOG("TEX-DIM2 3D texture fetched: base=0x%08x fmt=%u %ux%u w2=0x%08x w5=0x%08x",
                baseAddr, fmtId, widthOut, heightOut, words[2], words[5]);
      }
    }
    return isCubeOut ? whiteTexCube_ : whiteTex2D_;
  }

  if (!isCubeOut) {
    if (const Resolved* r = ResolvedAt(baseAddr)) {
      const bool isCompressedFmt =
          (fmtId == 18u || fmtId == 19u || fmtId == 20u || fmtId == 49u || fmtId == 51u ||
           fmtId == 52u || fmtId == 53u || fmtId == 59u);
      const bool dirtied =
          watch_ && (curWriteSeq == 0u || curWriteSeq != r->lastWriteSeq) &&
          RangeDirtiedSince(baseAddr, baseAddr + 4096u, r->lastWriteSeq);
      if (isCompressedFmt || dirtied) {
        const uint32_t rAddr = baseAddr & 0x1FFFF000u;
        if (lastFrontbuffer_ == r) lastFrontbuffer_ = nullptr;
        if (r->tex) glDeleteTextures(1, &resolved_[rAddr].tex);
        resolved_.erase(rAddr);
        RebuildResolvedDepthList();
      } else {
        widthOut = r->guestWidth > 0 ? r->guestWidth : r->width;
        heightOut = r->guestHeight > 0 ? r->guestHeight : r->height;
        resolvedOut = r;
        if (hwSwizzlePtrOut) *hwSwizzlePtrOut = &r->hwSwizzle;
        if (watchMetaOut) {
          watchMetaOut->physAddr = baseAddr;
          watchMetaOut->byteSize = 4096u;
          watchMetaOut->watchArmed = (watch_ != nullptr);
        }
        return r->tex;
      }
    }
  }

  // Decode pre-swizzle RGB sRGB mode in TMU hardware when RGB are all gamma (3) and A is unsigned (0).
  const uint32_t rawSigns = (words[0] >> 2) & 0xFFu;
  const bool wantSrgb = ((rawSigns & 0x3Fu) == 0x3Fu) && (((rawSigns >> 6) & 3u) == 0u);

  // Match Windows texture key: (baseAddr, format | (dimension << 8) | (wantSrgb << 12), width, height)
  uint64_t key = 1469598103934665603ULL;
  const uint32_t kWords[4] = {baseAddr, fmtId | (dimension << 8) | (wantSrgb ? (1u << 12) : 0u),
                              widthOut, heightOut};
  for (uint32_t kw : kWords) {
    key = (key ^ kw) * 1099511628211ULL;
  }

  const uint32_t texL1Slot = static_cast<uint32_t>(key ^ (key >> 10) ^ (key >> 20)) & 1023u;
  GuestTexture* foundTex = nullptr;
  if (texL1_[texL1Slot].ptr && texL1_[texL1Slot].key == key) {
    foundTex = texL1_[texL1Slot].ptr;
  } else if (auto it = textures_.find(key); it != textures_.end()) {
    foundTex = &it->second;
    texL1_[texL1Slot] = TexL1Entry{key, foundTex};
  }
  if (foundTex) {
    GuestTexture& t = *foundTex;
    const uint64_t prevUsedFrame = t.lastFrame;
    t.lastFrame = frame_;
    bool watchHit = false;
    bool needCheck = false;
    if (watch_) {
      needCheck = t.byteSize > 0 &&
                  NeedsRefresh(t.address, t.address + t.byteSize, t.uploadSeq, prevUsedFrame,
                               t.dynamicUntilFrame, t.watchArmed, watchHit, curWriteSeq);
    } else {
      const bool isDynamic = frame_ <= t.dynamicUntilFrame;
      const uint64_t stableInterval = t.compressed ? 30u : 3u;
      needCheck = t.byteSize > 0 &&
                  (isDynamic || t.stableCount < 16u ? (t.lastCheckedFrame != frame_)
                                                    : (frame_ >= t.lastCheckedFrame + stableInterval));
    }
    if (needCheck) {
      t.lastCheckedFrame = frame_;
      if (const uint8_t* ptr = PhysicalPtr(t.address, t.byteSize)) {
        const uint32_t seqBeforeRead = writeSeq_.load(std::memory_order_acquire);
        const uint64_t fp = Fingerprint(ptr, t.byteSize);
        const bool changed = (fp != t.fingerprint);
        if (watch_) {
          FinishRefresh(t.address, t.byteSize, changed, watchHit, prevUsedFrame, t.rewriteStreak,
                        t.dynamicUntilFrame, t.watchArmed);
          t.uploadSeq = seqBeforeRead;
        }
        if (changed) {
          t.stableCount = 0;
          if (!watch_) t.dynamicUntilFrame = frame_ + 300u;
          UploadTextureData(t, words, wantSrgb);
        } else if (!watch_ && t.stableCount < 16u) {
          ++t.stableCount;
        }
      }
    }
    if (t.tex) {
      if (hwSrgbOut) *hwSrgbOut = t.hwSrgb;
      if (hwSwizzlePtrOut) *hwSwizzlePtrOut = &t.hwSwizzle;
      if (watchMetaOut) {
        watchMetaOut->physAddr = t.address;
        watchMetaOut->byteSize = t.byteSize;
        watchMetaOut->watchArmed = t.watchArmed;
      }
      return t.tex;
    }
    return isCubeOut ? whiteTexCube_ : whiteTex2D_;
  }

  GuestTexture& t = textures_[key];
  texL1_[texL1Slot] = TexL1Entry{key, &t};
  t.lastFrame = frame_;
  t.uploadSeq = writeSeq_.load(std::memory_order_acquire);
  UploadTextureData(t, words, wantSrgb);
  if (watch_ && t.byteSize > 0) {
    ArmWatch(t.address, t.byteSize);
    t.watchArmed = true;
  }
  if (t.tex) {
    if (hwSrgbOut) *hwSrgbOut = t.hwSrgb;
    if (hwSwizzlePtrOut) *hwSwizzlePtrOut = &t.hwSwizzle;
    if (watchMetaOut) {
      watchMetaOut->physAddr = t.address;
      watchMetaOut->byteSize = t.byteSize;
      watchMetaOut->watchArmed = t.watchArmed;
    }
    return t.tex;
  }
  return isCubeOut ? whiteTexCube_ : whiteTex2D_;
}

void Gles3Resources::DeleteVertexBufferGl(VertexBuffer& vb) {
  if (vb.tbo) glDeleteTextures(1, &vb.tbo);
  if (vb.ssbo) glDeleteBuffers(1, &vb.ssbo);
  vb.tbo = 0;
  vb.ssbo = 0;
}

static uint32_t TboBucketCap(uint32_t exactSize) {
  if (exactSize <= 1024u) return 1024u;
  if (exactSize <= 4096u) return 4096u;
  if (exactSize <= 16384u) return 16384u;
  if (exactSize <= 65536u) return 65536u;
  if (exactSize <= 262144u) return 262144u;
  return exactSize;
}

void Gles3Resources::RecycleVertexBufferGl(VertexBuffer& vb, bool allowPool) {
  if (vb.ssbo && vb.tbo && useVertexTextureBuffers_) {
    const uint32_t poolCap = vb.cap ? vb.cap : vb.bytes;
    if (allowPool && poolCap > 0 && poolCap <= 262144u && freeTboPoolCount_ < 2048u) {
      freeTboPool_[poolCap].push_back(TboPair{vb.ssbo, vb.tbo});
      ++freeTboPoolCount_;
      vb.ssbo = 0;
      vb.tbo = 0;
      return;
    }
    // Not safe to pool immediately — retire for 6 frames before pooling/deleting.
    retiredTbos_.push_back(RetiredTbo{frame_, poolCap, vb.ssbo, vb.tbo});
    vb.ssbo = 0;
    vb.tbo = 0;
    return;
  }
  DeleteVertexBufferGl(vb);
}

void Gles3Resources::UploadVertexTbo(VertexBuffer& vb, const uint8_t* ptr, uint32_t exactSize) {
  ++tboUploads_;
  // Always retire the previous (ssbo, tbo) for 6 full frames instead of overwriting in-flight
  // Mali draws (fixes vertex flickering when a buffer is updated multiple times per frame).
  if (vb.ssbo && vb.tbo) {
    const uint32_t oldCap = vb.cap ? vb.cap : vb.bytes;
    retiredTbos_.push_back(RetiredTbo{frame_, oldCap, vb.ssbo, vb.tbo});
    vb.ssbo = 0;
    vb.tbo = 0;
  } else {
    DeleteVertexBufferGl(vb);
  }

  // Round capacity to 5 power-of-two size classes (1KB..256KB) so dynamic VBs with varying
  // vertex counts hit freeTboPool_ ~100% of the time (tboNews_ -> 0). Shaders clamp to
  // vbSlice[binding].y = (vb.bytes >> 2) - 1, so vb.bytes stays exactSize.
  const uint32_t bucketCap = TboBucketCap(exactSize);
  if (auto pit = freeTboPool_.find(bucketCap); pit != freeTboPool_.end() && !pit->second.empty()) {
    TboPair p = pit->second.back();
    pit->second.pop_back();
    --freeTboPoolCount_;
    vb.ssbo = p.buf;
    vb.tbo = p.tbo;
    glBindBuffer(GL_TEXTURE_BUFFER, vb.ssbo);
    glBufferSubData(GL_TEXTURE_BUFFER, 0, static_cast<GLsizeiptr>(exactSize), ptr);
    vb.bytes = exactSize;
    vb.cap = bucketCap;
    vb.uploadedBytes = exactSize;
    return;
  }

  ++tboNews_;
  glGenTextures(1, &vb.tbo);
  glGenBuffers(1, &vb.ssbo);
  glBindBuffer(GL_TEXTURE_BUFFER, vb.ssbo);
  glBufferData(GL_TEXTURE_BUFFER, static_cast<GLsizeiptr>(bucketCap), nullptr,
               bucketCap <= 262144u ? GL_DYNAMIC_DRAW : GL_STATIC_DRAW);
  glBufferSubData(GL_TEXTURE_BUFFER, 0, static_cast<GLsizeiptr>(exactSize), ptr);
  glActiveTexture(GL_TEXTURE31);
  glBindTexture(GL_TEXTURE_BUFFER, vb.tbo);
  glTexBuffer(GL_TEXTURE_BUFFER, GL_R32UI, vb.ssbo);
  glBindTexture(GL_TEXTURE_BUFFER, 0);
  glBindBuffer(GL_TEXTURE_BUFFER, 0);
  vb.bytes = exactSize;
  vb.cap = bucketCap;
  vb.uploadedBytes = exactSize;
}

GLuint Gles3Resources::VertexBufferFor(uint32_t address, uint32_t bytes, size_t& offsetOut,
                                       size_t& rangeSizeOut, GLuint* tboOut,
                                       uint32_t curWriteSeq) {
  offsetOut = 0;
  rangeSizeOut = 0;
  if (tboOut) *tboOut = 0;
  const uint32_t phys = address & kPhysicalMask;
  const uint32_t size = std::max<uint32_t>((bytes + 15u) & ~15u, 16u);
  if (phys == 0) return 0;

  // Ultra-fast L1 hit path for watch-armed static SSBO vertex buffers on Adreno:
  // avoids PhysicalPtr, allocVbRing setup, and NeedsRefresh call when clean!
  const bool ringUsable = vbRingPtr_ && !useVertexTextureBuffers_;
  if (!useVertexTextureBuffers_ && size > 256u) {
    const uint64_t key = static_cast<uint64_t>(phys);
    const uint32_t l1Slot = static_cast<uint32_t>((key >> 4) ^ (key >> 14) ^ (key >> 24)) & 1023u;
    VertexBuffer* fvb = vbL1_[l1Slot].ptr;
    if (fvb && vbL1_[l1Slot].key == key && fvb->ssbo && fvb->watchArmed &&
        size <= fvb->uploadedBytes && watch_) {
      const uint32_t curSeq =
          (curWriteSeq != 0u) ? curWriteSeq : writeSeq_.load(std::memory_order_acquire);
      if (fvb->uploadSeq == curSeq || !RangeDirtiedSince(phys, phys + fvb->uploadedBytes, fvb->uploadSeq)) {
        fvb->uploadSeq = curSeq;
        fvb->lastFrame = frame_;
        return fvb->ssbo;
      }
    }
  }

  const uint8_t* ptr = PhysicalPtr(phys, size);
  if (!ptr) return 0;

  auto allocVbRing = [&](const uint8_t* src, uint32_t len) -> GLuint {
    if (!vbRingPtr_ || len == 0 || len > vbRingSize_ / 4u) return 0;
    vbRingOffset_ = (vbRingOffset_ + ssboAlign_ - 1u) & ~(ssboAlign_ - 1u);
    const size_t halfSize = vbRingSize_ / 2u;
    const size_t halfEnd = vbHalf_ ? vbRingSize_ : halfSize;
    if (vbRingOffset_ + len > halfEnd) {
      if (vbHalfFence_[vbHalf_]) glDeleteSync(vbHalfFence_[vbHalf_]);
      vbHalfFence_[vbHalf_] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
      vbHalf_ ^= 1;
      if (vbHalfFence_[vbHalf_]) {
        glClientWaitSync(vbHalfFence_[vbHalf_], GL_SYNC_FLUSH_COMMANDS_BIT, 500000000ULL);
        glDeleteSync(vbHalfFence_[vbHalf_]);
        vbHalfFence_[vbHalf_] = nullptr;
      }
      vbRingOffset_ = vbHalf_ ? halfSize : 0u;
    }
    const size_t off = vbRingOffset_;
    std::memcpy(vbRingPtr_ + off, src, len);
    vbRingOffset_ = off + len;
    offsetOut = off;
    rangeSizeOut = len;
    if (tboOut && useVertexTextureBuffers_) *tboOut = vbRingTbo_;
    return vbRing_;
  };

  // Fast path: tiny immediate quads (<= 256 B: 3-vertex DI_PT_RECTLIST quads) stream directly
  // into the persistent coherent SSBO ring on Adreno. Meshes in (256 B .. 8 KB] use 1-frame
  // promotion below so static level meshes are cached in dedicated GPU SSBOs while transient
  // 1-frame guest ring allocations still stream via allocVbRing without glGenBuffers churn!
  if (size <= 256u && ringUsable) {
    return allocVbRing(ptr, size);
  }

  // On Mali (TBOs), key by (phys, size) so sub-draws sharing a base address with different
  // sizes stay independently cached instead of ping-ponging UploadVertexTbo() every draw!
  const uint64_t key = useVertexTextureBuffers_
                           ? ((static_cast<uint64_t>(phys) << 24) | ((size >> 4) & 0xFFFFFFu))
                           : static_cast<uint64_t>(phys);
  const uint32_t l1Slot = static_cast<uint32_t>((key >> 4) ^ (key >> 14) ^ (key >> 24)) & 1023u;
  VertexBuffer* foundVb = nullptr;
  if (vbL1_[l1Slot].ptr && vbL1_[l1Slot].key == key) {
    foundVb = vbL1_[l1Slot].ptr;
  } else if (auto it = vertexBuffers_.find(key); it != vertexBuffers_.end()) {
    foundVb = &it->second;
    vbL1_[l1Slot] = VbL1Entry{key, foundVb};
  }
  if (foundVb) {
    VertexBuffer& vb = *foundVb;
    const uint64_t prevUsedFrame = vb.lastFrame;
    vb.lastFrame = frame_;
    const uint32_t wanted = useVertexTextureBuffers_ ? size : std::max(size, vb.uploadedBytes);
    if (frame_ <= vb.volatileUntilFrame && size <= 65536u && ringUsable) {
      if (vb.ssbo) {
        DeleteVertexBufferGl(vb);
        vb.bytes = 0;
        vb.watchArmed = false;
      }
      return allocVbRing(ptr, size);
    }
    if (vb.ssbo == 0 && ringUsable) {
      if (prevUsedFrame == frame_) {
        if (wanted > vb.uploadedBytes || Fingerprint(ptr, size) != vb.fingerprint) {
          vb.volatileUntilFrame = frame_ + 60u;
        }
        return allocVbRing(ptr, size);
      }
      const uint64_t fp = Fingerprint(ptr, wanted);
      if (wanted != vb.uploadedBytes || fp != vb.fingerprint) {
        vb.uploadedBytes = wanted;
        vb.fingerprint = fp;
        vb.volatileUntilFrame = frame_ + 60u;
        return allocVbRing(ptr, size);
      }
      // Survived into a subsequent frame unchanged -> promote to a dedicated GPU SSBO!
      const uint32_t allocCap = (wanted + wanted / 8u + 4095u) & ~4095u;
      const uint32_t uploadLen =
          static_cast<uint32_t>(std::min<size_t>(allocCap, physSize_ - phys));
      vb.bytes = allocCap;
      vb.uploadedBytes = wanted;
      vb.uploadSeq = writeSeq_.load(std::memory_order_acquire);
      vb.lastCheckedFrame = frame_;
      if (watch_) {
        ArmWatch(phys, wanted);
        vb.watchArmed = true;
      }
      glGenBuffers(1, &vb.ssbo);
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, vb.ssbo);
      glBufferData(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(allocCap), nullptr,
                   GL_DYNAMIC_DRAW);
      glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, static_cast<GLsizeiptr>(uploadLen), ptr);
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
      return vb.ssbo;
    }
    if (useVertexTextureBuffers_ ? (wanted != vb.bytes || vb.tbo == 0) : (wanted > vb.bytes)) {
      vb.uploadSeq = writeSeq_.load(std::memory_order_acquire);
      vb.fingerprint = Fingerprint(ptr, wanted);
      vb.lastCheckedFrame = frame_;
      if (watch_) {
        ArmWatch(phys, wanted);
        vb.watchArmed = true;
      }
      if (useVertexTextureBuffers_) {
        UploadVertexTbo(vb, ptr, wanted);
        if (tboOut) *tboOut = vb.tbo;
        rangeSizeOut = vb.bytes;
        return vb.ssbo;
      }
      const uint32_t newCap = (wanted + wanted / 4u + 4095u) & ~4095u;
      const uint32_t uploadLen =
          static_cast<uint32_t>(std::min<size_t>(newCap, physSize_ - phys));
      vb.bytes = newCap;
      vb.uploadedBytes = wanted;
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, vb.ssbo);
      glBufferData(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(newCap), nullptr,
                   GL_DYNAMIC_DRAW);
      glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, static_cast<GLsizeiptr>(uploadLen), ptr);
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
      return vb.ssbo;
    }
    bool watchHit = false;
    bool needCheck = false;
    if (watch_) {
      needCheck = (wanted > vb.uploadedBytes) ||
                  NeedsRefresh(phys, phys + wanted, vb.uploadSeq, prevUsedFrame,
                               vb.volatileUntilFrame, vb.watchArmed, watchHit, curWriteSeq);
    } else {
      const bool isVolatile = (frame_ <= vb.volatileUntilFrame);
      needCheck = (wanted > vb.uploadedBytes) || isVolatile ||
                  (vb.stableCount < 16u ? (vb.lastCheckedFrame != frame_)
                                        : (frame_ >= vb.lastCheckedFrame + 16u));
    }
    if (needCheck) {
      vb.lastCheckedFrame = frame_;
      const uint32_t seqBeforeRead = writeSeq_.load(std::memory_order_acquire);
      const uint64_t fp = Fingerprint(ptr, wanted);
      const bool changed = (wanted > vb.uploadedBytes) || (fp != vb.fingerprint);
      if (watch_) {
        FinishRefresh(phys, wanted, changed, watchHit, prevUsedFrame, vb.rewriteStreak,
                      vb.volatileUntilFrame, vb.watchArmed);
        vb.uploadSeq = seqBeforeRead;
      }
      if (changed) {
        if (fp != vb.fingerprint && wanted <= vb.uploadedBytes &&
            frame_ <= vb.volatileUntilFrame && size <= 65536u && ringUsable) {
          // Volatile buffer (rewritten >= 3 times): destroy the stale SSBO so it can never be
          // bound after volatileUntilFrame expires, and stream cleanly via the persistent ring.
          DeleteVertexBufferGl(vb);
          vb.bytes = 0;
          vb.uploadedBytes = size;
          vb.fingerprint = fp;
          vb.watchArmed = false;
          return allocVbRing(ptr, size);
        }
        if (fp != vb.fingerprint && !watch_) {
          vb.volatileUntilFrame = frame_ + 180u;
          vb.stableCount = 0;
        }
        vb.uploadedBytes = wanted;
        vb.fingerprint = fp;
        if (useVertexTextureBuffers_) {
          UploadVertexTbo(vb, ptr, wanted);
        } else {
          glBindBuffer(GL_SHADER_STORAGE_BUFFER, vb.ssbo);
          // Orphan before upload so Adreno never stalls waiting on in-flight draws
          glBufferData(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(vb.bytes), nullptr,
                       GL_DYNAMIC_DRAW);
          glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, static_cast<GLsizeiptr>(wanted), ptr);
          glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        }
      } else if (!watch_ && vb.stableCount < 16u) {
        ++vb.stableCount;
      }
    }
    if (tboOut) *tboOut = vb.tbo;
    if (useVertexTextureBuffers_) rangeSizeOut = vb.bytes;
    return vb.ssbo;
  }

  // Hard cap live SSBO/TBO count so rapid ring-buffer sub-allocations never exhaust mmap slots,
  // while NEVER evicting active static level meshes used on frame_ or frame_ - 1!
  // Rate-limit the full sweep to at most once per frame to guarantee O(1) insert (never O(N^2)).
  if (vertexBuffers_.size() >= 4096u) {
    if (vbEvictFrame_ != frame_) {
      vbEvictFrame_ = frame_;
      bool erasedAny = false;
      for (auto vit = vertexBuffers_.begin(); vit != vertexBuffers_.end();) {
        if (vit->second.lastFrame + 2u < frame_ ||
            (vit->second.ssbo == 0u && vit->second.lastFrame < frame_)) {
          RecycleVertexBufferGl(vit->second, frame_ >= vit->second.lastFrame + 6u);
          vit = vertexBuffers_.erase(vit);
          erasedAny = true;
        } else {
          ++vit;
        }
      }
      if (erasedAny) ClearVbL1();
    }
    if (vertexBuffers_.size() >= 4096u && ringUsable && size <= vbRingSize_ / 4u) {
      return allocVbRing(ptr, size);
    }
  }

  VertexBuffer& vb = vertexBuffers_[key];
  vbL1_[l1Slot] = VbL1Entry{key, &vb};
  vb.address = phys;
  vb.uploadSeq = writeSeq_.load(std::memory_order_acquire);
  vb.fingerprint = Fingerprint(ptr, size);
  vb.lastFrame = frame_;
  vb.lastCheckedFrame = frame_;
  if (size <= 8192u && ringUsable) {
    // Stage 1 for <= 8 KB buffers on Adreno: stream via vbRing_ on first frame; promote to a
    // dedicated GPU SSBO on the next frame if reused with identical contents.
    vb.uploadedBytes = size;
    return allocVbRing(ptr, size);
  }
  if (watch_) {
    ArmWatch(phys, size);
    vb.watchArmed = true;
  }
  if (useVertexTextureBuffers_) {
    UploadVertexTbo(vb, ptr, size);
    if (tboOut) *tboOut = vb.tbo;
    rangeSizeOut = vb.bytes;
    return vb.ssbo;
  }
  const uint32_t allocCap = (size + size / 8u + 4095u) & ~4095u;
  const uint32_t uploadLen =
      static_cast<uint32_t>(std::min<size_t>(allocCap, physSize_ - phys));
  vb.bytes = allocCap;
  vb.uploadedBytes = size;
  glGenBuffers(1, &vb.ssbo);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, vb.ssbo);
  glBufferData(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(allocCap), nullptr,
               size <= 262144u ? GL_DYNAMIC_DRAW : GL_STATIC_DRAW);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, static_cast<GLsizeiptr>(uploadLen), ptr);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
  return vb.ssbo;
}

GLuint Gles3Resources::StaticIndexBufferFor(uint32_t address, uint32_t count, bool wide,
                                            bool resetEnabled, uint32_t resetIdx,
                                            uint32_t curWriteSeq) {
  const uint32_t phys = address & kPhysicalMask;
  if (phys == 0 || count < 3u) return 0;
  const uint32_t elemBytes = wide ? 4u : 2u;
  const uint32_t rawBytes = count * elemBytes;

  uint64_t key = 1469598103934665603ULL;
  const uint32_t kWords[4] = {phys, count, (wide ? 1u : 0u) | (resetEnabled ? 2u : 0u),
                              resetEnabled ? resetIdx : 0u};
  for (uint32_t kw : kWords) key = (key ^ kw) * 1099511628211ULL;

  const uint32_t ibL1Slot = static_cast<uint32_t>(key ^ (key >> 10) ^ (key >> 20)) & 1023u;
  StaticIndexBuffer* foundIb = nullptr;
  if (ibL1_[ibL1Slot].ptr && ibL1_[ibL1Slot].key == key) {
    foundIb = ibL1_[ibL1Slot].ptr;
    if (foundIb->ebo == 0u && frame_ <= foundIb->volatileUntilFrame) {
      foundIb->lastFrame = frame_;
      return 0;
    }
    if (foundIb->ebo && foundIb->watchArmed && watch_) {
      const uint32_t curSeq =
          (curWriteSeq != 0u) ? curWriteSeq : writeSeq_.load(std::memory_order_acquire);
      if (foundIb->uploadSeq == curSeq ||
          !RangeDirtiedSince(phys, phys + rawBytes, foundIb->uploadSeq)) {
        foundIb->uploadSeq = curSeq;
        foundIb->lastFrame = frame_;
        return foundIb->ebo;
      }
    }
  } else if (auto it = indexBuffers_.find(key); it != indexBuffers_.end()) {
    foundIb = &it->second;
    ibL1_[ibL1Slot] = IbL1Entry{key, foundIb};
  }
  const uint8_t* ptr = PhysicalPtr(phys, rawBytes);
  if (!ptr) return 0;
  if (foundIb) {
    StaticIndexBuffer& ib = *foundIb;
    const uint64_t prevUsedFrame = ib.lastFrame;
    ib.lastFrame = frame_;
    if (ib.ebo) {
      bool watchHit = false;
      bool needCheck = false;
      if (watch_) {
        needCheck = NeedsRefresh(phys, phys + rawBytes, ib.uploadSeq, prevUsedFrame,
                                 ib.volatileUntilFrame, ib.watchArmed, watchHit, curWriteSeq);
      } else {
        needCheck = (frame_ >= ib.lastCheckedFrame + 16u);
      }
      if (needCheck) {
        ib.lastCheckedFrame = frame_;
        const uint32_t seqBeforeRead = writeSeq_.load(std::memory_order_acquire);
        const uint64_t fp = Fingerprint(ptr, rawBytes);
        const bool changed = (fp != ib.fingerprint);
        if (watch_) {
          FinishRefresh(phys, rawBytes, changed, watchHit, prevUsedFrame, ib.rewriteStreak,
                        ib.volatileUntilFrame, ib.watchArmed);
          ib.uploadSeq = seqBeforeRead;
        }
        if (changed) {
          glDeleteBuffers(1, &ib.ebo);
          ib.ebo = 0;
          ib.fingerprint = fp;
          ib.stableCount = 0;
          ib.volatileUntilFrame = frame_ + 120u;
          return 0;
        }
      }
      return ib.ebo;
    }
    if (frame_ <= ib.volatileUntilFrame) return 0;
    if (ib.lastCheckedFrame != frame_) {
      ib.lastCheckedFrame = frame_;
      const uint64_t fp = Fingerprint(ptr, rawBytes);
      if (fp != ib.fingerprint) {
        ib.fingerprint = fp;
        ib.stableCount = 0;
        ib.volatileUntilFrame = frame_ + 120u;
        return 0;
      }
      if (++ib.stableCount < 2u) return 0;

      if (wide) {
        idxScratch_.resize(count);
        const auto* src = reinterpret_cast<const uint32_t*>(ptr);
        const uint32_t r = resetIdx & 0xFFFFFFu;
        for (uint32_t i = 0; i < count; ++i) {
          const uint32_t idx = ByteSwap32(src[i]) & 0xFFFFFFu;
          idxScratch_[i] = (resetEnabled && idx == r) ? 0xFFFFFFFFu : idx;
        }
        glGenBuffers(1, &ib.ebo);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ib.ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(count) * 4,
                     idxScratch_.data(), GL_STATIC_DRAW);
      } else {
        idxScratch_.resize((count + 1u) / 2u);
        auto* dst16 = reinterpret_cast<uint16_t*>(idxScratch_.data());
        const auto* src = reinterpret_cast<const uint16_t*>(ptr);
        const uint16_t r = static_cast<uint16_t>(resetIdx & 0xFFFFu);
        if (resetEnabled) {
          for (uint32_t i = 0; i < count; ++i) {
            const uint16_t idx = ByteSwap16(src[i]);
            dst16[i] = (idx == r) ? 0xFFFFu : idx;
          }
        } else {
          for (uint32_t i = 0; i < count; ++i) {
            dst16[i] = ByteSwap16(src[i]);
          }
        }
        glGenBuffers(1, &ib.ebo);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ib.ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(count) * 2,
                     dst16, GL_STATIC_DRAW);
      }
      ib.uploadSeq = writeSeq_.load(std::memory_order_acquire);
      if (watch_) {
        ArmWatch(phys, rawBytes);
        ib.watchArmed = true;
      }
      return ib.ebo;
    }
    return 0;
  }

  // Rate-limit emergency sweep to at most once per frame to prevent O(N^2) meltdown when
  // moving the camera spawns many transient dynamic index buffers per frame.
  if (indexBuffers_.size() >= 4096u) {
    if (ibEvictFrame_ != frame_) {
      ibEvictFrame_ = frame_;
      bool erasedAny = false;
      for (auto iit = indexBuffers_.begin(); iit != indexBuffers_.end();) {
        if ((iit->second.ebo == 0u && iit->second.lastFrame < frame_) ||
            (iit->second.lastFrame + 16u < frame_)) {
          if (iit->second.ebo) glDeleteBuffers(1, &iit->second.ebo);
          iit = indexBuffers_.erase(iit);
          erasedAny = true;
        } else {
          ++iit;
        }
      }
      if (erasedAny) ClearIbL1();
    }
    if (indexBuffers_.size() >= 4096u) {
      return 0;
    }
  }

  StaticIndexBuffer& ib = indexBuffers_[key];
  ibL1_[ibL1Slot] = IbL1Entry{key, &ib};
  ib.address = phys;
  ib.count = count;
  ib.rawBytes = rawBytes;
  ib.fingerprint = Fingerprint(ptr, rawBytes);
  ib.lastFrame = frame_;
  ib.lastCheckedFrame = frame_;
  ib.stableCount = 1u;
  return 0;
}

GLuint Gles3Resources::SamplerFor(const uint32_t words[6]) {
  const uint32_t clampX = (words[0] >> 10) & 7u;
  const uint32_t clampY = (words[0] >> 13) & 7u;
  const uint32_t clampZ = (words[0] >> 16) & 7u;
  uint32_t magFilter = (words[3] >> 19) & 3u;
  uint32_t minFilter = (words[3] >> 21) & 3u;
  uint32_t mipFilter = (words[3] >> 23) & 3u;
  if (magFilter == 3u) magFilter = 1u;
  if (minFilter == 3u) minFilter = 1u;
  if (mipFilter == 3u) mipFilter = 1u;
  const uint32_t borderColor = words[5] & 3u;
  const bool noMips = (mipFilter == 2u);
  const bool magLin = (magFilter != 0u);
  const bool minLin = (minFilter != 0u);
  // Respect Xenos fetch-constant aniso_filter (bits 25..27) instead of forcing 4x AF on
  // normal maps, lightmaps, masks, water ripples, and particles that requested 1x filtering.
  const uint32_t anisoBits = (words[3] >> 25) & 7u;
  uint32_t effAniso = 1u;
  if (!noMips && maxDeviceAniso_ > 1.0f && anisotropy_ > 1u && minLin) {
    if (anisoBits == 0u) {
      effAniso = 1u;
    } else if (anisoBits <= 4u) {
      effAniso = std::min(anisotropy_, 1u << anisoBits);
    } else {
      effAniso = std::min(anisotropy_, 2u);
    }
  }
  const uint64_t key = static_cast<uint64_t>(clampX) | (static_cast<uint64_t>(clampY) << 3) |
                       (static_cast<uint64_t>(clampZ) << 6) | (static_cast<uint64_t>(magFilter) << 9) |
                       (static_cast<uint64_t>(minFilter) << 11) | (static_cast<uint64_t>(mipFilter) << 13) |
                       (static_cast<uint64_t>(borderColor) << 15) | (static_cast<uint64_t>(effAniso) << 20);
  const uint32_t sSlot = static_cast<uint32_t>(key ^ (key >> 6) ^ (key >> 12) ^ (key >> 18)) & 63u;
  if (samplerL1_[sSlot].sampler != 0u && samplerL1_[sSlot].key == key) {
    return samplerL1_[sSlot].sampler;
  }
  if (auto it = samplers_.find(key); it != samplers_.end()) {
    samplerL1_[sSlot] = SamplerL1Entry{key, it->second};
    return it->second;
  }

  GLuint s = 0;
  glGenSamplers(1, &s);
  auto wrap = [&](uint32_t c) -> GLenum {
    GLenum m = WrapMode(c);
    if (m == kGlClampToBorder && !hasBorderClamp_) m = GL_CLAMP_TO_EDGE;
    if (m == kGlMirrorClampToEdge && !hasMirrorClamp_) m = GL_CLAMP_TO_EDGE;
    return m;
  };
  glSamplerParameteri(s, GL_TEXTURE_WRAP_S, static_cast<GLint>(wrap(clampX)));
  glSamplerParameteri(s, GL_TEXTURE_WRAP_T, static_cast<GLint>(wrap(clampY)));
  glSamplerParameteri(s, GL_TEXTURE_WRAP_R, static_cast<GLint>(wrap(clampZ)));

  const GLenum glMag = magLin ? GL_LINEAR : GL_NEAREST;
  GLenum glMin = minLin ? GL_LINEAR : GL_NEAREST;
  if (!noMips) {
    if (mipFilter == 0u) {
      glMin = minLin ? GL_LINEAR_MIPMAP_NEAREST : GL_NEAREST_MIPMAP_NEAREST;
    } else if (mipFilter == 1u) {
      glMin = minLin ? GL_LINEAR_MIPMAP_LINEAR : GL_NEAREST_MIPMAP_LINEAR;
    }
  }
  glSamplerParameteri(s, GL_TEXTURE_MAG_FILTER, static_cast<GLint>(glMag));
  glSamplerParameteri(s, GL_TEXTURE_MIN_FILTER, static_cast<GLint>(glMin));
  glSamplerParameterf(s, GL_TEXTURE_MIN_LOD, 0.0f);
  glSamplerParameterf(s, GL_TEXTURE_MAX_LOD, noMips ? 0.0f : 1000.0f);
  if (effAniso > 1u) {
    glSamplerParameterf(s, kGlTextureMaxAnisotropy,
                        std::min(maxDeviceAniso_, static_cast<float>(effAniso)));
  }
  if (hasBorderClamp_) {
    const float white = (borderColor == 1u) ? 1.0f : 0.0f;
    float bc[4] = {white, white, white, white};
    glSamplerParameterfv(s, 0x1004 /* GL_TEXTURE_BORDER_COLOR */, bc);
  }
  samplers_[key] = s;
  samplerL1_[sSlot] = SamplerL1Entry{key, s};
  return s;
}

void Gles3Resources::UpdateGammaLut(const uint32_t table[256], uint64_t version) {
  if (version == gammaVersion_ && gammaValid_) return;
  float rgba[256 * 4];
  for (int i = 0; i < 256; ++i) {
    const uint32_t v = table[i];
    rgba[i * 4 + 0] = static_cast<float>((v >> 20) & 0x3FFu) / 1023.0f;
    rgba[i * 4 + 1] = static_cast<float>((v >> 10) & 0x3FFu) / 1023.0f;
    rgba[i * 4 + 2] = static_cast<float>(v & 0x3FFu) / 1023.0f;
    rgba[i * 4 + 3] = 1.0f;
  }
  glActiveTexture(GL_TEXTURE31);
  glBindTexture(GL_TEXTURE_2D, gammaTex_);
  glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 1, GL_RGBA, GL_FLOAT, rgba);
  glBindTexture(GL_TEXTURE_2D, 0);
  gammaVersion_ = version;
  gammaValid_ = true;
}

}  // namespace bs1::renderer::gles3
