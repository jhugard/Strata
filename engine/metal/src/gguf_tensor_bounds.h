// metal/src/gguf_tensor_bounds.h - the arithmetic that turns a GGUF tensor's declared shape into a payload
// size without overflowing, and the check that the size and the declared offset fit the file.  Header-only and
// free of system headers on purpose: metal/src/gguf_lite.cpp needs mmap, so the CPU test
// (tests/core/metal_tensor_bounds_test.cpp) checks this logic directly, on any platform.
//
// The block geometry is deliberately NOT here.  gguf_lite asks gguf::type_geometry (gguf_geometry.h), which is
// answered at link time - gguf_geometry_ref.cpp from ref_quant's table, or hy4flash_gguf/gguf_geometry_own.cpp
// from own_quant - so the sizing and the dequantizer of a given binary can never disagree about a type, and no
// second table is kept in sync by hand.
//
// The same rule already ships in the CUDA / CPU reader (include/strata/artifact/gguf_reader.hpp:
// tensor_payload_bytes, GgufModel::in_bounds); this is the Metal reader's copy of it.
#pragma once

#include <cstdint>
#include <limits>
#include <vector>

namespace gguf {

// Bytes a tensor's payload occupies from its shape, given the block geometry resolved for its type: elements
// divided into whole blocks, times the block size.  0 - a refusal, not a size - when the geometry is unknown,
// the shape is empty, a dimension is zero, the contiguous row is not a whole number of blocks (ggml asserts
// that it is for a quantized tensor, so a file saying otherwise is not readable by this engine), or the element
// count or the byte product overflows.  The old code did `n = n * d` then `n / be * bb` with no check on either
// product, so a hostile shape could wrap to a small count and the reader would then read that many bytes.
inline uint64_t tensor_payload_bytes(uint64_t block_elems, uint64_t block_bytes,
                                     const std::vector<uint64_t>& shape) {
    if (block_elems == 0 || block_bytes == 0) return 0;
    if (shape.empty() || shape[0] % block_elems) return 0;
    uint64_t elements = 1;
    for (uint64_t d : shape) {
        if (d == 0 || elements > (std::numeric_limits<uint64_t>::max)() / d) return 0;
        elements *= d;
    }
    const uint64_t blocks = elements / block_elems;
    if (blocks > (std::numeric_limits<uint64_t>::max)() / block_bytes) return 0;
    return blocks * block_bytes;
}

// True when [offset, offset + bytes) lies wholly inside a payload of `payload` bytes, without overflowing.
// A zero-length tensor is out of bounds: every caller here reads the tensor it is given.
inline bool tensor_in_bounds(uint64_t offset, uint64_t bytes, uint64_t payload) {
    return bytes != 0 && offset <= payload && bytes <= payload - offset;
}

// A byte count rounded up to the 256-byte multiple every reader here stages at; 0 when the rounding itself
// would overflow, which a caller must treat as a refusal rather than as a zero-sized tensor.
inline uint64_t pad_up256(uint64_t bytes) {
    return bytes > (std::numeric_limits<uint64_t>::max)() - 255 ? 0 : (bytes + 255) / 256 * 256;
}

}  // namespace gguf
