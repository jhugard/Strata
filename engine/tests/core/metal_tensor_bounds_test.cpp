// tests/core/metal_tensor_bounds_test.cpp - the Metal reader's tensor sizing and bounds arithmetic
// (metal/src/gguf_tensor_bounds.h) on hand-written shapes and offsets: no model, no GPU, no Metal.
//
// Why these cases.  metal/src/gguf_lite.cpp used to size a tensor with `n = n * d` over the shape and then
// `n / block_elems * block_bytes`, with no check on either product, no check that the row is a whole number of
// blocks, and no check of the result (or the tensor's declared offset) against the file.  A file could
// therefore claim a payload size that wrapped to a small number, or an offset past EOF.  Both numbers feed the
// readers downstream: gguf_lite's Tensor::bytes is the byte count of every pread the engine issues, and
// metal/src/engine/stream.cpp sums it to size the buffer those reads land in.
//
// The (elems, bytes) pair is not tested here.  gguf_lite asks gguf::type_geometry for it (gguf_geometry.h),
// which is answered per-binary at link time - gguf_geometry_ref.cpp from ref_quant's table, or
// hy4flash_gguf/gguf_geometry_own.cpp from own_quant - so sizing and dequantizing cannot disagree about a type.
// What is tested is what the reader does with whatever pair it is handed.  The pairs below are the ref_quant
// table's values, written out so the arithmetic is checked against the numbers real tensors carry.

#include "gguf_tensor_bounds.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

const uint64_t kMax = (std::numeric_limits<uint64_t>::max)();

using gguf::pad_up256;
using gguf::tensor_in_bounds;
using gguf::tensor_payload_bytes;

std::vector<uint64_t> shape2(uint64_t a, uint64_t b) { return {a, b}; }
std::vector<uint64_t> shape3(uint64_t a, uint64_t b, uint64_t c) { return {a, b, c}; }

// ---- tensor_payload_bytes -------------------------------------------------------------------------------
void sizes_known_types() {
    std::printf("tensor_payload_bytes sizes a well-formed tensor as its blocks:\n");
    // F32 / F16: one element per block.
    check(tensor_payload_bytes(1, 4, {4096}) == 4096 * 4, "F32 [4096] is 16384 B");
    check(tensor_payload_bytes(1, 2, shape2(2048, 2048)) == 2048ull * 2048 * 2, "F16 [2048,2048]");
    // 32-element blocks: n / 32 * bytes.
    check(tensor_payload_bytes(32, 18, shape2(4096, 4096)) == 4096ull * 4096 / 32 * 18, "Q4_0 [4096,4096]");
    check(tensor_payload_bytes(32, 34, shape2(2560, 2560)) == 2560ull * 2560 / 32 * 34, "Q8_0 [2560,2560]");
    check(tensor_payload_bytes(32, 18, shape2(4096, 1)) == 4096ull / 32 * 18, "IQ4_NL [4096,1]");
    // Q2_0 is the 64-element, 18-byte block (docs/q2_0-contract.md).
    check(tensor_payload_bytes(64, 18, shape2(4096, 4096)) == 4096ull * 4096 / 64 * 18, "Q2_0 [4096,4096]");
    // 256-element blocks, the quants a Q3-era model carries.
    check(tensor_payload_bytes(256, 110, shape2(4096, 4096)) == 4096ull * 4096 / 256 * 110, "IQ3_S [4096,4096]");
    check(tensor_payload_bytes(256, 144, shape2(4096, 4096)) == 4096ull * 4096 / 256 * 144, "Q4_K [4096,4096]");
    check(tensor_payload_bytes(256, 210, shape2(4096, 4096)) == 4096ull * 4096 / 256 * 210, "Q6_K [4096,4096]");
    check(tensor_payload_bytes(256, 56, shape2(4096, 4096)) == 4096ull * 4096 / 256 * 56, "IQ1_M [4096,4096]");
    // the trellis types (Gyro): 128 values a block.
    check(tensor_payload_bytes(128, 26, shape2(4096, 4096)) == 4096ull * 4096 / 128 * 26, "TQK6 [4096,4096]");
    // a 3-D expert tensor, the shape the MoE loader takes.
    check(tensor_payload_bytes(256, 144, shape3(4096, 4096, 512)) == 4096ull * 4096 / 256 * 144 * 512,
          "Q4_K [4096,4096,512]");
    // a single block.
    check(tensor_payload_bytes(256, 144, {256}) == 144, "Q4_K [256] is one block");
}

void refuses_unknown_geometry() {
    std::printf("tensor_payload_bytes is 0 when the caller had no geometry for the type:\n");
    // type_geometry returns false and writes nothing for a type its binary cannot size, so 0/0 is what an
    // unresolved request leaves behind; sizing must refuse it rather than divide by it.
    check(tensor_payload_bytes(0, 0, shape2(4096, 4096)) == 0, "an unresolved geometry gives 0 bytes");
    check(tensor_payload_bytes(0, 144, shape2(4096, 4096)) == 0, "0 elems per block gives 0 bytes");
    check(tensor_payload_bytes(256, 0, shape2(4096, 4096)) == 0, "0 bytes per block gives 0 bytes");
}

void refuses_partial_rows() {
    std::printf("tensor_payload_bytes is 0 when the contiguous row is not whole blocks:\n");
    check(tensor_payload_bytes(256, 144, shape2(4095, 4096)) == 0, "Q4_K [4095,4096] (4095 % 256)");
    check(tensor_payload_bytes(32, 18, shape2(33, 128)) == 0, "Q4_0 [33,128] (33 % 32)");
    check(tensor_payload_bytes(64, 18, shape2(194, 64)) == 0, "Q2_0 [194,64] (194 % 64)");
    check(tensor_payload_bytes(128, 26, shape2(200, 512)) == 0, "TQK6 [200,512] (200 % 128)");
    // shape[1] may be anything; only the contiguous row must divide.
    check(tensor_payload_bytes(256, 144, shape2(4096, 7)) == 4096ull * 7 / 256 * 144, "Q4_K [4096,7] still sizes");
}

void refuses_degenerate_shapes() {
    std::printf("tensor_payload_bytes is 0 for a shape it cannot multiply out:\n");
    check(tensor_payload_bytes(1, 4, {}) == 0, "an empty shape gives 0 bytes");
    check(tensor_payload_bytes(1, 4, {0}) == 0, "a zero dimension gives 0 bytes (not an empty tensor)");
    check(tensor_payload_bytes(1, 4, shape2(4096, 0)) == 0, "a zero in a later dimension gives 0 bytes");
}

void refuses_overflow() {
    std::printf("tensor_payload_bytes is 0 when the element count or the product overflows:\n");
    // the old code wrapped these to a small number and the reader then read that many bytes.
    check(tensor_payload_bytes(1, 4, shape2(kMax, 4)) == 0, "F32 [2^64-1,4] overflows the element count");
    check(tensor_payload_bytes(1, 4, {kMax}) == 0, "F32 [2^64-1] overflows the product");
    check(tensor_payload_bytes(32, 34, {kMax & ~31ull}) == 0, "Q8_0 [~2^64] overflows the byte product");
    check(tensor_payload_bytes(1, 4, shape3(1ull << 34, 1ull << 34, 4)) == 0, "F32 [2^34,2^34,4] overflows");
    // Just under each limit must still size, or the guard is a ceiling and not an overflow check.
    check(tensor_payload_bytes(1, 4, {1ull << 32}) == (1ull << 32) * 4, "F32 [2^32] sizes (2^34 B)");
}

// ---- tensor_in_bounds -----------------------------------------------------------------------------------
void bounds_accept_inside() {
    std::printf("tensor_in_bounds accepts a span wholly inside the payload:\n");
    check(tensor_in_bounds(0, 1024, 1024), "a tensor filling the payload");
    check(tensor_in_bounds(0, 1, 1), "one byte at offset 0 of a one-byte payload");
    check(tensor_in_bounds(1024, 1024, 4096), "a tensor in the middle");
    check(tensor_in_bounds(4096 - 1024, 1024, 4096), "a tensor ending exactly at the end");
    check(tensor_in_bounds(4096, 0, 4096) == false, "zero bytes is refused (every caller reads what it is given)");
}

void bounds_refuse_outside() {
    std::printf("tensor_in_bounds refuses a span that leaves the payload:\n");
    check(!tensor_in_bounds(1024, 1024, 1024), "one whole tensor past the end");
    check(!tensor_in_bounds(1023, 2, 1024), "one byte past the end");
    check(!tensor_in_bounds(kMax, 1, 4096), "an offset at the top of the range");
    check(!tensor_in_bounds(0, kMax, 4096), "a byte count of 2^64-1");
    // the wrapping the old `offset + bytes <= payload` form would have allowed
    check(!tensor_in_bounds(4096, kMax - 4095, 4096), "offset+bytes that wraps round to a small number");
    check(!tensor_in_bounds(2048, kMax, 4096), "a byte count that wraps past the offset");
    check(!tensor_in_bounds(0, 16ull << 30, 4ull << 30), "a 16 GiB tensor in a 4 GiB file");
}

void bounds_on_an_empty_payload() {
    std::printf("tensor_in_bounds refuses everything in a file with no data section:\n");
    check(!tensor_in_bounds(0, 1, 0), "one byte in an empty payload");
    check(!tensor_in_bounds(0, 0, 0), "not even a zero-length tensor");
}

// ---- the two together, the way the reader uses them ------------------------------------------------------
//
// What the fixed open() loop does per tensor, and what the old one did not: resolve the geometry, size from it,
// then bound it.  These are the shapes an attacker writes into a small file.
void reader_rejects_a_small_file() {
    std::printf("a tensor an attacker wrote into a 4 MiB file is refused:\n");
    const uint64_t payload = 4ull << 20;
    auto refuses = [&](uint64_t be, uint64_t bb, const std::vector<uint64_t>& dims, uint64_t off,
                       const char* what) {
        const uint64_t bytes = tensor_payload_bytes(be, bb, dims);
        const bool bad = bytes == 0 || !tensor_in_bounds(off, bytes, payload);
        check(bad, what);
    };
    refuses(256, 144, shape2(4096, 4096), 0, "a 4096x4096 Q4_K (23.6 MB) claimed at offset 0");
    refuses(256, 110, shape2(4096, 4096), payload - 16, "an IQ3_S matrix starting 16 B before EOF");
    refuses(1, 4, shape2(1024, 1024), payload, "an F32 matrix starting exactly at EOF");
    refuses(1, 4, shape2(1024, 1024), kMax, "an F32 matrix at offset 2^64-1");
    refuses(256, 144, shape2(4096, 4096), kMax - 100, "an offset that wraps when added to");
    refuses(0, 0, shape2(4096, 4096), 0, "a type this binary cannot size");
    refuses(256, 144, shape2(4095, 4096), 0, "a row that is not whole blocks");
    refuses(1, 4, shape2(kMax, 4), 0, "a shape whose element count overflows");
    // and the same file's honest tensor is still accepted
    const uint64_t bytes = tensor_payload_bytes(32, 18, shape2(4096, 256));
    check(bytes == 4096ull * 256 / 32 * 18, "a 4096x256 Q4_0 is 737280 B");
    check(tensor_in_bounds(0, bytes, payload), "and fits the 4 MiB file");
}

// What stream.cpp sums: the padded per-tensor total that sizes the buffer the reads land in.
void padded_total_is_checked() {
    std::printf("the padded total in load_dense cannot wrap unseen:\n");
    check(pad_up256(1) == 256 && pad_up256(256) == 256 && pad_up256(257) == 512, "a byte count rounds up to 256");
    check(pad_up256(kMax) == 0, "a count whose padding itself would overflow reads as 0 (a refusal)");
    check(pad_up256(kMax & ~255ull) == (kMax & ~255ull), "a large padded count is stable");
    // the check the loop now makes before each +=
    const uint64_t big = kMax & ~255ull;
    check(pad_up256(256) > kMax - big, "adding one more tensor to a total at the top of the range is detected");
}

}  // namespace

int main() {
    sizes_known_types();
    refuses_unknown_geometry();
    refuses_partial_rows();
    refuses_degenerate_shapes();
    refuses_overflow();
    bounds_accept_inside();
    bounds_refuse_outside();
    bounds_on_an_empty_payload();
    reader_rejects_a_small_file();
    padded_total_is_checked();
    std::printf("%s\n", g_fail == 0 ? "all metal tensor bounds checks passed" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
