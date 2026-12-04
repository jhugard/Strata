// metal/src/gguf_lite.cpp - see gguf_lite.h.
#include "gguf_lite.h"

#include "gguf_geometry.h"
#include "gguf_tensor_bounds.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <limits>

namespace gguf {

namespace {
struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    template <class T> T get() {
        T v{};
        if (p + sizeof(T) > end) { ok = false; return v; }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok || p + n > end) { ok = false; return {}; }
        std::string s((const char*)p, n);
        p += n;
        return s;
    }
};
// value types: 0 u8 1 i8 2 u16 3 i16 4 u32 5 i32 6 f32 7 bool 8 string 9 array 10 u64 11 i64 12 f64
size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
    }
    return 0;
}
double scalar_num(Reader& r, uint32_t t) {
    switch (t) {
        case 0: return r.get<uint8_t>(); case 1: return r.get<int8_t>(); case 2: return r.get<uint16_t>();
        case 3: return r.get<int16_t>(); case 4: return r.get<uint32_t>(); case 5: return r.get<int32_t>();
        case 6: return r.get<float>(); case 7: return r.get<uint8_t>(); case 10: return (double)r.get<uint64_t>();
        case 11: return (double)r.get<int64_t>(); case 12: return r.get<double>();
    }
    r.ok = false;
    return 0;
}
}  // namespace

bool File::open(const std::string& p, std::string& err) {
    path = p;
    const int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + p; return false; }
    struct stat st;
    fstat(fd, &st);
    file_bytes = (size_t)st.st_size;
    const size_t page = (size_t)getpagesize();
    map_bytes = (file_bytes + page - 1) / page * page;
    map = mmap(nullptr, map_bytes, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) { map = nullptr; err = "mmap failed: " + p; return false; }
    Reader r{(const uint8_t*)map, (const uint8_t*)map + file_bytes};
    if (r.get<uint32_t>() != 0x46554747u) { err = "not a GGUF file"; return false; }
    if (r.get<uint32_t>() != 3) { err = "GGUF version is not 3"; return false; }
    const uint64_t n_t = r.get<uint64_t>(), n_kv = r.get<uint64_t>();
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
        const std::string key = r.str();
        const uint32_t t = r.get<uint32_t>();
        if (t == 8) meta_str[key] = r.str();
        else if (t == 9) {
            const uint32_t et = r.get<uint32_t>();
            const uint64_t n = r.get<uint64_t>();
            if (et == 8) for (uint64_t k = 0; k < n && r.ok; ++k) r.str();
            else r.p += n * scalar_size(et);
        } else {
            const double v = scalar_num(r, t);
            meta_num[key] = v;
            if (key == "general.alignment") align = (uint64_t)v;
        }
    }
    std::vector<Tensor> ts;
    for (uint64_t i = 0; i < n_t && r.ok; ++i) {
        Tensor t;
        t.name = r.str();
        const uint32_t nd = r.get<uint32_t>();
        for (uint32_t k = 0; k < nd; ++k) t.shape.push_back(r.get<uint64_t>());
        t.type = (int)r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        ts.push_back(t);
    }
    if (!r.ok) { err = "truncated GGUF header"; return false; }
    if (align == 0) { err = "GGUF: general.alignment is 0"; return false; }   // the rounding below divides by it
    const uint64_t pos = (uint64_t)(r.p - (const uint8_t*)map);
    uint64_t data = align - 1 > (std::numeric_limits<uint64_t>::max)() - pos ? file_bytes : (pos + align - 1) / align * align;
    // A file whose header runs to EOF has no data section.  Nothing can be read from it, and clamping the
    // start keeps `file_bytes - data` (the bound every tensor is checked against below) at 0 instead of
    // wrapping it to a huge number that bounds nothing.
    if (data > file_bytes) data = file_bytes;
    const uint64_t payload = file_bytes > data ? (uint64_t)file_bytes - data : 0;
    for (Tensor& t : ts) {
        // A shape, type or offset an attacker wrote must be refused here, not followed: bytes came from
        // n * block_bytes with no check on the product, and no tensor was ever compared with the file.  The
        // geometry comes from the same seam the dequantizer uses (gguf_geometry.h), so the two cannot disagree
        // about a type.  A tensor that cannot be sized or does not fit is named and the file refused (the same
        // rule as the CUDA / CPU reader).
        uint64_t be = 0, bb = 0;
        if (!type_geometry(t.type, be, bb) || be == 0) {
            err = "tensor " + t.name + " has type " + std::to_string(t.type) + ", whose block size this build does not know";
            return false;
        }
        t.bytes = tensor_payload_bytes(be, bb, t.shape);
        if (t.bytes == 0) {
            err = "GGUF: tensor " + t.name + " has a shape or a row length this build cannot size";
            return false;
        }
        if (!tensor_in_bounds(t.offset, t.bytes, payload)) {
            err = "GGUF: tensor " + t.name + " runs past the end of the file (a truncated file?)";
            return false;
        }
        t.offset += data;
        tensors[t.name] = t;
    }
    return true;
}

File::~File() {
    if (map) munmap(map, map_bytes);
}

}  // namespace gguf
