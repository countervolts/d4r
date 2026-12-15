// d4r's PAL pipeline builder: turns one kernel of an AMDGPU HSA code object (vkhip::Module) into a PAL compute
// pipeline ELF that AMD's D3D12 driver extension (IAmdExtD3DDevice5::CreateComputePipelineFromElf) accepts.
//
// AMD's drivers want a complete PAL pipeline ELF, laid out the way their own compiler writes it. So we start from a
// real one, compiled by AMD's Vulkan driver from a tiny shader (pal_template.h), and replace what makes it a different
// pipeline: the code, the hardware-stage metadata and the pipeline hashes. Everything else stays the driver's own.
//
// Written from the public formats only: ELF64, MessagePack, and the AMDPAL code-object metadata and user-data rules
// of LLVM's AMDGPUUsage ("AMDPAL") plus the PAL 3.x hardware-stage keys LLVM emits (AMDGPUAsmPrinter.cpp).
//
// The HSA kernel and the PAL pipeline differ in their entry state, which a short prologue bridges:
//   HSA (what the kernel was compiled for): s[0:1] = kernarg pointer, then the system SGPRs (workgroup id x/y/z,
//     workgroup info) in that order, one per enable bit of COMPUTE_PGM_RSRC2.
//   PAL: user SGPR 0 is always the GlobalTable (AMDGPUUsage, "User Data"). Like the template, which AMD's compiler
//     gives three user SGPRs (GlobalTable, then two user-data entries), we map SGPRs 1 and 2 to the user-data entries
//     carrying the kernel argument pointer (D3D12: the root UAV's address, entries 4 and 5); the system SGPRs start at s3.
//   The prologue copies s[1:2] to s[0:1] and moves every system SGPR down by one, then branches to the kernel's entry.
//
// The builder only handles what it understands: a kernel with scratch, extra HSA user SGPRs, relocations or a
// template with sections it cannot move makes build() throw, and the caller keeps another network.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace d4r::pal {

using Bytes = std::vector<uint8_t>;

[[noreturn]] inline void fail(const std::string& why) { throw std::runtime_error("PAL ELF: " + why); }

// ---------------------------------------------------------------------------------------------------- MessagePack
// Enough of MessagePack for PAL metadata: every type is read; ext values are kept as raw bytes and written back.
struct Node {
    enum class Kind : uint8_t { Nil, Bool, UInt, Int, F32, F64, Str, Bin, Ext, Array, Map } kind = Kind::Nil;
    bool b = false;
    uint64_t u = 0;     // UInt; Int as two's complement; F32/F64 bit patterns
    int8_t extType = 0;
    std::string s;      // Str, Bin, Ext payload
    std::vector<Node> items;                    // Array
    std::vector<std::pair<Node, Node>> fields;  // Map, in file order

    static Node uint(uint64_t v) { Node n; n.kind = Kind::UInt; n.u = v; return n; }
    static Node boolean(bool v) { Node n; n.kind = Kind::Bool; n.b = v; return n; }
    static Node str(std::string v) { Node n; n.kind = Kind::Str; n.s = std::move(v); return n; }
    static Node array() { Node n; n.kind = Kind::Array; return n; }
    static Node map() { Node n; n.kind = Kind::Map; return n; }

    bool isStr(const char* t) const { return kind == Kind::Str && s == t; }
    bool isInt() const { return kind == Kind::UInt || kind == Kind::Int; }
    // map lookup by string key (null when absent or not a map)
    Node* find(const char* key) {
        if (kind != Kind::Map) return nullptr;
        for (auto& f : fields) if (f.first.isStr(key)) return &f.second;
        return nullptr;
    }
    Node* findInt(uint64_t key) {
        if (kind != Kind::Map) return nullptr;
        for (auto& f : fields) if (f.first.isInt() && f.first.u == key) return &f.second;
        return nullptr;
    }
    // map member by string key, added (nil) when absent
    Node& at(const char* key) {
        if (Node* n = find(key)) return *n;
        fields.emplace_back(str(key), Node{});
        return fields.back().second;
    }
};

class Reader {
public:
    Reader(const uint8_t* p, size_t n) : p(p), n(n) {}
    Node read(int depth = 0) {
        if (depth > 64) fail("metadata nested too deeply");
        const uint8_t t = byte();
        if (t <= 0x7f) return Node::uint(t);
        if (t >= 0xe0) return sint(int8_t(t));
        if ((t & 0xf0) == 0x80) return mapOf(t & 0x0f, depth);
        if ((t & 0xf0) == 0x90) return arrayOf(t & 0x0f, depth);
        if ((t & 0xe0) == 0xa0) return strOf(t & 0x1f, Node::Kind::Str);
        switch (t) {
        case 0xc0: return Node{};
        case 0xc2: return Node::boolean(false);
        case 0xc3: return Node::boolean(true);
        case 0xc4: return strOf(be(1), Node::Kind::Bin);
        case 0xc5: return strOf(be(2), Node::Kind::Bin);
        case 0xc6: return strOf(be(4), Node::Kind::Bin);
        case 0xc7: return extOf(be(1));
        case 0xc8: return extOf(be(2));
        case 0xc9: return extOf(be(4));
        case 0xca: { Node x; x.kind = Node::Kind::F32; x.u = be(4); return x; }
        case 0xcb: { Node x; x.kind = Node::Kind::F64; x.u = be(8); return x; }
        case 0xcc: return Node::uint(be(1));
        case 0xcd: return Node::uint(be(2));
        case 0xce: return Node::uint(be(4));
        case 0xcf: return Node::uint(be(8));
        case 0xd0: return sint(int8_t(be(1)));
        case 0xd1: return sint(int16_t(be(2)));
        case 0xd2: return sint(int32_t(be(4)));
        case 0xd3: return sint(int64_t(be(8)));
        case 0xd4: return extOf(1);
        case 0xd5: return extOf(2);
        case 0xd6: return extOf(4);
        case 0xd7: return extOf(8);
        case 0xd8: return extOf(16);
        case 0xd9: return strOf(be(1), Node::Kind::Str);
        case 0xda: return strOf(be(2), Node::Kind::Str);
        case 0xdb: return strOf(be(4), Node::Kind::Str);
        case 0xdc: return arrayOf(be(2), depth);
        case 0xdd: return arrayOf(be(4), depth);
        case 0xde: return mapOf(be(2), depth);
        case 0xdf: return mapOf(be(4), depth);
        default: fail("bad MessagePack byte");
        }
    }
    bool done() const { return at == n; }

private:
    const uint8_t* p; size_t n, at = 0;
    uint8_t byte() { if (at >= n) fail("metadata truncated"); return p[at++]; }
    uint64_t be(unsigned bytes) { uint64_t v = 0; while (bytes--) v = v << 8 | byte(); return v; }
    static Node sint(int64_t v) {
        Node x; x.kind = v < 0 ? Node::Kind::Int : Node::Kind::UInt; x.u = uint64_t(v); return x;
    }
    Node strOf(uint64_t len, Node::Kind kind) {
        if (len > n - at) fail("metadata truncated");
        Node x; x.kind = kind; x.s.assign(reinterpret_cast<const char*>(p + at), size_t(len)); at += size_t(len); return x;
    }
    Node extOf(uint64_t len) { const int8_t type = int8_t(byte()); Node x = strOf(len, Node::Kind::Ext); x.extType = type; return x; }
    Node arrayOf(uint64_t count, int depth) {
        if (count > n - at) fail("metadata truncated");
        Node x = Node::array(); x.items.reserve(size_t(count));
        while (count--) x.items.push_back(read(depth + 1));
        return x;
    }
    Node mapOf(uint64_t count, int depth) {
        if (count > (n - at) / 2) fail("metadata truncated");
        Node x = Node::map(); x.fields.reserve(size_t(count));
        while (count--) { Node k = read(depth + 1); x.fields.emplace_back(std::move(k), read(depth + 1)); }
        return x;
    }
};

inline void writeBe(Bytes& out, uint8_t tag, uint64_t v, unsigned bytes) {
    out.push_back(tag);
    for (int i = int(bytes) - 1; i >= 0; --i) out.push_back(uint8_t(v >> (8 * i)));
}
inline void writeLen(Bytes& out, size_t len, uint8_t fix, uint8_t fixMax, uint8_t t8, uint8_t t16, uint8_t t32) {
    if (fix && len <= fixMax) out.push_back(uint8_t(fix | len));
    else if (t8 && len <= 0xff) writeBe(out, t8, len, 1);
    else if (len <= 0xffff) writeBe(out, t16, len, 2);
    else writeBe(out, t32, len, 4);
}
inline void write(Bytes& out, const Node& x) {
    switch (x.kind) {
    case Node::Kind::Nil: out.push_back(0xc0); break;
    case Node::Kind::Bool: out.push_back(x.b ? 0xc3 : 0xc2); break;
    case Node::Kind::UInt:
        if (x.u <= 0x7f) out.push_back(uint8_t(x.u));
        else if (x.u <= 0xff) writeBe(out, 0xcc, x.u, 1);
        else if (x.u <= 0xffff) writeBe(out, 0xcd, x.u, 2);
        else if (x.u <= 0xffffffffu) writeBe(out, 0xce, x.u, 4);
        else writeBe(out, 0xcf, x.u, 8);
        break;
    case Node::Kind::Int: {
        const int64_t v = int64_t(x.u);
        if (v >= -32) out.push_back(uint8_t(v));
        else if (v >= INT8_MIN) writeBe(out, 0xd0, uint64_t(v), 1);
        else if (v >= INT16_MIN) writeBe(out, 0xd1, uint64_t(v), 2);
        else if (v >= INT32_MIN) writeBe(out, 0xd2, uint64_t(v), 4);
        else writeBe(out, 0xd3, uint64_t(v), 8);
        break;
    }
    case Node::Kind::F32: writeBe(out, 0xca, x.u, 4); break;
    case Node::Kind::F64: writeBe(out, 0xcb, x.u, 8); break;
    case Node::Kind::Str: writeLen(out, x.s.size(), 0xa0, 31, 0xd9, 0xda, 0xdb); out.insert(out.end(), x.s.begin(), x.s.end()); break;
    case Node::Kind::Bin: writeLen(out, x.s.size(), 0, 0, 0xc4, 0xc5, 0xc6); out.insert(out.end(), x.s.begin(), x.s.end()); break;
    case Node::Kind::Ext: {
        static constexpr uint8_t fixed[17] = {0, 0xd4, 0xd5, 0, 0xd6, 0, 0, 0, 0xd7, 0, 0, 0, 0, 0, 0, 0, 0xd8};
        const size_t len = x.s.size();
        if (len <= 16 && fixed[len]) out.push_back(fixed[len]);
        else writeLen(out, len, 0, 0, 0xc7, 0xc8, 0xc9);
        out.push_back(uint8_t(x.extType));
        out.insert(out.end(), x.s.begin(), x.s.end());
        break;
    }
    case Node::Kind::Array: writeLen(out, x.items.size(), 0x90, 15, 0, 0xdc, 0xdd); for (auto& i : x.items) write(out, i); break;
    case Node::Kind::Map:
        writeLen(out, x.fields.size(), 0x80, 15, 0, 0xde, 0xdf);
        for (auto& f : x.fields) { write(out, f.first); write(out, f.second); }
        break;
    }
}

// ----------------------------------------------------------------------------------------------------------- ELF64
struct Ehdr { uint8_t ident[16]; uint16_t type, machine; uint32_t version; uint64_t entry, phoff, shoff; uint32_t flags;
              uint16_t ehsize, phentsize, phnum, shentsize, shnum, shstrndx; };
struct Shdr { uint32_t name, type; uint64_t flags, addr, offset, size; uint32_t link, info; uint64_t addralign, entsize; };
struct Phdr { uint32_t type, flags; uint64_t offset, vaddr, paddr, filesz, memsz, align; };
struct Sym { uint32_t name; uint8_t info, other; uint16_t shndx; uint64_t value, size; };
static_assert(sizeof(Ehdr) == 64 && sizeof(Shdr) == 64 && sizeof(Phdr) == 56 && sizeof(Sym) == 24, "ELF64 layout");

constexpr uint16_t EM_AMDGPU = 224;
constexpr uint8_t ELFOSABI_AMDGPU_PAL = 65;
constexpr uint32_t SHT_SYMTAB = 2, SHT_RELA = 4, SHT_NOTE = 7, SHT_NOBITS = 8, SHT_REL = 9;
constexpr uint32_t NT_AMDGPU_METADATA = 32;
constexpr uint64_t SHF_ALLOC = 2;

template <class T> T load(const Bytes& b, uint64_t at) {
    if (at > b.size() || sizeof(T) > b.size() - at) fail("truncated");
    T t; std::memcpy(&t, b.data() + at, sizeof t); return t;
}
template <class T> void store(Bytes& b, uint64_t at, const T& t) { std::memcpy(b.data() + at, &t, sizeof t); }

// The EF_AMDGPU_MACH value of an AMDGPU ELF (vkhip::Module::mach uses the same numbers).
inline uint32_t machOf(const Bytes& elf) { return load<Ehdr>(elf, 0).flags & 0xff; }
// RDNA3 and RDNA 3.5 (gfx1100-gfx1103, gfx1150-gfx1153)
inline bool isGfx11(uint32_t mach) {
    switch (mach) { case 0x41: case 0x46: case 0x47: case 0x44: case 0x43: case 0x4a: case 0x55: case 0x58: return true; default: return false; }
}
// RDNA4 (gfx1200, gfx1201)
inline bool isGfx12(uint32_t mach) { return mach == 0x48 || mach == 0x4e; }
inline bool isGfx11Or12(uint32_t mach) { return isGfx11(mach) || isGfx12(mach); }

// ---------------------------------------------------------------------------------------------------- the builder
struct Kernel {
    std::vector<uint32_t> text;  // the module's .text, data sites already redirected (vkhip::Module::patchedText)
    uint32_t entry = 0;          // byte offset of the kernel's entry in text
    uint32_t rsrc1 = 0, rsrc2 = 0, rsrc3 = 0, props = 0;  // from its kernel descriptor
    uint32_t lds = 0, scratch = 0;                        // bytes
    uint32_t block[3] = {1, 1, 1};
    uint32_t argEntry = 4;       // the user-data entry holding the low dword of the kernel argument pointer
    std::string name;            // for messages and the hash
};

// stable 64-bit hash for the pipeline hashes (PAL caches and replaces pipelines by them: each kernel needs its own)
inline uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h ^= h >> 31; h *= 0xbf58476d1ce4e5b9ull; h ^= h >> 29;
    return h;
}

// The ELF of one PAL compute pipeline running `k`, built from `templ` (an AMD Vulkan driver compute pipeline ELF).
inline Bytes build(const Bytes& templ, const Kernel& k) {
    // ---- the kernel: what the prologue and the metadata can express
    const uint32_t templMach = machOf(templ);
    const bool gfx12 = isGfx12(templMach);
    auto bits = [](uint32_t v, unsigned lo, unsigned n) { return (v >> lo) & ((1u << n) - 1); };
    // Flat scratch is architected on gfx12 (RDNA4), so .scratch_en / .scratch_memory_size work directly through PAL
    // without an HSA private-segment buffer SGPR; gfx11 stays refused.
    if ((k.scratch || bits(k.rsrc2, 0, 1)) && !gfx12) fail(k.name + " uses scratch");
    // kernel_code_properties: only the kernarg segment pointer among the HSA user SGPRs
    if ((k.props & 0x7f) != 0x08 || bits(k.rsrc2, 1, 5) != 2) fail(k.name + " needs HSA user SGPRs other than the kernarg pointer");
    if (k.entry % 4 || k.entry / 4 >= k.text.size()) fail(k.name + ": entry outside .text");
    const bool wave32 = (k.props >> 10) & 1;
    const unsigned system = bits(k.rsrc2, 7, 1) + bits(k.rsrc2, 8, 1) + bits(k.rsrc2, 9, 1) + bits(k.rsrc2, 10, 1);
    constexpr unsigned userSgprs = 3;  // GlobalTable, argument pointer (2)

    // ---- code: prologue, the module's .text, then s_code_end padding for the instruction prefetch
    std::vector<uint32_t> code;
    auto movS = [&](unsigned dst, unsigned src) { code.push_back(0xbe800000u | dst << 16 | src); };  // s_mov_b32
    movS(0, 1); movS(1, 2);  // ascending: every source is above every register written before it
    for (unsigned i = 0; i < system; ++i) movS(2 + i, userSgprs + i);
    const size_t at = code.size() + 1 + k.entry / 4;  // the entry's word once .text follows the branch
    const int64_t jump = int64_t(at) - int64_t(code.size() + 1);
    if (jump > 32767) fail(k.name + ": entry too far for s_branch");
    code.push_back(0xbfa00000u | uint32_t(jump & 0xffff));  // s_branch
    code.insert(code.end(), k.text.begin(), k.text.end());
    code.insert(code.end(), 64, 0xbf9f0000u);              // s_code_end
    Bytes text(code.size() * 4);
    std::memcpy(text.data(), code.data(), text.size());

    // ---- the template
    const Ehdr eh = load<Ehdr>(templ, 0);
    if (std::memcmp(eh.ident, "\x7f" "ELF\x02\x01", 6) || eh.machine != EM_AMDGPU || eh.ident[7] != ELFOSABI_AMDGPU_PAL)
        fail("the template is not a 64-bit AMDGPU PAL ELF");
    if (eh.shentsize != sizeof(Shdr) || eh.shnum == 0 || eh.shstrndx >= eh.shnum || (eh.phnum && eh.phentsize != sizeof(Phdr)))
        fail("unexpected template header");
    std::vector<Shdr> sh(eh.shnum);
    for (unsigned i = 0; i < eh.shnum; ++i) sh[i] = load<Shdr>(templ, eh.shoff + uint64_t(i) * sizeof(Shdr));
    std::vector<Phdr> ph(eh.phnum);
    for (unsigned i = 0; i < eh.phnum; ++i) ph[i] = load<Phdr>(templ, eh.phoff + uint64_t(i) * sizeof(Phdr));
    std::vector<Bytes> data(eh.shnum);
    for (unsigned i = 1; i < eh.shnum; ++i)
        if (sh[i].type != SHT_NOBITS) {
            if (sh[i].offset > templ.size() || sh[i].size > templ.size() - sh[i].offset) fail("template section outside the file");
            data[i].assign(templ.begin() + long(sh[i].offset), templ.begin() + long(sh[i].offset + sh[i].size));
        }
    auto nameOf = [&](unsigned i) {
        const Bytes& s = data[eh.shstrndx];
        if (sh[i].name >= s.size()) return std::string();
        return std::string(reinterpret_cast<const char*>(s.data() + sh[i].name), strnlen(reinterpret_cast<const char*>(s.data() + sh[i].name), s.size() - sh[i].name));
    };
    unsigned textIx = 0, noteIx = 0, symIx = 0;
    for (unsigned i = 1; i < eh.shnum; ++i) {
        if (sh[i].type == SHT_REL || sh[i].type == SHT_RELA) fail("the template has relocations (" + nameOf(i) + ")");
        if (nameOf(i) == ".text") textIx = i;
        if (sh[i].type == SHT_NOTE) noteIx = noteIx ? noteIx : i;
        if (sh[i].type == SHT_SYMTAB) symIx = i;
    }
    if (!textIx || !noteIx) fail("the template has no .text or no note section");

    // ---- the metadata note: AMDGPU / NT_AMDGPU_METADATA
    Bytes& note = data[noteIx];
    size_t mdAt = 0, mdLen = 0, recAt = 0, recLen = 0;
    for (size_t p = 0; p + 12 <= note.size();) {
        uint32_t nsz, dsz, type; std::memcpy(&nsz, &note[p], 4); std::memcpy(&dsz, &note[p + 4], 4); std::memcpy(&type, &note[p + 8], 4);
        const size_t nameAt = p + 12, descAt = nameAt + ((nsz + 3) & ~3u), end = descAt + ((dsz + 3) & ~3u);
        if (end > note.size()) fail("template note truncated");
        if (type == NT_AMDGPU_METADATA && nsz == 7 && !std::memcmp(&note[nameAt], "AMDGPU", 7)) { mdAt = descAt; mdLen = dsz; recAt = p; recLen = end - p; }
        p = end;
    }
    if (!recLen) fail("the template has no AMDGPU metadata note");
    Reader reader(note.data() + mdAt, mdLen);
    Node md = reader.read();
    Node* pipes = md.find("amdpal.pipelines");
    if (!pipes || pipes->kind != Node::Kind::Array || pipes->items.size() != 1) fail("the template is not one PAL pipeline");
    Node& pipe = pipes->items[0];
    Node* stages = pipe.find(".hardware_stages");
    Node* cs = stages ? stages->find(".cs") : nullptr;
    if (!cs || cs->kind != Node::Kind::Map) fail("the template has no compute stage");

    // ---- hashes: one per kernel and configuration
    uint64_t h = mix(0x6434725f70616cull, k.text.size());
    for (uint32_t w : code) h = mix(h, w);
    for (uint64_t v : {uint64_t(k.rsrc1), uint64_t(k.rsrc2), uint64_t(k.rsrc3), uint64_t(k.lds), uint64_t(k.block[0]), uint64_t(k.block[1]),
                       uint64_t(k.block[2]), uint64_t(k.argEntry), uint64_t(k.entry)})
        h = mix(h, v);
    const uint64_t h2 = mix(h, 0x756e69717565ull);
    auto setHash = [&](Node* n) {
        if (!n) return;
        *n = Node::array(); n->items = {Node::uint(h), Node::uint(h2)};
    };
    setHash(pipe.find(".internal_pipeline_hash"));
    if (Node* shaders = pipe.find(".shaders"))
        for (auto& s : shaders->fields) setHash(s.second.find(".api_shader_hash"));

    if (Node* c = cs->find(".checksum_value"); c && c->isInt()) *c = Node::uint(uint32_t(h ^ h >> 32));
    if (Node* xgl = pipe.find(".xgl_cache_info")) setHash(xgl->find(".128_bit_cache_hash"));

    // ---- user data: SGPR 0 the template's GlobalTable, SGPRs 1/2 the argument pointer
    const uint32_t rsrc2 = (k.rsrc2 & ~(0x1fu << 1) & ~(0x1ffu << 15)) | userSgprs << 1 | ((k.lds + 511) / 512) << 15;
    constexpr uint32_t globalTable = 0x10000000u;
    Node* regMap = cs->find(".user_data_reg_map");
    Node* regs = pipe.find(".registers");
    if (regMap) {
        if (regMap->kind != Node::Kind::Array || regMap->items.size() < userSgprs) fail("unexpected .user_data_reg_map");
        if (regMap->items[0].u != globalTable) fail("the template's user SGPR 0 is not the GlobalTable");
        const Node unused = regMap->items.back();  // the template maps only a few SGPRs: its last slot is the unused value
        for (size_t i = userSgprs; i < regMap->items.size(); ++i) regMap->items[i] = unused;
        regMap->items[1] = Node::uint(k.argEntry);
        regMap->items[2] = Node::uint(k.argEntry + 1);
        cs->at(".user_sgprs") = Node::uint(userSgprs);
    } else if (regs && regs->findInt(0x2e12)) {
        // PAL metadata 2.x: the registers themselves (dword offsets: COMPUTE_PGM_RSRC1/2/3, NUM_THREAD_X/Y/Z, USER_DATA_0..)
        Node* u0 = regs->findInt(0x2e40);
        if (!u0 || u0->u != globalTable) fail("the template's COMPUTE_USER_DATA_0 is not the GlobalTable");
        // a user-data register without an entry is not loaded: drop the template's mappings past ours
        std::erase_if(regs->fields, [&](const std::pair<Node, Node>& f) {
            return f.first.isInt() && f.first.u >= 0x2e40 + userSgprs && f.first.u < 0x2e50;
        });
        auto setReg = [&](uint64_t r, uint64_t v) {
            if (Node* n = regs->findInt(r)) { *n = Node::uint(v); return; }
            regs->fields.emplace_back(Node::uint(r), Node::uint(v));
        };
        setReg(0x2e41, k.argEntry); setReg(0x2e42, k.argEntry + 1);
        setReg(0x2e12, k.rsrc1); setReg(0x2e13, rsrc2); setReg(0x2e28, k.rsrc3);
        setReg(0x2e07, k.block[0]); setReg(0x2e08, k.block[1]); setReg(0x2e09, k.block[2]);
    } else {
        fail("the template has neither .user_data_reg_map nor a register map");
    }
    if (Node* limit = pipe.find(".user_data_limit"); limit && limit->isInt() && limit->u < k.argEntry + 2) *limit = Node::uint(k.argEntry + 2);

    // ---- the compute stage (PAL 3.x keys; harmless extras where the driver programs registers from .registers)
    cs->at(".threadgroup_dimensions") = Node::array();
    cs->at(".threadgroup_dimensions").items = {Node::uint(k.block[0]), Node::uint(k.block[1]), Node::uint(k.block[2])};
    cs->at(".wavefront_size") = Node::uint(wave32 ? 32 : 64);
    cs->at(".vgpr_count") = Node::uint((bits(k.rsrc1, 0, 6) + 1) * (wave32 ? 8 : 4));
    cs->at(".sgpr_count") = Node::uint(106);  // gfx10+: SGPRs are not allocated per wave
    cs->at(".lds_size") = Node::uint(k.lds);
    cs->at(".scratch_memory_size") = Node::uint(k.scratch);
    cs->at(".scratch_en") = Node::boolean(k.scratch != 0);
    cs->at(".float_mode") = Node::uint(bits(k.rsrc1, 12, 8));
    cs->at(".debug_mode") = Node::boolean(bits(k.rsrc1, 22, 1));
    if (!gfx12) {
        // gfx12 (RDNA4) dropped these hardware-stage mode keys from its PAL metadata
        cs->at(".dx10_clamp") = Node::boolean(bits(k.rsrc1, 21, 1));
        cs->at(".ieee_mode") = Node::boolean(bits(k.rsrc1, 23, 1));
        cs->at(".fp16_overflow") = Node::boolean(bits(k.rsrc1, 26, 1));
    }
    cs->at(".wgp_mode") = Node::boolean(bits(k.rsrc1, 29, 1));
    cs->at(".mem_ordered") = Node::boolean(bits(k.rsrc1, 30, 1));
    cs->at(".forward_progress") = Node::boolean(bits(k.rsrc1, 31, 1));
    cs->at(".trap_present") = Node::boolean(bits(k.rsrc2, 6, 1));
    if (!gfx12)
        cs->at(".excp_en_msb") = Node::uint(bits(k.rsrc2, 13, 2));
    cs->at(".excp_en") = Node::uint(bits(k.rsrc2, 24, 7));
    cs->at(".image_op") = Node::boolean(bits(k.rsrc3, 31, 1));
    Node& cr = pipe.at(".compute_registers");
    if (cr.kind != Node::Kind::Map) cr = Node::map();
    cr.at(".tgid_x_en") = Node::boolean(bits(k.rsrc2, 7, 1));
    cr.at(".tgid_y_en") = Node::boolean(bits(k.rsrc2, 8, 1));
    cr.at(".tgid_z_en") = Node::boolean(bits(k.rsrc2, 9, 1));
    cr.at(".tg_size_en") = Node::boolean(bits(k.rsrc2, 10, 1));
    cr.at(".tidig_comp_cnt") = Node::uint(bits(k.rsrc2, 11, 2));

    Bytes desc; write(desc, md);
    Bytes rec(12);
    const uint32_t nsz = 7, dsz = uint32_t(desc.size()), type = NT_AMDGPU_METADATA;
    std::memcpy(&rec[0], &nsz, 4); std::memcpy(&rec[4], &dsz, 4); std::memcpy(&rec[8], &type, 4);
    rec.insert(rec.end(), {'A', 'M', 'D', 'G', 'P', 'U', 0, 0});
    rec.insert(rec.end(), desc.begin(), desc.end());
    rec.resize((rec.size() + 3) & ~size_t(3), 0);
    Bytes newNote(note.begin(), note.begin() + long(recAt));
    newNote.insert(newNote.end(), rec.begin(), rec.end());
    newNote.insert(newNote.end(), note.begin() + long(recAt + recLen), note.end());
    note = std::move(newNote);

    // ---- .text and the addresses behind it: loaded sections after .text move up by the growth, rounded to their alignment
    const Shdr oldText = sh[textIx];
    data[textIx] = std::move(text);
    std::vector<Shdr> old = sh;
    sh[textIx].size = data[textIx].size();
    uint64_t end = sh[textIx].addr + sh[textIx].size;
    std::vector<int64_t> shift(eh.shnum, 0);
    std::vector<unsigned> order;
    for (unsigned i = 1; i < eh.shnum; ++i)
        if ((sh[i].flags & SHF_ALLOC) && i != textIx && sh[i].addr >= oldText.addr + oldText.size) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](unsigned a, unsigned b) { return sh[a].addr < sh[b].addr; });
    for (unsigned i : order) {
        const uint64_t a = std::max<uint64_t>(sh[i].addralign, 1);
        const uint64_t want = std::max(sh[i].addr, (end + a - 1) / a * a);
        shift[i] = int64_t(want - sh[i].addr);
        sh[i].addr = want;
        end = want + sh[i].size;
    }
    for (unsigned i = 1; i < eh.shnum; ++i)
        if ((sh[i].flags & SHF_ALLOC) && i != textIx && !shift[i] && sh[i].addr > oldText.addr && sh[i].addr < oldText.addr + sh[textIx].size)
            fail("a loaded section overlaps the grown .text");

    // ---- symbols: the entry at the start of .text spanning it, the rest move with their sections
    if (symIx) {
        Bytes& st = data[symIx];
        const Bytes& names = data[sh[symIx].link < eh.shnum ? sh[symIx].link : 0];
        std::string entryName = "_amdgpu_cs_main";
        if (Node* e = cs->find(".entry_point_symbol"); e && e->kind == Node::Kind::Str) entryName = e->s;
        bool found = false;
        for (size_t p = sizeof(Sym); p + sizeof(Sym) <= st.size(); p += sizeof(Sym)) {
            Sym s = load<Sym>(st, p);
            if (s.shndx == textIx) {
                const char* nm = s.name < names.size() ? reinterpret_cast<const char*>(names.data() + s.name) : "";
                if (entryName == std::string(nm, strnlen(nm, names.size() - std::min<size_t>(s.name, names.size())))) {
                    s.value = sh[textIx].addr; s.size = sh[textIx].size; found = true;
                } else {
                    s.value = sh[textIx].addr; s.size = 0;
                }
            } else if (s.shndx > 0 && s.shndx < eh.shnum) {
                s.value = uint64_t(int64_t(s.value) + shift[s.shndx]);
            }
            store(st, p, s);
        }
        if (!found) fail("the template has no " + entryName + " symbol in .text");
    }

    // ---- file layout: header, program headers, sections in their order, section headers
    Bytes out(sizeof(Ehdr) + ph.size() * sizeof(Phdr), 0);
    for (unsigned i = 1; i < eh.shnum; ++i) {
        const uint64_t a = std::max<uint64_t>(sh[i].addralign, 1);
        if (sh[i].type == SHT_NOBITS) { sh[i].offset = (out.size() + a - 1) / a * a; continue; }
        out.resize((out.size() + a - 1) / a * a, 0);
        sh[i].offset = out.size();
        sh[i].size = data[i].size();
        out.insert(out.end(), data[i].begin(), data[i].end());
    }
    // a program header covers the same sections it covered in the template
    for (auto& p : ph) {
        uint64_t lo = UINT64_MAX, hi = 0, vlo = UINT64_MAX, vhi = 0;
        for (unsigned i = 1; i < eh.shnum; ++i) {
            const bool inFile = old[i].type != SHT_NOBITS && old[i].size && old[i].offset >= p.offset && old[i].offset + old[i].size <= p.offset + p.filesz;
            const bool inMem = (old[i].flags & SHF_ALLOC) && old[i].size && old[i].addr >= p.vaddr && old[i].addr + old[i].size <= p.vaddr + p.memsz;
            if (inFile) { lo = std::min(lo, sh[i].offset); hi = std::max(hi, sh[i].offset + sh[i].size); }
            if (inMem && p.memsz) { vlo = std::min(vlo, sh[i].addr); vhi = std::max(vhi, sh[i].addr + sh[i].size); }
        }
        if (lo != UINT64_MAX) { p.offset = lo; p.filesz = hi - lo; }
        if (vlo != UINT64_MAX) { p.vaddr = p.paddr = vlo; p.memsz = std::max(vhi - vlo, p.filesz); }
    }
    out.resize((out.size() + 7) & ~size_t(7), 0);
    Ehdr ne = eh;
    ne.phoff = ph.empty() ? 0 : sizeof(Ehdr);
    ne.shoff = out.size();
    for (auto& s : sh) { const size_t at2 = out.size(); out.resize(at2 + sizeof(Shdr)); store(out, at2, s); }
    store(out, 0, ne);
    for (size_t i = 0; i < ph.size(); ++i) store(out, sizeof(Ehdr) + i * sizeof(Phdr), ph[i]);
    return out;
}

} // namespace d4r::pal
