// Allocation tracer for the PS Vita build. The public allocators (malloc, calloc, realloc, memalign,
// aligned_alloc) and newlib's reentrant ones (_malloc_r and friends, which some code calls directly)
// are wrapped with -Wl,--wrap. Every request is added to a per-caller table (cumulative bytes and
// count); requests of 1 MB or more are also logged one by one. VitaAllocTraceDump writes the top
// callers into memlog.txt. Match the addresses against the executable with addr2line.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <reent.h>

extern "C" {
void *__real_malloc(std::size_t size);
void *__real_calloc(std::size_t count, std::size_t size);
void *__real_realloc(void *pointer, std::size_t size);
void *__real_memalign(std::size_t alignment, std::size_t size);
void *__real_aligned_alloc(std::size_t alignment, std::size_t size);
void *__real__malloc_r(struct _reent *r, std::size_t size);
void *__real__calloc_r(struct _reent *r, std::size_t count, std::size_t size);
void *__real__realloc_r(struct _reent *r, void *pointer, std::size_t size);
void *__real__memalign_r(struct _reent *r, std::size_t alignment, std::size_t size);
}

namespace {

constexpr std::size_t kTraceBytes = 1024 * 1024;
constexpr int         kSlots = 256;

struct Slot {
    std::uintptr_t caller;
    const char    *kind;
    unsigned long  count;
    unsigned long long bytes;
};

Slot               g_slots[kSlots];
std::atomic_flag   g_lock = ATOMIC_FLAG_INIT;
unsigned long long g_total = 0;
unsigned long long g_large_total = 0;
bool               g_in_log = false;

// The reentrant allocators are also reached from inside newlib's own malloc and friends; those calls
// were already counted (with the real caller) by the public wrapper, so skip them here.
bool FromPublicAllocator(std::uintptr_t caller) {
    const std::uintptr_t starts[] = {
        reinterpret_cast<std::uintptr_t>(&__real_malloc),  reinterpret_cast<std::uintptr_t>(&__real_calloc),
        reinterpret_cast<std::uintptr_t>(&__real_realloc), reinterpret_cast<std::uintptr_t>(&__real_memalign),
        reinterpret_cast<std::uintptr_t>(&__real_aligned_alloc)};
    for (std::uintptr_t start : starts) {
        start &= ~std::uintptr_t{1};
        if (caller >= start && caller < start + 96) return true;
    }
    return false;
}

bool InWrapper(std::uintptr_t caller);
void Record(const char *kind, std::size_t size, void *result, void *caller_pointer) {
    if (g_in_log) return;
    // The inner layers of operator new and malloc show up with the wrappers as callers; skip them.
    if (InWrapper(reinterpret_cast<std::uintptr_t>(caller_pointer))) return; // the fprintf below allocates; don't count or log our own logging
    std::uintptr_t caller = reinterpret_cast<std::uintptr_t>(caller_pointer);
    while (g_lock.test_and_set(std::memory_order_acquire)) {
    }
    g_total += size;
    unsigned index = static_cast<unsigned>((caller >> 1) * 2654435761u) % kSlots;
    for (int probe = 0; probe < kSlots; ++probe, index = (index + 1) % kSlots) {
        Slot &slot = g_slots[index];
        if (slot.caller == caller || slot.caller == 0) {
            slot.caller = caller;
            slot.kind = kind;
            slot.count += 1;
            slot.bytes += size;
            break;
        }
    }
    bool large = size >= kTraceBytes;
    if (large) g_large_total += size;
    unsigned long large_mb = static_cast<unsigned long>(g_large_total >> 20);
    g_lock.clear(std::memory_order_release);
    if (large) {
        g_in_log = true;
        std::fprintf(stderr, "alloc: %s %lu KB -> %p from %p (large total %lu MB)\n", kind,
                     static_cast<unsigned long>(size / 1024), result, caller_pointer, large_mb);
        g_in_log = false;
    }
}

} // namespace

extern "C" {

void *__wrap_malloc(std::size_t size) {
    void *result = __real_malloc(size);
    Record("malloc", size, result, __builtin_return_address(0));
    return result;
}
void *__wrap_calloc(std::size_t count, std::size_t size) {
    void *result = __real_calloc(count, size);
    Record("calloc", count * size, result, __builtin_return_address(0));
    return result;
}
void *__wrap_realloc(void *pointer, std::size_t size) {
    void *result = __real_realloc(pointer, size);
    Record("realloc", size, result, __builtin_return_address(0));
    return result;
}
void *__wrap_memalign(std::size_t alignment, std::size_t size) {
    void *result = __real_memalign(alignment, size);
    Record("memalign", size, result, __builtin_return_address(0));
    return result;
}
void *__wrap_aligned_alloc(std::size_t alignment, std::size_t size) {
    void *result = __real_aligned_alloc(alignment, size);
    Record("aligned_alloc", size, result, __builtin_return_address(0));
    return result;
}
void *__wrap__malloc_r(struct _reent *r, std::size_t size) {
    void *result = __real__malloc_r(r, size);
    void *caller = __builtin_return_address(0);
    if (!FromPublicAllocator(reinterpret_cast<std::uintptr_t>(caller))) Record("_malloc_r", size, result, caller);
    return result;
}
void *__wrap__calloc_r(struct _reent *r, std::size_t count, std::size_t size) {
    void *result = __real__calloc_r(r, count, size);
    void *caller = __builtin_return_address(0);
    if (!FromPublicAllocator(reinterpret_cast<std::uintptr_t>(caller))) Record("_calloc_r", count * size, result, caller);
    return result;
}
void *__wrap__realloc_r(struct _reent *r, void *pointer, std::size_t size) {
    void *result = __real__realloc_r(r, pointer, size);
    void *caller = __builtin_return_address(0);
    if (!FromPublicAllocator(reinterpret_cast<std::uintptr_t>(caller))) Record("_realloc_r", size, result, caller);
    return result;
}
void *__wrap__memalign_r(struct _reent *r, std::size_t alignment, std::size_t size) {
    void *result = __real__memalign_r(r, alignment, size);
    void *caller = __builtin_return_address(0);
    if (!FromPublicAllocator(reinterpret_cast<std::uintptr_t>(caller))) Record("_memalign_r", size, result, caller);
    return result;
}

} // extern "C"

namespace dc::platform {

// Writes the callers that asked for the most memory (cumulative, frees not subtracted).
void VitaAllocTraceDump(std::FILE *log) {
    Slot top[16] = {};
    unsigned long long total;
    while (g_lock.test_and_set(std::memory_order_acquire)) {
    }
    total = g_total;
    for (const Slot &slot : g_slots) {
        if (slot.caller == 0) continue;
        for (int i = 0; i < 16; ++i) {
            if (slot.bytes > top[i].bytes) {
                for (int j = 15; j > i; --j) top[j] = top[j - 1];
                top[i] = slot;
                break;
            }
        }
    }
    g_lock.clear(std::memory_order_release);
    std::fprintf(log, "alloc top callers (cumulative %.1f MB requested):\n", total / 1048576.0);
    for (const Slot &slot : top) {
        if (slot.caller == 0) break;
        std::fprintf(log, "  %08lx %-13s %8.1f MB in %lu calls\n", static_cast<unsigned long>(slot.caller),
                     slot.kind, slot.bytes / 1048576.0, slot.count);
    }
    std::fflush(log);
}

} // namespace dc::platform

// operator new: libstdc++'s version calls malloc, which would hide the real caller, so wrap it too.
extern "C" {
void *__real__Znwj(std::size_t size);
void *__real__Znaj(std::size_t size);
void *__wrap__Znwj(std::size_t size) {
    void *result = __real__Znwj(size);
    Record("new", size, result, __builtin_return_address(0));
    return result;
}
void *__wrap__Znaj(std::size_t size) {
    void *result = __real__Znaj(size);
    Record("new[]", size, result, __builtin_return_address(0));
    return result;
}
}

namespace {
bool InWrapper(std::uintptr_t caller) {
    const std::uintptr_t starts[] = {reinterpret_cast<std::uintptr_t>(&__wrap_malloc),
                                     reinterpret_cast<std::uintptr_t>(&__wrap__Znwj),
                                     reinterpret_cast<std::uintptr_t>(&__wrap__Znaj),
                                     reinterpret_cast<std::uintptr_t>(&__real__Znwj),
                                     reinterpret_cast<std::uintptr_t>(&__real__Znaj)};
    for (std::uintptr_t start : starts) {
        start &= ~std::uintptr_t{1};
        if (caller >= start && caller < start + 64) return true;
    }
    return false;
}
} // namespace
