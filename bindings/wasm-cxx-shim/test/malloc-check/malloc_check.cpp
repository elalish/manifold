// test/malloc-check/malloc_check.cpp
//
// Checks that the shim's malloc copes with something else in the same
// module growing linear memory between its own sbrk calls. That is
// what happens when a Rust program on wasm32-unknown-unknown links the
// shim: Rust's System allocator calls memory.grow directly and keeps
// the new pages for itself, so the heap the shim's dlmalloc grows is
// no longer contiguous.
//
// The "foreign" allocator here is __builtin_wasm_memory_grow plus a
// fill pattern. The tests check that malloc never hands out a byte of
// a foreign region, that the pattern survives every malloc, realloc
// and free, and that the heap carries on above the foreign regions.
//
// Compiled as C++ for WCS_TEST's static registration. Uses only the
// shim's C headers. malloc, realloc and free go through volatile
// function pointers so clang cannot drop an allocation whose result
// it can see is only compared.

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <wcs-test.h>

namespace {

constexpr size_t kPage = 65536;
constexpr unsigned char kForeignByte = 0xA5;

void* (*volatile malloc_fn)(size_t) = malloc;
void* (*volatile realloc_fn)(void*, size_t) = realloc;
void (*volatile free_fn)(void*) = free;

struct Region {
  uintptr_t begin;
  uintptr_t end;
};

constexpr int kMaxForeign = 16;
Region foreign[kMaxForeign];
int num_foreign = 0;
size_t foreign_pages = 0;

// Grows memory by `pages` behind malloc's back and fills the new pages.
bool GrowForeign(size_t pages) {
  if (num_foreign == kMaxForeign) return false;
  size_t old = __builtin_wasm_memory_grow(0, pages);
  if (old == SIZE_MAX) return false;
  Region r{old * kPage, (old + pages) * kPage};
  memset(reinterpret_cast<void*>(r.begin), kForeignByte, r.end - r.begin);
  foreign[num_foreign++] = r;
  foreign_pages += pages;
  return true;
}

bool OverlapsForeign(const void* p, size_t n) {
  uintptr_t b = reinterpret_cast<uintptr_t>(p);
  for (int i = 0; i < num_foreign; ++i) {
    if (b < foreign[i].end && foreign[i].begin < b + n) return true;
  }
  return false;
}

bool ForeignIntact() {
  for (int i = 0; i < num_foreign; ++i) {
    const unsigned char* p =
        reinterpret_cast<const unsigned char*>(foreign[i].begin);
    for (uintptr_t j = 0; j < foreign[i].end - foreign[i].begin; ++j) {
      if (p[j] != kForeignByte) return false;
    }
  }
  return true;
}

bool Filled(const void* p, size_t n, unsigned char c) {
  const unsigned char* b = static_cast<const unsigned char*>(p);
  for (size_t i = 0; i < n; ++i) {
    if (b[i] != c) return false;
  }
  return true;
}

// Sizes from a small-bin request up to several pages, so some requests
// fit in the current top chunk and some make dlmalloc call sbrk.
size_t SizeFor(int i) {
  static const size_t sizes[] = {24, 200, 1000, 5000, 70000, 150000, 300000};
  return sizes[i % 7];
}

}  // namespace

// Allocations interleaved with foreign growth: every six mallocs, the
// "other allocator" takes one page or two, alternating. Then realloc
// and free.
WCS_TEST(Malloc, ForeignGrowthBetweenMallocs) {
  constexpr int kBlocks = 42;
  void* blocks[kBlocks];
  size_t sizes[kBlocks];
  uintptr_t highest_end = 0;

  for (int i = 0; i < kBlocks; ++i) {
    if (i % 6 == 0) WCS_REQUIRE(GrowForeign(1 + (i / 6) % 2));
    sizes[i] = SizeFor(i);
    blocks[i] = malloc_fn(sizes[i]);
    WCS_REQUIRE(blocks[i] != nullptr);
    WCS_CHECK_EQ(reinterpret_cast<uintptr_t>(blocks[i]) % 16, 0u);
    WCS_CHECK(!OverlapsForeign(blocks[i], sizes[i]));
    memset(blocks[i], i, sizes[i]);
    uintptr_t end = reinterpret_cast<uintptr_t>(blocks[i]) + sizes[i];
    if (end > highest_end) highest_end = end;
  }
  WCS_REQUIRE_EQ(num_foreign, 7);
  WCS_REQUIRE_EQ(foreign_pages, 10u);
  WCS_CHECK(ForeignIntact());
  // The heap went on growing past the foreign regions rather than
  // stopping at the first one.
  WCS_CHECK_GT(highest_end, foreign[num_foreign - 1].end);
  for (int i = 0; i < kBlocks; ++i) {
    WCS_CHECK(Filled(blocks[i], sizes[i], static_cast<unsigned char>(i)));
  }

  // Grow every other block, with more foreign growth in between, so
  // some reallocs have to move.
  for (int i = 0; i < kBlocks; i += 2) {
    if (i % 8 == 0) WCS_REQUIRE(GrowForeign(1));
    size_t bigger = sizes[i] * 2 + 100000;
    void* p = realloc_fn(blocks[i], bigger);
    WCS_REQUIRE(p != nullptr);
    WCS_CHECK(!OverlapsForeign(p, bigger));
    WCS_CHECK(Filled(p, sizes[i], static_cast<unsigned char>(i)));
    memset(p, i, bigger);
    blocks[i] = p;
    sizes[i] = bigger;
  }
  WCS_REQUIRE_EQ(num_foreign, 13);
  WCS_CHECK(ForeignIntact());
  for (int i = 0; i < kBlocks; ++i) {
    WCS_CHECK(Filled(blocks[i], sizes[i], static_cast<unsigned char>(i)));
    free_fn(blocks[i]);
  }
  WCS_CHECK(ForeignIntact());
}

// Runs after ForeignGrowthBetweenMallocs and needs the blocks it freed
// and the foreign regions it left. That free space is split into
// segments by the foreign regions. Smaller requests must reuse it
// without growing memory or touching the foreign pages, and a request
// bigger than any free chunk must grow memory.
WCS_TEST(Malloc, ReuseAfterForeignGrowth) {
  WCS_REQUIRE_EQ(num_foreign, 13);
  const size_t pages_before = __builtin_wasm_memory_size(0);
  void* small[64];
  for (int i = 0; i < 64; ++i) {
    small[i] = malloc_fn(SizeFor(i));
    WCS_REQUIRE(small[i] != nullptr);
    WCS_CHECK(!OverlapsForeign(small[i], SizeFor(i)));
    memset(small[i], 0x5A, SizeFor(i));
  }
  WCS_CHECK_EQ(__builtin_wasm_memory_size(0), pages_before);

  constexpr size_t kBig = 4 * 1024 * 1024;
  void* big = malloc_fn(kBig);
  WCS_REQUIRE(big != nullptr);
  WCS_CHECK(!OverlapsForeign(big, kBig));
  WCS_CHECK_GT(__builtin_wasm_memory_size(0), pages_before);
  memset(big, 0x3C, kBig);
  for (int i = 0; i < 64; ++i) {
    WCS_CHECK(Filled(small[i], SizeFor(i), 0x5A));
  }
  WCS_CHECK(Filled(big, kBig, 0x3C));
  WCS_CHECK(ForeignIntact());
  for (int i = 0; i < 64; ++i) free_fn(small[i]);
  free_fn(big);
  WCS_CHECK(ForeignIntact());
}
