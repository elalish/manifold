// Copyright 2026 The Manifold Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "parallel.h"
#include "vec.h"

// The search of the 2D arrangement for edges that are near each other, and
// its sort. They are here so that tests can call them.
namespace manifold {

// A point of the grid.
struct IVec {
  int64_t x, y;
};
inline IVec operator-(IVec a, IVec b) { return {a.x - b.x, a.y - b.y}; }

// Sorts v. The vertices of a contour come in runs that rise or fall, and so do
// its edges. Where the runs are long, this merges them, which takes a pass over
// v for each doubling of their length. Equal elements come in any order.
template <typename T, typename Less>
void SortRuns(std::vector<T>& v, Less less) {
  const size_t n = v.size();
  // Runs shorter than this on average are not worth finding.
  const size_t minRun = 32;
  if (n < 2 * minRun) return std::sort(v.begin(), v.end(), less);
  std::vector<size_t> starts = {0};
  for (size_t i = 0; i < n && starts.size() * minRun <= n + minRun;) {
    size_t j = i + 1;
    if (j < n && less(v[j], v[i])) {
      // Strictly falling, so that equal elements keep their order.
      while (j + 1 < n && less(v[j + 1], v[j])) ++j;
      std::reverse(v.begin() + i, v.begin() + ++j);
    } else {
      while (j < n && !less(v[j], v[j - 1])) ++j;
    }
    starts.push_back(j);
    i = j;
  }
  if (starts.back() < n) return manifold::stable_sort(v.begin(), v.end(), less);
  if (starts.size() <= 2) return;
  std::vector<T> from(n);
  while (starts.size() > 2) {
    v.swap(from);
    const size_t numPair = starts.size() / 2;
    for_each_n(autoPolicy(n, 1e5), countAt(0_uz), numPair, [&](size_t k) {
      const auto first = from.begin() + starts[2 * k];
      const auto mid = from.begin() + starts[2 * k + 1];
      // The last run has no partner if their number is odd.
      const auto last =
          from.begin() + starts[std::min(2 * k + 2, starts.size() - 1)];
      std::merge(first, mid, mid, last, v.begin() + starts[2 * k], less);
    });
    for (size_t k = 1; k <= numPair; ++k)
      starts[k] = starts[std::min(2 * k, starts.size() - 1)];
    starts.resize(numPair + 1);
  }
}

// A box around an item, in grid steps. In a strip, lo and hi may be those of
// the item's part in that strip only.
struct Span {
  int64_t lo, hi;       // in x
  int64_t bottom, top;  // in y, of the whole item
  int id;
  int below;  // which of Strips::below is its span in the strip below, or -1
};

// A strip has about this many items, if they are short.
constexpr int kPerStrip = 64;
// The items are in at most about this many strips each, on average.
constexpr int kStripsPerItem = 8;

// A strip whose spans each lie over more than this many times kPerStrip
// others, on average, is cut into lower strips. Then the strips are built
// again, at most kMaxCut times. These change the cost only, not what the
// strips give.
constexpr int kDeep = 4;
constexpr int kMaxCut = 3;

// Horizontal strips. Each lists the spans of the items that reach into it, in
// the order of where they start in x. So the items that overlap one of them
// in a strip follow it there, up to the first that starts after its end.
// Items that are far apart in y share no strip. The strips are of equal
// height, but for the ones that held a deep stack of spans: each of those is
// cut into lower strips where its spans are.
struct Strips {
  int64_t bottom = 0;  // of the lowest strip
  int shift = 0;       // a strip is 2^shift grid rows high, if none is cut
  // The first row of each strip and the end of the last, if some are cut.
  std::vector<int64_t> row;
  int numCut = 0;             // how many times Build cut strips and built again
  std::vector<size_t> start;  // of each strip in `spans`, and the end of all
  Vec<Span> spans;
  // The x-range of an item in the strip below, for each span that has one.
  std::vector<std::pair<int64_t, int64_t>> below;
  // For each span, the last one before it in `spans` that ends further right,
  // or the last of the strip before. Only after SetWider. ForReaching moves
  // these links further back.
  Vec<int> wider;
  // Whether each strip has many spans that each lie over more than kPerStrip
  // others, on average.
  std::vector<char> isDeep;
  // For each span and each of its item's two keys, the first span after it
  // in its strip whose item has another such key. Only after SetRuns, and
  // only in the strips that are deep.
  Vec<std::array<int, 2>> runs;
  // Up to this many items in one strip skip the passes of Build. A test sets
  // it to 0 to compare.
  size_t maxDirect = kDeep * kPerStrip;

  size_t NumStrip() const { return start.empty() ? 0 : start.size() - 1; }
  int64_t StripOf(int64_t y) const {
    if (row.empty()) return (y - bottom) >> shift;
    return std::upper_bound(row.begin(), row.end(), y) - row.begin() - 1;
  }
  int64_t Row(int64_t strip) const {
    return row.empty() ? bottom + (strip << shift) : row[strip];
  }

  // spanOf(i, y0, y1) is the box of item i if it is between the rows y0 and
  // y1, and otherwise a box that holds its part between them. It gives the
  // same top and bottom for any rows.
  template <typename SpanOf>
  void Build(size_t num, SpanOf spanOf) {
    // Nothing is left of the strips of a build before, but their buffers.
    start.clear();
    runs.clear(false);
    if (num == 0) return;
    const int64_t kMin = std::numeric_limits<int64_t>::min();
    const int64_t kMax = std::numeric_limits<int64_t>::max();
    // The items go in chunks, which threads share. The chunks are the same
    // for any number of threads, and so is the result.
    constexpr size_t kMaxChunk = 16;
    const size_t numChunk = std::min(kMaxChunk, num / 4096 + 1);
    const auto forChunks = [&](auto f) {
      for_each_n(autoPolicy(num, 1e4), countAt(0_uz), numChunk, [&](size_t c) {
        f(c, num * c / numChunk, num * (c + 1) / numChunk);
      });
    };
    struct Size {
      int64_t low = std::numeric_limits<int64_t>::max();
      int64_t high = std::numeric_limits<int64_t>::min();
      double total = 0, slanted = 0;
    };
    Size sizes[kMaxChunk];
    forChunks([&](size_t c, size_t first, size_t last) {
      Size size;
      for (size_t i = first; i < last; ++i) {
        const Span span = spanOf(i, kMin, kMax);
        size.low = std::min(size.low, span.bottom);
        size.high = std::max(size.high, span.top);
        const int64_t tall = span.top - span.bottom;
        size.total += static_cast<double>(tall);
        size.slanted += static_cast<double>(std::min(tall, span.hi - span.lo));
      }
      sizes[c] = size;
    });
    Size all;
    for (size_t c = 0; c < numChunk; ++c) {
      all.low = std::min(all.low, sizes[c].low);
      all.high = std::max(all.high, sizes[c].high);
      all.total += sizes[c].total;
      all.slanted += sizes[c].slanted;
    }
    bottom = all.low;
    // A horizontal line meets total / height items on average, and each
    // strip holds that many spans or more. So if that is many, the strips are
    // higher. They are less so where the tall items are slanted, since a
    // strip cuts a slanted item into a narrow part, and an upright one into
    // parts as wide as itself.
    const double height = static_cast<double>(all.high - all.low) + 1;
    const double perItem =
        1 + (kStripsPerItem - 1) * all.slanted / (all.total + 1);
    double fit =
        num / std::max<double>(kPerStrip, all.total / height / perItem);
    // Not past 62, so that a strip's height is an int64_t for any constants.
    for (shift = 0; fit < height && shift < 62; fit *= 2) ++shift;
    const size_t numWhole = ((all.high - bottom) >> shift) + 1;
    row.clear();
    const auto less = [](const Span& p, const Span& q) {
      return p.lo != q.lo ? p.lo < q.lo : p.id < q.id;
    };
    // One strip of so few spans is never cut, and each item's span in it is
    // its box. This gives what the passes below give then, without them.
    if (numWhole == 1 && num <= maxDirect) {
      numCut = 0;
      start.assign({0, num});
      below.clear();
      isDeep.assign(1, 0);
      spans.resize_nofill(num);
      for (size_t i = 0; i < num; ++i) {
        spans[i] = spanOf(i, kMin, kMax);
        spans[i].below = -1;
      }
      if (!std::is_sorted(spans.begin(), spans.end(), less))
        std::sort(spans.begin(), spans.end(), less);
      return;
    }
    for (numCut = 0;; ++numCut) {
      const size_t numStrip = row.empty() ? numWhole : row.size() - 1;
      // For each chunk and strip: how many spans the chunk has in the strip,
      // and from there, where its next span in the strip goes.
      std::vector<size_t> next(numChunk * numStrip, 0);
      // How many spans of the chunks before each have a span below them.
      size_t numBelow[kMaxChunk + 1] = {};
      forChunks([&](size_t c, size_t first, size_t last) {
        size_t* count = next.data() + c * numStrip;
        size_t numAbove = 0;
        for (size_t i = first; i < last; ++i) {
          const Span span = spanOf(i, kMin, kMax);
          const int64_t top = StripOf(span.top);
          for (int64_t s = StripOf(span.bottom); s <= top; ++s) ++count[s];
          numAbove += top - StripOf(span.bottom);
        }
        numBelow[c + 1] = numAbove;
      });
      start.resize(numStrip + 1);
      size_t numSpan = 0;
      for (size_t s = 0; s < numStrip; ++s) {
        start[s] = numSpan;
        for (size_t c = 0; c < numChunk; ++c) {
          const size_t count = next[c * numStrip + s];
          next[c * numStrip + s] = numSpan;
          numSpan += count;
        }
      }
      start[numStrip] = numSpan;
      for (size_t c = 0; c < numChunk; ++c) numBelow[c + 1] += numBelow[c];
      spans.resize_nofill(numSpan);
      below.resize(numBelow[numChunk]);
      forChunks([&](size_t c, size_t first, size_t last) {
        size_t* place = next.data() + c * numStrip;
        int nextBelow = numBelow[c];
        for (size_t i = first; i < last; ++i) {
          const Span span = spanOf(i, kMin, kMax);
          const int64_t low = StripOf(span.bottom), top = StripOf(span.top);
          for (int64_t s = low; s <= top; ++s) {
            Span& in = spans[place[s]++];
            in = low == top ? span : spanOf(i, Row(s), Row(s + 1) - 1);
            in.below = s > low ? nextBelow - 1 : -1;
            if (s < top) below[nextBelow++] = {in.lo, in.hi};
          }
        }
      });
      // Where to cut each strip: `parts` equal parts between the rows lo and
      // hi, or not at all.
      struct Cut {
        int64_t lo, hi, parts = 1;
      };
      std::vector<Cut> cuts(numStrip);
      isDeep.assign(numStrip, 0);
      for_each_n(
          autoPolicy(numSpan, 1e4), countAt(0_uz), numStrip, [&](size_t s) {
            const auto first = spans.begin() + start[s];
            const auto last = spans.begin() + start[s + 1];
            // The items come in the order of where they start, or nearly, so
            // most strips are in order already.
            if (!std::is_sorted(first, last, less))
              std::sort(first, last, less);
            const double count = last - first;
            if (count <= kDeep * kPerStrip) return;
            // How many spans lie over a span on average: twice the pairs
            // that ForPairs would look at, for each span. The search for the
            // last of them goes outward from the span, since most are few.
            double pairs = 0;
            for (auto p = first; p != last; ++p) {
              const size_t num = last - p;
              size_t step = 1;
              while (step < num && p[step].lo <= p->hi) step *= 2;
              pairs += std::partition_point(
                           p + step / 2 + 1, p + std::min(step, num),
                           [p](const Span& q) { return q.lo <= p->hi; }) -
                       (p + 1);
            }
            const double deep = 2 * pairs / count;
            isDeep[s] = deep > kPerStrip;
            if (numCut == kMaxCut || deep <= kDeep * kPerStrip) return;
            // The rows that hold the spans that do not pass through the whole
            // strip.
            Cut& cut = cuts[s];
            cut = {Row(s + 1), Row(s), 1};
            for (auto p = first; p != last; ++p) {
              if (p->bottom > Row(s)) cut.lo = std::min(cut.lo, p->bottom);
              if (p->top < Row(s + 1) - 1)
                cut.hi = std::max(cut.hi, p->top + 1);
            }
            if (cut.lo == Row(s + 1)) cut.lo = Row(s);
            if (cut.hi == Row(s)) cut.hi = Row(s + 1);
            if (cut.lo >= cut.hi) cut = {Row(s), Row(s + 1), 1};
            // How many times the height from lo to hi the spans are tall
            // there, in all.
            double tall = 0;
            for (auto p = first; p != last; ++p)
              tall += static_cast<double>(std::max<int64_t>(
                  0,
                  std::min(p->top + 1, cut.hi) - std::max(p->bottom, cut.lo)));
            tall /= static_cast<double>(cut.hi - cut.lo);
            // Halves the parts until the stack is low, but not so often that
            // the tall spans become more spans than the strip has now.
            while (deep > 2 * cut.parts * kPerStrip &&
                   2 * cut.parts * tall <= count &&
                   cut.hi - cut.lo >= 2 * cut.parts)
              cut.parts *= 2;
          });
      std::vector<int64_t> rows;
      for (size_t s = 0; s < numStrip; ++s) {
        rows.push_back(Row(s));
        const Cut& cut = cuts[s];
        if (cut.parts == 1) continue;
        if (cut.lo > Row(s)) rows.push_back(cut.lo);
        for (int64_t part = 1; part < cut.parts; ++part)
          rows.push_back(cut.lo + (cut.hi - cut.lo) / cut.parts * part);
        if (cut.hi < Row(s + 1)) rows.push_back(cut.hi);
      }
      // A cut adds at most two strips more than a part in kPerStrip of the
      // strip's spans, so the strips stay far fewer than the spans. Lower
      // strips can show a stack that the pairs of the whole strip hid, so the
      // next build looks again, kMaxCut times at most.
      if (rows.size() == numStrip) return;
      rows.push_back(Row(numStrip));
      row = std::move(rows);
    }
  }

  // Calls f with the ids of each two items whose spans overlap in the strip,
  // unless their spans overlap in a strip below too, where f got them
  // already. So f gets a pair once, in the lowest strip where its spans
  // overlap. The next strip down does not tell that alone: two slanted items
  // side by side have wide spans in a high strip and narrow ones in a low
  // strip, so their spans can overlap above and below a strip that was cut.
  // A pair that skip(id, id) is not 0 for is left out, before the look below.
  // If it is 1 or 2, every item that has the second item's first or second
  // key is left out with the first item, and after SetRuns the scan of a deep
  // strip steps over a run of such spans at once. So a span meets a run once
  // for each other span before it, not once for each span of the run.
  template <typename F, typename Skip>
  void ForPairs(size_t strip, F f, Skip skip) const {
    const bool hasRuns = !runs.empty() && isDeep[strip];
    const Span* last = spans.data() + start[strip + 1];
    for (const Span* p = spans.data() + start[strip]; p != last; ++p) {
      for (const Span* q = p + 1; q != last && q->lo <= p->hi; ++q) {
        if (q->bottom > p->top || p->bottom > q->top) continue;
        if (const int key = skip(p->id, q->id)) {
          if (hasRuns) q = spans.data() + runs[q - spans.data()][key - 1] - 1;
          continue;
        }
        // Both have a span in this many strips below. A span's ranges in
        // those are in `below`, each before the one above it.
        const int64_t num = strip - StripOf(std::max(p->bottom, q->bottom));
        bool given = false;
        for (int64_t k = 0; k < num && !given; ++k)
          given = below[p->below - k].first <= below[q->below - k].second &&
                  below[q->below - k].first <= below[p->below - k].second;
        if (!given) f(p->id, q->id);
      }
    }
  }

  // keys(id) is the two keys of an item.
  template <typename Keys>
  void SetRuns(Keys keys) {
    if (std::none_of(isDeep.begin(), isDeep.end(),
                     [](char deep) { return deep == 1; }))
      return;
    runs.resize_nofill(spans.size());
    for_each_n(autoPolicy(spans.size(), 1e4), countAt(0_uz), NumStrip(),
               [&](size_t s) {
                 if (!isDeep[s]) return;
                 const int to = start[s + 1];
                 for (int k = to - 1; k >= static_cast<int>(start[s]); --k) {
                   runs[k] = {k + 1, k + 1};
                   if (k + 1 == to) continue;
                   const auto here = keys(spans[k].id);
                   const auto next = keys(spans[k + 1].id);
                   for (const int i : {0, 1})
                     if (here[i] == next[i]) runs[k][i] = runs[k + 1][i];
                 }
               });
  }

  void SetWider() {
    wider.resize_nofill(spans.size());
    for_each_n(autoPolicy(spans.size(), 1e4), countAt(0_uz), NumStrip(),
               [&](size_t s) {
                 const int from = start[s], to = start[s + 1];
                 for (int k = from; k < to; ++k) {
                   int j = k - 1;
                   while (j >= from && spans[j].hi <= spans[k].hi) j = wider[j];
                   wider[k] = j;
                 }
               });
  }

  // Calls f with each span of the strip that starts at `to` or left of it and
  // ends at `from` or right of it. It skips the others by `wider`, which
  // SetWider must have set: the spans between a span and its `wider` end no
  // further right. Each span that it skips then links to where the skips
  // after it end, so that no later call follows them one by one. For that,
  // `from` must not fall from one call for a strip to the next. Returns how
  // many spans it looked at, which the arrangement only passes on to the
  // tests of the cost.
  template <typename F>
  size_t ForReaching(size_t strip, int64_t from, int64_t to, F f) {
    const int first = start[strip];
    int k = std::partition_point(
                spans.begin() + first, spans.begin() + start[strip + 1],
                [to](const Span& span) { return span.lo <= to; }) -
            spans.begin() - 1;
    size_t numSeen = 0;
    for (; k >= first; ++numSeen) {
      if (spans[k].hi >= from) {
        f(spans[k--]);
        continue;
      }
      int end = wider[k];
      for (; end >= first && spans[end].hi < from; ++numSeen) end = wider[end];
      while (k != end) k = std::exchange(wider[k], end);
    }
    return numSeen;
  }
};

// The box of the segment from a to b, where a is not right of b, or the box
// of its part between the rows y0 and y1 if it is not all between them, with
// a margin of `reach` or more. So if two segments cross, touch or are within
// twice `reach` of each other, then the point halfway between their nearest
// points is in both of their spans in its strip.
inline Span SegmentSpan(IVec a, IVec b, int id, int64_t reach, int64_t y0,
                        int64_t y1) {
  Span span = {a.x - reach,
               b.x + reach,
               std::min(a.y, b.y) - reach,
               std::max(a.y, b.y) + reach,
               id,
               -1};
  // A level or upright segment is as wide in a strip as it is in all.
  if (a.y == b.y || a.x == b.x || (span.bottom >= y0 && span.top <= y1))
    return span;
  // Where the segment is at a height, or its end if it does not go that far.
  // This is off by less than 16 grid steps: the differences are below 2^54,
  // and the roundings add up to less than 2^-50 of them.
  const double dx = static_cast<double>(b.x - a.x);
  const double dy = static_cast<double>(b.y - a.y);
  const auto xAt = [&](int64_t y) {
    const double place =
        std::min(1.0, std::max(0.0, static_cast<double>(y - a.y) / dy));
    return static_cast<int64_t>(
        std::rint(static_cast<double>(a.x) + place * dx));
  };
  // A point of the strip within `reach` of the segment is within `reach` of a
  // point of it between these heights.
  const int64_t x0 = xAt(y0 - reach - 1), x1 = xAt(y1 + reach + 1);
  span.lo = std::max(span.lo, std::min(x0, x1) - reach - 16);
  span.hi = std::min(span.hi, std::max(x0, x1) + reach + 16);
  return span;
}

}  // namespace manifold
