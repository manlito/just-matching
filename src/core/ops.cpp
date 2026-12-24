// Host forms of the operations a backend may leave to the base class (see core/ops.h).
#include "core/ops.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "core/assignment.h"

namespace jmt {
namespace {

std::vector<float> read(const TensorPtr& t) {
  std::vector<float> v(t->size());
  if (!v.empty()) t->read(v.data());
  return v;
}

}  // namespace

TensorPtr Ops::rotary_keypoints(const TensorPtr& x, const TensorPtr& cos, const TensorPtr& sin, int heads) {
  const int pairs = x->c / heads / 2;
  if (cos->n() != x->n() || cos->c != pairs || sin->n() != x->n() || sin->c != pairs)
    throw std::runtime_error("rotary: shape mismatch");
  std::vector<float> v = read(x);
  rotary_rows(v.data(), read(cos).data(), read(sin).data(), x->n(), heads, pairs);
  return upload(v.data(), x->h, x->w, x->c);
}

TensorPtr Ops::gather_rows(const TensorPtr& x, const std::vector<int>& rows) {
  const std::vector<float> v = read(x);
  std::vector<float> out(rows.size() * static_cast<size_t>(x->c));
  for (size_t r = 0; r < rows.size(); ++r) {
    if (rows[r] < 0 || rows[r] >= x->n()) throw std::runtime_error("gather_rows: index out of range");
    std::copy_n(v.data() + static_cast<size_t>(rows[r]) * x->c, x->c, out.data() + r * x->c);
  }
  return upload(out.data(), 1, static_cast<int>(rows.size()), x->c);
}

void Ops::assignment(const TensorPtr& a, const TensorPtr& b, const TensorPtr& za, const TensorPtr& zb,
                     std::vector<int>* best0, std::vector<float>* max0, std::vector<int>* best1,
                     std::vector<float>* max1) {
  if (a->c != b->c || za->n() != a->n() || zb->n() != b->n() || za->c != 1 || zb->c != 1)
    throw std::runtime_error("assignment: shape mismatch");
  assignment_host(read(a).data(), a->n(), read(b).data(), b->n(), a->c, read(za).data(), read(zb).data(),
                  [](int n, const std::function<void(int, int)>& fn) { if (n > 0) fn(0, n); }, best0, max0, best1, max1);
}

void Ops::sparse_nearest(const std::vector<PointPair>& a, const std::vector<PointPair>& b,
                         std::vector<int>& best0, std::vector<int>& best1) {
  best0.assign(a.size(), -1);
  best1.assign(b.size(), -1);
  // Contiguous coordinates let the compiler vectorize the distance loop over b.
  std::vector<float> bx(b.size()), by(b.size()), bu(b.size()), bv(b.size());
  for (size_t j = 0; j < b.size(); ++j) {
    bx[j] = b[j][0], by[j] = b[j][1], bu[j] = b[j][2], bv[j] = b[j][3];
  }
  std::vector<float> row(b.size()), col_min(b.size(), INFINITY);
  for (size_t i = 0; i < a.size(); ++i) {
    const auto [x, y, u, v] = a[i];
    for (size_t j = 0; j < b.size(); ++j) {
      const float dx = x - bx[j], dy = y - by[j], du = u - bu[j], dv = v - bv[j];
      row[j] = dx * dx + dy * dy + du * du + dv * dv;
    }
    // Branch-free, so it vectorizes; the first j at the smallest distance is then looked up. A distance that
    // is not a number never wins, as with a plain comparison.
    constexpr size_t kLanes = 16;
    float lane[kLanes];
    std::fill(lane, lane + kLanes, INFINITY);
    size_t j = 0;
    for (; j + kLanes <= b.size(); j += kLanes)
      for (size_t l = 0; l < kLanes; ++l) lane[l] = row[j + l] < lane[l] ? row[j + l] : lane[l];
    for (; j < b.size(); ++j) lane[0] = row[j] < lane[0] ? row[j] : lane[0];
    const float row_min = *std::min_element(lane, lane + kLanes);
    if (row_min < INFINITY) best0[i] = static_cast<int>(std::find(row.begin(), row.end(), row_min) - row.begin());
    const float* const d = row.data();
    float* const nearest = col_min.data();
    int* const arg = best1.data();
    const int row_index = static_cast<int>(i);
    for (j = 0; j < b.size(); ++j) {
      const bool closer = d[j] < nearest[j];
      arg[j] = closer ? row_index : arg[j];
      nearest[j] = closer ? d[j] : nearest[j];
    }
  }
}

}  // namespace jmt
