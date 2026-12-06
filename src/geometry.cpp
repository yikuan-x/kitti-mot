#include "mot/geometry.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mot {
namespace {

void validate(const Box& b) {
  if (!b.finite()) throw std::invalid_argument("box has non-finite coordinates");
  if (b.x2 < b.x1 || b.y2 < b.y1) throw std::invalid_argument("box is inverted (x2<x1 or y2<y1)");
}

struct Terms {
  double inter, uni, iou;
  double areaA, areaB;
};

Terms terms(const Box& a, const Box& b) {
  validate(a);
  validate(b);
  const double ax1 = a.x1, ay1 = a.y1, ax2 = a.x2, ay2 = a.y2;
  const double bx1 = b.x1, by1 = b.y1, bx2 = b.x2, by2 = b.y2;
  const double iw = std::max(0.0, std::min(ax2, bx2) - std::max(ax1, bx1));
  const double ih = std::max(0.0, std::min(ay2, by2) - std::max(ay1, by1));
  Terms t;
  t.areaA = (ax2 - ax1) * (ay2 - ay1);
  t.areaB = (bx2 - bx1) * (by2 - by1);
  t.inter = iw * ih;
  t.uni = t.areaA + t.areaB - t.inter;
  t.iou = t.uni > 0.0 ? t.inter / t.uni : 0.0;
  return t;
}

}  // namespace

double iou(const Box& a, const Box& b) { return terms(a, b).iou; }

double giou(const Box& a, const Box& b) {
  const Terms t = terms(a, b);
  const double cw = std::max<double>(a.x2, b.x2) - std::min<double>(a.x1, b.x1);
  const double ch = std::max<double>(a.y2, b.y2) - std::min<double>(a.y1, b.y1);
  const double c = cw * ch;
  if (c <= 0.0) return t.iou;
  return t.iou - (c - t.uni) / c;
}

double diou(const Box& a, const Box& b) {
  const Terms t = terms(a, b);
  const double cw = std::max<double>(a.x2, b.x2) - std::min<double>(a.x1, b.x1);
  const double ch = std::max<double>(a.y2, b.y2) - std::min<double>(a.y1, b.y1);
  const double c2 = cw * cw + ch * ch;
  if (c2 <= 0.0) return t.iou;
  const double dx = 0.5 * (static_cast<double>(a.x1) + a.x2) - 0.5 * (static_cast<double>(b.x1) + b.x2);
  const double dy = 0.5 * (static_cast<double>(a.y1) + a.y2) - 0.5 * (static_cast<double>(b.y1) + b.y2);
  return t.iou - (dx * dx + dy * dy) / c2;
}

double ciou(const Box& a, const Box& b) {
  const Terms t = terms(a, b);
  const double d = diou(a, b);
  const double wa = static_cast<double>(a.x2) - a.x1, ha = static_cast<double>(a.y2) - a.y1;
  const double wb = static_cast<double>(b.x2) - b.x1, hb = static_cast<double>(b.y2) - b.y1;
  // atan2(w, h) == atan(w/h) but stays finite for h == 0.
  const double diff = std::atan2(wb, hb) - std::atan2(wa, ha);
  const double v = 4.0 / (M_PI * M_PI) * diff * diff;
  const double denom = (1.0 - t.iou) + v;
  const double alpha = denom > 1e-12 ? v / denom : 0.0;
  return d - alpha * v;
}

double overlap(IouType type, const Box& a, const Box& b) {
  switch (type) {
    case IouType::IoU: return iou(a, b);
    case IouType::GIoU: return giou(a, b);
    case IouType::DIoU: return diou(a, b);
    case IouType::CIoU: return ciou(a, b);
  }
  throw std::invalid_argument("unknown IouType");
}

IouType parseIouType(const std::string& name) {
  if (name == "iou") return IouType::IoU;
  if (name == "giou") return IouType::GIoU;
  if (name == "diou") return IouType::DIoU;
  if (name == "ciou") return IouType::CIoU;
  throw std::invalid_argument("nms_iou_type must be one of iou|giou|diou|ciou, got '" + name + "'");
}

const char* toString(IouType type) {
  switch (type) {
    case IouType::IoU: return "iou";
    case IouType::GIoU: return "giou";
    case IouType::DIoU: return "diou";
    case IouType::CIoU: return "ciou";
  }
  return "?";
}

}  // namespace mot
