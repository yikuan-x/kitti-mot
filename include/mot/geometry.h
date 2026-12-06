// IoU and its variants for xyxy boxes with continuous coordinates.
//
// Conventions (all documented by tests):
//  * Non-finite coordinates or inverted boxes (x2 < x1 or y2 < y1) throw std::invalid_argument.
//  * Zero-area boxes are legal. If the union area is 0 the overlap is defined as 0.
//  * Touching boxes (zero-width intersection) have IoU 0.
//  * Computation is done in double precision.
#pragma once
#include <string>
#include "mot/types.h"

namespace mot {

enum class IouType { IoU, GIoU, DIoU, CIoU };

double iou(const Box& a, const Box& b);   // [0, 1]
double giou(const Box& a, const Box& b);  // [-1, 1]
double diou(const Box& a, const Box& b);  // [-1, 1]
double ciou(const Box& a, const Box& b);  // [-1, 1]
double overlap(IouType type, const Box& a, const Box& b);

IouType parseIouType(const std::string& name);  // "iou|giou|diou|ciou", else throws
const char* toString(IouType type);

}  // namespace mot
