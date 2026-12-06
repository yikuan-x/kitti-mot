// Basic value types shared by every module. Coordinates are continuous pixel values
// (x1,y1 = top-left, x2,y2 = bottom-right); no "+1" pixel convention anywhere.
#pragma once
#include <cmath>
#include <string>

namespace mot {

struct Box {
  float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
  float width() const { return x2 - x1; }
  float height() const { return y2 - y1; }
  float area() const { return (x2 > x1 && y2 > y1) ? (x2 - x1) * (y2 - y1) : 0.f; }
  bool finite() const { return std::isfinite(x1) && std::isfinite(y1) && std::isfinite(x2) && std::isfinite(y2); }
};

// Class indices are the *model output* indices (COCO order, 0-based), not COCO JSON ids.
constexpr int kModelPedestrian = 0;  // "person"
constexpr int kModelCar = 2;         // "car"

struct Detection {
  Box box;
  float score = 0.f;
  int cls = kModelCar;
};

inline const char* kittiTypeName(int modelCls) {
  switch (modelCls) {
    case kModelPedestrian: return "Pedestrian";
    case kModelCar: return "Car";
    default: return nullptr;
  }
}

}  // namespace mot
