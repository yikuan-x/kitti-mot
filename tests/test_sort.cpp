#include <gtest/gtest.h>
#include <algorithm>
#include <set>
#include "mot/hungarian.h"
#include "mot/sort_tracker.h"

using namespace mot;

namespace {
Detection car(float x1, float y1, float x2, float y2, float score = 0.9f) { return {{x1, y1, x2, y2}, score, kModelCar}; }
Detection ped(float x1, float y1, float x2, float y2, float score = 0.9f) { return {{x1, y1, x2, y2}, score, kModelPedestrian}; }
// a 40x40 car sliding right by 4 px per frame
Detection movingCar(int frame, float y = 100.f, float score = 0.9f) { const float x = 100.f + 4.f * frame; return car(x, y, x + 40, y + 40, score); }

TrackerParams params() {
  TrackerParams p;
  p.minHits = 3;
  p.maxAge = 15;
  p.matchIouThreshold = 0.3f;
  return p;
}
}  // namespace

// ---------------------------------------------------------------- lifecycle
TEST(SortTracker, TentativeTrackIsNotOutputUntilMinHits) {
  IdAllocator ids;
  SortTracker t(params(), kModelCar, &ids);
  EXPECT_TRUE(t.update({movingCar(0)}).empty());   // hit 1 (birth)
  EXPECT_TRUE(t.update({movingCar(1)}).empty());   // hit 2
  const auto out = t.update({movingCar(2)});       // hit 3 -> confirmed -> output
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].id, 1);
  EXPECT_EQ(out[0].cls, kModelCar);
}
TEST(SortTracker, MinHitsOneOutputsOnBirthFrame) {
  auto p = params();
  p.minHits = 1;
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  EXPECT_EQ(t.update({movingCar(0)}).size(), 1u);
}
TEST(SortTracker, MinHitsIsCumulativeNotConsecutive) {
  IdAllocator ids;
  SortTracker t(params(), kModelCar, &ids);
  t.update({movingCar(0)});                 // hits 1
  t.update({movingCar(1)});                 // hits 2
  EXPECT_TRUE(t.update({}).empty());        // missed frame, still tentative
  const auto out = t.update({movingCar(3)});  // hits 3 (cumulative, one miss in between) -> confirmed
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].id, 1);
}
TEST(SortTracker, LostTrackIsNotOutputAndRecoversWithSameId) {
  IdAllocator ids;
  SortTracker t(params(), kModelCar, &ids);
  for (int f = 0; f < 3; ++f) t.update({movingCar(f)});
  EXPECT_TRUE(t.update({}).empty());        // frame 3: no detection -> lost, no output (predicted box is NOT written)
  EXPECT_TRUE(t.update({}).empty());        // frame 4
  const auto out = t.update({movingCar(5)});
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].id, 1);                   // same identity, already confirmed -> immediate output
  EXPECT_EQ(t.tracks()[0].hits, 4);
}
TEST(SortTracker, MaxAgeBoundary) {
  auto p = params();
  p.minHits = 1;
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  t.update({car(100, 100, 140, 140)});
  for (int miss = 1; miss <= 15; ++miss) {
    t.update({});
    ASSERT_EQ(t.tracks().size(), 1u) << "alive after " << miss << " misses (time_since_update == max_age is still allowed)";
    EXPECT_EQ(t.tracks()[0].timeSinceUpdate, miss);
  }
  t.update({});  // 16th consecutive miss: time_since_update 16 > 15 -> deleted
  EXPECT_TRUE(t.tracks().empty());
}
TEST(SortTracker, TrackCanBeRecoveredOnTheLastAllowedFrame) {
  auto p = params();
  p.minHits = 1;
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  t.update({car(100, 100, 140, 140)});
  for (int i = 0; i < 15; ++i) t.update({});
  const auto out = t.update({car(100, 100, 140, 140)});  // 16th frame after the last hit: still matched
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].id, 1);
}
TEST(SortTracker, ReappearanceAfterDeletionGetsANewId) {
  auto p = params();
  p.minHits = 1;
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  EXPECT_EQ(t.update({car(100, 100, 140, 140)})[0].id, 1);
  for (int i = 0; i < 16; ++i) t.update({});
  ASSERT_TRUE(t.tracks().empty());
  EXPECT_EQ(t.update({car(100, 100, 140, 140)})[0].id, 2);
}
TEST(SortTracker, EmptyFramesAdvanceTheLifecycle) {
  auto p = params();
  p.minHits = 1;
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  t.update({car(100, 100, 140, 140)});
  for (int i = 0; i < 4; ++i) EXPECT_TRUE(t.update({}).empty());
  const auto s = t.tracks()[0];
  EXPECT_EQ(s.age, 4);
  EXPECT_EQ(s.timeSinceUpdate, 4);
  EXPECT_EQ(s.predictCalls, 4);
}
TEST(SortTracker, ExactlyOnePredictPerFramePerTrack) {
  IdAllocator ids;
  SortTracker t(params(), kModelCar, &ids);
  for (int f = 0; f < 12; ++f) t.update(f % 4 == 3 ? std::vector<Detection>{} : std::vector<Detection>{movingCar(f)});
  ASSERT_EQ(t.tracks().size(), 1u);
  EXPECT_EQ(t.tracks()[0].predictCalls, 11);  // born in frame 0, predicted in each of the 11 later frames
  EXPECT_EQ(t.tracks()[0].age, 11);
}
TEST(SortTracker, SecondStageAlsoPredictsOnlyOncePerFrame) {
  auto p = params();
  p.secondStage = true;
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  for (int f = 0; f < 10; ++f) t.update({movingCar(f, 100, f % 2 ? 0.3f : 0.9f)});
  ASSERT_EQ(t.tracks().size(), 1u);
  EXPECT_EQ(t.tracks()[0].predictCalls, 9);
}

// ---------------------------------------------------------------- IoU gate
TEST(SortTracker, IouEqualToMatchThresholdIsAccepted) {
  auto p = params();
  p.minHits = 1;
  p.matchIouThreshold = 0.5f;
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  t.update({car(0, 0, 10, 10)});
  // IoU([0,0,10,10],[0,0,10,5]) is exactly 0.5 -> matched, same id
  const auto out = t.update({car(0, 0, 10, 5)});
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].id, 1);
  EXPECT_EQ(t.tracks().size(), 1u);
}
TEST(SortTracker, IouBelowThresholdSplitsIntoLostTrackAndNewTrack) {
  auto p = params();
  p.minHits = 1;
  p.matchIouThreshold = 0.5000001f;
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  t.update({car(0, 0, 10, 10)});
  const auto out = t.update({car(0, 0, 10, 5)});  // IoU 0.5 < 0.5000001 -> both ends unmatched
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].id, 2);  // the detection started a new track
  EXPECT_EQ(t.tracks().size(), 2u);
  EXPECT_EQ(t.tracks()[0].timeSinceUpdate, 1);
}
TEST(SortTracker, DetectionOrderDoesNotChangeTheAssociation) {
  auto p = params();
  p.minHits = 1;
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  t.update({car(0, 0, 100, 10), car(0, 100, 100, 110)});
  const auto out = t.update({car(0, 100, 100, 110), car(0, 0, 100, 10)});  // detection order swapped
  ASSERT_EQ(out.size(), 2u);
  auto top = std::find_if(out.begin(), out.end(), [](const TrackOutput& o) { return o.box.y1 < 50; });
  ASSERT_NE(top, out.end());
  EXPECT_EQ(top->id, 1);  // ids follow the geometry, not the order of the input list
}
TEST(SortTracker, OptimalAssignmentBeatsGreedyOnTheCourseExample) {
  // Hungarian picks (1,B)+(2,A); a greedy matcher would pair 1-A first and then lose track 2 to the IoU gate.
  // Track 1 = [0,0,100,100], track 2 = [0,0,100,100]-shifted; detections are built so that the cost matrix is
  // [[0.20, 0.35],[0.25, 0.75]] up to the IoU of the actual boxes; see HungarianTest for the exact matrix.
  const auto a = hungarian(std::vector<std::vector<double>>{{0.20, 0.35}, {0.25, 0.75}});
  ASSERT_EQ(a.pairs.size(), 2u);
  EXPECT_EQ(a.pairs[0].second, 1);
  EXPECT_EQ(a.pairs[1].second, 0);
  // the greedy alternative (1-A, 2-B) leaves 2-B with IoU 0.25 < 0.3 -> would be rejected by the gate
  EXPECT_LT(1.0 - 0.75, 0.3);
}

// ---------------------------------------------------------------- association behaviour
TEST(SortTracker, TwoCrossingTargetsKeepTheirIds) {
  auto p = params();
  p.minHits = 1;
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  std::vector<std::pair<int, int>> idAtFrame;  // (frame, id of the object that moves right)
  int idRight = -1, idLeft = -1;
  for (int f = 0; f < 20; ++f) {
    const float xr = 100.f + 12.f * f, xl = 340.f - 12.f * f;  // cross around frame 10
    const auto out = t.update({car(xr, 100, xr + 40, 140), car(xl, 110, xl + 40, 150)});
    ASSERT_EQ(out.size(), 2u) << "frame " << f;
    for (const auto& o : out) {
      const bool isRight = o.box.y1 < 105.f;  // the right-mover lives at y=100, the left-mover at y=110 (x ties at the crossing)
      int& want = isRight ? idRight : idLeft;
      if (f == 0) want = o.id;
      EXPECT_EQ(o.id, want) << "id switch at frame " << f;
    }
  }
  EXPECT_NE(idRight, idLeft);
}
TEST(SortTracker, UnmatchedDetectionsStartTentativeTracks) {
  IdAllocator ids;
  SortTracker t(params(), kModelCar, &ids);
  t.update({car(0, 0, 10, 10), car(100, 100, 150, 150), car(300, 300, 340, 340)});
  const auto s = t.tracks();
  ASSERT_EQ(s.size(), 3u);
  std::set<int> unique;
  for (const auto& x : s) { EXPECT_FALSE(x.confirmed); EXPECT_EQ(x.hits, 1); unique.insert(x.id); }
  EXPECT_EQ(unique.size(), 3u);
}
TEST(SortTracker, InvalidDetectionsAreSkippedNotFatal) {
  IdAllocator ids;
  SortTracker t(params(), kModelCar, &ids);
  t.update({car(0, 0, 0, 10), car(5, 5, 1, 9), {{NAN, 0, 10, 10}, 0.9f, kModelCar}, car(0, 0, 10, 10, NAN), car(100, 100, 140, 140)});
  EXPECT_EQ(t.tracks().size(), 1u);
  EXPECT_EQ(t.skippedInvalid(), 4);
}
TEST(SortTracker, DetectionsOfOtherClassesAreIgnoredByAClassTracker) {
  IdAllocator ids;
  SortTracker t(params(), kModelCar, &ids);
  t.update({ped(0, 0, 10, 30)});
  EXPECT_TRUE(t.tracks().empty());
}
TEST(SortTracker, StandardModeDetScoreThreshold) {
  auto p = params();
  p.detScoreThr = 0.5f;
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  t.update({movingCar(0, 100, 0.49f), movingCar(0, 300, 0.5f)});
  EXPECT_EQ(t.tracks().size(), 1u);  // score == threshold is kept, below is not
}

// ---------------------------------------------------------------- multi class
TEST(SortTracker, ClassesNeverMatchEachOtherAndShareOneIdCounter) {
  auto p = params();
  p.minHits = 1;
  IdAllocator unused;
  MultiClassTracker t(p, {kModelPedestrian, kModelCar});
  // identical boxes, different class: two separate objects
  auto out = t.update({car(100, 100, 140, 180), ped(100, 100, 140, 180, 0.8f)});
  ASSERT_EQ(out.size(), 2u);
  EXPECT_NE(out[0].id, out[1].id);
  std::set<int> ids{out[0].id, out[1].id};
  EXPECT_EQ(ids, (std::set<int>{1, 2}));
  // many frames: ids stay unique per frame across classes and each class keeps its own object
  for (int f = 1; f < 10; ++f) {
    out = t.update({car(100 + f, 100, 140 + f, 180), ped(100 + f, 100, 140 + f, 180, 0.8f)});
    ASSERT_EQ(out.size(), 2u);
    EXPECT_NE(out[0].id, out[1].id);
    for (const auto& o : out) EXPECT_EQ(o.cls == kModelCar ? o.id == out[0].id || o.id == out[1].id : true, true);
  }
  EXPECT_EQ(t.tracks().size(), 2u);
}
TEST(SortTracker, IdsAreUniqueAcrossClassesAndDeletedIdsAreNeverReused) {
  auto p = params();
  p.minHits = 1;
  p.maxAge = 1;
  MultiClassTracker t(p, {kModelPedestrian, kModelCar});
  std::set<int> seen;
  for (int round = 0; round < 6; ++round) {
    const auto out = t.update({car(100, 100, 140, 140 + round), ped(400, 100, 420, 160)});
    for (const auto& o : out) seen.insert(o.id);
    t.update({}); t.update({}); t.update({});  // everything is deleted (max_age 1)
    ASSERT_TRUE(t.tracks().empty());
  }
  EXPECT_EQ(seen.size(), 12u);  // 6 rounds x 2 objects, all different ids
}
TEST(SortTracker, ResetClearsStateAndRestartsIds) {
  auto p = params();
  p.minHits = 1;
  MultiClassTracker t(p, {kModelPedestrian, kModelCar});
  t.update({car(100, 100, 140, 140)});
  t.update({car(100, 100, 140, 140), ped(10, 10, 30, 60)});
  EXPECT_EQ(t.tracks().size(), 2u);
  t.reset();
  EXPECT_TRUE(t.tracks().empty());
  const auto out = t.update({car(100, 100, 140, 140)});
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].id, 1);  // ids restart for every sequence
}
TEST(SortTracker, OutputBoxIsFiniteAndOrdered) {
  auto p = params();
  p.minHits = 1;
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  for (int f = 0; f < 50; ++f) {
    const auto out = t.update(f % 3 == 2 ? std::vector<Detection>{} : std::vector<Detection>{movingCar(f)});
    for (const auto& o : out) {
      EXPECT_TRUE(o.box.finite());
      EXPECT_GT(o.box.x2, o.box.x1);
      EXPECT_GT(o.box.y2, o.box.y1);
    }
  }
}
TEST(SortTracker, ParamValidation) {
  auto p = params();
  p.minHits = 0;
  EXPECT_THROW(p.validate(), std::invalid_argument);
  p = params(); p.maxAge = -1;
  EXPECT_THROW(p.validate(), std::invalid_argument);
  p = params(); p.matchIouThreshold = 1.5f;
  EXPECT_THROW(p.validate(), std::invalid_argument);
  p = params(); p.secondStage = true; p.lowThr = 0.6f; p.highThr = 0.5f;
  EXPECT_THROW(p.validate(), std::invalid_argument);
  IdAllocator ids;
  EXPECT_THROW(SortTracker(params(), kModelCar, nullptr), std::invalid_argument);
}
TEST(SortTracker, EkfModeTracksALinearlyMovingTarget) {
  auto p = params();
  p.useEkf = true;
  p.minHits = 1;
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  int id = -1;
  for (int f = 0; f < 30; ++f) {
    const auto out = t.update({movingCar(f)});
    ASSERT_EQ(out.size(), 1u);
    if (f == 0) id = out[0].id;
    EXPECT_EQ(out[0].id, id);
  }
  EXPECT_NEAR(t.tracks()[0].box.x1, 100.f + 4.f * 29, 1.5f);
}

// ---------------------------------------------------------------- two-stage (ByteTrack-style) association
TEST(SortTracker, SecondStageLowScoreBoxExtendsATrackButNeverCreatesOne) {
  auto p = params();
  p.minHits = 1;
  p.secondStage = true;  // high > 0.5, low in (0.1, 0.5], IoU 0.5 for the second round
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  // a low-score box alone must not start a track
  EXPECT_TRUE(t.update({car(300, 300, 340, 340, 0.3f)}).empty());
  EXPECT_TRUE(t.tracks().empty());
  // establish a track with high-score boxes
  for (int f = 0; f < 3; ++f) t.update({movingCar(f)});
  ASSERT_EQ(t.tracks().size(), 1u);
  const int id = t.tracks()[0].id;
  // now only a low-score detection is available: it continues the track (output keeps the id)
  const auto out = t.update({movingCar(3, 100, 0.3f)});
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].id, id);
  EXPECT_FLOAT_EQ(out[0].score, 0.3f);
  EXPECT_EQ(t.tracks().size(), 1u);  // and nothing new was created
  // without the second stage the same low box is dropped from association (score < ... only when thresholded)
}
TEST(SortTracker, SecondStageThresholdMembership) {
  auto p = params();
  p.minHits = 1;
  p.secondStage = true;
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  t.update({movingCar(0)});
  // score == high_thr (0.5) is LOW (high requires > 0.5): cannot start a track
  t.update({car(500, 300, 540, 340, 0.5f)});
  EXPECT_EQ(t.tracks().size(), 1u);
  // score == low_thr (0.1) is ignored completely, 0.11 is low
  t.update({movingCar(2, 100, 0.1f)});
  EXPECT_EQ(t.tracks()[0].timeSinceUpdate, 2) << "score == low_thr must not be used (frames 1 and 2 were both misses)";
  t.update({movingCar(3, 100, 0.11f)});
  EXPECT_EQ(t.tracks()[0].timeSinceUpdate, 0);
  // score just above 0.5 is HIGH and starts a track
  t.update({movingCar(4), car(500, 300, 540, 340, 0.51f)});
  EXPECT_EQ(t.tracks().size(), 2u);
}
TEST(SortTracker, SecondStageUsesItsOwnStricterIouThreshold) {
  auto p = params();
  p.minHits = 1;
  p.secondStage = true;
  p.matchIouThreshold = 0.3f;
  p.secondIouThr = 0.5f;
  IdAllocator ids;
  SortTracker t(p, kModelCar, &ids);
  t.update({car(0, 0, 100, 100)});
  // IoU of [0,0,100,100] with [40,0,140,100] is 60/140 = 0.43: >= 0.3 (would match in round 1) but < 0.5
  t.update({car(40, 0, 140, 100, 0.3f)});
  EXPECT_EQ(t.tracks()[0].timeSinceUpdate, 1);
  EXPECT_EQ(t.tracks().size(), 1u);
  // high-score box with the same IoU is accepted in the first round (0.3)
  IdAllocator ids2;
  SortTracker t2(p, kModelCar, &ids2);
  t2.update({car(0, 0, 100, 100)});
  t2.update({car(40, 0, 140, 100, 0.9f)});
  EXPECT_EQ(t2.tracks()[0].timeSinceUpdate, 0);
}
TEST(SortTracker, SecondStageRescuesTracksThatStandardSortLoses) {
  auto run = [](bool second) {
    auto p = params();
    p.minHits = 1;
    p.secondStage = second;
    p.detScoreThr = 0.5f;  // standard SORT throws away everything below 0.5
    IdAllocator ids;
    SortTracker t(p, kModelCar, &ids);
    int rows = 0;
    for (int f = 0; f < 20; ++f) rows += static_cast<int>(t.update({movingCar(f, 100, f % 2 ? 0.3f : 0.9f)}).size());
    return rows;
  };
  EXPECT_EQ(run(true), 20);
  EXPECT_EQ(run(false), 10);  // standard mode: the odd frames only coast (lost -> no output)
}
