#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include "mot/kitti_io.h"

using namespace mot;
namespace fs = std::filesystem;

namespace {
fs::path tmpDir(const std::string& name) {
  fs::path d = fs::temp_directory_path() / ("mot_test_" + name);
  fs::remove_all(d);
  fs::create_directories(d);
  return d;
}
std::vector<std::string> lines(const fs::path& p) {
  std::ifstream f(p);
  std::vector<std::string> out;
  for (std::string l; std::getline(f, l);) out.push_back(l);
  return out;
}
std::vector<std::string> split(const std::string& s) {
  std::istringstream ss(s);
  std::vector<std::string> v;
  for (std::string t; ss >> t;) v.push_back(t);
  return v;
}
}  // namespace

TEST(KittiWriter, EighteenColumnsAndFixedFields) {
  const auto d = tmpDir("w1");
  KittiWriter w((d / "0000.txt").string(), 10);
  w.add(3, {7, kModelCar, {10.5f, 20.25f, 110.f, 80.f}, 0.875f});
  w.add(3, {8, kModelPedestrian, {1, 2, 3, 4}, 0.5f});
  w.close();
  const auto l = lines(d / "0000.txt");
  ASSERT_EQ(l.size(), 2u);
  const auto c = split(l[0]);
  ASSERT_EQ(c.size(), 18u);
  EXPECT_EQ(c[0], "3");
  EXPECT_EQ(c[1], "7");
  EXPECT_EQ(c[2], "Car");
  EXPECT_EQ(c[3], "-1");
  EXPECT_EQ(c[4], "-1");
  EXPECT_EQ(c[5], "-10");
  EXPECT_DOUBLE_EQ(std::stod(c[6]), 10.5);
  EXPECT_DOUBLE_EQ(std::stod(c[7]), 20.25);
  EXPECT_DOUBLE_EQ(std::stod(c[8]), 110.0);
  EXPECT_DOUBLE_EQ(std::stod(c[9]), 80.0);
  for (int i = 10; i <= 12; ++i) EXPECT_EQ(c[i], "-1");
  for (int i = 13; i <= 15; ++i) EXPECT_EQ(c[i], "-1000");
  EXPECT_EQ(c[16], "-10");
  EXPECT_DOUBLE_EQ(std::stod(c[17]), 0.875);
  EXPECT_EQ(split(l[1])[2], "Pedestrian");
}
TEST(KittiWriter, EmptySequenceStillProducesAnEmptyFile) {
  const auto d = tmpDir("w2");
  KittiWriter w((d / "0001.txt").string(), 5);
  w.close();
  ASSERT_TRUE(fs::exists(d / "0001.txt"));
  EXPECT_EQ(fs::file_size(d / "0001.txt"), 0u);
}
TEST(KittiWriter, RejectsInvalidRows) {
  const auto d = tmpDir("w3");
  KittiWriter w((d / "0002.txt").string(), 5);
  EXPECT_THROW(w.add(5, {1, kModelCar, {0, 0, 1, 1}, 0.5f}), std::runtime_error);    // frame == numFrames
  EXPECT_THROW(w.add(-1, {1, kModelCar, {0, 0, 1, 1}, 0.5f}), std::runtime_error);
  EXPECT_THROW(w.add(0, {1, 1 /* bicycle */, {0, 0, 1, 1}, 0.5f}), std::runtime_error);
  EXPECT_THROW(w.add(0, {1, kModelCar, {0, 0, 0, 1}, 0.5f}), std::runtime_error);    // zero width
  EXPECT_THROW(w.add(0, {1, kModelCar, {0, 0, NAN, 1}, 0.5f}), std::runtime_error);
  EXPECT_THROW(w.add(0, {1, kModelCar, {0, 0, 1, 1}, NAN}), std::runtime_error);
  w.add(0, {1, kModelCar, {0, 0, 1, 1}, 0.5f});
  EXPECT_THROW(w.add(0, {1, kModelPedestrian, {5, 5, 9, 9}, 0.5f}), std::runtime_error);  // duplicate id in a frame
  w.add(1, {1, kModelCar, {0, 0, 1, 1}, 0.5f});  // same id in another frame is fine
  EXPECT_EQ(w.rows(), 2u);
  EXPECT_THROW(KittiWriter("x", 0), std::runtime_error);
}

TEST(KittiIo, SeqmapParsing) {
  const auto d = tmpDir("seqmap");
  { std::ofstream f(d / "map.txt"); f << "0000 empty 000000 000154\n0017 empty 000000 000145\n"; }
  const auto s = readSeqmap((d / "map.txt").string());
  ASSERT_EQ(s.size(), 2u);
  EXPECT_EQ(s[0].name, "0000");
  EXPECT_EQ(s[0].length, 154);
  EXPECT_EQ(s[1].length, 145);
  { std::ofstream f(d / "bad.txt"); f << "0000 empty 5 3\n"; }
  EXPECT_THROW(readSeqmap((d / "bad.txt").string()), std::runtime_error);
  { std::ofstream f(d / "empty.txt"); }
  EXPECT_THROW(readSeqmap((d / "empty.txt").string()), std::runtime_error);
  EXPECT_THROW(readSeqmap((d / "nope.txt").string()), std::runtime_error);
}
TEST(KittiIo, GtReaderKeepsOnlyCarAndPedestrian) {
  const auto d = tmpDir("gt");
  {
    std::ofstream f(d / "0000.txt");
    f << "0 -1 DontCare -1 -1 -10 220.4 130.5 387.9 230.2 -1000 -1000 -1000 -10 -1 -1 -1\n"
      << "0 0 Car 0 0 -1.5 100 100 200 160 1.5 1.6 3.9 0 1.7 20 0.1\n"
      << "0 1 Pedestrian 0 1 -1.5 10 20 30 80 1.8 0.6 0.8 0 1.7 20 0.1\n"
      << "1 2 Van 0 0 -1.5 100 100 200 160 1.5 1.6 3.9 0 1.7 20 0.1\n"
      << "1 3 Person_sitting 0 0 -1.5 100 100 120 160 1.5 1.6 3.9 0 1.7 20 0.1\n"
      << "1 4 Car 0 0 -1.5 300 100 400 160 1.5 1.6 3.9 0 1.7 20 0.1\n";
  }
  const auto gt = readGtDetections((d / "0000.txt").string());
  ASSERT_EQ(gt.size(), 2u);
  ASSERT_EQ(gt.at(0).size(), 2u);
  EXPECT_EQ(gt.at(0)[0].cls, kModelCar);
  EXPECT_EQ(gt.at(0)[1].cls, kModelPedestrian);
  EXPECT_FLOAT_EQ(gt.at(0)[0].score, 1.f);
  ASSERT_EQ(gt.at(1).size(), 1u);
  EXPECT_FLOAT_EQ(gt.at(1)[0].box.x1, 300.f);
}
TEST(KittiIo, DetectionCacheRoundTrip) {
  const auto d = tmpDir("cache");
  std::map<int, std::vector<Detection>> m;
  m[0] = {{{1.5f, 2.5f, 30.25f, 40.f}, 0.8125f, kModelCar}};
  m[7] = {{{5, 6, 7, 8}, 0.25f, kModelPedestrian}, {{9, 9, 19, 29}, 0.5f, kModelCar}};
  writeDetCache((d / "c.txt").string(), 0.2f, m);
  const auto c = readDetCache((d / "c.txt").string());
  EXPECT_FLOAT_EQ(c.scoreThr, 0.2f);
  ASSERT_EQ(c.frames.size(), 2u);
  EXPECT_EQ(c.frames.at(7).size(), 2u);
  EXPECT_NEAR(c.frames.at(0)[0].box.x2, 30.25f, 1e-4);
  EXPECT_FLOAT_EQ(c.frames.at(0)[0].score, 0.8125f);
  { std::ofstream f(d / "nohdr.txt"); f << "0 2 0.5 1 2 3 4\n"; }
  EXPECT_THROW(readDetCache((d / "nohdr.txt").string()), std::runtime_error);
}
