#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <unistd.h>
#include "mot/config.h"

TEST(Config, CachedDetectionsCannotDropSecondStageLowScores) {
  const auto path = std::filesystem::temp_directory_path() /
                    ("mot_config_" + std::to_string(getpid()) + ".yaml");
  {
    std::ofstream file(path);
    file << "run_id: test\noutput_dir: outputs/test\n"
            "data:\n  seqmap: ignored\n"
            "detector:\n  source: cache\n  cache_dir: ignored\n  score_thr: 0.3\n"
            "tracker:\n  enabled: true\n  second_stage:\n    enabled: true\n    low_thr: 0.1\n";
  }
  EXPECT_THROW(mot::loadConfig(path.string(), "."), std::runtime_error);
  EXPECT_NO_THROW(mot::loadConfig(path.string(), ".", {"detector.score_thr=0.1"}));
  std::filesystem::remove(path);
}
