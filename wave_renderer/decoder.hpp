#pragma once

#include <memory>
#include <string>
#include <vector>

constexpr float SAMPLE_RATE = 16000.0;          // 16KHz
constexpr float FRAME_DURATION = 25.0 / 1000.0; // 25 ms = 0.025 s
constexpr float OFFSET_DURATION = 10.0 / 1000.0;
// frame size in samples (400)
constexpr int FRAME_SIZE = SAMPLE_RATE * FRAME_DURATION;
constexpr int OFFSET = std::max<float>(1.0, SAMPLE_RATE *OFFSET_DURATION);

/* [0, K) positive discrete frequency bands.
 * Freqs in the range [K, N) are negative.
 *(Bins)
 */
constexpr size_t K = FRAME_SIZE / 2 + 1;

class ParquetIter {
public:
  explicit ParquetIter();
  ~ParquetIter();

  // Disable copying (using unique_ptr)
  ParquetIter(const ParquetIter &) = delete;
  ParquetIter &operator=(const ParquetIter &) = delete;

  void open(std::string path);
  void close();
  std::vector<float> next();
  bool has_next();
  void remove();

private:
  class ArrowReader;
  std::unique_ptr<ArrowReader> reader;

  std::string parquet_file = "";
};
