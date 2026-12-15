#include "decoder.hpp"

#include <algorithm>
#include <arrow/io/api.h>
#include <arrow/scalar.h>
#include <arrow/table.h>
#include <arrow/type_fwd.h>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numbers>
#include <parquet/arrow/reader.h>

#include <FLAC++/decoder.h>
#include <parquet/properties.h>

/*
 * Set these to their max values.
 */
constexpr int BLOCK_SIZE = 4096;
constexpr int CHANNELS = 1;

using OutputFrame = std::array<int16_t, BLOCK_SIZE * CHANNELS>;
using OutputWave = std::vector<int16_t>; // note that reallocation takes O(n)

class Decoder : public FLAC::Decoder::Stream {
public:
  explicit Decoder(const FLAC__byte *input, size_t size, OutputFrame &output,
                   size_t *output_end, OutputWave &output_wave)
      : input_(input), size_(size), output_(output), output_end_(output_end),
        output_wave_(output_wave) {}

protected:
  FLAC__StreamDecoderReadStatus read_callback(FLAC__byte buffer[],
                                              size_t *buffer_size) override {

    if (this->input_ == nullptr || this->size_ == 0) {
      *buffer_size = 0;
      return FLAC__STREAM_DECODER_READ_STATUS_ABORT;
    }

    /*
     * Copy from buffer containing the input binary data into the buffer
     * provided by the libFLAC API.
     */

    size_t actual_count = std::min(*buffer_size, this->size_ - this->position_);

    *buffer_size = actual_count;

    if (actual_count == 0)
      return FLAC__STREAM_DECODER_READ_STATUS_END_OF_STREAM;

    std::memcpy(buffer, this->input_ + this->position_, actual_count);

    this->position_ += actual_count;

    return FLAC__STREAM_DECODER_READ_STATUS_CONTINUE;
  }

  FLAC__StreamDecoderWriteStatus
  write_callback(const FLAC__Frame *frame,
                 const FLAC__int32 *const buffer[]) override {
    const unsigned blocksize = frame->header.blocksize;
    const unsigned channels = frame->header.channels;
    auto sample_rate = frame->header.sample_rate;
    auto bits_per_sample = frame->header.bits_per_sample;

    // TODO: write directly to ouput_wave
    for (int i = 0; i < blocksize; ++i) {
      for (int j = 0; j < channels; ++j) {
        this->output_[i * channels + j] = static_cast<int16_t>(buffer[j][i]);
      }
    }

    this->output_wave_.insert(this->output_wave_.end(), this->output_.begin(),
                              this->output_.begin() + blocksize * channels);

    *this->output_end_ = blocksize * channels;

    return FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE;
  }

  void error_callback(FLAC__StreamDecoderErrorStatus status) override {
    std::cout << "Got error callback: "
              << FLAC__StreamDecoderErrorStatusString[status];
  }

private:
  const FLAC__byte *input_;
  size_t size_;
  size_t position_ = 0;
  OutputFrame &output_;
  size_t *output_end_;
  OutputWave &output_wave_;
};

arrow::Result<std::shared_ptr<arrow::Table>>
read_parquet(std::string path_to_file) {
  arrow::MemoryPool *pool = arrow::default_memory_pool();
  std::shared_ptr<arrow::io::RandomAccessFile> input;
  ARROW_ASSIGN_OR_RAISE(input, arrow::io::ReadableFile::Open(path_to_file));

  // open parquet file reader
  std::unique_ptr<parquet::arrow::FileReader> arrow_reader;
  ARROW_ASSIGN_OR_RAISE(arrow_reader, parquet::arrow::OpenFile(input, pool));

  std::shared_ptr<arrow::Table> table;
  ARROW_ASSIGN_OR_RAISE(table, arrow_reader->ReadTable());

  return table;
}

class AudioWave {
public:
  explicit AudioWave() {}

  static std::vector<float> to_spectrogram(OutputWave &buffer,
                                           const float &SAMPLE_RATE,
                                           const float &FRAME_DURATION,
                                           const float &OFFSET_DURATION) {
    const size_t size = buffer.size();

    // frame size in samples (400)
    const int FRAME_SIZE = SAMPLE_RATE * FRAME_DURATION;
    const int OFFSET = std::max<float>(1.0, SAMPLE_RATE * OFFSET_DURATION);
    const int K = FRAME_SIZE / 2 + 1;
    const size_t n_frames = (size + OFFSET - 1) / OFFSET;

    std::vector<float> spectrogram(n_frames * K);
    std::vector<float> out_buffer(FRAME_SIZE);
    size_t p = 0;

    for (int i = 0; i < size; i += OFFSET) {
      const auto window_size = std::min(static_cast<size_t>(FRAME_SIZE),
                                        static_cast<size_t>(size - i));

      std::fill(out_buffer.begin(), out_buffer.end(), 0.0f);
      AudioWave::compute_window(buffer, i, window_size, FRAME_SIZE, out_buffer);
      AudioWave::discrete_fourier_transform(spectrogram, p, out_buffer,
                                            FRAME_SIZE, K);
    }

    return spectrogram;
  }

private:
  static void compute_window(OutputWave &buffer, const int &pos,
                             const int &window_size, const int &FRAME_SIZE,
                             std::vector<float> &out_buffer) {
    // Hamming window
    for (int i = 0; i < window_size; ++i) {
      out_buffer[i] =
          buffer[pos + i] *
          (0.54f - 0.46f * std::cos(2.0f * std::numbers::pi * i / FRAME_SIZE));
    }
  }

  static void discrete_fourier_transform(std::vector<float> &spectrogram,
                                         size_t &p,
                                         const std::vector<float> &window,
                                         const int &FRAME_SIZE,
                                         const int &bins) {
    const auto end = p + bins;
    const float c1 = ((2 * std::numbers::pi) / FRAME_SIZE);
    int k = 0;
    for (; p < end; ++p) {
      const float c2 = c1 * k;
      float real = 0, imag = 0;
      for (int i = 0; i < FRAME_SIZE; ++i) {
        const auto theta = c2 * i;
        real += window[i] * std::cos(theta);
        imag -= window[i] * std::sin(theta);
      }
      spectrogram[p] = std::sqrt(real * real + imag * imag);
      ++k;
    }
  }
};

using ArrowReaderData =
    std::pair<std::string, std::shared_ptr<arrow::BinaryScalar>>;

class ParquetIter::ArrowReader {
public:
  ArrowReader() {}

  void open(std::string& path) {
    this->table = *read_parquet(path);
    this->cur_row_idx = 0;
  }

  void close() {
    this->cur_row_idx = 0;
    this->table.reset();
  }

  std::vector<float> next() {
    auto waveform = this->flac_decode(this->get_data());

    const size_t n_frames = (waveform->size() + OFFSET - 1) / OFFSET;

    auto spectrogram = AudioWave::to_spectrogram(
        *waveform, SAMPLE_RATE, FRAME_DURATION, OFFSET_DURATION);

    // TODO: return size of each spectrogram

    return spectrogram;
  }

  bool has_next() { return this->table->num_rows() > this->cur_row_idx; }

private:
  int cur_row_idx = 0;
  std::shared_ptr<arrow::Table> table;

  ArrowReaderData get_data() {
    auto audio_col = this->table->GetColumnByName("audio");
    auto struct_type =
        std::static_pointer_cast<arrow::StructType>(audio_col->type());

    int bytes_idx = struct_type->GetFieldIndex("bytes");
    int path_idx = struct_type->GetFieldIndex("path");

    auto audio_scalar = *audio_col->GetScalar(this->cur_row_idx++);
    auto audio_struct =
        std::static_pointer_cast<arrow::StructScalar>(audio_scalar);

    auto audio_path = *audio_struct->field(path_idx);
    auto audio_bytes = *audio_struct->field(bytes_idx);

    if (!audio_bytes->is_valid)
      throw audio_bytes->Validate().ToString();

    auto audio_bin = std::static_pointer_cast<arrow::BinaryScalar>(audio_bytes);

    return {audio_path->ToString(), audio_bin};
  }

  std::unique_ptr<OutputWave> flac_decode(ArrowReaderData data) {
    const auto &[audio_path, audio_bin] = data;
    const FLAC__byte *audio_bin_buff = audio_bin->value->data();
    auto audio_size = audio_bin->value->size();
    auto output_wave = std::make_unique<OutputWave>();
    size_t output_end = 0;
    OutputFrame output_frame;

    Decoder decoder(audio_bin_buff, audio_size, output_frame, &output_end,
                    *output_wave);

    auto init_status = decoder.init();

    if (init_status != FLAC__STREAM_DECODER_INIT_STATUS_OK)
      throw -1;

    decoder.process_until_end_of_stream();
    decoder.finish();

    return output_wave;
  }
};

ParquetIter::ParquetIter() : reader(std::make_unique<ArrowReader>()) {};
ParquetIter::~ParquetIter() = default;

std::vector<float> ParquetIter::next() { return this->reader->next(); }

bool ParquetIter::has_next() { return this->reader->has_next(); }

void ParquetIter::open(std::string path) {
  this->parquet_file = path;
  this->reader->open(this->parquet_file);
}

void ParquetIter::close() { this->reader->close(); }

void ParquetIter::remove() {
  this->reader->close();
  std::filesystem::remove(this->parquet_file);
}

// NB_MODULE(decoder, m) {
//   nb::class_<FLACDatasetIter>(m, "FLACDatasetIter")
//       .def(nb::init())
//       .def("next_batch", &FLACDatasetIter::next_batch);
// }
