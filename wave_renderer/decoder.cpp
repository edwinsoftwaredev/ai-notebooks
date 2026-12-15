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
#include <new>
#include <numbers>
#include <parquet/arrow/reader.h>

#include <FLAC++/decoder.h>
#include <fftw3.h>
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

// fftwf_plan (the return type of fftwf_plan_dft_r2c_1d function) is a ptr
// to a struct.
// fftwf_plan_s is the struct itself

// https://cppreference.com/cpp/language/storage_duration
static fftwf_plan FFTW_plan = []() {
  auto *in = fftwf_alloc_real(FRAME_SIZE);
  auto *out = fftwf_alloc_complex(K);

  if (!in || !out) {
    fftwf_free(in);
    fftwf_free(out);
    throw std::bad_alloc{};
  }

  auto plan = fftwf_plan_dft_r2c_1d(FRAME_SIZE, in, out, FFTW_MEASURE);

  fftwf_free(in);
  fftwf_free(out);

  if (!plan)
    throw std::runtime_error("FFTW plan creation failed");

  return plan;
}();

// This (Cleanup) declaration MUST happen after the declaration of FFTW_plan
static struct FFTWPlanCleanup {
  ~FFTWPlanCleanup() { fftwf_destroy_plan(FFTW_plan); }
} cleanup;

class AudioWave {
public:
  explicit AudioWave()
      : in(fftwf_alloc_real(FRAME_SIZE)), out(fftwf_alloc_complex(K)),
        plan(FFTW_plan) {}

  ~AudioWave() {
    fftwf_free(in);
    fftwf_free(out);
  }

  AudioWave(const AudioWave &) = delete;
  AudioWave &operator=(const AudioWave &) = delete;

  std::vector<float> to_spectrogram(OutputWave &buffer) {
    const size_t size = buffer.size();
    const size_t n_frames = (size + OFFSET - 1) / OFFSET;

    std::vector<float> spectrogram(n_frames * K);
    std::vector<float> window(FRAME_SIZE);
    size_t p = 0;

    for (int i = 0; i < size; i += OFFSET) {
      const auto window_size = std::min(static_cast<size_t>(FRAME_SIZE),
                                        static_cast<size_t>(size - i));

      std::fill(window.begin(), window.end(), 0.0f);

      AudioWave::compute_window(buffer, i, window_size, window);

      // AudioWave::dft(spectrogram, p, out_buffer);

      fft(spectrogram, p, window);
    }

    return spectrogram;
  }

private:
  float *in;
  fftwf_complex *out;
  fftwf_plan plan;

  void fft(std::vector<float> &spectrogram, size_t &p,
           const std::vector<float> &window) {
    std::copy(window.begin(), window.end(), in);

    fftwf_execute_dft_r2c(plan, in, out);

    for (int k = 0; k < K; ++k) {
      const float real = out[k][0];
      const float imag = out[k][1];
      spectrogram[p++] = std::hypot(real, imag);
    }
  }

  static void compute_window(OutputWave &buffer, const int &pos,
                             const int &window_size,
                             std::vector<float> &out_buffer) {
    // Hamming window
    for (int i = 0; i < window_size; ++i) {
      out_buffer[i] =
          buffer[pos + i] *
          (0.54f - 0.46f * std::cos(2.0f * std::numbers::pi * i / FRAME_SIZE));
    }
  }

  static void dft(std::vector<float> &spectrogram, size_t &p,
                  const std::vector<float> &window) {
    const auto end = p + K;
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
      // spectrogram[p] = std::sqrt(real * real + imag * imag);
      spectrogram[p] = std::hypot(real, imag);
      ++k;
    }
  }
};

using ArrowReaderData =
    std::pair<std::string, std::shared_ptr<arrow::BinaryScalar>>;

class ParquetIter::ArrowReader {
public:
  ArrowReader() {}

  void open(std::string &path) {
    table = *read_parquet(path);
    cur_row_idx = 0;
  }

  void close() {
    cur_row_idx = 0;
    table.reset();
  }

  std::vector<float> next() {
    auto waveform = flac_decode(get_data());

    const size_t n_frames = (waveform->size() + OFFSET - 1) / OFFSET;

    auto spectrogram = audio_wave.to_spectrogram(*waveform);

    return spectrogram;
  }

  bool has_next() { return table->num_rows() > cur_row_idx; }

private:
  int cur_row_idx = 0;
  std::shared_ptr<arrow::Table> table;
  AudioWave audio_wave;

  ArrowReaderData get_data() {
    auto audio_col = table->GetColumnByName("audio");
    auto struct_type =
        std::static_pointer_cast<arrow::StructType>(audio_col->type());

    int bytes_idx = struct_type->GetFieldIndex("bytes");
    int path_idx = struct_type->GetFieldIndex("path");

    auto audio_scalar = *audio_col->GetScalar(cur_row_idx++);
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
