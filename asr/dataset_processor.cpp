#include "../wave_renderer/decoder.hpp"
#include "dataset_downloader.hpp"
#include "datasets.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <optional>
#include <ostream>
#include <syncstream>
#include <thread>

std::string get_hf_token() {
  std::string hf_token;

  if (const char *env = std::getenv("HF_TOKEN"))
    return hf_token = env;

  throw std::runtime_error("HF_TOKEN is a nullprt");
};

struct Batch {
  std::vector<float> batch;
  std::vector<int> size;
};

template <class T> class ThreadSafeQueue {
public:
  explicit ThreadSafeQueue(std::optional<size_t> max_q_size)
      : limit(max_q_size) {}

  // FIX: producer might not lock until q is empty
  void push(T obj) {
    {
      std::unique_lock lock(this->q_mutex);

      this->q_cv.wait(lock, [this] {
        return !this->limit || this->q.size() < this->limit;
      });

      this->q.push(std::move(obj));
    }

    this->q_cv.notify_all();
  }

  T pop() {
    std::unique_lock lock(this->q_mutex);
    this->q_cv.wait(lock, [this] { return !this->q.empty(); });
    auto x = std::move(this->q.front());
    this->q.pop();
    q_cv.notify_all();
    return x;
  }

  size_t size() {
    std::lock_guard lock(this->q_mutex);
    return this->q.size();
  }

private:
  std::queue<T> q;
  std::mutex q_mutex;
  std::condition_variable q_cv;
  std::optional<size_t> limit;
};

class ProcessorThread {
public:
  ProcessorThread(ThreadSafeQueue<std::string> &parquet_queue,
                  ThreadSafeQueue<Batch> &batch_queue, const int max_bq_size_,
                  const int batch_size_, const int max_sample_duration)
      : pq(parquet_queue), bq(batch_queue), max_bq_size(max_bq_size_),
        batch_size(batch_size_), MAX_SAMPLE_DURATION(max_sample_duration),
        thread([this](std::stop_token st) { this->process_parquet(st); }) {}

private:
  ThreadSafeQueue<std::string> &pq;
  ThreadSafeQueue<Batch> &bq;
  const int max_bq_size;
  const int batch_size;
  const int MAX_SAMPLE_DURATION;
  std::jthread thread;

  void process_parquet(std::stop_token st) {
    std::osyncstream(std::cout)
        << "start thread: " << std::this_thread::get_id() << '\n'
        << std::flush;

    ParquetIter iter;
    int cur_batch_size = 0;
    iter.open(this->pq.pop());
    std::vector<float> batch;
    std::vector<int> size;

    const size_t MAX_FRAMES =
        static_cast<size_t>(MAX_SAMPLE_DURATION * SAMPLE_RATE / OFFSET);

    // spectrograms (flatten) larger than MAX_SPECTROGRAM_SIZE are dropped
    const size_t MAX_SPECTROGRAM_SIZE = MAX_FRAMES * K;

    const float PAD_VALUE = 0.0f;

    auto start = std::chrono::steady_clock::now();

    while (!st.stop_requested()) {
      if (!iter.has_next()) {
        iter.remove();
        iter.open(this->pq.pop());
        std::osyncstream(std::cout) << "thread: " << std::this_thread::get_id()
                                    << " - remove parquet" << '\n'
                                    << std::flush;
      }

      auto spectrogram = iter.next();

      if (spectrogram.size() > MAX_SPECTROGRAM_SIZE)
        continue;

      int padding = MAX_SPECTROGRAM_SIZE - spectrogram.size();

      // TODO: decode to normalized log-Mel spectrogram
      size.push_back(spectrogram.size());
      batch.insert(batch.end(), spectrogram.begin(), spectrogram.end());
      batch.insert(batch.end(), padding, PAD_VALUE);
      ++cur_batch_size;

      if (cur_batch_size == batch_size) {
        this->bq.push(Batch{std::move(batch), std::move(size)});
        batch = {};
        size = {};
        cur_batch_size = 0;

        auto delta = std::chrono::steady_clock::now() - start;

        std::osyncstream(std::cout)
            << "Thread: " << std::this_thread::get_id()
            << " - push batch, time: "
            << std::chrono::duration<double, std::milli>(delta).count() << '\n'
            << std::flush;

        start = std::chrono::steady_clock::now();
      }
    }
  }
};

class DownloaderThread {
public:
  DownloaderThread(std::queue<datasets::HFDatasetListing> &download_queue,
                   ThreadSafeQueue<std::string> &parquet_queue,
                   const int max_pq_size)
      : download_queue_(download_queue), parquet_queue_(parquet_queue),
        max_pq_size_(max_pq_size),
        thread([this](std::stop_token st) { this->download_parquet(st); }) {}

private:
  std::queue<datasets::HFDatasetListing> &download_queue_;
  ThreadSafeQueue<std::string> &parquet_queue_;
  const int max_pq_size_;

  std::jthread thread;

  void download_parquet(std::stop_token st) {
    std::string hf_token = get_hf_token();
    DatasetDownloader dataset_downloader;

    while (!st.stop_requested() && !this->download_queue_.empty()) {
      auto url_path = this->download_queue_.front();
      this->download_queue_.pop();

      std::osyncstream(std::cout) << "downloading: " << url_path.path << '\n'
                                  << std::flush;

      auto file = dataset_downloader.download_parquet(url_path.path,
                                                      url_path.oid, hf_token);

      std::osyncstream(std::cout) << "downloaded: " << url_path.path << '\n'
                                  << std::flush;

      this->parquet_queue_.push(file);
    }
  }
};

class ConsumerThread {};

class DatasetProcessor {
public:
  explicit DatasetProcessor(std::string &split)
      : parquet_queue(MAX_PQ_SIZE), batch_queue(std::nullopt) {

    init_download_queue();

    this->downloader_thread.emplace(download_queue[split], parquet_queue,
                                    MAX_PQ_SIZE);

    int thread_count = 8;
    this->p_threads.reserve(thread_count);
    for (int i = 0; i < thread_count; ++i) {
      this->p_threads.emplace_back(parquet_queue, batch_queue, MAX_BQ_SIZE,
                                   BATCH_SIZE, MAX_SD);
    }
  }

private:
  std::map<std::string, std::queue<datasets::HFDatasetListing>>
      download_queue; // memory

  // this is based on the average parquet size: 600MB
  const int MAX_PQ_SIZE = (5 * 1024 / 600); // max parquet queue size
  const int MAX_BQ_SIZE = 64;               // max batch queue size
  const int BATCH_SIZE = 256;               // batch size
  const int MAX_SD = 20;                    // max sample duration 20s

  ThreadSafeQueue<std::string> parquet_queue; // persistent storage
  ThreadSafeQueue<Batch> batch_queue;         // memory

  std::optional<DownloaderThread> downloader_thread;
  std::vector<ProcessorThread> p_threads;

  void init_download_queue() {
    auto dataset_downloader = DatasetDownloader();
    const std::string hf_token = get_hf_token();

    for (const auto &[split, list] : datasets::librispeech::splits) {
      this->download_queue[split] = std::queue<datasets::HFDatasetListing>();

      for (auto &dir : list)
        dataset_downloader.list_split(dir,
                                      datasets::librispeech::HF_DATASET_PATH,
                                      hf_token, this->download_queue[split]);
    }
  }
};

int main() {
  std::string split = "train";
  DatasetProcessor dataset_processor(split);
  std::this_thread::sleep_for(std::chrono::seconds(60 * 5));
  return 0;
}
