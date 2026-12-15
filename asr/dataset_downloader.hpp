#pragma once

#include "datasets.hpp"
#include <curl/curl.h>
#include <filesystem>
#include <queue>
#include <string>

const inline std::filesystem::path OUT_PARQUET_DIR{"wave_renderer/dataset_temp"};

class DatasetDownloader {
public:
  explicit DatasetDownloader();
  ~DatasetDownloader();

  std::string download_parquet(const std::string &parquet_url,
                        const std::string &out_path,
                        const std::string &token = "");

  bool list_split(const std::string &url, const std::string &repo_path,
                  const std::string &token,
                  std::queue<datasets::HFDatasetListing> &q);

private:
  CURL *curl;
  char error_buffer[CURL_ERROR_SIZE];

  static size_t file_writer(char *contents, size_t size, size_t nmemb,
                            void *file);

  static size_t mem_writer(char *contents, size_t size, size_t nmemb,
                           void *ptr);
};
