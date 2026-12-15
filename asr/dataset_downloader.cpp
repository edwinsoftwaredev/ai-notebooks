#include "dataset_downloader.hpp"
#include "datasets.hpp"

#include <algorithm>
#include <curl/curl.h>
#include <curl/easy.h>
#include <filesystem>
#include <fstream>
#include <glaze/core/reflect.hpp>
#include <glaze/json/lazy.hpp>
#include <sstream>
#include <stdexcept>

DatasetDownloader::DatasetDownloader()
    : curl(curl_easy_init()), error_buffer{} {}

DatasetDownloader::~DatasetDownloader() {
  if (this->curl)
    curl_easy_cleanup(this->curl);
}

std::string DatasetDownloader::download_parquet(const std::string &parquet_url,
                                                const std::string &out_path,
                                                const std::string &token) {
  if (!this->curl)
    throw "CURL init did not return easy handle.";

  // std::println("Working directory: {}",
  //            std::filesystem::current_path().string());

  const std::filesystem::path out_dir_path = OUT_PARQUET_DIR / out_path;
  std::filesystem::create_directories(out_dir_path.parent_path());
  std::ofstream out_file(out_dir_path, std::ios::binary);

  if (!out_file)
    throw std::runtime_error("Failed to associate file.");

  curl_easy_reset(this->curl);

  curl_easy_setopt(this->curl, CURLOPT_ERRORBUFFER, this->error_buffer);
  curl_easy_setopt(this->curl, CURLOPT_URL, parquet_url.c_str());
  curl_easy_setopt(this->curl, CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(this->curl, CURLOPT_WRITEFUNCTION, this->file_writer);
  curl_easy_setopt(this->curl, CURLOPT_WRITEDATA, &out_file);
  curl_easy_setopt(this->curl, CURLOPT_FAILONERROR, 1L);

  if (!token.empty()) {
    curl_easy_setopt(this->curl, CURLOPT_HTTPAUTH, CURLAUTH_BEARER);
    curl_easy_setopt(this->curl, CURLOPT_XOAUTH2_BEARER, token.c_str());
  }

  CURLcode result = curl_easy_perform(this->curl);

  out_file.close();

  if (result != CURLE_OK)
    throw std::runtime_error(this->error_buffer);

  return out_dir_path;
}

size_t DatasetDownloader::file_writer(char *contents, size_t size, size_t nmemb,
                                      void *file) {
  auto *out = static_cast<std::ofstream *>(file);
  out->write(contents, size * nmemb);
  return *out ? size * nmemb : 0;
}

size_t DatasetDownloader::mem_writer(char *contents, size_t size, size_t nmemb,
                                     void *ptr) {
  auto *out = static_cast<std::ostringstream *>(ptr);
  out->write(contents, size * nmemb);
  return *out ? size * nmemb : 0;
}

bool DatasetDownloader::list_split(const std::string &url,
                                   const std::string &repo_path,
                                   const std::string &token,
                                   std::queue<datasets::HFDatasetListing> &q) {
  if (!this->curl)
    throw std::runtime_error("CURL init did not return easy handle.");

  std::ostringstream out;

  curl_easy_reset(this->curl);

  curl_easy_setopt(this->curl, CURLOPT_ERRORBUFFER, this->error_buffer);
  curl_easy_setopt(this->curl, CURLOPT_URL, url.c_str());
  curl_easy_setopt(this->curl, CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(this->curl, CURLOPT_WRITEFUNCTION, this->mem_writer);
  curl_easy_setopt(this->curl, CURLOPT_WRITEDATA, &out);
  curl_easy_setopt(this->curl, CURLOPT_FAILONERROR, 1L);

  if (!token.empty()) {
    curl_easy_setopt(this->curl, CURLOPT_HTTPAUTH, CURLAUTH_BEARER);
    curl_easy_setopt(this->curl, CURLOPT_XOAUTH2_BEARER, token.c_str());
  }

  CURLcode result = curl_easy_perform(this->curl);

  if (result != CURLE_OK)
    throw std::runtime_error(this->error_buffer);

  auto data = glz::read_json<std::vector<datasets::HFDatasetListing>>(
      std::move(out).str());

  if (!data)
    throw std::runtime_error(glz::format_error(data.error()));

  std::reverse(data.value().begin(), data.value().end());

  for (auto &item : data.value()) {
    item.path = repo_path + "/" + item.path;
    q.push(std::move(item));
  }

  return result == CURLE_OK;
}
