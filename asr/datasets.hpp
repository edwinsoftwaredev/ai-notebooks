#pragma once

#include <map>
#include <string>
#include <vector>

namespace datasets {

struct HFDatasetListing {
  struct LFS {
    std::string oid;
    size_t size;
    int pointerSize;
  };

  std::string type;
  std::string oid;
  size_t size;
  LFS lfs;
  std::string xetHash;
  std::string path;
};

} // namespace datasets

namespace datasets::librispeech {

inline const std::string hf_datasets = "https://huggingface.co/api/datasets/";
inline const std::string librspch_rp = "openslr/librispeech_asr/tree/main/";

const std::string HF_DATASET_PATH =
    "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/main";

inline std::string lbr_url(const std::string &directory) {
  return hf_datasets + librspch_rp + directory;
};

inline const std::vector<std::string> librispeech_train{
    lbr_url("all/train.clean.100"), lbr_url("all/train.clean.360"),
    lbr_url("all/train.other.500")};

inline const std::vector<std::string> librispeech_test{
    lbr_url("all/test.clean"), lbr_url("all/test.other")};

inline const std::vector<std::string> librispeech_validation{
    lbr_url("all/validation.clean"), lbr_url("all/validation.other")};

inline const std::map<std::string, std::vector<std::string>>
    splits({{"test", librispeech_test},
            {"train", librispeech_train},
            {"validation", librispeech_validation}});
} // namespace datasets::librispeech
