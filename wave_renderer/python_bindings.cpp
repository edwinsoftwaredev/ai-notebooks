#include "decoder.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;

using AudioWaveBatch = nb::ndarray<float, nb::numpy, nb::ndim<3>, nb::c_contig>;

NB_MODULE(decoder, m) {
  auto iter = std::make_unique<ParquetIter>();
  iter->open("wave_renderer/dataset");

  m.def("next_batch", [iter = std::move(iter)]() {
    auto batch = new std::vector<float>();
    // note that nb::ndarray requires a storage with a contiguous layout
    // when the Order template argument is set to nb::c_contig

    auto spectrogram = iter->next();

    batch->insert(batch->end(), spectrogram.begin(), spectrogram.end());

    nb::capsule owner(batch, [](void *p) noexcept {
      delete static_cast<std::vector<float> *>(p);
    });

    // FIX
    return AudioWaveBatch(batch->data(), {1, batch->size() / K, K}, owner);
  });
};
