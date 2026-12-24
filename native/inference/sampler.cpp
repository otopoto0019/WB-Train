#define WB_EXPORTS
#include "../simulator/include/api.h"
#include <algorithm>
#include <cmath>

// Match the rectangular CPU sampler's draw order. All lengths count elements.
int wb_sample(const float *scores, size_t count, const float *noise, size_t draws,
              const int *sizes, size_t n, size_t stride, int *choices) {
    if (!scores || !noise || !sizes || !choices || !stride || n > draws / stride)
        return 0;
    size_t pos = 0;
    for (size_t i = 0; i < n; ++i) {
        if (sizes[i] < 1 || size_t(sizes[i]) > stride || size_t(sizes[i]) > count - pos)
            return 0;
        double best = 0;
        float center = scores[pos];
        for (int j = 1; j < sizes[i]; ++j) center = std::max(center, scores[pos+j]);
        for (int j = 0; j < sizes[i]; ++j) {
            float x = scores[pos++];
            if (!std::isfinite(x)) return 0;
            double value = (double(x) - center) - std::log(noise[i * stride + j]);
            if (!j || value > best) {
                best = value;
                choices[i] = j;
            }
        }
    }
    return pos == count;
}
