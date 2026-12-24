#pragma once
#include <stdint.h>
#include <stddef.h>
#if defined(_WIN32) && defined(WB_EXPORTS)
#define WB_API __declspec(dllexport)
#elif defined(_WIN32)
#define WB_API
#else
#define WB_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef struct WBGame WBGame;
// Deck pointers each refer to exactly 40 ids. No caller memory is retained.
// Errors return NULL. Read wb_error on the calling thread before the next call.
WB_API WBGame *wb_create(uint64_t seed, const int *left, const int *right);
WB_API const char *wb_error(void);
// -1 inspects the current state. Nonnegative actions step exactly once.
// winner is -1 while playing. Status calls return 1 on success, 0 on error.
typedef struct WBFrame {
    int player, count, winner;
} WBFrame;
WB_API int wb_advance(WBGame *game, int action, WBFrame *frame);
// Worker only: advance through forced actions until a choice or terminal frame.
WB_API int wb_decision(WBGame *game, int action, WBFrame *frame);
// Independent worker games. On error discard the job (earlier games may have advanced).
WB_API int wb_step_batch(WBGame *const *games, const int *actions, WBFrame *out, size_t n);
// Capacities in floats. Buffers belong to the caller and are never retained.
// Up to nine source counts, zero padded. Compact features contain singleton materials only.
// Gather 10 eight-wide embeddings and interleave slot details. Lengths are float counts.
WB_API int wb_prepare(const float *moves, size_t moves_len, const float *embedding, size_t vocab, float *out, size_t capacity);
WB_API int wb_layout(WBGame *game, uint8_t sizes[9]);
WB_API int wb_compact(WBGame *game, float *context, size_t context_len, float *moves, size_t moves_len);
WB_API int wb_features(WBGame *game, float *context, size_t context_len, float *moves, size_t moves_len);
// Binary public snapshot for logs and legacy models, valid until next snapshot.
WB_API const uint8_t *wb_snapshot(WBGame *game, size_t *bytes);
// Per-thread counters: step (inclusive), apply, legal, features.
WB_API void wb_timing(int enabled, uint64_t *calls, uint64_t *ns);
WB_API int wb_sample(const float *scores, size_t count, const float *noise, size_t draws,
                     const int *sizes, size_t n, size_t stride, int *choices);
// In-place nonzero values followed by int32 indices. Returns original length for dense inputs.
WB_API size_t wb_sparse(float *data, size_t length);
WB_API void wb_free(WBGame *game);
#ifdef __cplusplus
}
#endif
