#pragma once
#include <stdint.h>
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
// UTF-8 transition JSON is owned by the game until the next call on it.
WB_API const char *wb_state(WBGame *game);
WB_API const char *wb_step(WBGame *game, int action);
WB_API void wb_free(WBGame *game);
#ifdef __cplusplus
}
#endif
