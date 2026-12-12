/* flmapi.h - step-level C surface over the FastFlowLM engine.
 * Plain C: int status returns (0 = ok, negative = error), text through flm_last_error(),
 * no STL and no exceptions across the boundary. One model per handle, one thread per handle. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef FLMAPI_BUILD
#define FLMAPI __declspec(dllexport)
#else
#define FLMAPI __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define FLM_OK 0
#define FLM_ERR_ARGUMENT -1      /* bad argument or handle */
#define FLM_ERR_LOAD -2          /* model could not be loaded */
#define FLM_ERR_ENGINE -3        /* the engine threw */
#define FLM_ERR_CONTEXT_FULL -4  /* the call would write past the context capacity */
#define FLM_ERR_UNSUPPORTED -5   /* the engine library exports no such call */
#define FLM_ERR_BUFFER -6        /* output buffer too small; the needed size is returned in the count argument */

typedef struct flm_model flm_model;       /* one loaded model: tokenizer + engine + NPU device */
typedef struct flm_saved_state flm_saved_state; /* one saved context of one engine */

/* Text of the last error on the calling thread; never NULL. */
FLMAPI const char* flm_last_error(void);

/* ---- runtime ------------------------------------------------------------------------------- */

/* Bumped on any change to this surface; a caller built for another value must not use the library. */
#define FLM_API_VERSION 1
FLMAPI int flm_api_version(void);

/* The FastFlowLM version this library was built from, e.g. "1.0.15". The engine libraries beside it must
 * come from the same release. */
FLMAPI const char* flm_upstream_version(void);

/* The folder that holds the runtime's data files: xclbins\, model_info.json and model_list.json.
 * FastFlowLM looks for them next to the host executable; call this before the first load when the
 * library lives somewhere else. */
FLMAPI int flm_set_runtime_directory(const char* directory_utf8);

/* ---- load ---------------------------------------------------------------------------------- */

/* Load by catalog tag (as `flm run <tag>`): model_list.json and the models directory are found
 * the way flm.exe finds them. context_length <= 0 takes the catalog default. */
FLMAPI int flm_model_load_tag(const char* tag, int context_length, flm_model** out);

/* Load from a model folder and its model_list.json entry (JSON text). */
FLMAPI int flm_model_load(const char* model_path, const char* model_info_json, int context_length, flm_model** out);

FLMAPI void flm_model_free(flm_model* model);

/* ---- tokenizer ----------------------------------------------------------------------------- */

/* Both follow the same buffer rule: *count is the capacity on entry and the needed size on return;
 * FLM_ERR_BUFFER when the capacity was too small (nothing written). */
FLMAPI int flm_tokenize(flm_model* model, const char* text_utf8, int32_t* ids, int* count);
FLMAPI int flm_detokenize(flm_model* model, const int32_t* ids, int n, char* text_utf8, int* count);

/* The bytes one token adds to the output (may be part of a UTF-8 character). Same buffer rule. */
FLMAPI int flm_token_text(flm_model* model, int32_t id, char* text, int* count);

FLMAPI int flm_vocab_size(flm_model* model);
FLMAPI int flm_bos_id(flm_model* model);                           /* -1 when the model has none */
FLMAPI int flm_eos_ids(flm_model* model, int32_t* ids, int* count); /* buffer rule */
FLMAPI int flm_chat_template(flm_model* model, char* text, int* count); /* Jinja source; buffer rule */

/* Diagnostic: the prompt FastFlowLM itself renders for a conversation, to compare a caller's own formatting against.
 * messages_json is an array of {role, content}; tools_json an array of tool definitions or NULL;
 * enable_thinking 1 / 0, or -1 to leave the model's setting. Buffer rule. */
FLMAPI int flm_chat_render(flm_model* model, const char* messages_json, const char* tools_json, int enable_thinking, char* text, int* count);

/* ---- decode -------------------------------------------------------------------------------- */

/* Run n tokens through the engine on top of the current context, chunked at the model's max
 * prefill length. *logits points at the bf16 row of the last token (n_logits values), valid until
 * the next call on this handle. */
FLMAPI int flm_prefill(flm_model* model, const int32_t* ids, int n, const uint16_t** logits, int* n_logits);

/* One forward step. Same logits rule. */
FLMAPI int flm_decode(flm_model* model, int32_t id, const uint16_t** logits, int* n_logits);

/* ---- context ------------------------------------------------------------------------------- */

FLMAPI int flm_context_length(flm_model* model);   /* tokens the engine holds */
FLMAPI int flm_context_capacity(flm_model* model); /* MAX_L */
FLMAPI int flm_context_clear(flm_model* model);

/* Drop the rows from `length` on: engine->set_context_length(length). The rows stay in memory and are
 * overwritten by what is run next. FLM_ERR_ARGUMENT when length is past the current length. */
FLMAPI int flm_context_truncate(flm_model* model, int length);

/* Whether this model's engine is on the in place allow list: 1 / 0. The list holds the engines that were
 * run and kept their rows; the others crash or clear the context. */
FLMAPI int flm_context_resize_supported(flm_model* model);

/* Grow in place: engine->update_max_length(max_l), rows kept. FLM_ERR_UNSUPPORTED when the engine is not on
 * the allow list (use save / flm_engine_recreate / load); FLM_ERR_ARGUMENT when max_l is not larger than the
 * capacity (no engine shrinks in place). */
FLMAPI int flm_context_resize(flm_model* model, int max_l);

/* The same call without the allow list, for probing an engine. It can crash the process or empty the context. */
FLMAPI int flm_context_resize_unchecked(flm_model* model, int max_l);

/* Tear the engine down and build it again at max_l (the context is lost; save it first). */
FLMAPI int flm_engine_recreate(flm_model* model, int max_l);

/* The engine's single checkpoint: both return the context length, or negative. */
FLMAPI int flm_checkpoint(flm_model* model);
FLMAPI int flm_restore(flm_model* model);

/* ---- saved state (the engine library's flm_state_api) ---------------------------------------- */

FLMAPI int flm_state_supported(flm_model* model); /* 1 / 0 */

/* Host bytes a state of the current context with K/V rows from `from` on would hold. */
FLMAPI int flm_state_size(flm_model* model, int from, uint64_t* bytes);

/* Copy the live context (K/V rows from `from` on; 0 = self-contained) into a new state. */
FLMAPI int flm_state_save(flm_model* model, int from, flm_saved_state** out);

/* Put a state back; returns the context length written, or negative. */
FLMAPI int flm_state_load(flm_model* model, const flm_saved_state* state);
/* Put back only its K/V rows; returns the state's context length, or negative. */
FLMAPI int flm_state_load_kv(flm_model* model, const flm_saved_state* state);

FLMAPI int flm_state_length(const flm_saved_state* state);
FLMAPI void flm_state_free(flm_saved_state* state);

#ifdef __cplusplus
}
#endif
