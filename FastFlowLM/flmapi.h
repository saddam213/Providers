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
#define FLM_ERR_CANCELLED -7     /* the caller's cancel callback stopped the call */

typedef struct flm_model flm_model;       /* one loaded model: tokenizer + engine + NPU device */
typedef struct flm_saved_state flm_saved_state; /* one saved context of one engine */
typedef struct flm_whisper flm_whisper;         /* one loaded Whisper speech recognition model */

/* Called with each piece of text as it becomes final. */
typedef void (*flm_text_callback)(const char* text_utf8, void* user);
/* Polled during a long call; return non-zero to stop it. */
typedef int (*flm_cancel_callback)(void* user);

/* Text of the last error on the calling thread; never NULL. */
FLMAPI const char* flm_last_error(void);

/* ---- runtime ------------------------------------------------------------------------------- */

/* Bumped on any change to this surface; a caller built for another value must not use the library. */
#define FLM_API_VERSION 3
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

/* ---- chat prompt ---------------------------------------------------------------------------- */

/* What flm_chat_prefill left for the caller to continue from. Exactly one of the two is given:
 *  - logits: the bf16 row of the last token the engine ran, when FastFlowLM feeds tokens of its own after the
 *    prompt (a thinking preamble). Those tokens are in `preamble`; they were run and belong to the response.
 *  - first_token: the first response token, sampled by FastFlowLM with the request's sampler settings, when the
 *    prompt ends where the response starts. It has not been run: pass it to flm_decode.
 * The pointers are valid until the next call on the model. */
typedef struct flm_chat_result {
    int32_t prompt_tokens;    /* tokens of the whole prompt, images and audio included */
    int32_t cached_tokens;    /* of those, tokens the context already held */
    int32_t context_length;   /* tokens the engine holds now */
    int32_t first_token;      /* -1 when logits are given */
    int32_t preamble_count;
    int32_t logit_count;      /* 0 when first_token is given */
    int32_t thinking_open;    /* 1 when the prompt itself ends inside an opened <think> block: the response starts as reasoning */
    const int32_t* preamble;
    const uint16_t* logits;
} flm_chat_result;

/* Render a conversation with the model's own chat template, prepare its images and audio, and run the part the
 * context does not hold yet. FastFlowLM keeps the conversation between calls: a prompt that continues the previous
 * one only runs what is new, anything else starts again. After this call the response is generated with flm_decode.
 * request_json:
 *   { "messages": [ { "role": "user", "content": "...", "images": ["<base64>"], "audios": ["<base64>"] },
 *                   { "role": "assistant", "content": "...", "tool_calls": [...] }, { "role": "tool", "content": "..." } ],
 *     "tools": [ ...OpenAI style tool definitions... ],          optional
 *     "thinking": true,                                          optional, models with a thinking switch
 *     "sampler": { "top_k": 20, "top_p": 0.95, "min_p": 0, "temperature": 0.7, "seed": 1 },   optional
 *     "parameters": { "reasoning_effort": "low", "img_pre_resize": 2, "image_max_tokens": 280 } optional, per model }
 * Images are PNG, JPEG or WebP files, audio is WAV, FLAC, MP3 or Ogg, both base64 encoded.
 * is_cancelled may be NULL; it is polled between the pieces a long prompt is run in.
 * FLM_ERR_CONTEXT_FULL when the prompt does not fit the context capacity: nothing ran, the context is as it was and
 *   result->prompt_tokens is the size of the rendered prompt without what its images and audio add. Grow the context
 *   and call again.
 * FLM_ERR_CANCELLED and any other error: the context is cleared, a prompt that stops part way can not be continued. */
FLMAPI int flm_chat_prefill(flm_model* model, const char* request_json, flm_cancel_callback is_cancelled, void* user,
                            flm_chat_result* result);

/* ---- speech recognition --------------------------------------------------------------------- */


/* Whether the loaded model transcribes speech itself (the r2t2 family): 1 / 0. */
FLMAPI int flm_transcribe_supported(flm_model* model);

/* Transcribe an encoded audio file (WAV, FLAC, MP3, Ogg) with a model for which flm_transcribe_supported is 1.
 * language: a name or ISO 639-1 code, NULL or "" to detect. context: optional hot words. Buffer rule for text.
 * chunk_ms > 0 runs the model the way it runs live: the audio is fed in steps of chunk_ms and on_text gets each
 * piece of text once it can no longer change; 0 transcribes the clip in one go and on_text gets the text at the end. */
FLMAPI int flm_transcribe(flm_model* model, const uint8_t* audio, int audio_bytes, const char* language, const char* context,
                          int chunk_ms, flm_text_callback on_text, flm_cancel_callback is_cancelled, void* user,
                          char* text, int* count);

/* Whisper is a separate engine with its own handle. model_info_json is its model_list.json entry. */
FLMAPI int flm_whisper_load(const char* model_path, const char* model_info_json, flm_whisper** out);
FLMAPI void flm_whisper_free(flm_whisper* whisper);

/* Transcribe an encoded audio file. language: ISO 639-1 code, NULL or "" to detect. prompt: optional text the
 * transcript continues from. timestamps non-zero keeps the <|t.tt|> time marks in the text. Buffer rule for text. */
FLMAPI int flm_whisper_transcribe(flm_whisper* whisper, const uint8_t* audio, int audio_bytes, const char* language,
                                  const char* prompt, int timestamps, char* text, int* count);

/* ---- context ------------------------------------------------------------------------------- */

FLMAPI int flm_context_length(flm_model* model);   /* tokens the engine holds */
FLMAPI int flm_context_capacity(flm_model* model); /* MAX_L */
FLMAPI int flm_context_clear(flm_model* model);

/* Probe only: drop the rows from `length` on with engine->set_context_length(length). Not every engine supports it
 * (qwen3.5 refuses, gpt-oss generates garbage afterwards); a conversation is rewound by flm_chat_prefill, which
 * uses the engine's checkpoint. FLM_ERR_ARGUMENT when length is past the current length. */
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
