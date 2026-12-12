// flmapi.cpp - step-level C surface over the FastFlowLM engine.
// Built as a second target of FastFlowLM's own CMake project (see inject.cmake): same sources as flm.exe
// without main.cpp, plus this file. No upstream file is edited.
#include "flmapi.h"

#include "AutoModel/all_models.hpp"
#include "AutoModel/automodel.hpp"
#include "AutoModel/model_backend.hpp"
#include "AutoModel/model_frontend.hpp"
#include "AutoModel/modeling_qwen3_asr.hpp"
#include "whisper/modeling_whisper.hpp"
#include "flm_state_api.h"
#include "model_list.hpp"
#include "utils/npu_platform.hpp"
#include "utils/utils.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

// The saved-state table each engine library exports (flm_state_api.h); an engine without one is not listed.
#define FLM_STATE_LOOKUP(name) extern "C" const flm_state_api* name(void* engine)
FLM_STATE_LOOKUP(gemma_npu_state_api);
FLM_STATE_LOOKUP(gemma_text_npu_state_api);
FLM_STATE_LOOKUP(gemma4_12b_npu_state_api);
FLM_STATE_LOOKUP(gemma4e_npu_state_api);
FLM_STATE_LOOKUP(gemma4e_dflash_state_api);
FLM_STATE_LOOKUP(gemma4e_dflash_flash_state_api);
FLM_STATE_LOOKUP(gpt_oss_npu_state_api);
FLM_STATE_LOOKUP(hy_mem_npu_state_api);
FLM_STATE_LOOKUP(inkling2_npu_state_api);
FLM_STATE_LOOKUP(lfm2_npu_state_api);
FLM_STATE_LOOKUP(lfm3_npu_state_api);
FLM_STATE_LOOKUP(llama_npu_state_api);
FLM_STATE_LOOKUP(minicpm5_moe_npu_state_api);
FLM_STATE_LOOKUP(minicpm_ocr_state_api);
FLM_STATE_LOOKUP(minicpm_v_4_7_state_api);
FLM_STATE_LOOKUP(minicpm_v_4_7_bf16_state_api);
FLM_STATE_LOOKUP(minicpm_v_4_7_moe_state_api);
FLM_STATE_LOOKUP(nanbeige_npu_state_api);
FLM_STATE_LOOKUP(phi4_npu_state_api);
FLM_STATE_LOOKUP(qwen2_npu_state_api);
FLM_STATE_LOOKUP(qwen2vl_npu_state_api);
FLM_STATE_LOOKUP(qwen3_npu_state_api);
FLM_STATE_LOOKUP(qwen3vl_npu_state_api);
FLM_STATE_LOOKUP(qwen3_5vl_state_api);
FLM_STATE_LOOKUP(qwen3_6_moe_state_api);
FLM_STATE_LOOKUP(qwen3_8mtp_state_api);
FLM_STATE_LOOKUP(qwen4_moe_state_api);
#undef FLM_STATE_LOOKUP

namespace {

thread_local std::string g_last_error;

int fail(int code, const std::string& message) {
    g_last_error = message;
    return code;
}

// AutoModel keeps tokenizer, engine and sizes protected. A using-declaration in a derived class makes the
// member pointers nameable (&Access::lm_engine has type `causal_lm* AutoModel::*`), which is all that is needed:
// no object of this class is ever made.
struct Access : AutoModel {
    using AutoModel::backend_;
    using AutoModel::bos_token_id;
    using AutoModel::chat_tmpl;
    using AutoModel::eos_token_ids;
    using AutoModel::history_media_;
    using AutoModel::last_token;
    using AutoModel::is_model_loaded;
    using AutoModel::lm_engine;
    using AutoModel::MAX_L;
    using AutoModel::tokenizer;
    using AutoModel::total_tokens;
    using AutoModel::token_history;
    using AutoModel::checkpoint_his;
};

template <typename T>
T& member(AutoModel& model, T AutoModel::* pointer) {
    return model.*pointer;
}

} // namespace

struct flm_model {
    flm::frontend::FrontendPtr frontend;
    std::string model_path;
    nlohmann::json model_info;
    int max_prefill_len = 0;
    const flm_state_api* state_api = nullptr;
    buffer<bf16> logits; // the row the last prefill / decode returned
    std::vector<int32_t> preamble; // the tokens flm_chat_prefill ran after the prompt
    bool chat_mode = false;        // FastFlowLM tracks the conversation: flm_decode keeps its history in step
    bool restore_valid = false;    // the engine checkpoint belongs to the conversation FastFlowLM tracks

    AutoModel& model() { return *frontend; }
    causal_lm* engine() { return member(model(), &Access::lm_engine); }
    Tokenizer* tokenizer() { return member(model(), &Access::tokenizer).get(); }
    uint32_t& max_l() { return member(model(), &Access::MAX_L); }
    flm::backend::ModelBackend* backend() { return member(model(), &Access::backend_).get(); }
};

struct flm_saved_state {
    const flm_state_api* api = nullptr;
    flm_state* state = nullptr;
    // What FastFlowLM tracked of the conversation when the state was read, put back with it
    std::vector<int> history;
    std::optional<std::vector<prompt_media_t>> media;
    uint32_t total_tokens = 0;
    bool chat_mode = false;
};

struct flm_whisper {
    std::unique_ptr<Whisper> engine;
};

namespace {

// What is known of a family: the saved-state lookup of the engine it is registered with (FastFlowLM's
// builtin_backends.cpp) and whether that engine keeps its rows through update_max_length.
// The state lookup is chosen by family, never by trying each: a lookup is only handed an engine of its own library.
// In place is true only for a family whose engine was run and kept its rows (harness `survey`, FastFlowLM 1.0.15).
// It is false for:
//   gemma4e, gemma4e-dflash, minicpm5, hy-memory         crash in update_max_length
//   gpt-oss, gemma3-text                                 clear the context
//   the flash and single-turn families                   fixed context
//   draft variants (qwen3.5-dflash2, lfm3-dspark, ...)    not run
struct family_t {
    const char* family;
    const flm_state_api* (*state_api)(void*);
    bool resize_in_place;
};

const family_t* find_family(const nlohmann::json& model_info) {
    static const family_t families[] = {
        {"llama3", llama_npu_state_api, true},
        {"deepseek-r1", llama_npu_state_api, true},
        {"deepseek-r1-0528", qwen3_npu_state_api, true},
        {"qwen2", qwen2_npu_state_api, true},
        {"qwen2vl", qwen2vl_npu_state_api, true},
        {"qwen3", qwen3_npu_state_api, true},
        {"qwen3-it", qwen3_npu_state_api, true},
        {"qwen3-tk", qwen3_npu_state_api, true},
        {"qwen3vl", qwen3vl_npu_state_api, true},
        {"qwen3.5", qwen3_5vl_state_api, true},
        {"qwen3.5-dflash2", qwen3_5vl_state_api, false},
        {"minicpm-v-4.7", minicpm_v_4_7_state_api, true},
        {"minicpm-ocr", minicpm_ocr_state_api, true},
        {"minicpm-v-4.7-moe", minicpm_v_4_7_moe_state_api, false},
        {"minicpm-v-4.7-bf16", minicpm_v_4_7_bf16_state_api, true},
        {"qwen3.6-moe", qwen3_6_moe_state_api, true},
        {"qwen3.8-mtp", qwen3_8mtp_state_api, true},
        {"qwen3.8-dflash2", qwen3_8mtp_state_api, false},
        {"gemma3", gemma_npu_state_api, true},
        {"gemma3-text", gemma_text_npu_state_api, false},
        {"gemma4e", gemma4e_npu_state_api, false},
        {"gemma4e-dflash", gemma4e_dflash_state_api, false},
        {"gemma4e-dflash-flash", gemma4e_dflash_flash_state_api, false},
        {"gemma4-12b", gemma4_12b_npu_state_api, true},
        {"hy-memory", hy_mem_npu_state_api, false},
        {"inkling-2", inkling2_npu_state_api, true},
        {"inkling-2-dflash2", inkling2_npu_state_api, false},
        {"gpt-oss", gpt_oss_npu_state_api, false},
        {"lfm2", lfm2_npu_state_api, true},
        {"lfm2.5-tk", lfm2_npu_state_api, true},
        {"lfm3", lfm3_npu_state_api, true},
        {"lfm3-dspark", lfm3_npu_state_api, false},
        {"minicpm5", minicpm5_moe_npu_state_api, false},
        {"qwen4", qwen4_moe_state_api, true},
        {"qwen4-dflash2", qwen4_moe_state_api, false},
        {"nanbeige", nanbeige_npu_state_api, true},
        {"phi4", phi4_npu_state_api, true},
    };
    std::string family;
    try {
        family = model_info.at("details").at("family").get<std::string>();
    } catch (...) {
        return nullptr;
    }
    for (const family_t& entry : families) {
        if (family == entry.family) return &entry;
    }
    return nullptr;
}

const flm_state_api* find_state_api(const nlohmann::json& model_info, causal_lm* engine) {
    const family_t* family = find_family(model_info);
    return family != nullptr ? family->state_api(engine) : nullptr;
}

// Names the first of the files that is missing from a model folder. flm calls exit(1) for a missing file while
// loading; checked first so the caller gets an error instead.
bool find_missing_file(const std::string& model_path, std::initializer_list<const char*> names, std::string& problem) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(model_path, ec)) {
        problem = "Model folder not found: " + model_path;
        return true;
    }
    for (const char* name : names) {
        if (!fs::is_regular_file(fs::path(model_path) / name, ec)) {
            problem = "Missing " + (fs::path(model_path) / name).string();
            return true;
        }
    }
    return false;
}

// The files and tokenizer settings a language model needs, flm exits without them.
bool check_model_files(const std::string& model_path, std::string& problem) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (find_missing_file(model_path, {"tokenizer_config.json", "tokenizer.json", "config.json"}, problem)) return false;
    const fs::path root(model_path);
    const fs::path config = root / "tokenizer_config.json";
    try {
        std::ifstream stream(config, std::ios::in | std::ios::binary);
        const nlohmann::json parsed = nlohmann::json::parse(stream);
        if (!fs::is_regular_file(root / "chat_template.jinja", ec) && !parsed.contains("chat_template")) {
            problem = "No chat_template.jinja and no chat_template in tokenizer_config.json";
            return false;
        }
        if (!parsed.contains("eos_token") || parsed["eos_token"].is_null()) {
            problem = "eos_token is null in tokenizer_config.json";
            return false;
        }
        // Not checked: a bos_token without bos_token_id. Gemma 4 packages omit it (the backend supplies the id),
        // so only the load itself can tell; for any other family flm still exits there.
        if (!parsed.contains("eos_token_id") || !parsed["eos_token_id"].is_array()) {
            problem = "eos_token_id is missing or not an array in tokenizer_config.json";
            return false;
        }
    } catch (const std::exception& e) {
        problem = std::string("tokenizer_config.json: ") + e.what();
        return false;
    }
    return true;
}

int finish_load(std::unique_ptr<flm_model> handle, int context_length, flm_model** out) {
    std::string problem;
    if (!check_model_files(handle->model_path, problem)) return fail(FLM_ERR_LOAD, problem);
    const std::string family = handle->model_info.at("details").at("family").get<std::string>();
    const auto selection = flm::backend::resolve_model_backend(handle->model_info, "");
    const auto traits = flm::backend::BackendRegistry::instance().traits(family, selection.backend, selection.provider);
    flm_rt::device* device = prepare_backend_device(traits, [] { return utils::require_npu_device(nullptr, "performance"); });
    handle->frontend = flm::frontend::FrontendRegistry::instance().create(
        family, device, handle->model_info.value("frontend_provider", ""));
    // No prefix slots: they keep copies of whole contexts in host memory. The conversation is resumed from the
    // engine's own checkpoint, and the caller moves it with flm_state_save / flm_state_load.
    handle->frontend->set_prefix_limits(-1, 0);
    handle->frontend->load_model(handle->model_path, handle->model_info, context_length > 0 ? context_length : -1, false, "");
    if (handle->engine() == nullptr) return fail(FLM_ERR_LOAD, "The model loaded without an engine");
    try {
        handle->max_prefill_len = handle->model_info.at("max_prefill_len").get<int>();
    } catch (...) {
        handle->max_prefill_len = 4096;
    }
    handle->state_api = find_state_api(handle->model_info, handle->engine());
    *out = handle.release();
    return FLM_OK;
}

template <typename Fn>
int guarded(int error_code, Fn&& fn) {
    try {
        return fn();
    } catch (const std::exception& e) {
        return fail(error_code, e.what());
    } catch (...) {
        return fail(error_code, "Unknown C++ exception");
    }
}

int copy_out(const std::string& text, char* buffer, int* count) {
    const int needed = static_cast<int>(text.size());
    if (count == nullptr) return fail(FLM_ERR_ARGUMENT, "count is null");
    const int capacity = *count;
    *count = needed;
    if (buffer == nullptr || capacity < needed) return fail(FLM_ERR_BUFFER, "Buffer too small");
    std::memcpy(buffer, text.data(), text.size());
    return FLM_OK;
}

int copy_out(const std::vector<int>& values, int32_t* buffer, int* count) {
    const int needed = static_cast<int>(values.size());
    if (count == nullptr) return fail(FLM_ERR_ARGUMENT, "count is null");
    const int capacity = *count;
    *count = needed;
    if (buffer == nullptr || capacity < needed) return fail(FLM_ERR_BUFFER, "Buffer too small");
    for (int i = 0; i < needed; i++) buffer[i] = values[i];
    return FLM_OK;
}

int publish_logits(flm_model* model, buffer<bf16>&& row, const uint16_t** logits, int* n_logits) {
    model->logits = std::move(row);
    if (logits != nullptr) *logits = reinterpret_cast<const uint16_t*>(model->logits.data());
    if (n_logits != nullptr) *n_logits = static_cast<int>(model->logits.size());
    return FLM_OK;
}

// Some frontends leave the last tokens of the rendered prompt out of the prefill and feed them when generation
// starts (a thinking preamble). Returns how many: the rendered prompt minus that many tokens ends as the history does.
int find_trimmed_tail(const std::vector<int>& history, const std::vector<int>& rendered) {
    const int rendered_size = static_cast<int>(rendered.size());
    const int history_size = static_cast<int>(history.size());
    for (int trimmed = 0; trimmed <= 8; trimmed++) {
        const int window = std::min({6, rendered_size - trimmed, history_size});
        if (window <= 0) break;
        if (std::equal(rendered.end() - trimmed - window, rendered.end() - trimmed, history.end() - window)) return trimmed;
    }
    return 0;
}

} // namespace

extern "C" {

const char* flm_last_error(void) {
    return g_last_error.c_str();
}

int flm_api_version(void) {
    return FLM_API_VERSION;
}

const char* flm_upstream_version(void) {
    return __FLM_VERSION__;
}

int flm_set_runtime_directory(const char* directory_utf8) {
    if (directory_utf8 == nullptr || *directory_utf8 == '\0') return fail(FLM_ERR_ARGUMENT, "directory is null or empty");
    return guarded(FLM_ERR_ARGUMENT, [&]() -> int {
        namespace fs = std::filesystem;
        const fs::path root = fs::u8path(directory_utf8);
        std::error_code ec;
        if (!fs::is_directory(root / "xclbins", ec)) return fail(FLM_ERR_ARGUMENT, "No xclbins folder in " + root.string());
        if (!fs::is_regular_file(root / "model_info.json", ec)) return fail(FLM_ERR_ARGUMENT, "No model_info.json in " + root.string());
        // FastFlowLM reads these where it would otherwise look beside the host executable (utils.cpp).
        if (_putenv_s("FLM_XCLBIN_PATH", root.string().c_str()) != 0 ||
            _putenv_s("FLM_MODELINFO_PATH", (root / "model_info.json").string().c_str()) != 0 ||
            _putenv_s("FLM_CONFIG_PATH", (root / "model_list.json").string().c_str()) != 0)
            return fail(FLM_ERR_ARGUMENT, "Could not set the runtime paths");
        return FLM_OK;
    });
}

int flm_model_load_tag(const char* tag, int context_length, flm_model** out) {
    if (tag == nullptr || out == nullptr) return fail(FLM_ERR_ARGUMENT, "tag or out is null");
    *out = nullptr;
    return guarded(FLM_ERR_LOAD, [&]() -> int {
        std::string config_path = utils::find_model_list(true);
        if (!std::filesystem::is_regular_file(config_path)) return fail(FLM_ERR_LOAD, "model_list.json not found: " + config_path);
        std::string models_dir = utils::get_models_directory();
        const utils::npu_platform platform = utils::get_device();
        auto& frontends = flm::frontend::FrontendRegistry::instance();
        auto& backends = flm::backend::BackendRegistry::instance();
        model_list models(config_path, models_dir, std::string(utils::platform_id(platform)), backends.backend_ids(),
                          frontends.catalog_overlays(), frontends.available(), backends.provider_inventory());
        if (!models.is_model_supported(tag)) return fail(FLM_ERR_LOAD, std::string("Unknown model tag: ") + tag);
        auto [resolved, info] = models.get_model_info(tag);
        auto handle = std::make_unique<flm_model>();
        handle->model_path = models.get_load_path(resolved);
        handle->model_info = info;
        return finish_load(std::move(handle), context_length, out);
    });
}

int flm_model_load(const char* model_path, const char* model_info_json, int context_length, flm_model** out) {
    if (model_path == nullptr || model_info_json == nullptr || out == nullptr) return fail(FLM_ERR_ARGUMENT, "null argument");
    *out = nullptr;
    return guarded(FLM_ERR_LOAD, [&]() -> int {
        auto handle = std::make_unique<flm_model>();
        handle->model_path = model_path;
        handle->model_info = nlohmann::json::parse(model_info_json);
        return finish_load(std::move(handle), context_length, out);
    });
}

void flm_model_free(flm_model* model) {
    try {
        delete model;
    } catch (...) {
    }
}

int flm_tokenize(flm_model* model, const char* text_utf8, int32_t* ids, int* count) {
    if (model == nullptr || text_utf8 == nullptr) return fail(FLM_ERR_ARGUMENT, "null argument");
    return guarded(FLM_ERR_ENGINE, [&]() -> int { return copy_out(model->tokenizer()->encode(text_utf8), ids, count); });
}

int flm_detokenize(flm_model* model, const int32_t* ids, int n, char* text_utf8, int* count) {
    if (model == nullptr || (ids == nullptr && n > 0) || n < 0) return fail(FLM_ERR_ARGUMENT, "bad argument");
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        std::vector<int> tokens(ids, ids + n);
        return copy_out(model->tokenizer()->decode(tokens), text_utf8, count);
    });
}

int flm_token_text(flm_model* model, int32_t id, char* text, int* count) {
    if (model == nullptr) return fail(FLM_ERR_ARGUMENT, "model is null");
    return guarded(FLM_ERR_ENGINE, [&]() -> int { return copy_out(model->model().token_text(id), text, count); });
}

int flm_vocab_size(flm_model* model) {
    if (model == nullptr) return fail(FLM_ERR_ARGUMENT, "model is null");
    return guarded(FLM_ERR_ENGINE, [&]() -> int { return static_cast<int>(model->tokenizer()->vocab_size()); });
}

int flm_bos_id(flm_model* model) {
    if (model == nullptr) return -1;
    return member(model->model(), &Access::bos_token_id);
}

int flm_eos_ids(flm_model* model, int32_t* ids, int* count) {
    if (model == nullptr) return fail(FLM_ERR_ARGUMENT, "model is null");
    return copy_out(member(model->model(), &Access::eos_token_ids), ids, count);
}

int flm_chat_template(flm_model* model, char* text, int* count) {
    if (model == nullptr) return fail(FLM_ERR_ARGUMENT, "model is null");
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        auto& tmpl = member(model->model(), &Access::chat_tmpl);
        if (!tmpl) return fail(FLM_ERR_UNSUPPORTED, "The model has no chat template");
        return copy_out(tmpl->source(), text, count);
    });
}

int flm_chat_render(flm_model* model, const char* messages_json, const char* tools_json, int enable_thinking, char* text, int* count) {
    if (model == nullptr || messages_json == nullptr) return fail(FLM_ERR_ARGUMENT, "null argument");
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        nlohmann::ordered_json messages = nlohmann::ordered_json::parse(messages_json);
        nlohmann::ordered_json tools = tools_json != nullptr && *tools_json != '\0' ? nlohmann::ordered_json::parse(tools_json)
                                                                                 : nlohmann::ordered_json::object();
        if (enable_thinking >= 0) model->model().configure_parameter(std::string("enable_think"), std::any(enable_thinking != 0));
        return copy_out(model->model().apply_chat_template(messages, tools, false), text, count);
    });
}

int flm_prefill(flm_model* model, const int32_t* ids, int n, const uint16_t** logits, int* n_logits) {
    if (model == nullptr || ids == nullptr || n <= 0) return fail(FLM_ERR_ARGUMENT, "bad argument");
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        causal_lm* engine = model->engine();
        const int held = engine->get_current_context_length();
        if (static_cast<uint32_t>(held + n) >= model->max_l())
            return fail(FLM_ERR_CONTEXT_FULL, "Prefill of " + std::to_string(n) + " tokens on top of " + std::to_string(held) +
                                                  " does not fit in " + std::to_string(model->max_l()));
        // Chunked as AutoModel::_chunked_insert does it: the limit rounded up to a power of two, none below 512.
        int chunk_len = model->max_prefill_len;
        if (chunk_len > 0) chunk_len = 1 << static_cast<int>(std::ceil(std::log2(chunk_len)));
        std::vector<int> tokens(ids, ids + n);
        buffer<bf16> row;
        if (chunk_len < 512) {
            row = engine->prefill(tokens, nullptr);
        } else {
            flm::backend::ModelBackend* backend = model->backend();
            const bool aligned = backend != nullptr && backend->aligns_prefill_chunks();
            const int lead = aligned ? held % chunk_len : 0;
            const int chunks = (lead + n + chunk_len - 1) / chunk_len;
            if (chunks > 1 && backend != nullptr) backend->expect_prefill(tokens);
            for (int i = 0; i < chunks; i++) {
                const int start = std::max(0, i * chunk_len - lead);
                const int end = std::min(n, (i + 1) * chunk_len - lead);
                std::vector<int> chunk(tokens.begin() + start, tokens.begin() + end);
                if (i + 1 < chunks && backend != nullptr) backend->skip_next_logits();
                buffer<bf16> chunk_row = engine->prefill(chunk, nullptr);
                if (i == chunks - 1) row = std::move(chunk_row);
            }
        }
        model->chat_mode = false;
        model->restore_valid = false;
        return publish_logits(model, std::move(row), logits, n_logits);
    });
}

int flm_decode(flm_model* model, int32_t id, const uint16_t** logits, int* n_logits) {
    if (model == nullptr) return fail(FLM_ERR_ARGUMENT, "model is null");
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        causal_lm* engine = model->engine();
        const int held = engine->get_current_context_length();
        if (static_cast<uint32_t>(held) >= model->max_l())
            return fail(FLM_ERR_CONTEXT_FULL, "The context is full at " + std::to_string(held) + " tokens");
        buffer<bf16> row = engine->forward(id);
        if (model->chat_mode) {
            member(model->model(), &Access::token_history).push_back(id);
            member(model->model(), &Access::total_tokens)++;
        }
        return publish_logits(model, std::move(row), logits, n_logits);
    });
}

int flm_context_length(flm_model* model) {
    if (model == nullptr) return fail(FLM_ERR_ARGUMENT, "model is null");
    return guarded(FLM_ERR_ENGINE, [&]() -> int { return model->engine()->get_current_context_length(); });
}

int flm_context_capacity(flm_model* model) {
    if (model == nullptr) return fail(FLM_ERR_ARGUMENT, "model is null");
    return static_cast<int>(model->max_l());
}

int flm_context_clear(flm_model* model) {
    if (model == nullptr) return fail(FLM_ERR_ARGUMENT, "model is null");
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        // AutoModel::clear_context: the engine, the tracked history and the sampler penalties
        model->model().clear_context();
        model->logits = buffer<bf16>();
        model->chat_mode = false;
        model->restore_valid = false;
        return FLM_OK;
    });
}

int flm_context_truncate(flm_model* model, int length) {
    if (model == nullptr || length < 0) return fail(FLM_ERR_ARGUMENT, "bad argument");
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        causal_lm* engine = model->engine();
        const int held = engine->get_current_context_length();
        if (length > held)
            return fail(FLM_ERR_ARGUMENT, "Cannot truncate to " + std::to_string(length) + ": the context holds " + std::to_string(held));
        if (length == 0) {
            engine->clear_context();
        } else if (length < held) {
            engine->set_context_length(length);
        }
        model->logits = buffer<bf16>();
        return engine->get_current_context_length();
    });
}

int flm_context_resize_supported(flm_model* model) {
    if (model == nullptr) return 0;
    return guarded(0, [&]() -> int {
        const family_t* family = find_family(model->model_info);
        return family != nullptr && family->resize_in_place ? 1 : 0;
    });
}

int flm_context_resize_unchecked(flm_model* model, int max_l) {
    if (model == nullptr || max_l <= 0) return fail(FLM_ERR_ARGUMENT, "bad argument");
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        // Every engine returns at once for a length that is not larger; the capacity then stays what it was.
        if (static_cast<uint32_t>(max_l) <= model->max_l())
            return fail(FLM_ERR_ARGUMENT, "The context only grows in place: " + std::to_string(max_l) + " is not larger than " +
                                              std::to_string(model->max_l()));
        model->engine()->update_max_length(static_cast<uint32_t>(max_l));
        model->max_l() = static_cast<uint32_t>(max_l);
        // Whether an engine checkpoint survives the resize is not known: the next prompt does not go back to it
        model->restore_valid = false;
        return FLM_OK;
    });
}

int flm_context_resize(flm_model* model, int max_l) {
    if (model == nullptr || max_l <= 0) return fail(FLM_ERR_ARGUMENT, "bad argument");
    if (flm_context_resize_supported(model) != 1)
        return fail(FLM_ERR_UNSUPPORTED, "This model's engine is not on the in place resize allow list; save the state, "
                                         "recreate the engine and load the state");
    return flm_context_resize_unchecked(model, max_l);
}

int flm_engine_recreate(flm_model* model, int max_l) {
    if (model == nullptr || max_l <= 0) return fail(FLM_ERR_ARGUMENT, "bad argument");
    return guarded(FLM_ERR_LOAD, [&]() -> int {
        // load_model returns early for the model it already holds; unmark it so the backend is torn down and built again.
        model->logits = buffer<bf16>();
        model->chat_mode = false;
        model->restore_valid = false;
        member(model->model(), &Access::is_model_loaded) = false;
        model->frontend->load_model(model->model_path, model->model_info, max_l, false, "");
        if (model->engine() == nullptr) return fail(FLM_ERR_LOAD, "The model reloaded without an engine");
        model->state_api = find_state_api(model->model_info, model->engine());
        return FLM_OK;
    });
}

int flm_checkpoint(flm_model* model) {
    if (model == nullptr) return fail(FLM_ERR_ARGUMENT, "model is null");
    return guarded(FLM_ERR_ENGINE, [&]() -> int { return model->engine()->checkpoint(); });
}

int flm_restore(flm_model* model) {
    if (model == nullptr) return fail(FLM_ERR_ARGUMENT, "model is null");
    return guarded(FLM_ERR_ENGINE, [&]() -> int { return model->engine()->restore(); });
}

int flm_state_supported(flm_model* model) {
    return model != nullptr && model->state_api != nullptr ? 1 : 0;
}

int flm_state_size(flm_model* model, int from, uint64_t* bytes) {
    if (model == nullptr || bytes == nullptr) return fail(FLM_ERR_ARGUMENT, "null argument");
    if (model->state_api == nullptr) return fail(FLM_ERR_UNSUPPORTED, "The engine library exports no state table");
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        const flm_state_api* api = model->state_api;
        flm_state* probe = api->state_new(model->engine());
        if (probe == nullptr) return fail(FLM_ERR_ENGINE, "state_new returned null");
        *bytes = api->state_estimate_bytes(probe, model->engine()->get_current_context_length(), from);
        api->state_free(probe);
        return FLM_OK;
    });
}

int flm_state_save(flm_model* model, int from, flm_saved_state** out) {
    if (model == nullptr || out == nullptr) return fail(FLM_ERR_ARGUMENT, "null argument");
    *out = nullptr;
    if (model->state_api == nullptr) return fail(FLM_ERR_UNSUPPORTED, "The engine library exports no state table");
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        const flm_state_api* api = model->state_api;
        flm_state* state = api->state_new(model->engine());
        if (state == nullptr) return fail(FLM_ERR_ENGINE, "state_new returned null");
        const int length = api->state_read(model->engine(), state, from);
        if (length < 0) {
            api->state_free(state);
            return fail(FLM_ERR_ENGINE, "state_read failed");
        }
        flm_saved_state* saved = new flm_saved_state();
        saved->api = api;
        saved->state = state;
        saved->history = member(model->model(), &Access::token_history);
        saved->media = member(model->model(), &Access::history_media_);
        saved->total_tokens = member(model->model(), &Access::total_tokens);
        saved->chat_mode = model->chat_mode;
        *out = saved;
        return length;
    });
}

int flm_state_load(flm_model* model, const flm_saved_state* state) {
    if (model == nullptr || state == nullptr) return fail(FLM_ERR_ARGUMENT, "null argument");
    if (model->state_api == nullptr) return fail(FLM_ERR_UNSUPPORTED, "The engine library exports no state table");
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        const int length = model->state_api->state_write(model->engine(), state->state);
        if (length < 0) return fail(FLM_ERR_ENGINE, "state_write refused the state");
        // The conversation FastFlowLM tracked goes back with the rows, its checkpoint does not
        member(model->model(), &Access::token_history) = state->history;
        member(model->model(), &Access::history_media_) = state->media;
        member(model->model(), &Access::total_tokens) = state->total_tokens;
        member(model->model(), &Access::checkpoint_his).clear();
        model->chat_mode = state->chat_mode;
        model->restore_valid = false;
        model->logits = buffer<bf16>();
        return length;
    });
}

int flm_state_load_kv(flm_model* model, const flm_saved_state* state) {
    if (model == nullptr || state == nullptr) return fail(FLM_ERR_ARGUMENT, "null argument");
    if (model->state_api == nullptr) return fail(FLM_ERR_UNSUPPORTED, "The engine library exports no state table");
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        const int length = model->state_api->state_write_kv(model->engine(), state->state);
        if (length < 0) return fail(FLM_ERR_ENGINE, "state_write_kv refused the state");
        return length;
    });
}

int flm_state_length(const flm_saved_state* state) {
    if (state == nullptr) return -1;
    return state->api->state_context_length(state->state);
}

void flm_state_free(flm_saved_state* state) {
    if (state == nullptr) return;
    try {
        state->api->state_free(state->state);
    } catch (...) {
    }
    delete state;
}

int flm_chat_prefill(flm_model* model, const char* request_json, flm_cancel_callback is_cancelled, void* user, flm_chat_result* result) {
    if (model == nullptr || request_json == nullptr || result == nullptr) return fail(FLM_ERR_ARGUMENT, "null argument");
    *result = flm_chat_result{};
    result->first_token = -1;
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        AutoModel& frontend = model->model();
        nlohmann::ordered_json request = nlohmann::ordered_json::parse(request_json);
        if (!request.contains("messages") || !request["messages"].is_array() || request["messages"].empty())
            return fail(FLM_ERR_ARGUMENT, "The request has no messages");
        const nlohmann::ordered_json tools = request.contains("tools") && request["tools"].is_array() && !request["tools"].empty()
                                                 ? request["tools"]
                                                 : nlohmann::ordered_json::object();

        // Settings of the model
        if (request.contains("thinking") && request["thinking"].is_boolean())
            frontend.configure_parameter(std::string("enable_think"), std::any(request["thinking"].get<bool>()));
        if (request.contains("parameters") && request["parameters"].is_object()) {
            for (const auto& [name, value] : request["parameters"].items()) {
                if (value.is_boolean()) frontend.configure_parameter(name, std::any(value.get<bool>()));
                else if (value.is_number_integer()) frontend.configure_parameter(name, std::any(value.get<int>()));
                else if (value.is_number_float()) frontend.configure_parameter(name, std::any(value.get<float>()));
                else if (value.is_string()) frontend.configure_parameter(name, std::any(value.get<std::string>()));
            }
        }

        // The sampler, FastFlowLM draws the first response token when it feeds no preamble
        if (request.contains("sampler") && request["sampler"].is_object()) {
            const auto& sampler = request["sampler"];
            const float temperature = sampler.value("temperature", 0.7f);
            if (temperature <= 0.0f) {
                frontend.set_topk(1);
            } else {
                frontend.set_topk(sampler.value("top_k", 20));
                frontend.set_topp(sampler.value("top_p", 0.95f));
                frontend.set_minp(sampler.value("min_p", 0.0f));
                frontend.set_temperature(temperature);
            }
            const long long seed = sampler.value("seed", -1LL);
            if (seed > 0) frontend.set_seed(static_cast<uint64_t>(seed));
        }

        // Prompt: template, media and prefill are the frontend's own
        chat_meta_info_t meta;
        meta.max_prefill_len = model->max_prefill_len;
        meta.restore_allowed = model->restore_valid;
        lm_uniform_input_t input;
        input.messages = request["messages"];
        input.tools = tools;
        model->logits = buffer<bf16>();
        model->preamble.clear();
        bool accepted = false;
        try {
            accepted = frontend.insert(meta, input, [&] { return is_cancelled != nullptr && is_cancelled(user) != 0; });
        } catch (...) {
            flm_context_clear(model);
            throw;
        }
        if (!accepted) {
            model->restore_valid = false;
            const bool cancelled = meta.stop_reason == CANCEL_DETECTED;
            const std::string message = meta.error_message.empty() ? std::string("The prompt was not accepted") : meta.error_message;
            if (!cancelled && message.find("does not fit") != std::string::npos) {
                // Refused before anything ran: the context is as it was. The size of the rendered prompt, without
                // what its images and audio add, tells the caller how far to grow.
                result->prompt_tokens = static_cast<int>(model->tokenizer()->encode(frontend.apply_chat_template(request["messages"], tools, false)).size());
                return fail(FLM_ERR_CONTEXT_FULL, message);
            }
            // Stopped part way: the engine holds part of a prompt its history does not describe
            flm_context_clear(model);
            return cancelled ? fail(FLM_ERR_CANCELLED, "The prompt was cancelled") : fail(FLM_ERR_ENGINE, message);
        }
        model->chat_mode = true;
        model->restore_valid = true;

        // The tokens the frontend left for the start of generation are run here
        causal_lm* engine = model->engine();
        std::vector<int>& history = member(frontend, &Access::token_history);
        const std::vector<int> rendered = model->tokenizer()->encode(frontend.apply_chat_template(request["messages"], tools, false));
        const int trimmed = find_trimmed_tail(history, rendered);
        if (trimmed > 0) {
            if (static_cast<uint32_t>(engine->get_current_context_length() + trimmed) >= model->max_l())
                return fail(FLM_ERR_CONTEXT_FULL, "The prompt does not fit in the context length of " + std::to_string(model->max_l()) + " tokens");
            std::vector<int> preamble(rendered.end() - trimmed, rendered.end());
            buffer<bf16> row = engine->prefill(preamble, nullptr);
            history.insert(history.end(), preamble.begin(), preamble.end());
            member(frontend, &Access::total_tokens) += static_cast<uint32_t>(trimmed);
            model->preamble.assign(preamble.begin(), preamble.end());
            publish_logits(model, std::move(row), &result->logits, &result->logit_count);
            result->preamble = model->preamble.data();
            result->preamble_count = trimmed;
        } else {
            result->first_token = member(frontend, &Access::last_token);
            // A template that opens the thinking block itself leaves the response to start inside it
            const size_t tail = std::min<size_t>(rendered.size(), 8);
            const std::string text = model->tokenizer()->decode(std::vector<int>(rendered.end() - tail, rendered.end()));
            const size_t opened = text.rfind("<think>");
            const size_t closed = text.rfind("</think>");
            result->thinking_open = opened != std::string::npos && (closed == std::string::npos || closed < opened) ? 1 : 0;
        }

        result->prompt_tokens = meta.prompt_tokens;
        result->cached_tokens = meta.cached_prompt_tokens;
        result->context_length = engine->get_current_context_length();
        return FLM_OK;
    });
}

int flm_transcribe_supported(flm_model* model) {
    return model != nullptr && dynamic_cast<Qwen3_ASR*>(model->frontend.get()) != nullptr ? 1 : 0;
}

int flm_transcribe(flm_model* model, const uint8_t* audio, int audio_bytes, const char* language, const char* context,
                   int chunk_ms, flm_text_callback on_text, flm_cancel_callback is_cancelled, void* user,
                   char* text, int* count) {
    if (model == nullptr || audio == nullptr || audio_bytes <= 0) return fail(FLM_ERR_ARGUMENT, "bad argument");
    Qwen3_ASR* recognizer = dynamic_cast<Qwen3_ASR*>(model->frontend.get());
    if (recognizer == nullptr) return fail(FLM_ERR_UNSUPPORTED, "The model does not transcribe speech");
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        const std::vector<uint8_t> bytes(audio, audio + audio_bytes);
        const std::string language_name = language != nullptr ? language : "";
        const std::string hot_words = context != nullptr ? context : "";
        const auto cancelled = [&] { return is_cancelled != nullptr && is_cancelled(user) != 0; };
        chat_meta_info_t meta;
        meta.max_prefill_len = model->max_prefill_len;
        std::string detected_language;
        double duration = 0;
        std::string transcript;
        model->chat_mode = false;
        model->restore_valid = false;
        if (chunk_ms > 0) {
            // The look-ahead and the number of tokens that may still change are FastFlowLM's own defaults
            transcript = recognizer->transcribe_streaming(meta, bytes, language_name, hot_words, chunk_ms, 160, 1,
                [&](const std::string& piece) { if (on_text != nullptr) on_text(piece.c_str(), user); },
                detected_language, duration, cancelled);
        } else {
            std::ostringstream sink;
            transcript = recognizer->transcribe(meta, bytes, language_name, hot_words, 8192, sink, detected_language, duration, cancelled);
            if (on_text != nullptr) on_text(transcript.c_str(), user);
        }
        return copy_out(transcript, text, count);
    });
}

int flm_whisper_load(const char* model_path, const char* model_info_json, flm_whisper** out) {
    if (model_path == nullptr || model_info_json == nullptr || out == nullptr) return fail(FLM_ERR_ARGUMENT, "null argument");
    *out = nullptr;
    return guarded(FLM_ERR_LOAD, [&]() -> int {
        std::string problem;
        if (find_missing_file(model_path, {"config.json", "tokenizer.json", "tokenizer_config.json", "model.q4nx"}, problem)) return fail(FLM_ERR_LOAD, problem);
        auto handle = std::make_unique<flm_whisper>();
        handle->engine = std::make_unique<Whisper>(utils::require_npu_device(nullptr, "performance"));
        handle->engine->load_model(model_path, nlohmann::ordered_json::parse(model_info_json), false);
        *out = handle.release();
        return FLM_OK;
    });
}

void flm_whisper_free(flm_whisper* whisper) {
    try {
        delete whisper;
    } catch (...) {
    }
}

int flm_whisper_transcribe(flm_whisper* whisper, const uint8_t* audio, int audio_bytes, const char* language,
                           const char* prompt, int timestamps, char* text, int* count) {
    if (whisper == nullptr || audio == nullptr || audio_bytes <= 0) return fail(FLM_ERR_ARGUMENT, "bad argument");
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        std::vector<uint8_t> bytes(audio, audio + audio_bytes);
        if (!whisper->engine->load_audio(bytes)) return fail(FLM_ERR_ARGUMENT, "The audio could not be read");
        std::ostringstream sink;
        const auto transcript = whisper->engine->generate(Whisper::e_transcribe, true, timestamps != 0, sink,
                                                          language != nullptr ? language : "", prompt != nullptr ? prompt : "");
        return copy_out(transcript.first, text, count);
    });
}

} // extern "C"
