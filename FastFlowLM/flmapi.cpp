// flmapi.cpp - step-level C surface over the FastFlowLM engine.
// Built as a second target of FastFlowLM's own CMake project (see inject.cmake): same sources as flm.exe
// without main.cpp, plus this file. No upstream file is edited.
#include "flmapi.h"

#include "AutoModel/all_models.hpp"
#include "AutoModel/automodel.hpp"
#include "AutoModel/model_backend.hpp"
#include "AutoModel/model_frontend.hpp"
#include "flm_state_api.h"
#include "model_list.hpp"
#include "utils/npu_platform.hpp"
#include "utils/utils.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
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

    AutoModel& model() { return *frontend; }
    causal_lm* engine() { return member(model(), &Access::lm_engine); }
    Tokenizer* tokenizer() { return member(model(), &Access::tokenizer).get(); }
    uint32_t& max_l() { return member(model(), &Access::MAX_L); }
    flm::backend::ModelBackend* backend() { return member(model(), &Access::backend_).get(); }
};

struct flm_saved_state {
    const flm_state_api* api = nullptr;
    flm_state* state = nullptr;
};

namespace {

// Family -> the lookup of the engine that family is registered with (FastFlowLM's builtin_backends.cpp).
// Chosen by family, never by trying each: a lookup is only handed an engine of its own library.
const flm_state_api* find_state_api(const nlohmann::json& model_info, causal_lm* engine) {
    typedef const flm_state_api* (*lookup_t)(void*);
    struct entry_t {
        const char* family;
        lookup_t lookup;
    };
    static const entry_t entries[] = {
        {"llama3", llama_npu_state_api},
        {"deepseek-r1", llama_npu_state_api},
        {"deepseek-r1-0528", qwen3_npu_state_api},
        {"qwen2", qwen2_npu_state_api},
        {"qwen2vl", qwen2vl_npu_state_api},
        {"qwen3", qwen3_npu_state_api},
        {"qwen3-it", qwen3_npu_state_api},
        {"qwen3-tk", qwen3_npu_state_api},
        {"qwen3vl", qwen3vl_npu_state_api},
        {"qwen3.5", qwen3_5vl_state_api},
        {"qwen3.5-dflash2", qwen3_5vl_state_api},
        {"minicpm-v-4.7", minicpm_v_4_7_state_api},
        {"minicpm-ocr", minicpm_ocr_state_api},
        {"minicpm-v-4.7-moe", minicpm_v_4_7_moe_state_api},
        {"minicpm-v-4.7-bf16", minicpm_v_4_7_bf16_state_api},
        {"qwen3.6-moe", qwen3_6_moe_state_api},
        {"qwen3.8-mtp", qwen3_8mtp_state_api},
        {"qwen3.8-dflash2", qwen3_8mtp_state_api},
        {"gemma3", gemma_npu_state_api},
        {"gemma3-text", gemma_text_npu_state_api},
        {"gemma4e", gemma4e_npu_state_api},
        {"gemma4e-dflash", gemma4e_dflash_state_api},
        {"gemma4e-dflash-flash", gemma4e_dflash_flash_state_api},
        {"gemma4-12b", gemma4_12b_npu_state_api},
        {"hy-memory", hy_mem_npu_state_api},
        {"inkling-2", inkling2_npu_state_api},
        {"inkling-2-dflash2", inkling2_npu_state_api},
        {"gpt-oss", gpt_oss_npu_state_api},
        {"lfm2", lfm2_npu_state_api},
        {"lfm2.5-tk", lfm2_npu_state_api},
        {"lfm3", lfm3_npu_state_api},
        {"lfm3-dspark", lfm3_npu_state_api},
        {"minicpm5", minicpm5_moe_npu_state_api},
        {"qwen4", qwen4_moe_state_api},
        {"qwen4-dflash2", qwen4_moe_state_api},
        {"nanbeige", nanbeige_npu_state_api},
        {"phi4", phi4_npu_state_api},
    };
    std::string family;
    try {
        family = model_info.at("details").at("family").get<std::string>();
    } catch (...) {
        return nullptr;
    }
    for (const entry_t& entry : entries) {
        if (family == entry.family) return entry.lookup(engine);
    }
    return nullptr;
}

// The in place resize allow list: families whose engine was run (commit 6e871974) and kept
// its rows through update_max_length. A family is listed with the engine it shares only when that engine was run.
// Not listed, and why:
//   gemma4e, gemma4e-dflash, minicpm5, hy-memory         crash in update_max_length
//   gpt-oss, gemma3-text                                 clear the context
//   the flash and single-turn families                   fixed context
//   draft variants (qwen3.5-dflash2, lfm3-dspark, ...)    not run
bool resize_in_place_allowed(const nlohmann::json& model_info) {
    static const char* const families[] = {
        // qwen3_npu
        "qwen3", "qwen3-it", "qwen3-tk", "deepseek-r1-0528",
        // one engine each
        "qwen3.5", "qwen3.6-moe", "qwen3.8-mtp", "qwen4", "gemma4-12b", "inkling-2", "lfm3",
        // run, but families TensorStack does not use
        "llama3", "deepseek-r1", "lfm2", "lfm2.5-tk", "qwen2", "qwen2vl", "qwen3vl", "phi4", "nanbeige", "gemma3",
        "minicpm-ocr", "minicpm-v-4.7", "minicpm-v-4.7-bf16",
    };
    std::string family;
    try {
        family = model_info.at("details").at("family").get<std::string>();
    } catch (...) {
        return false;
    }
    for (const char* allowed : families) {
        if (family == allowed) return true;
    }
    return false;
}

// The files whose absence makes flm call exit(1) while loading; checked here so the caller gets an error instead.
bool check_model_files(const std::string& model_path, std::string& problem) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(model_path, ec)) {
        problem = "Model folder not found: " + model_path;
        return false;
    }
    const fs::path root(model_path);
    const fs::path config = root / "tokenizer_config.json";
    if (!fs::is_regular_file(config, ec)) {
        problem = "Missing " + config.string();
        return false;
    }
    if (!fs::is_regular_file(root / "tokenizer.json", ec)) {
        problem = "Missing " + (root / "tokenizer.json").string();
        return false;
    }
    if (!fs::is_regular_file(root / "config.json", ec)) {
        problem = "Missing " + (root / "config.json").string();
        return false;
    }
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
        std::string config_path = utils::find_model_list();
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
        return publish_logits(model, engine->forward(id), logits, n_logits);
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
        model->engine()->clear_context();
        member(model->model(), &Access::total_tokens) = 0;
        member(model->model(), &Access::token_history).clear();
        member(model->model(), &Access::checkpoint_his).clear();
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
    return guarded(0, [&]() -> int { return resize_in_place_allowed(model->model_info) ? 1 : 0; });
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
        *out = new flm_saved_state{api, state};
        return length;
    });
}

int flm_state_load(flm_model* model, const flm_saved_state* state) {
    if (model == nullptr || state == nullptr) return fail(FLM_ERR_ARGUMENT, "null argument");
    if (model->state_api == nullptr) return fail(FLM_ERR_UNSUPPORTED, "The engine library exports no state table");
    return guarded(FLM_ERR_ENGINE, [&]() -> int {
        const int length = model->state_api->state_write(model->engine(), state->state);
        if (length < 0) return fail(FLM_ERR_ENGINE, "state_write refused the state");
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

} // extern "C"
