#include "models/formula_model.hpp"
#include "models/formula_preprocess.hpp"
#include "runtime/onnx_runtime.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <nlohmann/json.hpp>

namespace file2md {
namespace fs = std::filesystem;
namespace {
std::string Environment(const char* name, const char* fallback = "") {
    const auto* value = std::getenv(name);
    return value ? value : fallback;
}

int PositiveEnvironment(const char* name, int fallback) {
    const auto value = Environment(name);
    if (value.empty()) return fallback;
    try {
        size_t end = 0;
        const int number = std::stoi(value, &end);
        if (end == value.size() && number > 0) return number;
    } catch (const std::exception&) {}
    throw std::invalid_argument(std::string(name) + " must be a positive integer");
}

bool UseMfrDecodeEp() {
    const auto value = Environment("FILE2MD_MFR_DECODE_EP");
    return value == "1" || value == "true" || value == "TRUE" ||
           value == "yes" || value == "YES";
}

nlohmann::json ReadJson(const fs::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("MFR configuration not found: " + path.string());
    return nlohmann::json::parse(input);
}

std::vector<uint32_t> Utf8Codepoints(const std::string& text) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < text.size();) {
        unsigned char c = text[i]; uint32_t cp = 0; size_t n = 1;
        if (c < 0x80) cp = c;
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; n = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; n = 3; }
        else { cp = c & 0x07; n = 4; }
        for (size_t j = 1; j < n && i + j < text.size(); ++j)
            cp = (cp << 6) | (text[i + j] & 0x3F);
        out.push_back(cp); i += n;
    }
    return out;
}

std::unordered_map<uint32_t, unsigned char> ByteDecoder() {
    std::vector<int> bs, cs;
    for (int i = 33; i <= 126; ++i) bs.push_back(i);
    for (int i = 161; i <= 172; ++i) bs.push_back(i);
    for (int i = 174; i <= 255; ++i) bs.push_back(i);
    cs = bs; int n = 0;
    for (int b = 0; b < 256; ++b)
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b); cs.push_back(256 + n++);
        }
    std::unordered_map<uint32_t, unsigned char> result;
    for (size_t i = 0; i < bs.size(); ++i)
        result[cs[i]] = static_cast<unsigned char>(bs[i]);
    return result;
}

Ort::Value FloatView(Ort::Value& value) {
    const auto info = value.GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    return Ort::Value::CreateTensor<float>(CpuMemoryInfo(), value.GetTensorMutableData<float>(),
        info.GetElementCount(), shape.data(), shape.size());
}

std::vector<const char*> Names(const std::vector<std::string>& names) {
    std::vector<const char*> result;
    for (const auto& name : names) result.push_back(name.c_str());
    return result;
}

int64_t NextToken(const Ort::Value& value) {
    const auto info = value.GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    if (shape.empty() || shape.back() <= 0)
        throw std::runtime_error("Invalid MFR logits shape");
    const auto vocab = size_t(shape.back());
    // Match logits[0, -1, :] even when a bundle exports several timesteps.
    const float* logits = value.GetTensorData<float>() + info.GetElementCount() - vocab;
    return std::max_element(logits, logits + vocab) - logits;
}
} // namespace

FormulaModelSettings ResolveFormulaModelSettings(const std::string& model_root,
        SpacemiT::File2MDProvider provider, int threads) {
    FormulaModelSettings result;
    const bool ep = provider == SpacemiT::File2MDProvider::kSpacemiT &&
                    Environment("MINERU_USE_EP", "1") == "1";
    // The public archive ships the adaptive bundle and no longer carries
    // the legacy unimernet_hf_small_2503 directory; prefer whichever one
    // is installed so an existing legacy cache keeps working.
    const auto adaptive = fs::path(model_root) / "MFR/mfr_onnx/unimernet_hf_small_2503_adaptive";
    const bool has_adaptive = fs::exists(adaptive / "encoder.dynq.onnx") ||
                              fs::exists(adaptive / "encoder.onnx");
    // Without explicit MINERU_MFR_* settings, the SpacemiT provider uses the
    // validated service configuration: the adaptive bundle, all stages on EP.
    const bool validated_default = ep && has_adaptive &&
        !std::getenv("MINERU_MFR_SCHEDULING") && !std::getenv("MINERU_MFR_MODEL_DIR");
    const auto scheduling = Environment("MINERU_MFR_SCHEDULING", validated_default ? "ep" : "cpu");
    if (validated_default) {
        result.directory = adaptive.string();
    } else if (scheduling == "ep" || scheduling == "adaptive") {
        result.directory = Environment("MINERU_MFR_MODEL_DIR");
        if (result.directory.empty())
            throw std::invalid_argument("MINERU_MFR_MODEL_DIR must identify the verified MFR bundle");
        if (scheduling == "adaptive")
            throw std::invalid_argument("Native MFR supports cpu and ep scheduling; adaptive area routing is not implemented");
    } else if (has_adaptive) {
        result.directory = adaptive.string();
    } else {
        result.directory = (fs::path(model_root) / "MFR/mfr_onnx/unimernet_hf_small_2503").string();
    }
    result.all_ep = ep && Environment("MINERU_MFR_ALL_EP", validated_default ? "1" : "0") == "1";
    result.decode_ep = ep && (result.all_ep || UseMfrDecodeEp());
    if (ep) {
        result.ep_threads = PositiveEnvironment("MINERU_EP_EXCLUSIVE_THREADS", threads > 0 ? threads : 6);
        result.ep_threads = std::min(result.ep_threads,
            PositiveEnvironment("MINERU_EP_COMPUTE_THREADS", result.ep_threads));
        result.ep_threads = std::min(6, result.ep_threads);
    }
    auto size = Environment("MINERU_MFR_ENCODER_SIZE");
    std::replace(size.begin(), size.end(), 'x', ',');
    const auto separator = size.find(',');
    if (separator != std::string::npos) {
        try {
            size_t end_h = 0, end_w = 0;
            const auto h_text = size.substr(0, separator), w_text = size.substr(separator + 1);
            const int h = std::stoi(h_text, &end_h), w = std::stoi(w_text, &end_w);
            const auto whitespace = [](const std::string& s, size_t end) {
                return s.find_first_not_of(" \t\r\n", end) == std::string::npos;
            };
            if (whitespace(h_text, end_h) && whitespace(w_text, end_w) &&
                h > 0 && w > 0 && h % 32 == 0 && w % 32 == 0) {
                result.encoder_height = h; result.encoder_width = w;
            }
        } catch (const std::exception&) {} // Python keeps the default for invalid sizes.
    }
    return result;
}

struct FormulaModel::Impl {
    FormulaModelSettings settings;
    fs::path encoder_path, prefill_path, decode_path;
    std::unique_ptr<OnnxSession> encoder, prefill, decode;
    int cpu_encoder_threads, cpu_decoder_threads;
    std::vector<std::string> id_to_token;
    std::set<int64_t> special_tokens;
    std::unordered_map<uint32_t, unsigned char> byte_decoder = ByteDecoder();
    int64_t bos = 0, eos = 2, pad = 1;
    int layers = 0;

    struct State {
        int64_t token = 0;
        std::vector<int64_t> generated;
        std::vector<Ort::Value> self_k, self_v, cross_k, cross_v;
    };

    Impl(FormulaModelSettings selected, int cpu_threads)
        : settings(std::move(selected)),
          cpu_encoder_threads(cpu_threads),
          cpu_decoder_threads(cpu_threads > 0 ? std::min(2, cpu_threads) : 2) {
        const fs::path root(settings.directory);
        // Validate the selected bundle. Never mix missing new graphs with
        // the old directory, or silently fall back to different weights.
        encoder_path = ResolveOnnxPath((root / "encoder.onnx").string());
        prefill_path = ResolveOnnxPath((root / "decoder_prefill.onnx").string());
        decode_path = ResolveOnnxPath((root / "decoder_decode.onnx").string());
        const auto tokenizer = ReadJson(root / "tokenizer.json");
        const auto& vocab = tokenizer.at("model").at("vocab");
        size_t max_id = 0;
        for (auto it = vocab.begin(); it != vocab.end(); ++it)
            max_id = std::max(max_id, it.value().get<size_t>());
        id_to_token.resize(max_id + 1);
        for (auto it = vocab.begin(); it != vocab.end(); ++it)
            id_to_token[it.value().get<size_t>()] = it.key();
        for (const auto& token : tokenizer.value("added_tokens", nlohmann::json::array()))
            if (token.value("special", false)) special_tokens.insert(token.at("id").get<int64_t>());
        const auto generation = ReadJson(root / "generation_config.json");
        bos = generation.value("bos_token_id", 0);
        eos = generation.value("eos_token_id", 2);
        pad = generation.value("pad_token_id", 1);
        if (!settings.all_ep) {
            encoder = Session(encoder_path, false, cpu_encoder_threads);
            prefill = Session(prefill_path, false, cpu_decoder_threads);
            SetLayers(*prefill);
            if (!settings.decode_ep) decode = Session(decode_path, false, cpu_decoder_threads);
        }
    }

    std::unique_ptr<OnnxSession> Session(const fs::path& path, bool ep, int cpu_threads,
                                       bool reuse_cached_session = true) const {
        return std::make_unique<OnnxSession>(path.string(), ep ?
            SpacemiT::File2MDProvider::kSpacemiT : SpacemiT::File2MDProvider::kCpu,
            ep ? settings.ep_threads : cpu_threads,
            GraphOptimizationLevel::ORT_ENABLE_ALL, reuse_cached_session);
    }

    void SetLayers(const OnnxSession& session) {
        const auto count = session.OutputNames().size();
        if (count < 5 || (count - 1) % 4)
            throw std::runtime_error("Invalid MFR prefill output count: " + std::to_string(count));
        layers = int((count - 1) / 4);
    }

    Ort::Value Encode(const cv::Mat& rgb, OnnxSession& session) const {
        const auto h = settings.encoder_height, w = settings.encoder_width;
        auto pixels = FormulaImageTensor(rgb, h, w);
        if (pixels.empty()) return Ort::Value{nullptr};
        const std::array<int64_t, 4> shape{1, 3, h, w};
        auto tensor = Ort::Value::CreateTensor<float>(CpuMemoryInfo(), pixels.data(), pixels.size(), shape.data(), shape.size());
        const char* in[] = {"pixel_values"}; const char* out[] = {"encoder_hidden_states"};
        auto values = session.Run( in, &tensor, 1, out, 1);
        return std::move(values[0]);
    }

    State Prefill(Ort::Value& features, OnnxSession& session) const {
        int64_t first = bos; const std::array<int64_t, 2> shape{1, 1};
        auto ids = Ort::Value::CreateTensor<int64_t>(CpuMemoryInfo(), &first, 1, shape.data(), shape.size());
        const char* in[] = {"input_ids", "encoder_hidden_states"};
        std::array<Ort::Value, 2> feed{std::move(ids), FloatView(features)};
        const auto names = session.OutputNames(); const auto out_names = Names(names);
        auto values = session.Run( in, feed.data(), feed.size(), out_names.data(), out_names.size());
        State state; state.token = NextToken(values[0]);
        if (state.token != eos) state.generated.push_back(state.token);
        for (int i = 0; i < layers; ++i) {
            state.self_k.push_back(std::move(values[1 + i * 4]));
            state.self_v.push_back(std::move(values[2 + i * 4]));
            state.cross_k.push_back(std::move(values[3 + i * 4]));
            state.cross_v.push_back(std::move(values[4 + i * 4]));
        }
        return state;
    }

    std::string Continue(State& state, OnnxSession& session, int max_tokens) const {
        const auto output_names = session.OutputNames(); const auto outputs = Names(output_names);
        if (output_names.size() != size_t(1 + 2 * layers))
            throw std::runtime_error("MFR decode outputs do not match prefill layer count");
        std::vector<std::string> input_names{"input_ids"};
        for (int i = 0; i < layers; ++i)
            for (const auto* kind : {"past_self_k_", "past_self_v_", "past_cross_k_", "past_cross_v_"})
                input_names.push_back(std::string(kind) + std::to_string(i));
        const auto inputs = Names(input_names);
        const std::array<int64_t, 2> shape{1, 1};
        for (int step = 1; step < max_tokens && state.token != eos; ++step) {
            auto ids = Ort::Value::CreateTensor<int64_t>(CpuMemoryInfo(), &state.token, 1, shape.data(), shape.size());
            std::vector<Ort::Value> feed; feed.reserve(inputs.size()); feed.push_back(std::move(ids));
            for (int i = 0; i < layers; ++i) {
                feed.push_back(FloatView(state.self_k[i])); feed.push_back(FloatView(state.self_v[i]));
                feed.push_back(FloatView(state.cross_k[i])); feed.push_back(FloatView(state.cross_v[i]));
            }
            auto values = session.Run( inputs.data(), feed.data(), feed.size(), outputs.data(), outputs.size());
            state.token = NextToken(values[0]);
            for (int i = 0; i < layers; ++i) {
                state.self_k[i] = std::move(values[1 + i * 2]);
                state.self_v[i] = std::move(values[2 + i * 2]);
            }
            if (state.token != eos) state.generated.push_back(state.token);
        }
        std::string raw;
        for (auto id : state.generated) {
            if (special_tokens.count(id) || id == bos || id == eos || id == pad ||
                id < 0 || id >= static_cast<int64_t>(id_to_token.size())) continue;
            for (auto cp : Utf8Codepoints(id_to_token[id])) {
                const auto it = byte_decoder.find(cp);
                if (it != byte_decoder.end()) raw.push_back(static_cast<char>(it->second));
            }
        }
        return CleanFormulaLatex(raw);
    }
};

FormulaModel::FormulaModel(const std::string& root, SpacemiT::File2MDProvider provider,
        int threads, int cpu_threads)
    : impl_(std::make_unique<Impl>(ResolveFormulaModelSettings(root, provider, threads), cpu_threads)) {}
FormulaModel::~FormulaModel() = default;

std::string FormulaModel::Predict(const cv::Mat& rgb, int max_tokens) {
    return PredictBatch({rgb}, max_tokens).front();
}

std::vector<std::string> FormulaModel::PredictBatch(const std::vector<cv::Mat>& images, int max_tokens) {
    std::vector<std::string> results(images.size());
    if (images.empty()) return results;
    if (impl_->settings.all_ep) {
        constexpr size_t group_size = 16;
        for (size_t offset = 0; offset < images.size(); offset += group_size) {
            const size_t count = std::min(group_size, images.size() - offset);
            std::vector<Ort::Value> features;
            features.reserve(count);
            {
                auto encoder = impl_->Session(impl_->encoder_path, true, 0);
                for (size_t i = 0; i < count; ++i)
                    features.push_back(impl_->Encode(images[offset + i], *encoder));
            }
            std::vector<Impl::State> states(count);
            std::vector<bool> valid(count, false);
            {
                auto prefill = impl_->Session(impl_->prefill_path, true, 0);
                impl_->SetLayers(*prefill);
                for (size_t i = 0; i < count; ++i) {
                    if (!features[i]) continue;
                    states[i] = impl_->Prefill(features[i], *prefill);
                    valid[i] = true;
                    features[i] = Ort::Value{nullptr};
                }
            }
            features.clear();
            std::unique_ptr<OnnxSession> decode;
            for (size_t i = 0; i < count; ++i) {
                if (!valid[i]) continue;
                // OnnxSession borrows the same cached compiled graph.
                if (!decode) decode = impl_->Session(impl_->decode_path, true, 0);
                results[offset + i] = impl_->Continue(states[i], *decode, max_tokens);
                states[i] = Impl::State{};
            }
        }
    } else {
        for (size_t i = 0; i < images.size(); ++i) {
            auto features = impl_->Encode(images[i], *impl_->encoder);
            if (!features) continue;
            auto state = impl_->Prefill(features, *impl_->prefill);
            auto temporary = impl_->settings.decode_ep ?
                impl_->Session(impl_->decode_path, true, 0) : nullptr;
            auto& decode = temporary ? *temporary : *impl_->decode;
            results[i] = impl_->Continue(state, decode, max_tokens);
        }
    }
    return results;
}
} // namespace file2md
