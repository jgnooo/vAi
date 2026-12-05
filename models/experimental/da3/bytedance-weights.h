/*=============================================================================
  Written by   jroot@vaistrata.com
  Checkpoint   Each variant reads data/ckpts/da3/bytedance/<ModelConfig::variant>/model.safetensors,
               taken from the matching repo on HuggingFace:
                 small          depth-anything/DA3-SMALL
                 base           depth-anything/DA3-BASE
                 mono-large     depth-anything/DA3MONO-LARGE
                 metric-large   depth-anything/DA3METRIC-LARGE
=============================================================================*/

#ifndef EXPERIMENTAL_DA3_BYTEDANCE_WEIGHTS_H
#define EXPERIMENTAL_DA3_BYTEDANCE_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>


namespace model::experimental::da3::bytedance {

// A checkpoint tensor as fp32 values, for the weights the loader computes with.
struct Floats
{
    std::vector<uint32_t> shape;
    std::vector<float> values;

    float& operator[](size_t i) { return values[i]; }
    float operator[](size_t i) const { return values[i]; }
};

inline Floats readFloats(const vai::Checkpoint& ckpt, const std::string& key)
{
    const vai::Tensor tensor(ckpt[key], vai::Dtype::Fp32);
    const float* data = static_cast<const float*>(tensor.hostData());
    return { tensor.shape(), std::vector<float>(data, data + tensor.numElements()) };
}

inline vai::Tensor toTensor(const std::vector<uint32_t>& shape, std::vector<float>&& values, vai::Dtype dtype)
{
    return vai::Tensor(shape, dtype).setFloats(std::move(values));
}


// The checkpoint's position grid, resampled to this pass's patch grid as DINOv2's
// interpolate_pos_encoding does: bicubic (A = -0.75), pixel centers aligned, mapped
// by the scale factors (grid + 0.1) / side rather than by the size ratio, borders
// clamped. src is [side * side, D]; the result is [gridHeight * gridWidth, D].
inline std::vector<float> resamplePositions(
    const float* src, uint32_t side, uint32_t D, uint32_t gridHeight, uint32_t gridWidth)
{
    if (gridHeight == side && gridWidth == side)
        return std::vector<float>(src, src + size_t(side) * side * D);

    struct Tap
    {
        int32_t index[4];
        float weight[4];
    };
    auto taps = [&](uint32_t grid) {
        constexpr float A = -0.75f;
        const float scale = float(1.0 / ((double(grid) + 0.1) / double(side)));
        std::vector<Tap> out(grid);
        for (uint32_t i = 0; i < grid; ++i)
        {
            const float real = scale * (float(i) + 0.5f) - 0.5f;
            const int32_t base = std::min(int32_t(std::floor(real)), int32_t(side) - 1);
            const float t = std::clamp(real - float(base), 0.0f, 1.0f);

            auto inner = [&](float x) { return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f; };
            auto outer = [&](float x) { return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A; };
            out[i].weight[0] = outer(t + 1.0f);
            out[i].weight[1] = inner(t);
            out[i].weight[2] = inner(1.0f - t);
            out[i].weight[3] = outer(2.0f - t);
            for (int32_t k = 0; k < 4; ++k)
                out[i].index[k] = std::clamp(base - 1 + k, 0, int32_t(side) - 1);
        }
        return out;
    };
    const std::vector<Tap> rows = taps(gridHeight);
    const std::vector<Tap> cols = taps(gridWidth);

    std::vector<float> dst(size_t(gridHeight) * gridWidth * D);
    for (uint32_t y = 0; y < gridHeight; ++y)
        for (uint32_t x = 0; x < gridWidth; ++x)
        {
            float* out = &dst[(size_t(y) * gridWidth + x) * D];
            for (int32_t i = 0; i < 4; ++i)
                for (int32_t j = 0; j < 4; ++j)
                {
                    const float w = rows[y].weight[i] * cols[x].weight[j];
                    const float* in = &src[(size_t(rows[y].index[i]) * side + cols[x].index[j]) * D];
                    for (uint32_t d = 0; d < D; ++d)
                        out[d] += w * in[d];
                }
        }
    return dst;
}


// DualDPT's UV position embedding for a [C, height, width] map of an image whose
// aspect ratio is aspect (width over height), already scaled by its ratio of 0.1.
// A quarter of the channels each: sin and cos of the column coordinate, then of the row's.
inline std::vector<float> uvPositionEmbedding(uint32_t C, uint32_t height, uint32_t width, double aspect)
{
    constexpr float ratio = 0.1f;
    constexpr float omega0 = 100.0f;
    VAI_ASSERT(C % 4 == 0);

    // torch.linspace over one axis of the grid, which spans (-span, span) pixel centers.
    auto coords = [](uint32_t steps, double span) {
        const float start = float(-span * double(steps - 1) / double(steps));
        const float end = float(span * double(steps - 1) / double(steps));
        std::vector<float> out(steps, start);
        if (steps < 2)
            return out;
        const float step = (end - start) / float(steps - 1);
        const uint32_t half = steps / 2;
        for (uint32_t i = 0; i < steps; ++i)
            out[i] = i < half ? start + float(i) * step : end - float(steps - 1 - i) * step;
        return out;
    };
    const double diagonal = std::sqrt(aspect * aspect + 1.0);
    const std::vector<float> u = coords(width, aspect / diagonal);
    const std::vector<float> v = coords(height, 1.0 / diagonal);

    const uint32_t q = C / 4;
    std::vector<float> omega(q);
    for (uint32_t k = 0; k < q; ++k)
        omega[k] = 1.0f / std::pow(omega0, float(k) / float(q));

    std::vector<float> out(size_t(C) * height * width);
    for (uint32_t quarter = 0; quarter < 4; ++quarter)
    {
        const bool alongRows = quarter >= 2;    // the second half encodes v
        const bool cosine = quarter % 2 == 1;   // sin quarter, then cos quarter
        for (uint32_t k = 0; k < q; ++k)
        {
            float* plane = &out[(size_t(quarter) * q + k) * height * width];
            for (uint32_t y = 0; y < height; ++y)
                for (uint32_t x = 0; x < width; ++x)
                {
                    const float angle = (alongRows ? v[y] : u[x]) * omega[k];
                    plane[size_t(y) * width + x] = ratio * (cosine ? std::cos(angle) : std::sin(angle));
                }
        }
    }
    return out;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Weight loading - maps HuggingFace safetensors key names to model members
//
// cam_enc and the head's *_aux branch stay unloaded: the net takes no posed input
// and estimates no rays.
/////////////////////////////////////////////////////////////////////////////////////////
inline void loadWeights(Net& net, const vai::Checkpoint& ckpt)
{
    // Weights load at the net's wDefaultDtype, norm coefficients and the tables
    // their kernels read as fp32.
    const vai::Dtype wDt = net.config().wDefaultDtype;
    const vai::Dtype normDt = vai::Dtype::Fp32;

    const ModelConfig& cfg = net.modelCfg;
    const uint32_t Gh = net.visionEncoder.gridHeight, Gw = net.visionEncoder.gridWidth;   // the patch grid of a view
    const uint32_t imageH = net.runtimeCfg.imageHeight, imageW = net.runtimeCfg.imageWidth;
    const uint32_t D = cfg.trf.embedDim;
    const uint32_t N = Gh * Gw;

    auto loadLin = [&](vai::node::Linear& lin, const std::string& prefix) {
        lin["weight"] = vai::Tensor(ckpt[prefix + ".weight"], wDt);
        lin["bias"] = vai::Tensor(ckpt[prefix + ".bias"], wDt);
    };

    // A branch's last projection with its LayerScale folded in:
    // gamma * (W x + b) = (diag(gamma) W) x + gamma * b.
    auto loadScaledLin = [&](vai::node::Linear& lin, const std::string& prefix, const std::string& gammaKey) {
        Floats weight = readFloats(ckpt, prefix + ".weight");   // [out, in]
        Floats bias = readFloats(ckpt, prefix + ".bias");
        const Floats gamma = readFloats(ckpt, gammaKey);
        const uint32_t out = weight.shape[0], in = weight.shape[1];
        for (uint32_t o = 0; o < out; ++o)
        {
            for (uint32_t i = 0; i < in; ++i)
                weight[size_t(o) * in + i] *= gamma[o];
            bias[o] *= gamma[o];
        }
        lin["weight"] = toTensor(weight.shape, std::move(weight.values), wDt);
        lin["bias"] = toTensor(bias.shape, std::move(bias.values), wDt);
    };

    auto loadLayerNorm = [&](vai::node::LayerNorm& ln, const std::string& prefix) {
        ln["scale"] = vai::Tensor(ckpt[prefix + ".weight"], normDt);
        ln["shift"] = vai::Tensor(ckpt[prefix + ".bias"], normDt);
    };

    // The checkpoint's RoPE keeps a head's row pairs in the first half of the head and its
    // column pairs in the second; vAi's RoPE pairs element d with d + Dh / 2, the first half of
    // the pairs turning by the row. A head's two middle quarters swapped is the one layout
    // from the other, so Q, K and the norms on them load in that order. values holds
    // [heads * Dh] rows of width elements.
    const uint32_t Dh = cfg.trf.headDim;
    auto toRopeOrder = [Dh](std::vector<float>& values, size_t heads, size_t width) {
        const size_t quarter = Dh / 4;
        for (size_t h = 0; h < heads; ++h)
        {
            const auto second = values.begin() + (h * Dh + quarter) * width;
            std::swap_ranges(second, second + quarter * width, second + quarter * width);
        }
    };
    auto loadRopeLayerNorm = [&](vai::node::LayerNorm& ln, const std::string& prefix) {
        Floats scale = readFloats(ckpt, prefix + ".weight");
        Floats shift = readFloats(ckpt, prefix + ".bias");
        toRopeOrder(scale.values, 1, 1);
        toRopeOrder(shift.values, 1, 1);
        ln["scale"] = toTensor(scale.shape, std::move(scale.values), normDt);
        ln["shift"] = toTensor(shift.shape, std::move(shift.values), normDt);
    };

    auto loadConv = [&](vai::node::Convolution& conv, const std::string& prefix, bool hasBias = true) {
        conv["weight"] = vai::Tensor(ckpt[prefix + ".weight"], wDt);
        if (hasBias)
            conv["bias"] = vai::Tensor(ckpt[prefix + ".bias"], wDt);
    };

    // Vision encoder
    {
        const std::string root = "model.backbone.pretrained.";
        auto& vision = net.visionEncoder;

        // Patch embedding. pos_embed is [1, 1 + side * side, D]: the class token's
        // position, then the grid's.
        {
            auto& patch = vision.patchEmbed;
            patch.project["weight"] = vai::Tensor(ckpt[root + "patch_embed.proj.weight"], wDt).reshape({ D, patch.K });

            const Floats pos = readFloats(ckpt, root + "pos_embed");
            const Floats bias = readFloats(ckpt, root + "patch_embed.proj.bias");
            const Floats cls = readFloats(ckpt, root + "cls_token");
            const uint32_t side = uint32_t(std::lround(std::sqrt(double(pos.shape[1] - 1))));
            VAI_ASSERT(pos.shape[1] == side * side + 1 && pos.shape[2] == D);

            // The position rides the projection's bias: one row per patch.
            std::vector<float> table = resamplePositions(&pos.values[D], side, D, Gh, Gw);
            for (uint32_t n = 0; n < N; ++n)
                for (uint32_t d = 0; d < D; ++d)
                    table[size_t(n) * D + d] += bias[d];
            patch.project["bias"] = toTensor({ N, D }, std::move(table), wDt);

            std::vector<float> token(D);
            for (uint32_t d = 0; d < D; ++d)
                token[d] = cls[d] + pos[d];
            vision.classToken["in0"] = toTensor({ 1, D }, std::move(token), vai::Dtype::Fp32);
        }

        // The camera token: row 0 for the reference view, row 1 for every other.
        if (vision.cameraToken)
            (*vision.cameraToken)["weight"] =
                vai::Tensor(ckpt[root + "camera_token"], vai::Dtype::Fp32).reshape({ 2, D });

        for (uint32_t i = 0; i < cfg.trf.nBlocks; ++i)
        {
            const std::string prefix = root + "blocks." + std::to_string(i) + ".";
            auto& block = vision.blocks[i];

            loadLayerNorm(block.norm1, prefix + "norm1");
            loadLayerNorm(block.norm2, prefix + "norm2");

            // qkv is already [3][H][Dh] over its output rows, the order the block splits in.
            // The any-view half's Q and K, the first 2 H heads of those rows, go in RoPE's order.
            if (block.mhAttn.cacheMgr && block.mhAttn.normQ && block.mhAttn.normK)
            {
                const size_t H = cfg.trf.numQHeads;
                Floats weight = readFloats(ckpt, prefix + "attn.qkv.weight");   // [3D, D]
                Floats bias = readFloats(ckpt, prefix + "attn.qkv.bias");
                toRopeOrder(weight.values, 2 * H, D);
                toRopeOrder(bias.values, 2 * H, 1);
                block.mhAttn.projQKV["weight"] = toTensor(weight.shape, std::move(weight.values), wDt);
                block.mhAttn.projQKV["bias"] = toTensor(bias.shape, std::move(bias.values), wDt);

                loadRopeLayerNorm(*block.mhAttn.normQ, prefix + "attn.q_norm");
                loadRopeLayerNorm(*block.mhAttn.normK, prefix + "attn.k_norm");
            }
            else
                loadLin(block.mhAttn.projQKV, prefix + "attn.qkv");
            loadScaledLin(block.mhAttn.projOut, prefix + "attn.proj", prefix + "ls1.gamma");

            loadLin(block.ffn.fc1, prefix + "mlp.fc1");
            loadScaledLin(block.ffn.fc2, prefix + "mlp.fc2", prefix + "ls2.gamma");
        }

        // One closing norm, applied at each tapped block.
        {
            const vai::Tensor scale(ckpt[root + "norm.weight"], normDt);
            const vai::Tensor shift(ckpt[root + "norm.bias"], normDt);
            for (auto& norm : vision.outNorm)
            {
                norm["scale"] = scale;
                norm["shift"] = shift;
            }
        }
    }

    // Head
    {
        const std::string root = "model.head.";
        const std::string scratch = root + "scratch.";
        auto& head = net.head;
        const bool dual = cfg.hasAnyView();
        const double aspect = double(imageW) / double(imageH);

        if (dual)
        {
            const vai::Tensor scale(ckpt[root + "norm.weight"], normDt);
            const vai::Tensor shift(ckpt[root + "norm.bias"], normDt);
            for (auto& norm : head.tokenNorm)
            {
                norm["scale"] = scale;
                norm["shift"] = shift;
            }
        }

        for (uint32_t i = 0; i < group::DptHead::numStages; ++i)
        {
            const std::string projectKey = root + "projects." + std::to_string(i);
            const uint32_t C = cfg.headChannels[i];
            auto& project = head.project[i];

            // The 1x1 projection, as a Linear on the tokens.
            project["weight"] = vai::Tensor(ckpt[projectKey + ".weight"], wDt).reshape({ C, cfg.featureDim() });
            if (dual)
            {
                // The UV position embedding added after it rides the bias: one row per patch.
                const Floats bias = readFloats(ckpt, projectKey + ".bias");
                const std::vector<float> embed = uvPositionEmbedding(C, Gh, Gw, aspect);
                std::vector<float> table(size_t(N) * C);
                for (uint32_t n = 0; n < N; ++n)
                    for (uint32_t c = 0; c < C; ++c)
                        table[size_t(n) * C + c] = bias[c] + embed[size_t(c) * N + n];
                project["bias"] = toTensor({ N, C }, std::move(table), wDt);
            }
            else
                project["bias"] = vai::Tensor(ckpt[projectKey + ".bias"], wDt);

            // A ConvTranspose2d whose kernel is its stride writes one k x k tile per token:
            // a Linear to [C, k, k]. Its weight is [in, out, k, k].
            if (i < head.expand.size())
            {
                const std::string key = root + "resize_layers." + std::to_string(i);
                const vai::Tensor weight =
                    vai::Tensor(ckpt[key + ".weight"], wDt).permute(1, 2, 3, 0);   // [out, k, k, in]
                const uint32_t tile = weight.shape()[1] * weight.shape()[2];
                const Floats bias = readFloats(ckpt, key + ".bias");
                std::vector<float> tiled(size_t(C) * tile);
                for (uint32_t c = 0; c < C; ++c)
                    std::fill_n(&tiled[size_t(c) * tile], tile, bias[c]);

                auto& expand = head.expand[i];
                expand["weight"] = weight.reshape({ C * tile, C });
                expand["bias"] = toTensor({ C * tile }, std::move(tiled), wDt);
            }

            loadConv(head.layerRn[i], scratch + "layer" + std::to_string(i + 1) + "_rn", false);

            const std::string refine = scratch + "refinenet" + std::to_string(i + 1) + ".";
            auto& fusion = head.refine[i];
            if (fusion.skipUnit)
            {
                loadConv(fusion.skipUnit->conv1, refine + "resConfUnit1.conv1");
                loadConv(fusion.skipUnit->conv2, refine + "resConfUnit1.conv2");
            }
            loadConv(fusion.unit.conv1, refine + "resConfUnit2.conv1");
            loadConv(fusion.unit.conv2, refine + "resConfUnit2.conv2");
            loadConv(fusion.outConv, refine + "out_conv");
        }
        loadConv(head.reduce, root + "resize_layers.3");

        loadConv(head.outputConv1, scratch + "output_conv1");
        loadConv(head.depthConv1, scratch + "output_conv2.0");
        loadConv(head.depthConv2, scratch + "output_conv2.2");

        if (head.positionShift)
        {
            const uint32_t C = cfg.headFeatures / 2;
            (*head.positionShift)["shift"] =
                toTensor({ C, imageH, imageW }, uvPositionEmbedding(C, imageH, imageW, aspect), wDt);
        }
        if (head.skyConv1 && head.sky)
        {
            loadConv(*head.skyConv1, scratch + "sky_output_conv2.0");
            loadConv(*head.sky, scratch + "sky_output_conv2.2");
        }
    }

    // Camera decoder
    if (net.cameraDecoder)
    {
        const std::string root = "model.cam_dec.";
        auto& decoder = *net.cameraDecoder;
        loadLin(decoder.fc1, root + "backbone.0");
        loadLin(decoder.fc2, root + "backbone.2");
        loadLin(decoder.translation, root + "fc_t");
        loadLin(decoder.rotation, root + "fc_qvec");
        loadLin(decoder.fov, root + "fc_fov.0");
    }
}

}   // namespace model::experimental::da3::bytedance


// loadWeights<"bytedance">(net) — composes the path in Checkpoint and loads it.
template <>
inline void loadWeights<"bytedance", model::experimental::da3::Net>(model::experimental::da3::Net& net)
{
    const std::string dir = std::string(VAI_DATA_DIR "/ckpts/da3/bytedance/") + net.modelCfg.variant;
    model::experimental::da3::bytedance::loadWeights(net, vai::Checkpoint(dir));
}

#endif   // EXPERIMENTAL_DA3_BYTEDANCE_WEIGHTS_H
