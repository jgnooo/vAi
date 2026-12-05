#ifndef EXPERIMENTAL_DA3_GROUPS_DPT_HEAD_H
#define EXPERIMENTAL_DA3_GROUPS_DPT_HEAD_H

#include "../nodes/bilinear-resize.h"
#include "../nodes/exp.h"
#include "vai/nodes/activation.h"
#include "vai/nodes/add.h"
#include "vai/nodes/convolution.h"
#include "vai/nodes/ele-affine.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/slice.h"
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace model::experimental::da3::group {


/////////////////////////////////////////////////////////////////////////////////////////
// ResidualConvUnit - two 3x3 convolutions around a skip, activation first
// Input: in0 [S, C, H, W]
// Output: out0 the shape of in0 = conv2(relu(conv1(relu(in0)))) + in0
//
// The leading ReLU is its own node because the skip takes in0 as it came.
/////////////////////////////////////////////////////////////////////////////////////////
struct ResidualConvUnit : public vai::NodeGroup
{
    struct Config
    {
        uint32_t features;
    };

    vai::node::Identity input;
    vai::node::Activation act;
    vai::node::Convolution conv1;   // ReLU fused
    vai::node::Convolution conv2;   // + in0

    ResidualConvUnit(Config config)
    : act({ .actType = vai::ActType::Relu })
    , conv1({
          .inChannels = config.features,
          .outChannels = config.features,
          .kernelSize = 3,
          .stride = 1,
          .actType = vai::ActType::Relu,
      })
    , conv2({
          .inChannels = config.features,
          .outChannels = config.features,
          .kernelSize = 3,
          .stride = 1,
          .acceptResidual = true,
      })
    {
        // clang-format off
        input - act - conv1 -            conv2;
        input               - "residual"/conv2;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("out0", conv2.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// FeatureFusionBlock - one step up the pyramid
// Input: in0  [S, C, h, w], from the coarser step
//        skip [S, C, h, w], with hasSkip
// Output: out0 [S, C, outHeight, outWidth]
//
// out0 = conv1x1(resize(unit(in0 + skipUnit(skip))))
//
// The coarsest step has no skip: its in0 is the pyramid level itself.
/////////////////////////////////////////////////////////////////////////////////////////
struct FeatureFusionBlock : public vai::NodeGroup
{
    struct Config
    {
        uint32_t features;
        bool hasSkip;
        uint32_t outHeight;
        uint32_t outWidth;
    };

    std::optional<ResidualConvUnit> skipUnit;   // resConfUnit1
    std::optional<vai::node::Add> merge;
    ResidualConvUnit unit;   // resConfUnit2
    node::BilinearResize resize;
    vai::node::Convolution outConv;

    FeatureFusionBlock(Config config)
    : unit({ .features = config.features })
    , resize({ .outHeight = config.outHeight, .outWidth = config.outWidth })
    , outConv({
          .inChannels = config.features,
          .outChannels = config.features,
          .kernelSize = 1,
          .stride = 1,
      })
    {
        if (config.hasSkip)
        {
            skipUnit.emplace(ResidualConvUnit::Config{ .features = config.features });
            merge.emplace();
        }

        // clang-format off
        skipUnit - "in1"/merge;
                         merge - unit - resize - outConv;
        // clang-format on

        defineSlot("in0", merge ? merge->slot("in0") : unit.slot("in0"));
        if (skipUnit)
            defineSlot("skip", skipUnit->slot("in0"));
        defineSlot("out0", outConv.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// DptHead - DPT decoder: four token maps to full-resolution maps
// Input: feat0 .. feat3 [S, N, inDim], shallow to deep
// Output: depth [S, H, W] = exp(logit)
//         confidence [S, H, W] = 1 + exp(logit), with dual
//         sky [S, H, W] = relu(logit), without dual
//
// Each token map is projected, laid out on the [Gh, Gw] grid and brought to its pyramid
// scale (4, 2, 1 and 1/2 of the grid); the four are fused coarse to fine and resized to
// the image. With dual the tokens are normalized first, and a UV position embedding is
// added at each projection (in its bias) and at image resolution (positionShift).
/////////////////////////////////////////////////////////////////////////////////////////
struct DptHead : public vai::NodeGroup
{
    static constexpr uint32_t numStages = 4;
    static constexpr uint32_t lastFeatures = 32;   // channels ahead of the output projection

    struct Config
    {
        uint32_t features;                     // the width once the four maps are fused
        std::array<uint32_t, 4> outChannels;   // the width at each stage
        bool dual;                             // DualDPT (any-view): depth and confidence; else DPT: depth and sky
        uint32_t inDim;
        uint32_t gridHeight;   // the token maps' patch grid
        uint32_t gridWidth;
        uint32_t imageHeight;   // the size the maps come out at
        uint32_t imageWidth;
    };

    // Tokens to pyramid, one entry per stage unless noted.
    std::vector<vai::node::LayerNorm> tokenNorm;   // dual only; the four share the checkpoint's one norm
    std::vector<vai::node::Linear> project;        // [S, N, inDim] -> [S, N, C]
    std::vector<vai::node::Linear> expand;         // stages 0, 1:  -> [S, N, C * k * k]
    std::vector<vai::node::Reshape> toGrid;        //               -> [S, Gh, Gw, C(, k, k)]
    std::vector<vai::node::Permute> toPlanes;      //               -> [S, C, Gh(, k), Gw(, k)]
    std::vector<vai::node::Reshape> mergeTiles;    // stages 0, 1:  -> [S, C, Gh * k, Gw * k]
    vai::node::Convolution reduce;                 // stage 3: 3x3 stride 2
    std::vector<vai::node::Convolution> layerRn;   // -> [S, features, h, w]

    std::vector<FeatureFusionBlock> refine;   // refine[i] is refinenet(i + 1); 3 runs first

    vai::node::Convolution outputConv1;                  // -> [S, features / 2, 8 Gh, 8 Gw]
    node::BilinearResize toImage;                        // -> [S, features / 2, H, W]
    std::optional<vai::node::EleAffine> positionShift;   // dual only

    vai::node::Convolution depthConv1;            // -> [S, 32, H, W], ReLU fused
    vai::node::Convolution depthConv2;            // -> [S, 2, H, W] with dual, [S, 1, H, W] without
    std::optional<vai::node::Slice> depthLogit;   // dual only: channel 0
    std::optional<vai::node::Slice> confLogit;    //            channel 1
    node::Exp depth;                              // exp(logit)
    std::optional<node::Exp> confidence;          // 1 + exp(logit)
    vai::node::Reshape depthMap;                  // -> [S, H, W]
    std::optional<vai::node::Reshape> confMap;

    std::optional<vai::node::Convolution> skyConv1;   // DPT only, off the same fused map
    std::optional<vai::node::Convolution> sky;        // relu(logit), the ReLU fused
    std::optional<vai::node::Reshape> skyMap;

    DptHead(Config config)
    : reduce({
          .inChannels = config.outChannels[3],
          .outChannels = config.outChannels[3],
          .kernelSize = 3,
          .stride = 2,
      })
    , outputConv1({
          .inChannels = config.features,
          .outChannels = config.features / 2,
          .kernelSize = 3,
          .stride = 1,
      })
    , toImage({ .outHeight = config.imageHeight, .outWidth = config.imageWidth })
    , depthConv1({
          .inChannels = config.features / 2,
          .outChannels = lastFeatures,
          .kernelSize = 3,
          .stride = 1,
          .actType = vai::ActType::Relu,
      })
    , depthConv2({
          .inChannels = lastFeatures,
          .outChannels = config.dual ? 2u : 1u,
          .kernelSize = 1,
          .stride = 1,
      })
    , depthMap({ config.imageHeight, config.imageWidth }, 3)
    {
        const uint32_t Gh = config.gridHeight;
        const uint32_t Gw = config.gridWidth;
        const uint32_t F = config.features;
        const uint32_t tile[numStages] = { 4, 2, 1, 1 };   // a token becomes a k x k tile

        // The pyramid's four maps: 4, 2, 1 and 1/2 of the grid.
        const uint32_t levelH[numStages] = { 4 * Gh, 2 * Gh, Gh, (Gh - 1) / 2 + 1 };
        const uint32_t levelW[numStages] = { 4 * Gw, 2 * Gw, Gw, (Gw - 1) / 2 + 1 };

        if (config.dual)
        {
            tokenNorm.reserve(numStages);
            for (uint32_t i = 0; i < numStages; ++i)
                tokenNorm.emplace_back(vai::node::LayerNorm::Config{});
        }

        project.reserve(numStages);
        for (uint32_t i = 0; i < numStages; ++i)
            project.emplace_back(vai::node::Linear::Config{ .inDim = config.inDim, .outDim = config.outChannels[i] });

        // A stage's tokens on the grid, at its scale. Where a token becomes a k x k tile,
        // that is the original's ConvTranspose2d (its kernel its stride): a Linear to the
        // tile's k * k values per channel, laid out by the permute.
        expand.reserve(2);
        toGrid.reserve(numStages);
        toPlanes.reserve(numStages);
        mergeTiles.reserve(2);
        for (uint32_t i = 0; i < numStages; ++i)
        {
            const uint32_t C = config.outChannels[i];
            const uint32_t k = tile[i];
            if (k > 1)
            {
                expand.emplace_back(vai::node::Linear::Config{ .inDim = C, .outDim = C * k * k });
                toGrid.emplace_back(std::vector<int64_t>{ Gh, Gw, C, k, k }, 2);
                toPlanes.emplace_back(std::vector<uint32_t>{ 2, 0, 3, 1, 4 });
                mergeTiles.emplace_back(std::vector<int64_t>{ C, int64_t(Gh) * k, int64_t(Gw) * k }, 5);
            }
            else
            {
                toGrid.emplace_back(std::vector<int64_t>{ Gh, Gw, C }, 2);
                toPlanes.emplace_back(std::vector<uint32_t>{ 2, 0, 1 });
            }
        }

        layerRn.reserve(numStages);
        for (uint32_t i = 0; i < numStages; ++i)
            layerRn.emplace_back(vai::node::Convolution::Config{
                .inChannels = config.outChannels[i],
                .outChannels = F,
                .kernelSize = 3,
                .stride = 1,
            });

        // A step lands on the next finer level's size; the last doubles.
        refine.reserve(numStages);
        for (uint32_t i = 0; i < numStages; ++i)
            refine.emplace_back(FeatureFusionBlock::Config{
                .features = F,
                .hasSkip = i + 1 < numStages,
                .outHeight = i == 0 ? 2 * levelH[0] : levelH[i - 1],
                .outWidth = i == 0 ? 2 * levelW[0] : levelW[i - 1],
            });

        if (config.dual)
        {
            positionShift.emplace(vai::node::EleAffine::Config{});
            depthLogit.emplace(vai::node::Slice::Config{ .axis = 1, .start = 0, .count = 1 });
            confLogit.emplace(vai::node::Slice::Config{ .axis = 1, .start = 1, .count = 1 });
            confidence.emplace(node::Exp::Config{ .offset = 1.0f });
            confMap.emplace(std::vector<int64_t>{ config.imageHeight, config.imageWidth }, 3);
        }
        else
        {
            skyConv1.emplace(vai::node::Convolution::Config{
                .inChannels = F / 2,
                .outChannels = lastFeatures,
                .kernelSize = 3,
                .stride = 1,
                .actType = vai::ActType::Relu,
            });
            sky.emplace(vai::node::Convolution::Config{
                .inChannels = lastFeatures,
                .outChannels = 1,
                .kernelSize = 1,
                .stride = 1,
                .actType = vai::ActType::Relu,
            });
            skyMap.emplace(std::vector<int64_t>{ config.imageHeight, config.imageWidth }, 3);
        }

        // clang-format off
        // Tokens to the pyramid: each map on the grid, then to its scale by the tiles
        // (stages 0, 1) or the stride-2 conv (stage 3).
        for (uint32_t i = 0; i < numStages; ++i)
        {
            if (config.dual)
                tokenNorm[i] - project[i];

            if (tile[i] > 1)
                project[i] - expand[i] - toGrid[i] - toPlanes[i] - mergeTiles[i] - layerRn[i];
            else if (i + 1 < numStages)
                project[i] - toGrid[i] - toPlanes[i] - layerRn[i];
            else
                project[i] - toGrid[i] - toPlanes[i] - reduce - layerRn[i];
        }

        // Fused coarse to fine.
        layerRn[numStages - 1] - refine[numStages - 1];
        for (uint32_t i = numStages - 1; i-- > 0;)
        {
            layerRn[i]    - "skip"/refine[i];
            refine[i + 1] - refine[i];
        }

        // To the image, and a logit per map. The sky branch reads what the depth branch does.
        refine[0] - outputConv1 - toImage - positionShift - depthConv1 - depthConv2 - depthLogit - depth      - depthMap;
                                                                         depthConv2 - confLogit  - confidence - confMap;
                                  toImage - skyConv1 - sky - skyMap;
        // clang-format on

        for (uint32_t i = 0; i < numStages; ++i)
            defineSlot("feat" + std::to_string(i), config.dual ? tokenNorm[i].slot("in0") : project[i].slot("in0"));
        defineSlot("depth", depthMap.slot("out0"));
        if (confMap)
            defineSlot("confidence", confMap->slot("out0"));
        if (skyMap)
            defineSlot("sky", skyMap->slot("out0"));
    }
};


}   // namespace model::experimental::da3::group

#endif   // EXPERIMENTAL_DA3_GROUPS_DPT_HEAD_H
