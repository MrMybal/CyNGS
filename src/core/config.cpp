// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#include "cyngs/core/config.hpp"

#include <cmath>

namespace cyngs {

Status validateDecoderConfig(const NgsDecoderConfig& cfg) {
    if (cfg.childrenPerAnchor == 0u || cfg.childrenPerAnchor > 16u) {
        return Status::error(StatusCode::InvalidArgument,
                             "childrenPerAnchor must be in [1, 16]");
    }
    const uint32_t cpe = cfg.childrenPerEval();
    if (cpe == 0u || (cfg.childrenPerAnchor % cpe) != 0u) {
        return Status::error(StatusCode::InvalidArgument,
                             "childrenPerAnchor must be a multiple of childrenPerEval");
    }
    if (cfg.mlpOutputDim() == 0u || cfg.mlpOutputDim() > cynnl::kMaxMlpOutputDim) {
        return Status::error(StatusCode::InvalidArgument,
                             "Decoder MLP outputDim exceeds CyNNL kMaxMlpOutputDim (128)");
    }
    if (!std::isfinite(cfg.mipFilterVarPx) || cfg.mipFilterVarPx < 0.0f) {
        return Status::error(StatusCode::InvalidArgument,
                             "mipFilterVarPx must be finite and >= 0");
    }
    if (!std::isfinite(cfg.maxChildOffsetScale) || cfg.maxChildOffsetScale <= 0.0f) {
        return Status::error(StatusCode::InvalidArgument,
                             "maxChildOffsetScale must be finite and > 0");
    }
    if (!std::isfinite(cfg.learningRate) || cfg.learningRate <= 0.0f) {
        return Status::error(StatusCode::InvalidArgument,
                             "learningRate must be finite and > 0");
    }
    return Status::success();
}

cynnl::NetworkConfig buildDecoderNetworkConfig(const NgsDecoderConfig& cfg) {
    cynnl::NetworkConfig net{};
    net.encoding = cynnl::EncodingConfig::makeIdentity(cfg.inputDim());

    net.mlp.hiddenWidth = cfg.hiddenWidth();
    net.mlp.hiddenLayers = 2u; // Tiny 2x16 or Balanced 2x32
    net.mlp.outputDim = cfg.mlpOutputDim();
    net.mlp.hiddenActivation = cynnl::Activation::SiLU;
    net.mlp.outputActivation = cynnl::Activation::None;
    net.mlp.useBias = true;
    net.mlp.outputLayerInitScale = 0.25f; // Gentle start around anchor center & default scale

    net.loss = cynnl::LossType::External; // Split Forward / Backward from differentiable EWA rasterizer
    net.optimizer.type = cynnl::OptimizerType::Adam;
    net.optimizer.learningRate = cfg.learningRate;
    net.optimizer.encodingLearningRate = cfg.learningRate;
    net.optimizer.beta1 = 0.9f;
    net.optimizer.beta2 = 0.999f;
    net.optimizer.epsilon = 1e-8f;
    net.optimizer.weightDecay = 1e-6f;
    net.optimizer.lossScale = 128.0f;
    net.optimizer.dynamicLossScale = false;

    net.ema.enabled = true;
    net.ema.decay = 0.985f;
    net.ema.biasCorrectedWarmup = true;

    net.qat.enabled = false;
    net.networkCount = 1u;
    net.seed = cfg.seed;
    return net;
}

} // namespace cyngs
