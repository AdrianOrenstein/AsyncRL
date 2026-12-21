"""Streaming QRC-SPR and StreamQ-SPR package."""

from __future__ import annotations

from algs.stream_spr.observe_update_stream_spr import UpdateObservingQRCSPR, UpdateObservingStreamQSPR
from algs.stream_spr.semi_mdp_stream_spr import SemiMDPQRCSPR, SemiMDPStreamQSPR
from algs.stream_spr.stream_spr import (
    AsyncQRCSPR,
    AsyncStreamQSPR,
    QRCSPRBase,
    StreamQSPRBase,
    StreamSPRBase,
)
from algs.stream_spr.sync_stream_spr import (
    SPR_METRIC_NAMES,
    OnlineEncoder,
    PredictorHead,
    ProjectionHead,
    QNetworkSPR,
    SPRState,
    SPRTrajectoryBuffer,
    StreamSPRConfig,
    TransitionHead,
    cosine_similarity_loss,
    ema_update,
    orthogonal_component_against,
    orthogonal_gradient_projection,
    qrc_spr_learn_step,
    sparse_init,
    streamq_spr_learn_step,
    update_momentum,
)

__all__ = [
    "SPR_METRIC_NAMES",
    "AsyncQRCSPR",
    "AsyncStreamQSPR",
    "OnlineEncoder",
    "PredictorHead",
    "ProjectionHead",
    "QNetworkSPR",
    "QRCSPRBase",
    "SPRState",
    "SPRTrajectoryBuffer",
    "SemiMDPQRCSPR",
    "SemiMDPStreamQSPR",
    "StreamQSPRBase",
    "StreamSPRBase",
    "StreamSPRConfig",
    "TransitionHead",
    "UpdateObservingQRCSPR",
    "UpdateObservingStreamQSPR",
    "cosine_similarity_loss",
    "ema_update",
    "orthogonal_component_against",
    "orthogonal_gradient_projection",
    "qrc_spr_learn_step",
    "sparse_init",
    "streamq_spr_learn_step",
    "update_momentum",
]
