// SPDX-License-Identifier: MIT

#pragma once

#include <stddef.h>
#include <stdint.h>

// Paper constants, Appendix B.1–B.2 (arXiv:2611.31018v1).
static const float kDiffsimpTau1 = 1.0e-4f;
static const float kDiffsimpTauScale = 3.16227766f; // sqrt(10)
static const float kDiffsimpKappa = 1.0e-3f;
static const float kDiffsimpEta = 1.0e-6f;
static const float kDiffsimpEpsilonS = 1.0e-7f;