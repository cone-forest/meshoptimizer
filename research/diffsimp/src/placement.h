// SPDX-License-Identifier: MIT

#pragma once

#include "diffsimp.h"
#include "quadric.h"

struct diffsimp_PlacementResult
{
	float ve[3];
	float cost; // C_e = E_e(v_e)
	unsigned char placement;
	unsigned char clamp;
	unsigned char k_e;
};

// Evaluate the three-branch rule (Appendix B.2, eqs. S3–S6 and midpoint)
// for edge (i, j) with Q_e = Q_i + Q_j and positions vi, vj.
diffsimp_PlacementResult diffsimp_placeEdge(
    const float* vi,
    const float* vj,
    const diffsimp_Quadric* Qi,
    const diffsimp_Quadric* Qj,
    const diffsimp_Config* config);