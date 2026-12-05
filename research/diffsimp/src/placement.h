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

struct diffsimp_PlacementVjp
{
	float g_vi[3];
	float g_vj[3];
	float G_A[9]; // row-major 3x3, symmetric
	float G_b[3];
};

// Appendix B.3, eqs. S7–S13. g_ve is the incoming dL/dv_e.
// The recorded branch, clamp and k_e are taken from `forward` and are not
// recomputed. A half-locked edge records EdgeSegment with Start or End, so
// its backward term is the clamp-to-endpoint VJP (S12) with G_e = 0.
void diffsimp_placeEdgeVjp(
    diffsimp_PlacementVjp* out,
    const float g_ve[3],
    const float* vi,
    const float* vj,
    const diffsimp_Quadric* Qi,
    const diffsimp_Quadric* Qj,
    const diffsimp_PlacementResult* forward,
    const diffsimp_Config* config);

// Apply a recorded branch (do not re-decide placement) and write ve.
void diffsimp_placeEdgeApply(
    float ve[3],
    const float* vi,
    const float* vj,
    const diffsimp_Quadric* Qi,
    const diffsimp_Quadric* Qj,
    unsigned char placement,
    unsigned char clamp,
    unsigned char k_e,
    const diffsimp_Config* config);
