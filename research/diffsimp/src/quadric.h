// SPDX-License-Identifier: MIT

#pragma once

#include "diffsimp.h"

struct diffsimp_Quadric
{
	float a00, a01, a02;
	float a11, a12;
	float a22;
	float b0, b1, b2;
	float c;
};

void diffsimp_quadricZero(diffsimp_Quadric* q);
void diffsimp_quadricAdd(diffsimp_Quadric* dst, const diffsimp_Quadric* src);
void diffsimp_quadricBlocks(const diffsimp_Quadric* q, float A[9], float b[3], float* c);

// S14 for one face. Writes a zero quadric and returns false if the face is degenerate.
bool diffsimp_faceQuadric(diffsimp_Quadric* k_f, const float* vi, const float* vj, const float* vk, float mean_area);

// Recompute all face and vertex quadrics from the current live mesh (memoryless pass start).
// vertex_quadrics has length vertex_count. mean_area is computed from non-degenerate faces
// and is also returned for the backward pass to hold fixed.
float diffsimp_computeQuadrics(
    diffsimp_Quadric* vertex_quadrics,
    const unsigned int* indices,
    size_t index_count,
    const float* positions,
    size_t vertex_count,
    size_t stride_bytes);

// S14 accumulation with ā held fixed (Sec. 4.1 footnote). Zeros vertex_quadrics, then adds
// each non-degenerate face quadric into its three vertices. Degenerate faces (||s||=0) are skipped.
void diffsimp_accumulateQuadrics(
    diffsimp_Quadric* vertex_quadrics,
    const unsigned int* indices,
    size_t index_count,
    const float* positions,
    size_t vertex_count,
    size_t stride_bytes,
    float mean_area);