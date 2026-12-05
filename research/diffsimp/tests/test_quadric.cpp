// SPDX-License-Identifier: MIT

#include "test_harness.h"
#include "diffsimp.h"
#include "../src/quadric.h"
#include <cmath>

TEST(diffsimp_header_compiles)
{
	CHECK(kDiffsimpTau1 > 0.f);
	CHECK_NEAR(kDiffsimpTauScale * kDiffsimpTauScale, 10.0, 1e-5);
}

TEST(face_quadric_unit_triangle_area_weight)
{
	const float vi[3] = {0.f, 0.f, 0.f};
	const float vj[3] = {1.f, 0.f, 0.f};
	const float vk[3] = {0.f, 1.f, 0.f};
	float area = 0.5f;
	diffsimp_Quadric k;
	CHECK(diffsimp_faceQuadric(&k, vi, vj, vk, area) == true);

	// n = (0,0,1), d = 0, w = 1, K = p p^T with p = (0,0,1,0)
	float A[9], b[3], c;
	diffsimp_quadricBlocks(&k, A, b, &c);
	CHECK_NEAR(A[0], 0.f, 1e-6);
	CHECK_NEAR(A[4], 0.f, 1e-6);
	CHECK_NEAR(A[8], 1.f, 1e-6);
	CHECK_NEAR(b[0], 0.f, 1e-6);
	CHECK_NEAR(b[1], 0.f, 1e-6);
	CHECK_NEAR(b[2], 0.f, 1e-6);
	CHECK_NEAR(c, 0.f, 1e-6);
}

TEST(face_quadric_degenerate_is_zero)
{
	const float vi[3] = {0.f, 0.f, 0.f};
	const float vj[3] = {1.f, 0.f, 0.f};
	const float vk[3] = {2.f, 0.f, 0.f};
	diffsimp_Quadric k;
	CHECK(diffsimp_faceQuadric(&k, vi, vj, vk, 1.f) == false);
	float A[9], b[3], c;
	diffsimp_quadricBlocks(&k, A, b, &c);
	for (int i = 0; i < 9; ++i)
		CHECK_NEAR(A[i], 0.f, 1e-8);
	CHECK_NEAR(c, 0.f, 1e-8);
}

TEST(vertex_quadrics_sum_incident_faces)
{
	// Two unit triangles sharing edge 0-1, opposite in xy, mean area 0.5.
	const float pos[] = {
		0.f, 0.f, 0.f,
		1.f, 0.f, 0.f,
		0.f, 1.f, 0.f,
		0.f, -1.f, 0.f,
	};
	const unsigned int idx[] = {0, 1, 2, 0, 3, 1};
	diffsimp_Quadric qs[4];
	float mean = diffsimp_computeQuadrics(qs, idx, 6, pos, 4, 12);
	CHECK_NEAR(mean, 0.5, 1e-6);
	// Vertex 0 is incident to both faces; both have n = (0,0,±1) so A_zz adds to 2.
	float A[9], b[3], c;
	diffsimp_quadricBlocks(&qs[0], A, b, &c);
	CHECK_NEAR(A[8], 2.f, 1e-5);
}