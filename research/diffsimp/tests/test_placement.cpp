// SPDX-License-Identifier: MIT

#include "test_harness.h"
#include "diffsimp.h"
#include "../src/quadric.h"
#include "../src/placement.h"

static diffsimp_Config cfg()
{
	return diffsimp_defaultConfig(1);
}

TEST(midpoint_keeps_plane_when_quadric_rank_one)
{
	// One unit triangle in z=0; rank-1 face quadric fails S3 (mu_min=0) and S5 (delta^T A delta=0).
	const float v0[3] = {0.f, 0.f, 0.f};
	const float v1[3] = {1.f, 0.f, 0.f};
	const float v2[3] = {0.f, 1.f, 0.f};
	diffsimp_Quadric k, Q0, Q1, Q2;
	diffsimp_quadricZero(&Q0);
	diffsimp_quadricZero(&Q1);
	diffsimp_quadricZero(&Q2);
	diffsimp_faceQuadric(&k, v0, v1, v2, 0.5f);
	diffsimp_quadricAdd(&Q0, &k);
	diffsimp_quadricAdd(&Q1, &k);
	diffsimp_quadricAdd(&Q2, &k);

	diffsimp_Config config = cfg();
	diffsimp_PlacementResult r = diffsimp_placeEdge(v1, v2, &Q1, &Q2, &config);
	CHECK(r.placement == diffsimp_Placement_Midpoint);
	CHECK_NEAR(r.ve[0], 0.5f, 1e-5);
	CHECK_NEAR(r.ve[1], 0.5f, 1e-5);
	CHECK_NEAR(r.ve[2], 0.f, 1e-5);
	CHECK(r.cost >= -1e-7f);
}

TEST(regularized_qem_places_on_plane)
{
	// Well-conditioned A_e (identity scale): S3 holds; regularized minimizer at (0.5, 0, 0).
	diffsimp_Quadric Q = {};
	const float scale = 100.f;
	Q.a00 = scale;
	Q.a11 = scale;
	Q.a22 = scale;
	// Q_e from Q+Q: A_e = 2*scale*I, b_e = (-scale,0,0) so unconstrained minimizer is (0.5,0,0).
	const float expected[3] = {0.5f, 0.f, 0.f};
	Q.b0 = -scale / 2.f;
	Q.b1 = 0.f;
	Q.b2 = 0.f;

	const float vi[3] = {0.f, 0.f, 0.f};
	const float vj[3] = {1.f, 0.f, 0.f};
	diffsimp_Config config = cfg();
	diffsimp_PlacementResult r = diffsimp_placeEdge(vi, vj, &Q, &Q, &config);
	CHECK(r.placement == diffsimp_Placement_RegularizedQem);
	CHECK_NEAR(r.ve[0], expected[0], 1e-4);
	CHECK_NEAR(r.ve[1], expected[1], 1e-4);
	CHECK_NEAR(r.ve[2], expected[2], 1e-4);
}

TEST(edge_segment_used_when_quadric_is_rank_deficient)
{
	// A_e rank-deficient (mu_min=0) so S3 fails; edge direction has delta^T A delta > eps_s.
	diffsimp_Quadric Q = {};
	Q.a00 = 1.f;
	const float vi[3] = {0.f, 0.f, 0.f};
	const float vj[3] = {1.f, 1.f, 0.f};
	diffsimp_Config config = cfg();
	diffsimp_PlacementResult r = diffsimp_placeEdge(vi, vj, &Q, &Q, &config);
	CHECK(r.placement == diffsimp_Placement_EdgeSegment);
	CHECK_NEAR(r.ve[0], 0.f, 1e-5);
	CHECK_NEAR(r.ve[1], 0.f, 1e-5);
	CHECK(r.clamp == diffsimp_SegmentClamp_Start || r.clamp == diffsimp_SegmentClamp_Interior);
}

TEST(midpoint_used_when_segment_denominator_vanishes)
{
	diffsimp_Quadric Q = {}; // A = 0, b = 0
	const float vi[3] = {0.f, 0.f, 0.f};
	const float vj[3] = {1.f, 0.f, 0.f};
	diffsimp_Config config = cfg();
	diffsimp_PlacementResult r = diffsimp_placeEdge(vi, vj, &Q, &Q, &config);
	CHECK(r.placement == diffsimp_Placement_Midpoint);
	CHECK_NEAR(r.ve[0], 0.5f, 1e-6);
	CHECK_NEAR(r.ve[1], 0.f, 1e-6);
	CHECK_NEAR(r.ve[2], 0.f, 1e-6);
	CHECK(r.clamp == diffsimp_SegmentClamp_None);
}

TEST(cost_is_quadric_error_at_ve)
{
	diffsimp_Quadric Q = {};
	Q.c = 4.f; // E(v) = c when A=0,b=0
	const float vi[3] = {0.f, 0.f, 0.f};
	const float vj[3] = {1.f, 0.f, 0.f};
	diffsimp_Config config = cfg();
	diffsimp_PlacementResult r = diffsimp_placeEdge(vi, vj, &Q, &Q, &config);
	// Q_e = Q+Q, so c_e = 8, E = 8
	CHECK_NEAR(r.cost, 8.f, 1e-5);
}