// SPDX-License-Identifier: MIT

#include "test_harness.h"
#include "diffsimp.h"
#include "../src/quadric.h"
#include "../src/placement.h"

static diffsimp_Config cfg()
{
	return diffsimp_defaultConfig(1);
}

TEST(regularized_qem_places_on_plane)
{
	// One unit triangle in z=0; collapsing the hypotenuse should stay on the plane.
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
	CHECK(r.placement == diffsimp_Placement_RegularizedQem);
	CHECK_NEAR(r.ve[2], 0.f, 1e-5);
	CHECK(r.cost >= -1e-7f);
}

TEST(edge_segment_used_when_quadric_is_rank_deficient)
{
	// A flat, nearly collinear hinge: A_e is poorly conditioned, delta^T A delta may still be > eps_s.
	// Construct Q_e with A = diag(1, 0, 0), b = 0, so regularized QEM is rejected (mu_min/mu_max = 0)
	// and segment placement is accepted if the edge is not along x.
	diffsimp_Quadric Q = {};
	Q.a00 = 1.f;
	const float vi[3] = {0.f, 0.f, 0.f};
	const float vj[3] = {0.f, 1.f, 0.f};
	diffsimp_Config config = cfg();
	diffsimp_PlacementResult r = diffsimp_placeEdge(vi, vj, &Q, &Q, &config);
	CHECK(r.placement == diffsimp_Placement_EdgeSegment);
	// A annihilates y, so the minimum on the segment is any point; alpha* = 0 because
	// A vi + b = 0, so ve should clamp to vi or sit at vi.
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