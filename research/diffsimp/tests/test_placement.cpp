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

TEST(quadric_cost_non_negative_far_from_origin)
{
	// Coplanar triangles translated far from the origin trigger float32 cancellation
	// in v^T A v + 2 b^T v + c; cost must still be non-negative.
	const float off = 1000.f;
	std::vector<float> pos = {
	    off + 0.f, off + 0.f, off + 0.f,
	    off + 1.f, off + 0.f, off + 0.f,
	    off + 0.f, off + 1.f, off + 0.f,
	    off + 1.f, off + 1.f, off + 0.f,
	};
	std::vector<unsigned int> idx = {0, 1, 2, 1, 3, 2};
	diffsimp_Quadric qs[4];
	diffsimp_computeQuadrics(qs, idx.data(), idx.size(), pos.data(), 4, 12);
	diffsimp_Config config = cfg();
	for (int i = 0; i < 4; ++i)
	{
		for (int j = i + 1; j < 4; ++j)
		{
			diffsimp_PlacementResult r = diffsimp_placeEdge(&pos[i * 3], &pos[j * 3], &qs[i], &qs[j], &config);
			CHECK(std::isfinite(r.cost));
			CHECK(r.cost >= 0.f);
		}
	}
}

TEST(midpoint_vjp_splits_gradient)
{
	diffsimp_Quadric Q = {};
	const float vi[3] = {0.f, 0.f, 0.f};
	const float vj[3] = {2.f, 0.f, 0.f};
	diffsimp_Config config = diffsimp_defaultConfig(1);
	diffsimp_PlacementResult fwd = diffsimp_placeEdge(vi, vj, &Q, &Q, &config);
	CHECK(fwd.placement == diffsimp_Placement_Midpoint);
	const float gve[3] = {4.f, -2.f, 1.f};
	diffsimp_PlacementVjp j;
	diffsimp_placeEdgeVjp(&j, gve, vi, vj, &Q, &Q, &fwd, &config);
	CHECK_NEAR(j.g_vi[0], 2.f, 1e-6);
	CHECK_NEAR(j.g_vj[0], 2.f, 1e-6);
	CHECK_NEAR(j.g_vi[1], -1.f, 1e-6);
	CHECK_NEAR(j.g_vj[1], -1.f, 1e-6);
	CHECK_NEAR(j.g_vi[2], 0.5f, 1e-6);
	CHECK_NEAR(j.g_vj[2], 0.5f, 1e-6);
	for (int i = 0; i < 9; ++i)
		CHECK_NEAR(j.G_A[i], 0.f, 1e-8);
	for (int i = 0; i < 3; ++i)
		CHECK_NEAR(j.G_b[i], 0.f, 1e-8);
}

TEST(segment_clamp_vjp_passes_through)
{
	// Rank-deficient A_e. The brief edge vj=(0,1,0) has δᵀAδ = 0, so strict
	// B.2 midpoints (Task 4). vj=(1,1,0) is the edge that clamps to vi (Start).
	diffsimp_Quadric Q = {};
	Q.a00 = 1.f;
	const float vi[3] = {0.f, 0.f, 0.f};
	const float vj[3] = {1.f, 1.f, 0.f};
	diffsimp_Config config = diffsimp_defaultConfig(1);
	diffsimp_PlacementResult fwd = diffsimp_placeEdge(vi, vj, &Q, &Q, &config);
	CHECK(fwd.placement == diffsimp_Placement_EdgeSegment);
	CHECK(fwd.clamp == diffsimp_SegmentClamp_Start);
	const float gve[3] = {1.f, 2.f, 3.f};
	diffsimp_PlacementVjp j;
	diffsimp_placeEdgeVjp(&j, gve, vi, vj, &Q, &Q, &fwd, &config);
	CHECK_NEAR(j.g_vi[0], 1.f, 1e-6);
	CHECK_NEAR(j.g_vi[1], 2.f, 1e-6);
	CHECK_NEAR(j.g_vi[2], 3.f, 1e-6);
	CHECK_NEAR(j.g_vj[0], 0.f, 1e-6);
	CHECK_NEAR(j.g_vj[1], 0.f, 1e-6);
	CHECK_NEAR(j.g_vj[2], 0.f, 1e-6);
	for (int i = 0; i < 9; ++i)
		CHECK_NEAR(j.G_A[i], 0.f, 1e-8);
	for (int i = 0; i < 3; ++i)
		CHECK_NEAR(j.G_b[i], 0.f, 1e-8);
}

TEST(segment_clamp_end_vjp_passes_through)
{
	diffsimp_Quadric Q = {};
	Q.a00 = 1.f;
	const float vi[3] = {1.f, 0.f, 0.f};
	const float vj[3] = {0.f, 0.f, 0.f};
	diffsimp_Config config = diffsimp_defaultConfig(1);
	diffsimp_PlacementResult fwd = diffsimp_placeEdge(vi, vj, &Q, &Q, &config);
	CHECK(fwd.placement == diffsimp_Placement_EdgeSegment);
	CHECK(fwd.clamp == diffsimp_SegmentClamp_End);
	const float gve[3] = {1.f, 2.f, 3.f};
	diffsimp_PlacementVjp j;
	diffsimp_placeEdgeVjp(&j, gve, vi, vj, &Q, &Q, &fwd, &config);
	CHECK_NEAR(j.g_vi[0], 0.f, 1e-6);
	CHECK_NEAR(j.g_vi[1], 0.f, 1e-6);
	CHECK_NEAR(j.g_vi[2], 0.f, 1e-6);
	CHECK_NEAR(j.g_vj[0], 1.f, 1e-6);
	CHECK_NEAR(j.g_vj[1], 2.f, 1e-6);
	CHECK_NEAR(j.g_vj[2], 3.f, 1e-6);
	for (int i = 0; i < 9; ++i)
		CHECK_NEAR(j.G_A[i], 0.f, 1e-8);
	for (int i = 0; i < 3; ++i)
		CHECK_NEAR(j.G_b[i], 0.f, 1e-8);
}

TEST(locked_half_edge_vjp_is_clamp_to_endpoint)
{
	// A well-conditioned quadric would take regularised QEM. A half-locked edge
	// records EdgeSegment clamped to the locked endpoint, and the VJP must follow
	// that record (S12) rather than re-deciding the branch from A_e. G_e = 0.
	diffsimp_Quadric Q = {};
	const float scale = 100.f;
	Q.a00 = scale;
	Q.a11 = scale;
	Q.a22 = scale;
	Q.b0 = -scale / 2.f;
	const float vi[3] = {0.f, 0.f, 0.f};
	const float vj[3] = {1.f, 0.2f, -0.3f};
	diffsimp_Config config = diffsimp_defaultConfig(1);
	diffsimp_PlacementResult natural = diffsimp_placeEdge(vi, vj, &Q, &Q, &config);
	CHECK(natural.placement == diffsimp_Placement_RegularizedQem);

	const float gve[3] = {1.5f, -0.25f, 0.75f};
	diffsimp_PlacementVjp j;

	diffsimp_PlacementResult locked_i = natural;
	locked_i.placement = diffsimp_Placement_EdgeSegment;
	locked_i.clamp = diffsimp_SegmentClamp_Start;
	locked_i.ve[0] = vi[0];
	locked_i.ve[1] = vi[1];
	locked_i.ve[2] = vi[2];
	diffsimp_placeEdgeVjp(&j, gve, vi, vj, &Q, &Q, &locked_i, &config);
	CHECK_NEAR(j.g_vi[0], gve[0], 1e-6);
	CHECK_NEAR(j.g_vi[1], gve[1], 1e-6);
	CHECK_NEAR(j.g_vi[2], gve[2], 1e-6);
	CHECK_NEAR(j.g_vj[0], 0.f, 1e-6);
	CHECK_NEAR(j.g_vj[1], 0.f, 1e-6);
	CHECK_NEAR(j.g_vj[2], 0.f, 1e-6);
	for (int i = 0; i < 9; ++i)
		CHECK_NEAR(j.G_A[i], 0.f, 1e-8);
	for (int i = 0; i < 3; ++i)
		CHECK_NEAR(j.G_b[i], 0.f, 1e-8);

	diffsimp_PlacementResult locked_j = natural;
	locked_j.placement = diffsimp_Placement_EdgeSegment;
	locked_j.clamp = diffsimp_SegmentClamp_End;
	locked_j.ve[0] = vj[0];
	locked_j.ve[1] = vj[1];
	locked_j.ve[2] = vj[2];
	diffsimp_placeEdgeVjp(&j, gve, vi, vj, &Q, &Q, &locked_j, &config);
	CHECK_NEAR(j.g_vi[0], 0.f, 1e-6);
	CHECK_NEAR(j.g_vi[1], 0.f, 1e-6);
	CHECK_NEAR(j.g_vi[2], 0.f, 1e-6);
	CHECK_NEAR(j.g_vj[0], gve[0], 1e-6);
	CHECK_NEAR(j.g_vj[1], gve[1], 1e-6);
	CHECK_NEAR(j.g_vj[2], gve[2], 1e-6);
	for (int i = 0; i < 9; ++i)
		CHECK_NEAR(j.G_A[i], 0.f, 1e-8);
	for (int i = 0; i < 3; ++i)
		CHECK_NEAR(j.G_b[i], 0.f, 1e-8);
}

TEST(regularized_qem_vjp_matches_finite_differences)
{
	const float v0[3] = {0.f, 0.f, 0.f};
	const float v1[3] = {1.f, 0.f, 0.f};
	const float v2[3] = {0.f, 1.f, 0.f};
	const float v3[3] = {0.2f, 0.2f, 0.1f};
	// Two face planes span at most rank 2, so S3 fails. A third face with an
	// independent normal makes A_e positive definite and selects regularised QEM.
	const float ax[3] = {0.f, 0.f, 0.f};
	const float ay[3] = {0.f, 1.f, 0.f};
	const float az[3] = {0.f, 0.f, 1.f};
	diffsimp_Quadric k0, k1, kx, Q1, Q3;
	diffsimp_quadricZero(&Q1);
	diffsimp_quadricZero(&Q3);
	diffsimp_faceQuadric(&k0, v0, v1, v2, 0.5f);
	diffsimp_faceQuadric(&k1, v1, v3, v2, 0.5f);
	diffsimp_faceQuadric(&kx, ax, ay, az, 0.5f);
	diffsimp_quadricAdd(&Q1, &k0);
	diffsimp_quadricAdd(&Q1, &k1);
	diffsimp_quadricAdd(&Q1, &kx);
	diffsimp_quadricAdd(&Q3, &k1);
	diffsimp_quadricAdd(&Q3, &kx);
	diffsimp_Config config = diffsimp_defaultConfig(1);
	diffsimp_PlacementResult fwd = diffsimp_placeEdge(v1, v3, &Q1, &Q3, &config);
	CHECK(fwd.placement == diffsimp_Placement_RegularizedQem);
	const float gve[3] = {0.3f, -0.2f, 0.5f};
	diffsimp_PlacementVjp j;
	diffsimp_placeEdgeVjp(&j, gve, v1, v3, &Q1, &Q3, &fwd, &config);
	// Regularized QEM: g_vi = g_vj = 0; gradient flows through G_A, G_b only.
	CHECK_NEAR(j.g_vi[0], 0.f, 1e-6);
	CHECK_NEAR(j.g_vj[0], 0.f, 1e-6);

	CHECK_NEAR(j.g_vi[1], 0.f, 1e-6);
	CHECK_NEAR(j.g_vi[2], 0.f, 1e-6);
	CHECK_NEAR(j.g_vj[1], 0.f, 1e-6);
	CHECK_NEAR(j.g_vj[2], 0.f, 1e-6);
	// On this branch the position VJP is zero; a non-zero incoming g_ve must
	// produce a non-zero G_b = -u (eq. S9).
	float gb_norm = j.G_b[0] * j.G_b[0] + j.G_b[1] * j.G_b[1] + j.G_b[2] * j.G_b[2];
	CHECK(gb_norm > 0.f);

	const float eps = 1e-3f;
	float fd_b[3];
	for (int k = 0; k < 3; ++k)
	{
		diffsimp_Quadric Qp = Q1;
		diffsimp_Quadric Qm = Q1;
		(&Qp.b0)[k] += eps;
		(&Qm.b0)[k] -= eps;
		diffsimp_PlacementResult rp = diffsimp_placeEdge(v1, v3, &Qp, &Q3, &config);
		diffsimp_PlacementResult rm = diffsimp_placeEdge(v1, v3, &Qm, &Q3, &config);
		CHECK(rp.placement == fwd.placement && rp.k_e == fwd.k_e);
		CHECK(rm.placement == fwd.placement && rm.k_e == fwd.k_e);
		float lp = gve[0] * rp.ve[0] + gve[1] * rp.ve[1] + gve[2] * rp.ve[2];
		float lm = gve[0] * rm.ve[0] + gve[1] * rm.ve[1] + gve[2] * rm.ve[2];
		fd_b[k] = (lp - lm) / (2.f * eps);
	}
	CHECK(relL2(j.G_b, fd_b, 3) < 5e-3f);
}

TEST(regularized_qem_vjp_matches_diagonal_closed_form)
{
	// Q_e = diag(4, 2, 1), b_e = (-2, 0, 0). η is raised so the S9 diagonal
	// term is visible to float finite differences; the branch test does not use η.
	diffsimp_Quadric Q = {};
	Q.a00 = 2.f;
	Q.a11 = 1.f;
	Q.a22 = 0.5f;
	Q.b0 = -1.f;
	const float vi[3] = {0.f, 1.f, -2.f};
	const float vj[3] = {3.f, 0.5f, 4.f};
	diffsimp_Config config = diffsimp_defaultConfig(1);
	config.eta = 1e-2f;
	diffsimp_PlacementResult fwd = diffsimp_placeEdge(vi, vj, &Q, &Q, &config);
	CHECK(fwd.placement == diffsimp_Placement_RegularizedQem);
	CHECK(fwd.k_e == 0);

	const double A00 = 4.0;
	const double A11 = 2.0;
	const double A22 = 1.0;
	const double b0 = -2.0;
	const double eta = 1e-2;
	const double lambda = eta * A00;
	const double M00 = A00 + lambda;
	const double M11 = A11 + lambda;
	const double M22 = A22 + lambda;
	const double ve0 = -b0 / M00;
	CHECK_NEAR(fwd.ve[0], ve0, 1e-5);
	CHECK_NEAR(fwd.ve[1], 0.0, 1e-6);
	CHECK_NEAR(fwd.ve[2], 0.0, 1e-6);

	const float gve[3] = {0.3f, -0.2f, 0.5f};
	diffsimp_PlacementVjp j;
	diffsimp_placeEdgeVjp(&j, gve, vi, vj, &Q, &Q, &fwd, &config);

	const double u0 = double(gve[0]) / M00;
	const double u1 = double(gve[1]) / M11;
	const double u2 = double(gve[2]) / M22;
	const double uve = u0 * ve0;
	const double GA00 = -(u0 * ve0) - eta * uve;
	const double GA01 = -0.5 * u1 * ve0;
	const double GA02 = -0.5 * u2 * ve0;

	CHECK_NEAR(j.g_vi[0], 0.f, 1e-6);
	CHECK_NEAR(j.g_vi[1], 0.f, 1e-6);
	CHECK_NEAR(j.g_vi[2], 0.f, 1e-6);
	CHECK_NEAR(j.g_vj[0], 0.f, 1e-6);
	CHECK_NEAR(j.g_vj[1], 0.f, 1e-6);
	CHECK_NEAR(j.g_vj[2], 0.f, 1e-6);
	CHECK_NEAR(j.G_b[0], -u0, 1e-5);
	CHECK_NEAR(j.G_b[1], -u1, 1e-5);
	CHECK_NEAR(j.G_b[2], -u2, 1e-5);
	CHECK_NEAR(j.G_A[0], GA00, 1e-5);
	CHECK_NEAR(j.G_A[1], GA01, 1e-5);
	CHECK_NEAR(j.G_A[3], GA01, 1e-5);
	CHECK_NEAR(j.G_A[2], GA02, 1e-5);
	CHECK_NEAR(j.G_A[6], GA02, 1e-5);
	CHECK_NEAR(j.G_A[4], 0.0, 1e-6);
	CHECK_NEAR(j.G_A[5], 0.0, 1e-6);
	CHECK_NEAR(j.G_A[7], 0.0, 1e-6);
	CHECK_NEAR(j.G_A[8], 0.0, 1e-6);

	const float eps = 1e-3f;
	float expected[9];
	float fd[9];
	float* fields[9];
	diffsimp_Quadric base = Q;
	fields[0] = &base.a00;
	fields[1] = &base.a01;
	fields[2] = &base.a02;
	fields[3] = &base.a11;
	fields[4] = &base.a12;
	fields[5] = &base.a22;
	fields[6] = &base.b0;
	fields[7] = &base.b1;
	fields[8] = &base.b2;
	// Stored a_ij is mirrored into both off-diagonal entries of A_e.
	expected[0] = j.G_A[0];
	expected[1] = j.G_A[1] + j.G_A[3];
	expected[2] = j.G_A[2] + j.G_A[6];
	expected[3] = j.G_A[4];
	expected[4] = j.G_A[5] + j.G_A[7];
	expected[5] = j.G_A[8];
	expected[6] = j.G_b[0];
	expected[7] = j.G_b[1];
	expected[8] = j.G_b[2];

	for (int p = 0; p < 9; ++p)
	{
		diffsimp_Quadric Qp = Q;
		diffsimp_Quadric Qm = Q;
		float* fp = (&Qp.a00) + (fields[p] - &base.a00);
		float* fm = (&Qm.a00) + (fields[p] - &base.a00);
		*fp += eps;
		*fm -= eps;
		diffsimp_PlacementResult rp = diffsimp_placeEdge(vi, vj, &Qp, &Q, &config);
		diffsimp_PlacementResult rm = diffsimp_placeEdge(vi, vj, &Qm, &Q, &config);
		CHECK(rp.placement == fwd.placement && rp.k_e == fwd.k_e);
		CHECK(rm.placement == fwd.placement && rm.k_e == fwd.k_e);
		float lp = gve[0] * rp.ve[0] + gve[1] * rp.ve[1] + gve[2] * rp.ve[2];
		float lm = gve[0] * rm.ve[0] + gve[1] * rm.ve[1] + gve[2] * rm.ve[2];
		fd[p] = (lp - lm) / (2.f * eps);
	}
	CHECK(relL2(expected, fd, 9) < 5e-3f);
}

TEST(edge_segment_interior_vjp_matches_finite_differences)
{
	diffsimp_Quadric Q = {};
	Q.a00 = 1.f;
	Q.a11 = 1.f;
	// a22 stays 0 so A_e is rank-deficient and S3 fails. A = 2I would be
	// regularised QEM. δ along x still has ρ > ε_s and α* = 1/2.
	const float vi[3] = {-1.f, 0.f, 0.f};
	const float vj[3] = {1.f, 0.f, 0.f};
	diffsimp_Config config = diffsimp_defaultConfig(1);
	diffsimp_PlacementResult fwd = diffsimp_placeEdge(vi, vj, &Q, &Q, &config);
	CHECK(fwd.placement == diffsimp_Placement_EdgeSegment);
	CHECK(fwd.clamp == diffsimp_SegmentClamp_Interior);
	const float gve[3] = {0.2f, -0.4f, 0.1f};
	diffsimp_PlacementVjp j;
	diffsimp_placeEdgeVjp(&j, gve, vi, vj, &Q, &Q, &fwd, &config);

	CHECK_NEAR(j.g_vi[0], 0.f, 1e-5);
	CHECK_NEAR(j.g_vi[1], -0.2f, 1e-5);
	CHECK_NEAR(j.g_vi[2], 0.05f, 1e-5);
	CHECK_NEAR(j.g_vj[0], 0.f, 1e-5);
	CHECK_NEAR(j.g_vj[1], -0.2f, 1e-5);
	CHECK_NEAR(j.g_vj[2], 0.05f, 1e-5);
	CHECK_NEAR(j.G_b[0], -0.1f, 1e-5);
	CHECK_NEAR(j.G_b[1], 0.f, 1e-5);
	CHECK_NEAR(j.G_b[2], 0.f, 1e-5);
	for (int i = 0; i < 9; ++i)
		CHECK_NEAR(j.G_A[i], 0.f, 1e-6);

	const float eps = 1e-4f;
	float fd_i[3], fd_j[3];
	for (int k = 0; k < 3; ++k)
	{
		float vip[3] = {vi[0], vi[1], vi[2]};
		float vim[3] = {vi[0], vi[1], vi[2]};
		vip[k] += eps;
		vim[k] -= eps;
		diffsimp_PlacementResult rp = diffsimp_placeEdge(vip, vj, &Q, &Q, &config);
		diffsimp_PlacementResult rm = diffsimp_placeEdge(vim, vj, &Q, &Q, &config);
		CHECK(rp.placement == fwd.placement && rp.clamp == fwd.clamp);
		CHECK(rm.placement == fwd.placement && rm.clamp == fwd.clamp);
		float lp = gve[0] * rp.ve[0] + gve[1] * rp.ve[1] + gve[2] * rp.ve[2];
		float lm = gve[0] * rm.ve[0] + gve[1] * rm.ve[1] + gve[2] * rm.ve[2];
		fd_i[k] = (lp - lm) / (2.f * eps);

		float vjp[3] = {vj[0], vj[1], vj[2]};
		float vjm[3] = {vj[0], vj[1], vj[2]};
		vjp[k] += eps;
		vjm[k] -= eps;
		rp = diffsimp_placeEdge(vi, vjp, &Q, &Q, &config);
		rm = diffsimp_placeEdge(vi, vjm, &Q, &Q, &config);
		CHECK(rp.placement == fwd.placement && rp.clamp == fwd.clamp);
		CHECK(rm.placement == fwd.placement && rm.clamp == fwd.clamp);
		lp = gve[0] * rp.ve[0] + gve[1] * rp.ve[1] + gve[2] * rp.ve[2];
		lm = gve[0] * rm.ve[0] + gve[1] * rm.ve[1] + gve[2] * rm.ve[2];
		fd_j[k] = (lp - lm) / (2.f * eps);
	}
	CHECK(relL2(j.g_vi, fd_i, 3) < 5e-3f);
	CHECK(relL2(j.g_vj, fd_j, 3) < 5e-3f);
}

TEST(edge_segment_interior_quadric_vjp_matches_finite_differences)
{
	// Rank-deficient A_e with a non-zero b so α* is interior and ve ≠ 0,
	// which makes both G_A and G_b nonzero (S11).
	diffsimp_Quadric Q = {};
	Q.a00 = 1.f;
	Q.a11 = 1.f;
	Q.a01 = 0.25f;
	Q.b0 = -0.25f;
	const float vi[3] = {0.f, 0.f, 0.f};
	const float vj[3] = {1.f, 0.5f, 0.25f};
	diffsimp_Config config = diffsimp_defaultConfig(1);
	diffsimp_PlacementResult fwd = diffsimp_placeEdge(vi, vj, &Q, &Q, &config);
	CHECK(fwd.placement == diffsimp_Placement_EdgeSegment);
	CHECK(fwd.clamp == diffsimp_SegmentClamp_Interior);
	const float gve[3] = {0.3f, -0.1f, 0.4f};
	diffsimp_PlacementVjp j;
	diffsimp_placeEdgeVjp(&j, gve, vi, vj, &Q, &Q, &fwd, &config);

	const float eps = 1e-4f;
	float fd_i[3], fd_j[3];
	for (int k = 0; k < 3; ++k)
	{
		float vip[3] = {vi[0], vi[1], vi[2]};
		float vim[3] = {vi[0], vi[1], vi[2]};
		vip[k] += eps;
		vim[k] -= eps;
		diffsimp_PlacementResult rp = diffsimp_placeEdge(vip, vj, &Q, &Q, &config);
		diffsimp_PlacementResult rm = diffsimp_placeEdge(vim, vj, &Q, &Q, &config);
		CHECK(rp.placement == fwd.placement && rp.clamp == fwd.clamp);
		CHECK(rm.placement == fwd.placement && rm.clamp == fwd.clamp);
		float lp = gve[0] * rp.ve[0] + gve[1] * rp.ve[1] + gve[2] * rp.ve[2];
		float lm = gve[0] * rm.ve[0] + gve[1] * rm.ve[1] + gve[2] * rm.ve[2];
		fd_i[k] = (lp - lm) / (2.f * eps);

		float vjp[3] = {vj[0], vj[1], vj[2]};
		float vjm[3] = {vj[0], vj[1], vj[2]};
		vjp[k] += eps;
		vjm[k] -= eps;
		rp = diffsimp_placeEdge(vi, vjp, &Q, &Q, &config);
		rm = diffsimp_placeEdge(vi, vjm, &Q, &Q, &config);
		CHECK(rp.placement == fwd.placement && rp.clamp == fwd.clamp);
		CHECK(rm.placement == fwd.placement && rm.clamp == fwd.clamp);
		lp = gve[0] * rp.ve[0] + gve[1] * rp.ve[1] + gve[2] * rp.ve[2];
		lm = gve[0] * rm.ve[0] + gve[1] * rm.ve[1] + gve[2] * rm.ve[2];
		fd_j[k] = (lp - lm) / (2.f * eps);
	}
	CHECK(relL2(j.g_vi, fd_i, 3) < 5e-3f);
	CHECK(relL2(j.g_vj, fd_j, 3) < 5e-3f);

	float expected[9];
	float fd[9];
	expected[0] = j.G_A[0];
	expected[1] = j.G_A[1] + j.G_A[3];
	expected[2] = j.G_A[2] + j.G_A[6];
	expected[3] = j.G_A[4];
	expected[4] = j.G_A[5] + j.G_A[7];
	expected[5] = j.G_A[8];
	expected[6] = j.G_b[0];
	expected[7] = j.G_b[1];
	expected[8] = j.G_b[2];

	float* slots[9] = {
	    &Q.a00, &Q.a01, &Q.a02, &Q.a11, &Q.a12, &Q.a22, &Q.b0, &Q.b1, &Q.b2};
	for (int p = 0; p < 9; ++p)
	{
		diffsimp_Quadric Qp = Q;
		diffsimp_Quadric Qm = Q;
		*((&Qp.a00) + (slots[p] - &Q.a00)) += eps;
		*((&Qm.a00) + (slots[p] - &Q.a00)) -= eps;
		diffsimp_PlacementResult rp = diffsimp_placeEdge(vi, vj, &Qp, &Q, &config);
		diffsimp_PlacementResult rm = diffsimp_placeEdge(vi, vj, &Qm, &Q, &config);
		CHECK(rp.placement == fwd.placement && rp.clamp == fwd.clamp);
		CHECK(rm.placement == fwd.placement && rm.clamp == fwd.clamp);
		float lp = gve[0] * rp.ve[0] + gve[1] * rp.ve[1] + gve[2] * rp.ve[2];
		float lm = gve[0] * rm.ve[0] + gve[1] * rm.ve[1] + gve[2] * rm.ve[2];
		fd[p] = (lp - lm) / (2.f * eps);
	}
	CHECK(relL2(expected, fd, 9) < 5e-3f);
}
