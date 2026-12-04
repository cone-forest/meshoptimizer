// SPDX-License-Identifier: MIT

#include "placement.h"

#include <cmath>
#include <cstring>

namespace
{

static float dot3(const float* a, const float* b)
{
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static float quadricError(const float A[9], const float b[3], float c, const float v[3])
{
	const float Av0 = A[0] * v[0] + A[1] * v[1] + A[2] * v[2];
	const float Av1 = A[3] * v[0] + A[4] * v[1] + A[5] * v[2];
	const float Av2 = A[6] * v[0] + A[7] * v[1] + A[8] * v[2];
	const float vAv = v[0] * Av0 + v[1] * Av1 + v[2] * Av2;
	const float err = vAv + 2.f * dot3(b, v) + c;
	return err < 0.f ? 0.f : (err == 0.f ? 0.f : err);
}

// Symmetric 3x3 eigenvalues (row-major). Returns mu_min and mu_max.
static void eigenvalues3x3(const float A[9], float* mu_min, float* mu_max)
{
	float work[9];
	std::memcpy(work, A, sizeof(work));

	const int max_sweeps = 32;
	for (int sweep = 0; sweep < max_sweeps; ++sweep)
	{
		float max_off = 0.f;
		int p = 0, q = 1;
		for (int i = 0; i < 3; ++i)
		{
			for (int j = i + 1; j < 3; ++j)
			{
				const float off = std::fabs(work[i * 3 + j]);
				if (off > max_off)
				{
					max_off = off;
					p = i;
					q = j;
				}
			}
		}
		if (max_off < 1e-12f)
			break;

		const float app = work[p * 3 + p];
		const float aqq = work[q * 3 + q];
		const float apq = work[p * 3 + q];

		const float tau = (aqq - app) / (2.f * apq);
		const float t = (tau >= 0.f ? 1.f : -1.f) / (std::fabs(tau) + std::sqrt(1.f + tau * tau));
		const float c = 1.f / std::sqrt(1.f + t * t);
		const float s = t * c;

		for (int k = 0; k < 3; ++k)
		{
			const float akp = work[k * 3 + p];
			const float akq = work[k * 3 + q];
			work[k * 3 + p] = c * akp - s * akq;
			work[k * 3 + q] = s * akp + c * akq;
		}
		for (int k = 0; k < 3; ++k)
		{
			const float apk = work[p * 3 + k];
			const float aqk = work[q * 3 + k];
			work[p * 3 + k] = c * apk - s * aqk;
			work[q * 3 + k] = s * apk + c * aqk;
		}
		work[p * 3 + q] = 0.f;
		work[q * 3 + p] = 0.f;
	}

	float evals[3] = {work[0], work[4], work[8]};
	float emin = evals[0];
	float emax = evals[0];
	for (int i = 1; i < 3; ++i)
	{
		if (evals[i] < emin)
			emin = evals[i];
		if (evals[i] > emax)
			emax = evals[i];
	}
	*mu_min = emin;
	*mu_max = emax;
}

static bool solve3x3(const float M[9], const float rhs[3], float x[3])
{
	float aug[3][4];
	for (int i = 0; i < 3; ++i)
	{
		for (int j = 0; j < 3; ++j)
			aug[i][j] = M[i * 3 + j];
		aug[i][3] = rhs[i];
	}

	for (int col = 0; col < 3; ++col)
	{
		int pivot = col;
		float best = std::fabs(aug[col][col]);
		for (int row = col + 1; row < 3; ++row)
		{
			const float v = std::fabs(aug[row][col]);
			if (v > best)
			{
				best = v;
				pivot = row;
			}
		}
		if (best < 1e-20f)
			return false;
		if (pivot != col)
		{
			for (int k = 0; k < 4; ++k)
			{
				const float tmp = aug[col][k];
				aug[col][k] = aug[pivot][k];
				aug[pivot][k] = tmp;
			}
		}
		const float diag = aug[col][col];
		for (int row = col + 1; row < 3; ++row)
		{
			const float factor = aug[row][col] / diag;
			for (int k = col; k < 4; ++k)
				aug[row][k] -= factor * aug[col][k];
		}
	}

	for (int row = 2; row >= 0; --row)
	{
		float sum = aug[row][3];
		for (int col = row + 1; col < 3; ++col)
			sum -= aug[row][col] * x[col];
		const float diag = aug[row][row];
		if (std::fabs(diag) < 1e-20f)
			return false;
		x[row] = sum / diag;
	}
	return true;
}

static unsigned char pickKe(const float A[9])
{
	float best = std::fabs(A[0]);
	unsigned char ke = 0;
	for (unsigned char k = 1; k < 3; ++k)
	{
		const float v = std::fabs(A[k * 3 + k]);
		if (v > best)
		{
			best = v;
			ke = k;
		}
	}
	return ke;
}

static float maxAbsDiagonal(const float A[9])
{
	float m = std::fabs(A[0]);
	for (int k = 1; k < 3; ++k)
	{
		const float v = std::fabs(A[k * 3 + k]);
		if (v > m)
			m = v;
	}
	return m;
}

static float clamp01(float x)
{
	if (x < 0.f)
		return 0.f;
	if (x > 1.f)
		return 1.f;
	return x;
}

static void mul3(const float A[9], const float v[3], float out[3])
{
	out[0] = A[0] * v[0] + A[1] * v[1] + A[2] * v[2];
	out[1] = A[3] * v[0] + A[4] * v[1] + A[5] * v[2];
	out[2] = A[6] * v[0] + A[7] * v[1] + A[8] * v[2];
}

// scale * sym(a b^T), row-major. sym(M) = 1/2 (M + M^T).
static void scaleSym(const float a[3], const float b[3], float scale, float out[9])
{
	for (int i = 0; i < 3; ++i)
	{
		for (int j = 0; j < 3; ++j)
			out[i * 3 + j] = scale * 0.5f * (a[i] * b[j] + a[j] * b[i]);
	}
}

} // namespace

diffsimp_PlacementResult diffsimp_placeEdge(
    const float* vi,
    const float* vj,
    const diffsimp_Quadric* Qi,
    const diffsimp_Quadric* Qj,
    const diffsimp_Config* config)
{
	diffsimp_PlacementResult result = {};
	result.clamp = diffsimp_SegmentClamp_None;

	diffsimp_Quadric Qe = *Qi;
	diffsimp_quadricAdd(&Qe, Qj);

	float A[9], b[3], c;
	diffsimp_quadricBlocks(&Qe, A, b, &c);

	float mu_min, mu_max;
	eigenvalues3x3(A, &mu_min, &mu_max);

	const bool use_regularized =
	    mu_max > 0.f && mu_min / mu_max > config->kappa;

	if (use_regularized)
	{
		result.placement = diffsimp_Placement_RegularizedQem;
		result.k_e = pickKe(A);
		const float lambda = config->eta * maxAbsDiagonal(A);

		float M[9];
		std::memcpy(M, A, sizeof(M));
		M[0] += lambda;
		M[4] += lambda;
		M[8] += lambda;

		const float rhs[3] = {-b[0], -b[1], -b[2]};
		solve3x3(M, rhs, result.ve);
		result.clamp = diffsimp_SegmentClamp_None;
	}
	else
	{
		const float delta[3] = {vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2]};
		const float Ad0 = A[0] * delta[0] + A[1] * delta[1] + A[2] * delta[2];
		const float Ad1 = A[3] * delta[0] + A[4] * delta[1] + A[5] * delta[2];
		const float Ad2 = A[6] * delta[0] + A[7] * delta[1] + A[8] * delta[2];
		const float rho = delta[0] * Ad0 + delta[1] * Ad1 + delta[2] * Ad2;

		const float Avi0 = A[0] * vi[0] + A[1] * vi[1] + A[2] * vi[2];
		const float Avi1 = A[3] * vi[0] + A[4] * vi[1] + A[5] * vi[2];
		const float Avi2 = A[6] * vi[0] + A[7] * vi[1] + A[8] * vi[2];
		const float Avib0 = Avi0 + b[0];
		const float Avib1 = Avi1 + b[1];
		const float Avib2 = Avi2 + b[2];
		const float numer = delta[0] * Avib0 + delta[1] * Avib1 + delta[2] * Avib2;

		if (rho > config->epsilon_s)
		{
			result.placement = diffsimp_Placement_EdgeSegment;
			const float alpha_star = -numer / rho;
			const float gamma = clamp01(alpha_star);
			result.ve[0] = vi[0] + gamma * delta[0];
			result.ve[1] = vi[1] + gamma * delta[1];
			result.ve[2] = vi[2] + gamma * delta[2];

			if (gamma == 0.f)
				result.clamp = diffsimp_SegmentClamp_Start;
			else if (gamma == 1.f)
				result.clamp = diffsimp_SegmentClamp_End;
			else if (alpha_star > 0.f && alpha_star < 1.f)
				result.clamp = diffsimp_SegmentClamp_Interior;
		}
		else
		{
			result.placement = diffsimp_Placement_Midpoint;
			result.ve[0] = 0.5f * (vi[0] + vj[0]);
			result.ve[1] = 0.5f * (vi[1] + vj[1]);
			result.ve[2] = 0.5f * (vi[2] + vj[2]);
			result.clamp = diffsimp_SegmentClamp_None;
		}
	}

	result.cost = quadricError(A, b, c, result.ve);
	return result;
}

void diffsimp_placeEdgeApply(
    float ve[3],
    const float* vi,
    const float* vj,
    const diffsimp_Quadric* Qi,
    const diffsimp_Quadric* Qj,
    unsigned char placement,
    unsigned char clamp,
    unsigned char k_e,
    const diffsimp_Config* config)
{
	ve[0] = 0.f;
	ve[1] = 0.f;
	ve[2] = 0.f;

	diffsimp_Quadric Qe = *Qi;
	diffsimp_quadricAdd(&Qe, Qj);

	float A[9], b[3], c;
	diffsimp_quadricBlocks(&Qe, A, b, &c);
	(void)c;

	const float eta = config ? config->eta : kDiffsimpEta;

	// S4. Recorded regularized branch: k_e stays fixed, λ_e = η |(A_e)_{k_e k_e}|.
	if (placement == diffsimp_Placement_RegularizedQem)
	{
		const unsigned ke = k_e < 3 ? unsigned(k_e) : 0u;
		const float lambda = eta * std::fabs(A[ke * 3 + ke]);

		float M[9];
		std::memcpy(M, A, sizeof(M));
		M[0] += lambda;
		M[4] += lambda;
		M[8] += lambda;

		const float rhs[3] = {-b[0], -b[1], -b[2]};
		solve3x3(M, rhs, ve);
		return;
	}

	// S6 / S12. Recorded clamp: start → v_i, end → v_j, interior → α* with the branch held fixed.
	if (placement == diffsimp_Placement_EdgeSegment)
	{
		if (clamp == diffsimp_SegmentClamp_Start)
		{
			std::memcpy(ve, vi, sizeof(float) * 3);
			return;
		}
		if (clamp == diffsimp_SegmentClamp_End)
		{
			std::memcpy(ve, vj, sizeof(float) * 3);
			return;
		}

		const float delta[3] = {vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2]};
		float Ad[3];
		mul3(A, delta, Ad);
		const float rho = dot3(delta, Ad);
		float Avi[3];
		mul3(A, vi, Avi);
		const float Avib[3] = {Avi[0] + b[0], Avi[1] + b[1], Avi[2] + b[2]};
		const float alpha = -dot3(delta, Avib) / rho;
		ve[0] = vi[0] + alpha * delta[0];
		ve[1] = vi[1] + alpha * delta[1];
		ve[2] = vi[2] + alpha * delta[2];
		return;
	}

	// Midpoint: v_e = 1/2 (v_i + v_j).
	ve[0] = 0.5f * (vi[0] + vj[0]);
	ve[1] = 0.5f * (vi[1] + vj[1]);
	ve[2] = 0.5f * (vi[2] + vj[2]);
}

void diffsimp_placeEdgeVjp(
    diffsimp_PlacementVjp* out,
    const float g_ve[3],
    const float* vi,
    const float* vj,
    const diffsimp_Quadric* Qi,
    const diffsimp_Quadric* Qj,
    const diffsimp_PlacementResult* forward,
    const diffsimp_Config* config)
{
	*out = {};

	diffsimp_Quadric Qe = *Qi;
	diffsimp_quadricAdd(&Qe, Qj);

	float A[9], b[3], c;
	diffsimp_quadricBlocks(&Qe, A, b, &c);
	(void)c;

	// S13. Midpoint does not depend on the quadric.
	if (forward->placement == diffsimp_Placement_Midpoint)
	{
		for (int k = 0; k < 3; ++k)
		{
			out->g_vi[k] = 0.5f * g_ve[k];
			out->g_vj[k] = 0.5f * g_ve[k];
		}
		return;
	}

	// S12 for a clamped segment, including a half-locked edge recorded as
	// EdgeSegment + Start/End. G_e stays zero. Do not re-decide from A_e.
	if (forward->placement == diffsimp_Placement_EdgeSegment)
	{
		if (forward->clamp == diffsimp_SegmentClamp_Start)
		{
			for (int k = 0; k < 3; ++k)
				out->g_vi[k] = g_ve[k];
			return;
		}
		if (forward->clamp == diffsimp_SegmentClamp_End)
		{
			for (int k = 0; k < 3; ++k)
				out->g_vj[k] = g_ve[k];
			return;
		}
		if (forward->clamp != diffsimp_SegmentClamp_Interior)
			return;

		// S10–S11. α* is recomputed with the branch held fixed; k_e is unused.
		const float delta[3] = {vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2]};
		float Ad[3];
		mul3(A, delta, Ad);
		const float rho = dot3(delta, Ad);

		float Avi[3];
		mul3(A, vi, Avi);
		const float Avib[3] = {Avi[0] + b[0], Avi[1] + b[1], Avi[2] + b[2]};
		const float alpha = -dot3(delta, Avib) / rho;

		const float* ve = forward->ve;
		float Ave[3];
		mul3(A, ve, Ave);
		const float z[3] = {Ave[0] + b[0], Ave[1] + b[1], Ave[2] + b[2]};

		const float beta = -dot3(delta, g_ve) / rho;
		const float h[3] = {
		    g_ve[0] + beta * Ad[0],
		    g_ve[1] + beta * Ad[1],
		    g_ve[2] + beta * Ad[2]};

		const float one_minus = 1.f - alpha;
		for (int k = 0; k < 3; ++k)
		{
			out->g_vi[k] = one_minus * h[k] - beta * z[k];
			out->g_vj[k] = alpha * h[k] + beta * z[k];
			out->G_b[k] = beta * delta[k];
		}
		scaleSym(delta, ve, beta, out->G_A);
		return;
	}

	// S8–S9. k_e is the recorded argmax; λ_e = η |(A_e)_{k_e k_e}|.
	// A_e is positive definite on this branch, so the absolute value is dropped
	// in the derivative: dλ_e = η (dA_e)_{k_e k_e}.
	if (forward->placement == diffsimp_Placement_RegularizedQem)
	{
		const unsigned ke = forward->k_e < 3 ? unsigned(forward->k_e) : 0u;
		const float lambda = config->eta * std::fabs(A[ke * 3 + ke]);

		float M[9];
		std::memcpy(M, A, sizeof(M));
		M[0] += lambda;
		M[4] += lambda;
		M[8] += lambda;

		float u[3] = {};
		float solved[3];
		if (solve3x3(M, g_ve, solved))
		{
			u[0] = solved[0];
			u[1] = solved[1];
			u[2] = solved[2];
		}

		const float* ve = forward->ve;
		scaleSym(u, ve, -1.f, out->G_A);
		const float uve = dot3(u, ve);
		out->G_A[ke * 3 + ke] -= config->eta * uve;
		out->G_b[0] = -u[0];
		out->G_b[1] = -u[1];
		out->G_b[2] = -u[2];
	}
}
