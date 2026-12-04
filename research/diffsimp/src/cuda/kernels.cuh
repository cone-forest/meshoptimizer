// SPDX-License-Identifier: MIT
// Device maths and kernel declarations. Arithmetic follows quadric.cpp / placement.cpp.

#pragma once

#include "device.cuh"

#include "../quadric.h"

struct diffsimp_DeviceEdge
{
	unsigned int i;
	unsigned int j;
	float ve[3];
	float cost;
	unsigned char placement;
	unsigned char clamp;
	unsigned char k_e;
	unsigned char eligible;
};

struct diffsimp_CollapseWrite
{
	unsigned int i;
	unsigned int j;
	unsigned int survivor;
	unsigned int removed;
	float ve[3];
};

struct diffsimp_PickedInfo
{
	unsigned int i;
	unsigned int j;
	unsigned int survivor;
	unsigned int removed;
	float ve[3];
	unsigned char placement;
	unsigned char clamp;
	unsigned char k_e;
	unsigned char overflow;
	unsigned int deg_surv;
	unsigned int deg_rem;
	unsigned int shared_tris;
	unsigned int third_n;
	unsigned int third_v[8];
	unsigned int third_deg[8];
	unsigned int third_cnt[8];
};

struct diffsimp_BackwardCollapse
{
	unsigned int i;
	unsigned int j;
	unsigned int survivor;
	unsigned int removed;
	unsigned char placement;
	unsigned char clamp;
	unsigned char k_e;
	unsigned char pad;
	float vi[3];
	float vj[3];
	float ve[3];
	diffsimp_Quadric Qi;
	diffsimp_Quadric Qj;
};

struct diffsimp_FaceRef
{
	unsigned int face;
	unsigned int corner;
};

__host__ __device__ inline float diffsimp_fabsf(float x)
{
#if defined(__CUDA_ARCH__)
	return fabsf(x);
#else
	return std::fabs(x);
#endif
}

__host__ __device__ inline float diffsimp_sqrtf(float x)
{
#if defined(__CUDA_ARCH__)
	return sqrtf(x);
#else
	return std::sqrt(x);
#endif
}

__host__ __device__ inline unsigned int diffsimp_float_bits(float f)
{
#if defined(__CUDA_ARCH__)
	return __float_as_uint(f);
#else
	unsigned int u;
	std::memcpy(&u, &f, sizeof(u));
	return u;
#endif
}

// Monotone with float '<'. -0 and +0 compare equal, so both become +0.
__host__ __device__ inline unsigned int diffsimp_ordered_cost(float cost)
{
	if (cost == 0.f)
		cost = 0.f;
	const unsigned int bits = diffsimp_float_bits(cost);
	const unsigned int mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
	return bits ^ mask;
}

__host__ __device__ inline const float* diffsimp_load_pos(const float* positions, size_t stride_bytes, unsigned int index)
{
	const char* base = reinterpret_cast<const char*>(positions);
	return reinterpret_cast<const float*>(base + stride_bytes * index);
}

__host__ __device__ inline float* diffsimp_store_pos(float* positions, size_t stride_bytes, unsigned int index)
{
	char* base = reinterpret_cast<char*>(positions);
	return reinterpret_cast<float*>(base + stride_bytes * index);
}

__host__ __device__ inline void diffsimp_q_zero(diffsimp_Quadric* q)
{
	q->a00 = 0.f;
	q->a01 = 0.f;
	q->a02 = 0.f;
	q->a11 = 0.f;
	q->a12 = 0.f;
	q->a22 = 0.f;
	q->b0 = 0.f;
	q->b1 = 0.f;
	q->b2 = 0.f;
	q->c = 0.f;
}

__host__ __device__ inline void diffsimp_q_add(diffsimp_Quadric* dst, const diffsimp_Quadric* src)
{
	dst->a00 += src->a00;
	dst->a01 += src->a01;
	dst->a02 += src->a02;
	dst->a11 += src->a11;
	dst->a12 += src->a12;
	dst->a22 += src->a22;
	dst->b0 += src->b0;
	dst->b1 += src->b1;
	dst->b2 += src->b2;
	dst->c += src->c;
}

__host__ __device__ inline void diffsimp_q_blocks(const diffsimp_Quadric* q, float A[9], float b[3], float* c)
{
	A[0] = q->a00;
	A[1] = q->a01;
	A[2] = q->a02;
	A[3] = q->a01;
	A[4] = q->a11;
	A[5] = q->a12;
	A[6] = q->a02;
	A[7] = q->a12;
	A[8] = q->a22;
	b[0] = q->b0;
	b[1] = q->b1;
	b[2] = q->b2;
	*c = q->c;
}

__host__ __device__ inline float diffsimp_q_error(const diffsimp_Quadric* q, const float v[3])
{
	float A[9], b[3], c;
	diffsimp_q_blocks(q, A, b, &c);
	const float Av0 = A[0] * v[0] + A[1] * v[1] + A[2] * v[2];
	const float Av1 = A[3] * v[0] + A[4] * v[1] + A[5] * v[2];
	const float Av2 = A[6] * v[0] + A[7] * v[1] + A[8] * v[2];
	const float vAv = v[0] * Av0 + v[1] * Av1 + v[2] * Av2;
	const float err = vAv + 2.f * (b[0] * v[0] + b[1] * v[1] + b[2] * v[2]) + c;
	return err < 0.f ? 0.f : (err == 0.f ? 0.f : err);
}

struct diffsimp_FaceGeom
{
	float n[3];
	float d;
	float slen;
	int valid;
};

__host__ __device__ inline diffsimp_FaceGeom diffsimp_face_geom(const float* vi, const float* vj, const float* vk)
{
	diffsimp_FaceGeom g;
	g.n[0] = 0.f;
	g.n[1] = 0.f;
	g.n[2] = 0.f;
	g.d = 0.f;
	g.slen = 0.f;
	g.valid = 0;

	const float ej0 = vj[0] - vi[0];
	const float ej1 = vj[1] - vi[1];
	const float ej2 = vj[2] - vi[2];
	const float ek0 = vk[0] - vi[0];
	const float ek1 = vk[1] - vi[1];
	const float ek2 = vk[2] - vi[2];
	const float s0 = ej1 * ek2 - ej2 * ek1;
	const float s1 = ej2 * ek0 - ej0 * ek2;
	const float s2 = ej0 * ek1 - ej1 * ek0;
	g.slen = diffsimp_sqrtf(s0 * s0 + s1 * s1 + s2 * s2);
	if (g.slen == 0.f)
		return g;

	const float inv = 1.f / g.slen;
	g.n[0] = s0 * inv;
	g.n[1] = s1 * inv;
	g.n[2] = s2 * inv;
	g.d = -(g.n[0] * vi[0] + g.n[1] * vi[1] + g.n[2] * vi[2]);
	g.valid = 1;
	return g;
}

__host__ __device__ inline void diffsimp_quadric_weighted(diffsimp_Quadric* k, const diffsimp_FaceGeom* g, float w)
{
	if (!g->valid)
	{
		diffsimp_q_zero(k);
		return;
	}
	k->a00 = w * g->n[0] * g->n[0];
	k->a01 = w * g->n[0] * g->n[1];
	k->a02 = w * g->n[0] * g->n[2];
	k->a11 = w * g->n[1] * g->n[1];
	k->a12 = w * g->n[1] * g->n[2];
	k->a22 = w * g->n[2] * g->n[2];
	k->b0 = w * g->d * g->n[0];
	k->b1 = w * g->d * g->n[1];
	k->b2 = w * g->d * g->n[2];
	k->c = w * g->d * g->d;
}

__host__ __device__ inline void diffsimp_eigenvalues(const float A[9], float* mu_min, float* mu_max)
{
	float work[9];
	for (int i = 0; i < 9; ++i)
		work[i] = A[i];

	const int max_sweeps = 32;
	for (int sweep = 0; sweep < max_sweeps; ++sweep)
	{
		float max_off = 0.f;
		int p = 0, q = 1;
		for (int i = 0; i < 3; ++i)
		{
			for (int j = i + 1; j < 3; ++j)
			{
				const float off = diffsimp_fabsf(work[i * 3 + j]);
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
		const float t = (tau >= 0.f ? 1.f : -1.f) / (diffsimp_fabsf(tau) + diffsimp_sqrtf(1.f + tau * tau));
		const float c = 1.f / diffsimp_sqrtf(1.f + t * t);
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

	float emin = work[0];
	float emax = work[0];
	const float diag[3] = {work[0], work[4], work[8]};
	for (int i = 1; i < 3; ++i)
	{
		if (diag[i] < emin)
			emin = diag[i];
		if (diag[i] > emax)
			emax = diag[i];
	}
	*mu_min = emin;
	*mu_max = emax;
}

__host__ __device__ inline bool diffsimp_solve3(const float M[9], const float rhs[3], float x[3])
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
		float best = diffsimp_fabsf(aug[col][col]);
		for (int row = col + 1; row < 3; ++row)
		{
			const float v = diffsimp_fabsf(aug[row][col]);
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
		if (diffsimp_fabsf(diag) < 1e-20f)
			return false;
		x[row] = sum / diag;
	}
	return true;
}

__host__ __device__ inline unsigned char diffsimp_pick_ke(const float A[9])
{
	float best = diffsimp_fabsf(A[0]);
	unsigned char ke = 0;
	for (unsigned char k = 1; k < 3; ++k)
	{
		const float v = diffsimp_fabsf(A[k * 3 + k]);
		if (v > best)
		{
			best = v;
			ke = k;
		}
	}
	return ke;
}

__host__ __device__ inline float diffsimp_max_abs_diag(const float A[9])
{
	float m = diffsimp_fabsf(A[0]);
	for (int k = 1; k < 3; ++k)
	{
		const float v = diffsimp_fabsf(A[k * 3 + k]);
		if (v > m)
			m = v;
	}
	return m;
}

__host__ __device__ inline float diffsimp_clamp01(float x)
{
	if (x < 0.f)
		return 0.f;
	if (x > 1.f)
		return 1.f;
	return x;
}

// Three-branch placement, Appendix B.2. k_e stays 0 outside the regularised branch.
__host__ __device__ inline void diffsimp_place_edge(
    float ve[3],
    float* cost,
    unsigned char* placement,
    unsigned char* clamp,
    unsigned char* k_e,
    const float* vi,
    const float* vj,
    const diffsimp_Quadric* Qi,
    const diffsimp_Quadric* Qj,
    float kappa,
    float eta,
    float epsilon_s)
{
	ve[0] = 0.f;
	ve[1] = 0.f;
	ve[2] = 0.f;
	*clamp = diffsimp_SegmentClamp_None;
	*k_e = 0;
	*placement = diffsimp_Placement_Midpoint;
	*cost = 0.f;

	diffsimp_Quadric Qe = *Qi;
	diffsimp_q_add(&Qe, Qj);

	float A[9], b[3], c;
	diffsimp_q_blocks(&Qe, A, b, &c);

	float mu_min, mu_max;
	diffsimp_eigenvalues(A, &mu_min, &mu_max);
	const bool use_regularized = mu_max > 0.f && mu_min / mu_max > kappa;

	if (use_regularized)
	{
		*placement = diffsimp_Placement_RegularizedQem;
		*k_e = diffsimp_pick_ke(A);
		const float lambda = eta * diffsimp_max_abs_diag(A);
		float M[9];
		for (int i = 0; i < 9; ++i)
			M[i] = A[i];
		M[0] += lambda;
		M[4] += lambda;
		M[8] += lambda;
		const float rhs[3] = {-b[0], -b[1], -b[2]};
		diffsimp_solve3(M, rhs, ve);
		*clamp = diffsimp_SegmentClamp_None;
	}
	else
	{
		const float delta0 = vj[0] - vi[0];
		const float delta1 = vj[1] - vi[1];
		const float delta2 = vj[2] - vi[2];
		const float Ad0 = A[0] * delta0 + A[1] * delta1 + A[2] * delta2;
		const float Ad1 = A[3] * delta0 + A[4] * delta1 + A[5] * delta2;
		const float Ad2 = A[6] * delta0 + A[7] * delta1 + A[8] * delta2;
		const float rho = delta0 * Ad0 + delta1 * Ad1 + delta2 * Ad2;

		const float Avi0 = A[0] * vi[0] + A[1] * vi[1] + A[2] * vi[2];
		const float Avi1 = A[3] * vi[0] + A[4] * vi[1] + A[5] * vi[2];
		const float Avi2 = A[6] * vi[0] + A[7] * vi[1] + A[8] * vi[2];
		const float numer = delta0 * (Avi0 + b[0]) + delta1 * (Avi1 + b[1]) + delta2 * (Avi2 + b[2]);

		if (rho > epsilon_s)
		{
			*placement = diffsimp_Placement_EdgeSegment;
			const float alpha_star = -numer / rho;
			const float gamma = diffsimp_clamp01(alpha_star);
			ve[0] = vi[0] + gamma * delta0;
			ve[1] = vi[1] + gamma * delta1;
			ve[2] = vi[2] + gamma * delta2;
			if (gamma == 0.f)
				*clamp = diffsimp_SegmentClamp_Start;
			else if (gamma == 1.f)
				*clamp = diffsimp_SegmentClamp_End;
			else if (alpha_star > 0.f && alpha_star < 1.f)
				*clamp = diffsimp_SegmentClamp_Interior;
		}
		else
		{
			*placement = diffsimp_Placement_Midpoint;
			ve[0] = 0.5f * (vi[0] + vj[0]);
			ve[1] = 0.5f * (vi[1] + vj[1]);
			ve[2] = 0.5f * (vi[2] + vj[2]);
			*clamp = diffsimp_SegmentClamp_None;
		}
	}

	*cost = diffsimp_q_error(&Qe, ve);
}

__host__ __device__ inline float diffsimp_dot3(const float* a, const float* b)
{
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

__host__ __device__ inline void diffsimp_mul3(const float A[9], const float v[3], float out[3])
{
	out[0] = A[0] * v[0] + A[1] * v[1] + A[2] * v[2];
	out[1] = A[3] * v[0] + A[4] * v[1] + A[5] * v[2];
	out[2] = A[6] * v[0] + A[7] * v[1] + A[8] * v[2];
}

__host__ __device__ inline void diffsimp_cross3(const float* a, const float* b, float out[3])
{
	out[0] = a[1] * b[2] - a[2] * b[1];
	out[1] = a[2] * b[0] - a[0] * b[2];
	out[2] = a[0] * b[1] - a[1] * b[0];
}

// scale * sym(a b^T). Off-diagonal pairs use the same product sum, so the matrix stays symmetric.
__host__ __device__ inline void diffsimp_scale_sym(const float a[3], const float b[3], float scale, float out[9])
{
	for (int i = 0; i < 3; ++i)
	{
		for (int j = 0; j < 3; ++j)
			out[i * 3 + j] = scale * 0.5f * (a[i] * b[j] + a[j] * b[i]);
	}
}

// Add G_e into a packed quadric gradient. G_e's scalar block is 0.
__host__ __device__ inline void diffsimp_q_add_G(diffsimp_Quadric* g, const float G_A[9], const float G_b[3])
{
	g->a00 += G_A[0];
	g->a01 += G_A[1];
	g->a02 += G_A[2];
	g->a11 += G_A[4];
	g->a12 += G_A[5];
	g->a22 += G_A[8];
	g->b0 += G_b[0];
	g->b1 += G_b[1];
	g->b2 += G_b[2];
}

struct diffsimp_DeviceVjp
{
	float g_vi[3];
	float g_vj[3];
	float G_A[9];
	float G_b[3];
};

// Appendix B.3, S8–S13. placement/clamp/k_e are the recorded branch and are not recomputed.
// A half-locked edge is EdgeSegment with Start or End, so its term is S12 and G_e stays 0.
__host__ __device__ inline void diffsimp_place_edge_vjp(
    diffsimp_DeviceVjp* out,
    const float g_ve[3],
    const float* vi,
    const float* vj,
    const diffsimp_Quadric* Qi,
    const diffsimp_Quadric* Qj,
    const float ve[3],
    unsigned char placement,
    unsigned char clamp,
    unsigned char k_e,
    float eta)
{
	out->g_vi[0] = 0.f;
	out->g_vi[1] = 0.f;
	out->g_vi[2] = 0.f;
	out->g_vj[0] = 0.f;
	out->g_vj[1] = 0.f;
	out->g_vj[2] = 0.f;
	for (int i = 0; i < 9; ++i)
		out->G_A[i] = 0.f;
	out->G_b[0] = 0.f;
	out->G_b[1] = 0.f;
	out->G_b[2] = 0.f;

	diffsimp_Quadric Qe = *Qi;
	diffsimp_q_add(&Qe, Qj);

	float A[9], b[3], c;
	diffsimp_q_blocks(&Qe, A, b, &c);
	(void)c;

	if (placement == diffsimp_Placement_Midpoint)
	{
		for (int k = 0; k < 3; ++k)
		{
			out->g_vi[k] = 0.5f * g_ve[k];
			out->g_vj[k] = 0.5f * g_ve[k];
		}
		return;
	}

	if (placement == diffsimp_Placement_EdgeSegment)
	{
		if (clamp == diffsimp_SegmentClamp_Start)
		{
			for (int k = 0; k < 3; ++k)
				out->g_vi[k] = g_ve[k];
			return;
		}
		if (clamp == diffsimp_SegmentClamp_End)
		{
			for (int k = 0; k < 3; ++k)
				out->g_vj[k] = g_ve[k];
			return;
		}
		if (clamp != diffsimp_SegmentClamp_Interior)
			return;

		const float delta[3] = {vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2]};
		float Ad[3];
		diffsimp_mul3(A, delta, Ad);
		const float rho = diffsimp_dot3(delta, Ad);

		float Avi[3];
		diffsimp_mul3(A, vi, Avi);
		const float Avib[3] = {Avi[0] + b[0], Avi[1] + b[1], Avi[2] + b[2]};
		const float alpha = -diffsimp_dot3(delta, Avib) / rho;

		float Ave[3];
		diffsimp_mul3(A, ve, Ave);
		const float z[3] = {Ave[0] + b[0], Ave[1] + b[1], Ave[2] + b[2]};

		const float beta = -diffsimp_dot3(delta, g_ve) / rho;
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
		diffsimp_scale_sym(delta, ve, beta, out->G_A);
		return;
	}

	if (placement == diffsimp_Placement_RegularizedQem)
	{
		const unsigned ke = k_e < 3 ? (unsigned)k_e : 0u;
		const float lambda = eta * diffsimp_fabsf(A[ke * 3 + ke]);

		float M[9];
		for (int i = 0; i < 9; ++i)
			M[i] = A[i];
		M[0] += lambda;
		M[4] += lambda;
		M[8] += lambda;

		float u[3] = {0.f, 0.f, 0.f};
		float solved[3];
		if (diffsimp_solve3(M, g_ve, solved))
		{
			u[0] = solved[0];
			u[1] = solved[1];
			u[2] = solved[2];
		}

		diffsimp_scale_sym(u, ve, -1.f, out->G_A);
		const float uve = diffsimp_dot3(u, ve);
		out->G_A[ke * 3 + ke] -= eta * uve;
		out->G_b[0] = -u[0];
		out->G_b[1] = -u[1];
		out->G_b[2] = -u[2];
	}
}

// S15–S17 for one face. Writes nine floats: g_vi, g_vj, g_vk. ā is held fixed.
// A degenerate face or ā = 0 contributes nothing.
__host__ __device__ inline void diffsimp_face_quadric_position_vjp(
    float g_corner[9],
    const diffsimp_Quadric* gK,
    const float* vi,
    const float* vj,
    const float* vk,
    float mean_area)
{
	for (int t = 0; t < 9; ++t)
		g_corner[t] = 0.f;
	if (mean_area == 0.f)
		return;

	const float ej[3] = {vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2]};
	const float ek[3] = {vk[0] - vi[0], vk[1] - vi[1], vk[2] - vi[2]};
	float s[3];
	diffsimp_cross3(ej, ek, s);
	const float slen = diffsimp_sqrtf(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
	if (slen == 0.f)
		return;

	const float inv_slen = 1.f / slen;
	const float n[3] = {s[0] * inv_slen, s[1] * inv_slen, s[2] * inv_slen};
	const float d = -(n[0] * vi[0] + n[1] * vi[1] + n[2] * vi[2]);
	const float w = slen / (2.f * mean_area);

	float A[9], b[3], c;
	diffsimp_q_blocks(gK, A, b, &c);
	float GA[9];
	for (int r = 0; r < 3; ++r)
	{
		for (int col = 0; col < 3; ++col)
			GA[r * 3 + col] = 0.5f * (A[r * 3 + col] + A[col * 3 + r]);
	}

	const float p[4] = {n[0], n[1], n[2], d};
	float Gp[4];
	for (int r = 0; r < 3; ++r)
		Gp[r] = GA[r * 3 + 0] * p[0] + GA[r * 3 + 1] * p[1] + GA[r * 3 + 2] * p[2] + 0.5f * b[r] * p[3];
	Gp[3] = 0.5f * (b[0] * p[0] + b[1] * p[1] + b[2] * p[2]) + c * p[3];

	float g_p[4];
	for (int t = 0; t < 4; ++t)
		g_p[t] = 2.f * w * Gp[t];
	const float g_w = p[0] * Gp[0] + p[1] * Gp[1] + p[2] * Gp[2] + p[3] * Gp[3];

	const float g_d = g_p[3];
	const float g_tilde[3] = {
	    g_p[0] - g_d * vi[0],
	    g_p[1] - g_d * vi[1],
	    g_p[2] - g_d * vi[2]};
	const float n_dot = diffsimp_dot3(n, g_tilde);
	const float w_coef = g_w / (2.f * mean_area);
	float g_s[3];
	for (int t = 0; t < 3; ++t)
		g_s[t] = (g_tilde[t] - n[t] * n_dot) * inv_slen + w_coef * n[t];

	float g_vj[3], g_vk[3];
	diffsimp_cross3(ek, g_s, g_vj);
	diffsimp_cross3(g_s, ej, g_vk);
	g_corner[0] = -g_d * n[0] - g_vj[0] - g_vk[0];
	g_corner[1] = -g_d * n[1] - g_vj[1] - g_vk[1];
	g_corner[2] = -g_d * n[2] - g_vj[2] - g_vk[2];
	g_corner[3] = g_vj[0];
	g_corner[4] = g_vj[1];
	g_corner[5] = g_vj[2];
	g_corner[6] = g_vk[0];
	g_corner[7] = g_vk[1];
	g_corner[8] = g_vk[2];
}

__host__ __device__ inline void diffsimp_place_edge_apply(
    float ve[3],
    const float* vi,
    const float* vj,
    const diffsimp_Quadric* Qi,
    const diffsimp_Quadric* Qj,
    unsigned char placement,
    unsigned char clamp,
    unsigned char k_e,
    float eta)
{
	ve[0] = 0.f;
	ve[1] = 0.f;
	ve[2] = 0.f;

	diffsimp_Quadric Qe = *Qi;
	diffsimp_q_add(&Qe, Qj);

	float A[9], b[3], c;
	diffsimp_q_blocks(&Qe, A, b, &c);
	(void)c;

	if (placement == diffsimp_Placement_RegularizedQem)
	{
		const unsigned ke = k_e < 3 ? (unsigned)k_e : 0u;
		const float lambda = eta * diffsimp_fabsf(A[ke * 3 + ke]);

		float M[9];
		for (int i = 0; i < 9; ++i)
			M[i] = A[i];
		M[0] += lambda;
		M[4] += lambda;
		M[8] += lambda;

		const float rhs[3] = {-b[0], -b[1], -b[2]};
		diffsimp_solve3(M, rhs, ve);
		return;
	}

	if (placement == diffsimp_Placement_EdgeSegment)
	{
		if (clamp == diffsimp_SegmentClamp_Start)
		{
			ve[0] = vi[0];
			ve[1] = vi[1];
			ve[2] = vi[2];
			return;
		}
		if (clamp == diffsimp_SegmentClamp_End)
		{
			ve[0] = vj[0];
			ve[1] = vj[1];
			ve[2] = vj[2];
			return;
		}

		const float delta[3] = {vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2]};
		float Ad[3];
		diffsimp_mul3(A, delta, Ad);
		const float rho = diffsimp_dot3(delta, Ad);
		float Avi[3];
		diffsimp_mul3(A, vi, Avi);
		const float Avib[3] = {Avi[0] + b[0], Avi[1] + b[1], Avi[2] + b[2]};
		const float alpha = -diffsimp_dot3(delta, Avib) / rho;
		ve[0] = vi[0] + alpha * delta[0];
		ve[1] = vi[1] + alpha * delta[1];
		ve[2] = vi[2] + alpha * delta[2];
		return;
	}

	ve[0] = 0.5f * (vi[0] + vj[0]);
	ve[1] = 0.5f * (vi[1] + vj[1]);
	ve[2] = 0.5f * (vi[2] + vj[2]);
}

__global__ void diffsimp_computeFaceQuadrics(
    const unsigned int* indices,
    const float* positions,
    size_t stride_bytes,
    unsigned int face_count,
    float* slen,
    diffsimp_Quadric* face_q);

__global__ void diffsimp_scaleFaceQuadrics(
    const unsigned int* indices,
    const float* positions,
    size_t stride_bytes,
    unsigned int face_count,
    float mean_area,
    diffsimp_Quadric* face_q);

__global__ void diffsimp_scatterVertexQuadrics(
    const diffsimp_Quadric* face_q,
    const unsigned int* face_ids,
    const unsigned int* offsets,
    diffsimp_Quadric* vertex_q,
    unsigned int vertex_count);

__global__ void diffsimp_enumerateEdges(
    const unsigned int* indices,
    unsigned int face_count,
    unsigned long long* keys,
    unsigned char* valid);

__global__ void diffsimp_computeEdgeCost(
    const unsigned long long* keys,
    unsigned int edge_count,
    const float* positions,
    size_t stride_bytes,
    const diffsimp_Quadric* quadrics,
    const unsigned char* locks,
    float kappa,
    float eta,
    float epsilon_s,
    diffsimp_DeviceEdge* edges);

__global__ void diffsimp_propagateFaceMinCost(
    const diffsimp_DeviceEdge* edges,
    unsigned int edge_count,
    const unsigned int* offsets,
    const unsigned int* face_ids,
    unsigned long long* face_key);

__global__ void diffsimp_selectIndependentEdges(
    const diffsimp_DeviceEdge* edges,
    unsigned int edge_count,
    const unsigned int* offsets,
    const unsigned int* face_ids,
    const unsigned long long* face_key,
    float tau,
    unsigned char* selected);

__global__ void diffsimp_remapIndices(
    unsigned int* indices,
    unsigned int index_count,
    unsigned int removed,
    unsigned int survivor);

__global__ void diffsimp_applyCollapseWrites(
    float* positions,
    size_t stride_bytes,
    diffsimp_Quadric* quadrics,
    const diffsimp_CollapseWrite* writes,
    unsigned int write_count);

__global__ void diffsimp_emitFaceVertexKeys(
    const unsigned int* indices,
    const float* slen,
    unsigned int face_count,
    unsigned int vertex_count,
    unsigned int* vert_deg,
    unsigned long long* keys);

__global__ void diffsimp_extractFaceIds(
    const unsigned long long* sorted_keys,
    const unsigned int* offsets,
    unsigned int vertex_count,
    unsigned int* face_ids);
