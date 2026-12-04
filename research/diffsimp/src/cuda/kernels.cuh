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
	return vAv + 2.f * (b[0] * v[0] + b[1] * v[1] + b[2] * v[2]) + c;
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
