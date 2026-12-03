// SPDX-License-Identifier: MIT

#include "quadric.h"

#include <cmath>
#include <cstring>

namespace
{

static void cross3(const float* a, const float* b, float out[3])
{
	out[0] = a[1] * b[2] - a[2] * b[1];
	out[1] = a[2] * b[0] - a[0] * b[2];
	out[2] = a[0] * b[1] - a[1] * b[0];
}

static float dot3(const float* a, const float* b)
{
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static float norm3(const float v[3])
{
	return std::sqrt(dot3(v, v));
}

static const float* vertexPos(const float* positions, size_t stride_bytes, unsigned int index)
{
	return reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(positions) + stride_bytes * index);
}

} // namespace

void diffsimp_quadricZero(diffsimp_Quadric* q)
{
	std::memset(q, 0, sizeof(*q));
}

void diffsimp_quadricAdd(diffsimp_Quadric* dst, const diffsimp_Quadric* src)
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

void diffsimp_quadricBlocks(const diffsimp_Quadric* q, float A[9], float b[3], float* c)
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

bool diffsimp_faceQuadric(diffsimp_Quadric* k_f, const float* vi, const float* vj, const float* vk, float mean_area)
{
	float ej[3] = {vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2]};
	float ek[3] = {vk[0] - vi[0], vk[1] - vi[1], vk[2] - vi[2]};
	float s[3];
	cross3(ej, ek, s);
	const float slen = norm3(s);
	if (slen == 0.f)
	{
		diffsimp_quadricZero(k_f);
		return false;
	}

	const float inv_slen = 1.f / slen;
	const float n[3] = {s[0] * inv_slen, s[1] * inv_slen, s[2] * inv_slen};
	const float d = -dot3(n, vi);
	const float w = (mean_area == 0.f) ? 0.f : slen / (2.f * mean_area);

	k_f->a00 = w * n[0] * n[0];
	k_f->a01 = w * n[0] * n[1];
	k_f->a02 = w * n[0] * n[2];
	k_f->a11 = w * n[1] * n[1];
	k_f->a12 = w * n[1] * n[2];
	k_f->a22 = w * n[2] * n[2];
	k_f->b0 = w * d * n[0];
	k_f->b1 = w * d * n[1];
	k_f->b2 = w * d * n[2];
	k_f->c = w * d * d;
	return true;
}

float diffsimp_computeQuadrics(
    diffsimp_Quadric* vertex_quadrics,
    const unsigned int* indices,
    size_t index_count,
    const float* positions,
    size_t vertex_count,
    size_t stride_bytes)
{
	(void)vertex_count;

	const size_t face_count = index_count / 3;
	float area_sum = 0.f;
	size_t valid_faces = 0;

	for (size_t f = 0; f < face_count; ++f)
	{
		const unsigned int i = indices[f * 3 + 0];
		const unsigned int j = indices[f * 3 + 1];
		const unsigned int k = indices[f * 3 + 2];
		const float* vi = vertexPos(positions, stride_bytes, i);
		const float* vj = vertexPos(positions, stride_bytes, j);
		const float* vk = vertexPos(positions, stride_bytes, k);

		float ej[3] = {vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2]};
		float ek[3] = {vk[0] - vi[0], vk[1] - vi[1], vk[2] - vi[2]};
		float s[3];
		cross3(ej, ek, s);
		const float slen = norm3(s);
		if (slen == 0.f)
			continue;
		area_sum += slen * 0.5f;
		valid_faces++;
	}

	const float mean_area = (valid_faces == 0) ? 1.f : (area_sum / static_cast<float>(valid_faces));
	diffsimp_accumulateQuadrics(
	    vertex_quadrics, indices, index_count, positions, vertex_count, stride_bytes, mean_area);
	return mean_area;
}

void diffsimp_accumulateQuadrics(
    diffsimp_Quadric* vertex_quadrics,
    const unsigned int* indices,
    size_t index_count,
    const float* positions,
    size_t vertex_count,
    size_t stride_bytes,
    float mean_area)
{
	for (size_t v = 0; v < vertex_count; ++v)
		diffsimp_quadricZero(&vertex_quadrics[v]);

	const size_t face_count = index_count / 3;
	for (size_t f = 0; f < face_count; ++f)
	{
		const unsigned int i = indices[f * 3 + 0];
		const unsigned int j = indices[f * 3 + 1];
		const unsigned int k = indices[f * 3 + 2];
		const float* vi = vertexPos(positions, stride_bytes, i);
		const float* vj = vertexPos(positions, stride_bytes, j);
		const float* vk = vertexPos(positions, stride_bytes, k);

		diffsimp_Quadric k_f;
		if (!diffsimp_faceQuadric(&k_f, vi, vj, vk, mean_area))
			continue;

		diffsimp_quadricAdd(&vertex_quadrics[i], &k_f);
		diffsimp_quadricAdd(&vertex_quadrics[j], &k_f);
		diffsimp_quadricAdd(&vertex_quadrics[k], &k_f);
	}
}