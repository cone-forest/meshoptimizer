// SPDX-License-Identifier: MIT
// Factorized backward (Sec. 4.3, Appendix B.3–B.4), fully GPU-resident replay + VJP.

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../forward.h"
#include "../history_internal.h"

#include "kernels.cuh"
#include "workspace.cuh"

static_assert(sizeof(diffsimp_Quadric) == sizeof(float) * 10, "quadric is 10 floats");

#define DIFFSIMP_LAUNCH_1D(kernel, count, ...) \
	do \
	{ \
		const unsigned int diffsimp_n_ = (unsigned int)(count); \
		if (diffsimp_n_ > 0u) \
		{ \
			const unsigned int diffsimp_block_ = 256u; \
			const unsigned int diffsimp_grid_ = (diffsimp_n_ + diffsimp_block_ - 1u) / diffsimp_block_; \
			DIFFSIMP_LAUNCH(kernel, diffsimp_grid_, diffsimp_block_, __VA_ARGS__); \
		} \
	} while (0)

using diffsimp_cuda::DevMem;
using diffsimp_cuda::copy_down;
using diffsimp_cuda::copy_up;
using diffsimp_cuda::gpu_exclusive_sum_u32;
using diffsimp_cuda::gpu_sort_keys_u64;
using diffsimp_cuda::launch_ok;
using diffsimp_cuda::memset_bytes;

__global__ void diffsimp_initTerminalGrad(
    float* __restrict__ g_v,
    diffsimp_Quadric* __restrict__ g_Q,
    const float* __restrict__ g_out,
    unsigned int vertex_count)
{
	const unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
	if (v >= vertex_count)
		return;
	g_v[3u * v + 0u] = g_out[3u * v + 0u];
	g_v[3u * v + 1u] = g_out[3u * v + 1u];
	g_v[3u * v + 2u] = g_out[3u * v + 2u];
	diffsimp_q_zero(&g_Q[v]);
}

__global__ void diffsimp_zeroQuadricGrad(diffsimp_Quadric* __restrict__ g_Q, unsigned int vertex_count)
{
	const unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
	if (v >= vertex_count)
		return;
	diffsimp_q_zero(&g_Q[v]);
}

__global__ void diffsimp_bwdCopyFloat3(
    float* __restrict__ dst,
    const float* __restrict__ src,
    unsigned int vertex_count)
{
	const unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
	if (v >= vertex_count)
		return;
	dst[3u * v + 0u] = src[3u * v + 0u];
	dst[3u * v + 1u] = src[3u * v + 1u];
	dst[3u * v + 2u] = src[3u * v + 2u];
}

__global__ void diffsimp_bwdComputeFaceQuadrics(
    const unsigned int* __restrict__ indices,
    const float* __restrict__ positions,
    unsigned int face_count,
    unsigned int vertex_count,
    float* __restrict__ slen,
    diffsimp_Quadric* __restrict__ face_q)
{
	const unsigned int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= face_count)
		return;

	const unsigned int i0 = indices[f * 3u + 0u];
	const unsigned int i1 = indices[f * 3u + 1u];
	const unsigned int i2 = indices[f * 3u + 2u];
	if (i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count)
	{
		slen[f] = 0.f;
		diffsimp_q_zero(&face_q[f]);
		return;
	}
	const float* p0 = positions + i0 * 3u;
	const float* p1 = positions + i1 * 3u;
	const float* p2 = positions + i2 * 3u;
	const diffsimp_FaceGeom g = diffsimp_face_geom(p0, p1, p2);
	slen[f] = g.slen;
	const float w = g.valid ? g.slen * 0.5f : 0.f;
	diffsimp_quadric_weighted(&face_q[f], &g, w);
}

__global__ void diffsimp_bwdScaleFaceQuadrics(
    const unsigned int* __restrict__ indices,
    const float* __restrict__ positions,
    unsigned int face_count,
    unsigned int vertex_count,
    float mean_area,
    diffsimp_Quadric* __restrict__ face_q)
{
	const unsigned int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= face_count)
		return;

	const unsigned int i0 = indices[f * 3u + 0u];
	const unsigned int i1 = indices[f * 3u + 1u];
	const unsigned int i2 = indices[f * 3u + 2u];
	if (i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count)
	{
		diffsimp_q_zero(&face_q[f]);
		return;
	}
	const float* p0 = positions + i0 * 3u;
	const float* p1 = positions + i1 * 3u;
	const float* p2 = positions + i2 * 3u;
	const diffsimp_FaceGeom g = diffsimp_face_geom(p0, p1, p2);
	const float w = (!g.valid || mean_area == 0.f) ? 0.f : g.slen / (2.f * mean_area);
	diffsimp_quadric_weighted(&face_q[f], &g, w);
}

__global__ void diffsimp_bwdEmitFaceVertexKeys(
    const unsigned int* __restrict__ indices,
    const float* __restrict__ slen,
    unsigned int face_count,
    unsigned int vertex_count,
    unsigned int* __restrict__ vert_deg,
    unsigned long long* __restrict__ keys)
{
	const unsigned int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= face_count)
		return;

	if (slen[f] == 0.f)
	{
		keys[f * 3u + 0u] = 0xffffffffffffffffull;
		keys[f * 3u + 1u] = 0xffffffffffffffffull;
		keys[f * 3u + 2u] = 0xffffffffffffffffull;
		return;
	}

	const unsigned int a = indices[f * 3u + 0u];
	const unsigned int b = indices[f * 3u + 1u];
	const unsigned int c = indices[f * 3u + 2u];
	// Match diffsimp_accumulateQuadrics: skip vertex if duplicate in same face.
	const unsigned int vs[3] = {a, b, c};
	for (unsigned int k = 0; k < 3u; ++k)
	{
		const unsigned int v = vs[k];
		bool dup = false;
		for (unsigned int p = 0; p < k; ++p)
		{
			if (vs[p] == v)
				dup = true;
		}
		if (!dup && v < vertex_count)
		{
			atomicAdd(&vert_deg[v], 1u);
			keys[f * 3u + k] = (static_cast<unsigned long long>(v) << 32) | static_cast<unsigned long long>(f);
		}
		else
		{
			keys[f * 3u + k] = 0xffffffffffffffffull;
		}
	}
}

__global__ void diffsimp_bwdExtractFaceIds(
    const unsigned long long* __restrict__ sorted_keys,
    const unsigned int* __restrict__ offsets,
    unsigned int vertex_count,
    unsigned int* __restrict__ face_ids)
{
	const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= offsets[vertex_count])
		return;
	face_ids[idx] = static_cast<unsigned int>(sorted_keys[idx]);
}

__global__ void diffsimp_bwdScatterVertexQuadrics(
    const diffsimp_Quadric* __restrict__ face_q,
    const unsigned int* __restrict__ face_ids,
    const unsigned int* __restrict__ offsets,
    diffsimp_Quadric* __restrict__ vertex_q,
    unsigned int vertex_count)
{
	const unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
	if (v >= vertex_count)
		return;

	diffsimp_Quadric acc;
	diffsimp_q_zero(&acc);
	for (unsigned int k = offsets[v]; k < offsets[v + 1u]; ++k)
		diffsimp_q_add(&acc, &face_q[face_ids[k]]);
	vertex_q[v] = acc;
}

__global__ void diffsimp_bwdReplayRoundCollapses(
    float* __restrict__ positions,
    diffsimp_Quadric* __restrict__ quadrics,
    const diffsimp_Collapse* __restrict__ collapses,
    unsigned int count,
    unsigned int vertex_count,
    float eta,
    diffsimp_BackwardCollapse* __restrict__ jobs)
{
	const unsigned int e = blockIdx.x * blockDim.x + threadIdx.x;
	if (e >= count)
		return;

	const diffsimp_Collapse col = collapses[e];
	if (col.i >= vertex_count || col.j >= vertex_count || col.survivor >= vertex_count || col.removed >= vertex_count)
	{
		diffsimp_BackwardCollapse bad = {};
		bad.i = vertex_count;
		bad.j = vertex_count;
		bad.survivor = vertex_count;
		bad.removed = vertex_count;
		jobs[e] = bad;
		return;
	}

	const float vi[3] = {positions[col.i * 3u + 0u], positions[col.i * 3u + 1u], positions[col.i * 3u + 2u]};
	const float vj[3] = {positions[col.j * 3u + 0u], positions[col.j * 3u + 1u], positions[col.j * 3u + 2u]};
	const diffsimp_Quadric Qi = quadrics[col.i];
	const diffsimp_Quadric Qj = quadrics[col.j];

	float ve[3];
	diffsimp_place_edge_apply(ve, vi, vj, &Qi, &Qj, col.placement, col.clamp, col.k_e, eta);

	diffsimp_BackwardCollapse job;
	job.i = col.i;
	job.j = col.j;
	job.survivor = col.survivor;
	job.removed = col.removed;
	job.placement = col.placement;
	job.clamp = col.clamp;
	job.k_e = col.k_e;
	job.pad = 0u;
	job.vi[0] = vi[0];
	job.vi[1] = vi[1];
	job.vi[2] = vi[2];
	job.vj[0] = vj[0];
	job.vj[1] = vj[1];
	job.vj[2] = vj[2];
	job.ve[0] = ve[0];
	job.ve[1] = ve[1];
	job.ve[2] = ve[2];
	job.Qi = Qi;
	job.Qj = Qj;
	jobs[e] = job;

	positions[col.survivor * 3u + 0u] = ve[0];
	positions[col.survivor * 3u + 1u] = ve[1];
	positions[col.survivor * 3u + 2u] = ve[2];

	diffsimp_Quadric Qe = Qi;
	diffsimp_q_add(&Qe, &Qj);
	quadrics[col.survivor] = Qe;
	diffsimp_q_zero(&quadrics[col.removed]);
}

__global__ void diffsimp_placementVjp(
    float* __restrict__ g_v,
    diffsimp_Quadric* __restrict__ g_Q,
    const diffsimp_BackwardCollapse* __restrict__ jobs,
    unsigned int job_count,
    unsigned int vertex_count,
    float eta)
{
	const unsigned int e = blockIdx.x * blockDim.x + threadIdx.x;
	if (e >= job_count)
		return;

	const diffsimp_BackwardCollapse job = jobs[e];
	if (job.i >= vertex_count || job.j >= vertex_count || job.survivor >= vertex_count || job.removed >= vertex_count)
		return;

	const float g_ve[3] = {
	    g_v[3u * job.survivor + 0u],
	    g_v[3u * job.survivor + 1u],
	    g_v[3u * job.survivor + 2u]};
	const float g_removed[3] = {
	    g_v[3u * job.removed + 0u],
	    g_v[3u * job.removed + 1u],
	    g_v[3u * job.removed + 2u]};

	diffsimp_DeviceVjp vjp;
	diffsimp_place_edge_vjp(
	    &vjp,
	    g_ve,
	    job.vi,
	    job.vj,
	    &job.Qi,
	    &job.Qj,
	    job.ve,
	    job.placement,
	    job.clamp,
	    job.k_e,
	    eta);

	diffsimp_Quadric g_endpoint = g_Q[job.survivor];
	diffsimp_q_add_G(&g_endpoint, vjp.G_A, vjp.G_b);
	g_Q[job.i] = g_endpoint;
	g_Q[job.j] = g_endpoint;

	float g_i0 = vjp.g_vi[0];
	float g_i1 = vjp.g_vi[1];
	float g_i2 = vjp.g_vi[2];
	float g_j0 = vjp.g_vj[0];
	float g_j1 = vjp.g_vj[1];
	float g_j2 = vjp.g_vj[2];
	if (job.removed == job.i)
	{
		g_i0 += g_removed[0];
		g_i1 += g_removed[1];
		g_i2 += g_removed[2];
	}
	else
	{
		g_j0 += g_removed[0];
		g_j1 += g_removed[1];
		g_j2 += g_removed[2];
	}
	g_v[3u * job.i + 0u] = g_i0;
	g_v[3u * job.i + 1u] = g_i1;
	g_v[3u * job.i + 2u] = g_i2;
	g_v[3u * job.j + 0u] = g_j0;
	g_v[3u * job.j + 1u] = g_j1;
	g_v[3u * job.j + 2u] = g_j2;
}

__global__ void diffsimp_accumulateFaceQuadricGrad(
    const unsigned int* __restrict__ indices,
    const diffsimp_Quadric* __restrict__ g_Q,
    unsigned int face_count,
    unsigned int vertex_count,
    diffsimp_Quadric* __restrict__ g_Kf)
{
	const unsigned int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= face_count)
		return;

	const unsigned int i = indices[f * 3u + 0u];
	const unsigned int j = indices[f * 3u + 1u];
	const unsigned int k = indices[f * 3u + 2u];
	diffsimp_Quadric acc;
	diffsimp_q_zero(&acc);
	if (i < vertex_count && j < vertex_count && k < vertex_count)
	{
		diffsimp_q_add(&acc, &g_Q[i]);
		diffsimp_q_add(&acc, &g_Q[j]);
		diffsimp_q_add(&acc, &g_Q[k]);
	}
	g_Kf[f] = acc;
}

__global__ void diffsimp_faceQuadricVjp(
    const unsigned int* __restrict__ indices,
    const float* __restrict__ positions,
    size_t stride_bytes,
    const diffsimp_Quadric* __restrict__ g_Kf,
    unsigned int face_count,
    unsigned int vertex_count,
    float mean_area,
    float* __restrict__ face_gv)
{
	const unsigned int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= face_count)
		return;

	float* dst = face_gv + f * 9u;
	const unsigned int i = indices[f * 3u + 0u];
	const unsigned int j = indices[f * 3u + 1u];
	const unsigned int k = indices[f * 3u + 2u];
	if (i >= vertex_count || j >= vertex_count || k >= vertex_count)
	{
		for (int t = 0; t < 9; ++t)
			dst[t] = 0.f;
		return;
	}

	const float* vi = diffsimp_load_pos(positions, stride_bytes, i);
	const float* vj = diffsimp_load_pos(positions, stride_bytes, j);
	const float* vk = diffsimp_load_pos(positions, stride_bytes, k);
	diffsimp_face_quadric_position_vjp(dst, &g_Kf[f], vi, vj, vk, mean_area);
}

__global__ void diffsimp_bwdEmitCornerKeys(
    const unsigned int* __restrict__ indices,
    unsigned int face_count,
    unsigned int vertex_count,
    unsigned int* __restrict__ vert_deg,
    unsigned long long* __restrict__ keys)
{
	const unsigned int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= face_count)
		return;

	for (unsigned int c = 0; c < 3u; ++c)
	{
		const unsigned int v = indices[f * 3u + c];
		if (v < vertex_count)
		{
			atomicAdd(&vert_deg[v], 1u);
			keys[f * 3u + c] = (static_cast<unsigned long long>(v) << 32) | static_cast<unsigned long long>(f * 3u + c);
		}
		else
		{
			keys[f * 3u + c] = 0xffffffffffffffffull;
		}
	}
}

__global__ void diffsimp_bwdExtractFaceRefs(
    const unsigned long long* __restrict__ sorted_keys,
    const unsigned int* __restrict__ offsets,
    unsigned int vertex_count,
    diffsimp_FaceRef* __restrict__ corners)
{
	const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= offsets[vertex_count])
		return;
	const unsigned int fc = static_cast<unsigned int>(sorted_keys[idx]);
	corners[idx].face = fc / 3u;
	corners[idx].corner = fc - (corners[idx].face * 3u);
}

__global__ void diffsimp_gatherFacePositionGrad(
    float* __restrict__ g_v,
    const float* __restrict__ face_gv,
    const diffsimp_FaceRef* __restrict__ corners,
    const unsigned int* __restrict__ offsets,
    unsigned int vertex_count)
{
	const unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
	if (v >= vertex_count)
		return;

	float x = g_v[3u * v + 0u];
	float y = g_v[3u * v + 1u];
	float z = g_v[3u * v + 2u];
	for (unsigned int k = offsets[v]; k < offsets[v + 1u]; ++k)
	{
		const unsigned int face = corners[k].face;
		const unsigned int corner = corners[k].corner;
		const unsigned int base = (face * 3u + corner) * 3u;
		x += face_gv[base + 0u];
		y += face_gv[base + 1u];
		z += face_gv[base + 2u];
	}
	g_v[3u * v + 0u] = x;
	g_v[3u * v + 1u] = y;
	g_v[3u * v + 2u] = z;
}

namespace
{

struct BackwardWorkspace
{
	DevMem g_out_buf;
	DevMem g_v_buf;
	DevMem g_Q_buf;
	DevMem pos_buf;
	DevMem pass_pos_buf;
	DevMem pass_indices_buf;
	DevMem quad_buf;
	DevMem face_q_buf;
	DevMem slen_buf;
	DevMem deg_buf;
	DevMem off_buf;
	DevMem vf_key_buf;
	DevMem vf_key_sorted_buf;
	DevMem adj_buf;
	DevMem collapses_buf;
	DevMem jobs_buf;
	DevMem g_Kf_buf;
	DevMem face_gv_buf;
	DevMem corner_key_buf;
	DevMem corner_key_sorted_buf;
	DevMem corners_buf;
	DevMem cub_temp;

	std::vector<float> host_pos_tight;
	std::vector<float> host_g_out_tight;
	std::vector<float> host_g_in_tight;
	std::vector<unsigned int> host_all_indices;
	std::vector<diffsimp_Collapse> host_all_collapses;
};

static BackwardWorkspace& get_backward_workspace()
{
	thread_local BackwardWorkspace ws;
	return ws;
}

static bool backward_gpu_core(
    BackwardWorkspace* ws,
    float* g_in_tight,
    const float* g_out_tight,
    const float* pos_in_tight,
    size_t vertex_count,
    const std::vector<diffsimp_Pass>& passes,
    float eta)
{
	const unsigned int n = (unsigned int)vertex_count;
	const size_t npasses = passes.size();
	if (n == 0)
		return true;
	if (npasses == 0)
	{
		std::memcpy(g_in_tight, g_out_tight, vertex_count * 3 * sizeof(float));
		return true;
	}

	std::vector<size_t> pass_idx_offsets(npasses, 0);
	std::vector<size_t> round_col_offsets;
	size_t total_indices = 0;
	size_t total_collapses = 0;
	size_t max_faces = 0;

	for (size_t p = 0; p < npasses; ++p)
	{
		pass_idx_offsets[p] = total_indices;
		total_indices += passes[p].input_indices.size();
		const size_t fc = passes[p].input_indices.size() / 3;
		if (fc > max_faces)
			max_faces = fc;
		for (size_t r = 0; r < passes[p].rounds.size(); ++r)
		{
			round_col_offsets.push_back(total_collapses);
			total_collapses += passes[p].rounds[r].collapses.size();
		}
	}

	ws->host_all_indices.resize(total_indices);
	for (size_t p = 0; p < npasses; ++p)
	{
		if (!passes[p].input_indices.empty())
		{
			std::memcpy(
			    ws->host_all_indices.data() + pass_idx_offsets[p],
			    passes[p].input_indices.data(),
			    passes[p].input_indices.size() * sizeof(unsigned int));
		}
	}

	ws->host_all_collapses.resize(total_collapses);
	{
		size_t off = 0;
		for (size_t p = 0; p < npasses; ++p)
		{
			for (size_t r = 0; r < passes[p].rounds.size(); ++r)
			{
				const std::vector<diffsimp_Collapse>& cols = passes[p].rounds[r].collapses;
				if (!cols.empty())
				{
					std::memcpy(ws->host_all_collapses.data() + off, cols.data(), cols.size() * sizeof(diffsimp_Collapse));
					off += cols.size();
				}
			}
		}
	}

	const size_t pos_bytes = vertex_count * 3 * sizeof(float);
	if (!copy_up(&ws->g_out_buf, g_out_tight, pos_bytes))
		return false;
	if (!copy_up(&ws->pos_buf, pos_in_tight, pos_bytes))
		return false;
	if (!copy_up(&ws->pass_indices_buf, ws->host_all_indices.empty() ? 0 : ws->host_all_indices.data(), total_indices * sizeof(unsigned int)))
		return false;
	if (!copy_up(&ws->collapses_buf, ws->host_all_collapses.empty() ? 0 : ws->host_all_collapses.data(), total_collapses * sizeof(diffsimp_Collapse)))
		return false;

	if (!ws->g_v_buf.ensure(pos_bytes) ||
	    !ws->g_Q_buf.ensure(vertex_count * sizeof(diffsimp_Quadric)) ||
	    !ws->pass_pos_buf.ensure(npasses * pos_bytes) ||
	    !ws->quad_buf.ensure(vertex_count * sizeof(diffsimp_Quadric)) ||
	    !ws->jobs_buf.ensure(sizeof(diffsimp_BackwardCollapse) * (total_collapses ? total_collapses : 1)))
		return false;

	if (max_faces > 0)
	{
		const size_t max_slots = max_faces * 3;
		if (!ws->face_q_buf.ensure(max_faces * sizeof(diffsimp_Quadric)) ||
		    !ws->slen_buf.ensure(max_faces * sizeof(float)) ||
		    !ws->deg_buf.ensure((vertex_count + 1) * sizeof(unsigned int)) ||
		    !ws->off_buf.ensure((vertex_count + 1) * sizeof(unsigned int)) ||
		    !ws->vf_key_buf.ensure(max_slots * sizeof(unsigned long long)) ||
		    !ws->vf_key_sorted_buf.ensure(max_slots * sizeof(unsigned long long)) ||
		    !ws->adj_buf.ensure(max_slots * sizeof(unsigned int)) ||
		    !ws->g_Kf_buf.ensure(max_faces * sizeof(diffsimp_Quadric)) ||
		    !ws->face_gv_buf.ensure(max_faces * 9 * sizeof(float)) ||
		    !ws->corner_key_buf.ensure(max_slots * sizeof(unsigned long long)) ||
		    !ws->corner_key_sorted_buf.ensure(max_slots * sizeof(unsigned long long)) ||
		    !ws->corners_buf.ensure(max_slots * sizeof(diffsimp_FaceRef)))
			return false;
	}

	DIFFSIMP_LAUNCH_1D(
	    diffsimp_initTerminalGrad,
	    n,
	    static_cast<float*>(ws->g_v_buf.p),
	    static_cast<diffsimp_Quadric*>(ws->g_Q_buf.p),
	    static_cast<const float*>(ws->g_out_buf.p),
	    n);
	if (!launch_ok())
		return false;

	// Forward replay pass-by-pass on GPU to populate pass input positions and round BackwardCollapse jobs.
	std::vector<size_t> pass_round_base(npasses, 0);
	size_t flat_round = 0;
	for (size_t p = 0; p < npasses; ++p)
	{
		pass_round_base[p] = flat_round;
		float* d_pass_pos = static_cast<float*>(ws->pass_pos_buf.p) + p * vertex_count * 3;
		DIFFSIMP_LAUNCH_1D(
		    diffsimp_bwdCopyFloat3,
		    n,
		    d_pass_pos,
		    static_cast<const float*>(ws->pos_buf.p),
		    n);
		if (!launch_ok())
			return false;

		const unsigned int face_count = (unsigned int)(passes[p].input_indices.size() / 3);
		const unsigned int* d_idx = static_cast<const unsigned int*>(ws->pass_indices_buf.p) + pass_idx_offsets[p];
		if (face_count > 0u)
		{
			DIFFSIMP_LAUNCH_1D(
			    diffsimp_bwdComputeFaceQuadrics,
			    face_count,
			    d_idx,
			    static_cast<const float*>(ws->pos_buf.p),
			    face_count,
			    n,
			    static_cast<float*>(ws->slen_buf.p),
			    static_cast<diffsimp_Quadric*>(ws->face_q_buf.p));
			if (!launch_ok())
				return false;

			DIFFSIMP_LAUNCH_1D(
			    diffsimp_bwdScaleFaceQuadrics,
			    face_count,
			    d_idx,
			    static_cast<const float*>(ws->pos_buf.p),
			    face_count,
			    n,
			    passes[p].mean_area,
			    static_cast<diffsimp_Quadric*>(ws->face_q_buf.p));
			if (!launch_ok())
				return false;

			if (!memset_bytes(&ws->deg_buf, 0, sizeof(unsigned int) * (vertex_count + 1)))
				return false;

			DIFFSIMP_LAUNCH_1D(
			    diffsimp_bwdEmitFaceVertexKeys,
			    face_count,
			    d_idx,
			    static_cast<const float*>(ws->slen_buf.p),
			    face_count,
			    n,
			    static_cast<unsigned int*>(ws->deg_buf.p),
			    static_cast<unsigned long long*>(ws->vf_key_buf.p));
			if (!launch_ok())
				return false;

			if (!gpu_exclusive_sum_u32(
			        &ws->cub_temp,
			        static_cast<const unsigned int*>(ws->deg_buf.p),
			        static_cast<unsigned int*>(ws->off_buf.p),
			        vertex_count + 1))
				return false;

			const unsigned int slots = face_count * 3u;
			if (!gpu_sort_keys_u64(
			        &ws->cub_temp,
			        static_cast<const unsigned long long*>(ws->vf_key_buf.p),
			        static_cast<unsigned long long*>(ws->vf_key_sorted_buf.p),
			        slots))
				return false;

			DIFFSIMP_LAUNCH_1D(
			    diffsimp_bwdExtractFaceIds,
			    slots,
			    static_cast<const unsigned long long*>(ws->vf_key_sorted_buf.p),
			    static_cast<const unsigned int*>(ws->off_buf.p),
			    n,
			    static_cast<unsigned int*>(ws->adj_buf.p));
			if (!launch_ok())
				return false;

			DIFFSIMP_LAUNCH_1D(
			    diffsimp_bwdScatterVertexQuadrics,
			    n,
			    static_cast<const diffsimp_Quadric*>(ws->face_q_buf.p),
			    static_cast<const unsigned int*>(ws->adj_buf.p),
			    static_cast<const unsigned int*>(ws->off_buf.p),
			    static_cast<diffsimp_Quadric*>(ws->quad_buf.p),
			    n);
			if (!launch_ok())
				return false;
		}
		else
		{
			if (!memset_bytes(&ws->quad_buf, 0, vertex_count * sizeof(diffsimp_Quadric)))
				return false;
		}

		for (size_t r = 0; r < passes[p].rounds.size(); ++r)
		{
			const unsigned int rc = (unsigned int)passes[p].rounds[r].collapses.size();
			const size_t col_off = round_col_offsets[flat_round++];
			if (rc > 0u)
			{
				DIFFSIMP_LAUNCH_1D(
				    diffsimp_bwdReplayRoundCollapses,
				    rc,
				    static_cast<float*>(ws->pos_buf.p),
				    static_cast<diffsimp_Quadric*>(ws->quad_buf.p),
				    static_cast<const diffsimp_Collapse*>(ws->collapses_buf.p) + col_off,
				    rc,
				    n,
				    eta,
				    static_cast<diffsimp_BackwardCollapse*>(ws->jobs_buf.p) + col_off);
				if (!launch_ok())
					return false;
			}
		}
	}

	// Reverse backward pass-by-pass on GPU.
	for (size_t step = 0; step < npasses; ++step)
	{
		if (step > 0)
		{
			DIFFSIMP_LAUNCH_1D(diffsimp_zeroQuadricGrad, n, static_cast<diffsimp_Quadric*>(ws->g_Q_buf.p), n);
			if (!launch_ok())
				return false;
		}
		const size_t p = npasses - 1 - step;
		const diffsimp_Pass& pass = passes[p];
		const size_t nrounds = pass.rounds.size();
		const size_t rbase = pass_round_base[p];

		for (size_t rstep = 0; rstep < nrounds; ++rstep)
		{
			const size_t r = nrounds - 1 - rstep;
			const unsigned int rc = (unsigned int)pass.rounds[r].collapses.size();
			if (rc == 0u)
				continue;
			const size_t col_off = round_col_offsets[rbase + r];
			DIFFSIMP_LAUNCH_1D(
			    diffsimp_placementVjp,
			    rc,
			    static_cast<float*>(ws->g_v_buf.p),
			    static_cast<diffsimp_Quadric*>(ws->g_Q_buf.p),
			    static_cast<const diffsimp_BackwardCollapse*>(ws->jobs_buf.p) + col_off,
			    rc,
			    n,
			    eta);
			if (!launch_ok())
				return false;
		}

		const unsigned int face_count = (unsigned int)(pass.input_indices.size() / 3);
		if (face_count == 0u || pass.mean_area == 0.f)
			continue;

		const unsigned int* d_idx = static_cast<const unsigned int*>(ws->pass_indices_buf.p) + pass_idx_offsets[p];
		const float* d_pass_pos = static_cast<const float*>(ws->pass_pos_buf.p) + p * vertex_count * 3;

		DIFFSIMP_LAUNCH_1D(
		    diffsimp_accumulateFaceQuadricGrad,
		    face_count,
		    d_idx,
		    static_cast<const diffsimp_Quadric*>(ws->g_Q_buf.p),
		    face_count,
		    n,
		    static_cast<diffsimp_Quadric*>(ws->g_Kf_buf.p));
		if (!launch_ok())
			return false;

		DIFFSIMP_LAUNCH_1D(
		    diffsimp_faceQuadricVjp,
		    face_count,
		    d_idx,
		    d_pass_pos,
		    sizeof(float) * 3,
		    static_cast<const diffsimp_Quadric*>(ws->g_Kf_buf.p),
		    face_count,
		    n,
		    pass.mean_area,
		    static_cast<float*>(ws->face_gv_buf.p));
		if (!launch_ok())
			return false;

		if (!memset_bytes(&ws->deg_buf, 0, sizeof(unsigned int) * (vertex_count + 1)))
			return false;

		DIFFSIMP_LAUNCH_1D(
		    diffsimp_bwdEmitCornerKeys,
		    face_count,
		    d_idx,
		    face_count,
		    n,
		    static_cast<unsigned int*>(ws->deg_buf.p),
		    static_cast<unsigned long long*>(ws->corner_key_buf.p));
		if (!launch_ok())
			return false;

		if (!gpu_exclusive_sum_u32(
		        &ws->cub_temp,
		        static_cast<const unsigned int*>(ws->deg_buf.p),
		        static_cast<unsigned int*>(ws->off_buf.p),
		        vertex_count + 1))
			return false;

		const unsigned int slots = face_count * 3u;
		if (!gpu_sort_keys_u64(
		        &ws->cub_temp,
		        static_cast<const unsigned long long*>(ws->corner_key_buf.p),
		        static_cast<unsigned long long*>(ws->corner_key_sorted_buf.p),
		        slots))
			return false;

		DIFFSIMP_LAUNCH_1D(
		    diffsimp_bwdExtractFaceRefs,
		    slots,
		    static_cast<const unsigned long long*>(ws->corner_key_sorted_buf.p),
		    static_cast<const unsigned int*>(ws->off_buf.p),
		    n,
		    static_cast<diffsimp_FaceRef*>(ws->corners_buf.p));
		if (!launch_ok())
			return false;

		DIFFSIMP_LAUNCH_1D(
		    diffsimp_gatherFacePositionGrad,
		    n,
		    static_cast<float*>(ws->g_v_buf.p),
		    static_cast<const float*>(ws->face_gv_buf.p),
		    static_cast<const diffsimp_FaceRef*>(ws->corners_buf.p),
		    static_cast<const unsigned int*>(ws->off_buf.p),
		    n);
		if (!launch_ok())
			return false;
	}

	return copy_down(g_in_tight, &ws->g_v_buf, pos_bytes);
}

} // namespace

void diffsimp_backwardCuda(
    float* g_positions_in,
    const float* g_positions_out,
    const diffsimp_History* history,
    const diffsimp_Mesh* mesh)
{
	diffsimp_clear_launch_error();

	if (g_positions_in == nullptr || g_positions_out == nullptr || mesh == nullptr)
		return;

	const size_t n = mesh->vertex_count;
	if (history == nullptr || n == 0)
	{
		std::memset(g_positions_in, 0, n * 3 * sizeof(float));
		return;
	}

	BackwardWorkspace& ws = get_backward_workspace();
	const size_t stride = mesh->vertex_positions_stride;

	// Fast sparse path when clodDiffsimpSimplify populated compact local passes.
	if (!history->compact_l2g.empty() &&
	    history->compact_passes.size() == history->passes.size() &&
	    n == history->vertex_count)
	{
		const size_t local_n = history->compact_l2g.size();
		ws.host_pos_tight.resize(local_n * 3);
		ws.host_g_out_tight.resize(local_n * 3);
		ws.host_g_in_tight.resize(local_n * 3);

		for (size_t lv = 0; lv < local_n; ++lv)
		{
			const unsigned int gv = history->compact_l2g[lv];
			const float* p = reinterpret_cast<const float*>(
			    reinterpret_cast<const unsigned char*>(mesh->vertex_positions) + stride * gv);
			ws.host_pos_tight[lv * 3 + 0] = p[0];
			ws.host_pos_tight[lv * 3 + 1] = p[1];
			ws.host_pos_tight[lv * 3 + 2] = p[2];

			ws.host_g_out_tight[lv * 3 + 0] = g_positions_out[gv * 3 + 0];
			ws.host_g_out_tight[lv * 3 + 1] = g_positions_out[gv * 3 + 1];
			ws.host_g_out_tight[lv * 3 + 2] = g_positions_out[gv * 3 + 2];
		}

		if (!backward_gpu_core(
		        &ws,
		        ws.host_g_in_tight.data(),
		        ws.host_g_out_tight.data(),
		        ws.host_pos_tight.data(),
		        local_n,
		        history->compact_passes,
		        history->eta))
		{
			std::memset(g_positions_in, 0, n * 3 * sizeof(float));
			return;
		}

		std::memcpy(g_positions_in, g_positions_out, n * 3 * sizeof(float));
		for (size_t lv = 0; lv < local_n; ++lv)
		{
			const unsigned int gv = history->compact_l2g[lv];
			g_positions_in[gv * 3 + 0] = ws.host_g_in_tight[lv * 3 + 0];
			g_positions_in[gv * 3 + 1] = ws.host_g_in_tight[lv * 3 + 1];
			g_positions_in[gv * 3 + 2] = ws.host_g_in_tight[lv * 3 + 2];
		}
		return;
	}

	ws.host_pos_tight.resize(n * 3);
	if (stride == sizeof(float) * 3)
	{
		std::memcpy(ws.host_pos_tight.data(), mesh->vertex_positions, n * 3 * sizeof(float));
	}
	else
	{
		for (size_t v = 0; v < n; ++v)
		{
			const float* src = reinterpret_cast<const float*>(
			    reinterpret_cast<const unsigned char*>(mesh->vertex_positions) + stride * v);
			ws.host_pos_tight[v * 3 + 0] = src[0];
			ws.host_pos_tight[v * 3 + 1] = src[1];
			ws.host_pos_tight[v * 3 + 2] = src[2];
		}
	}

	if (!backward_gpu_core(
	        &ws,
	        g_positions_in,
	        g_positions_out,
	        ws.host_pos_tight.data(),
	        n,
	        history->passes,
	        history->eta))
	{
		std::memset(g_positions_in, 0, n * 3 * sizeof(float));
	}
}
