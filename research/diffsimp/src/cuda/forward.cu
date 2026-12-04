// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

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
using diffsimp_cuda::gpu_flagged_u64;
using diffsimp_cuda::gpu_reduce_sum_u32;
using diffsimp_cuda::gpu_sort_keys_u64;
using diffsimp_cuda::gpu_unique_u64;
using diffsimp_cuda::launch_ok;
using diffsimp_cuda::memset_bytes;

namespace
{

struct ForwardWorkspace
{
	DevMem index_buf;
	DevMem index_tmp_buf;
	DevMem pos_buf;
	DevMem quad_buf;
	DevMem face_buf;
	DevMem slen_buf;
	DevMem key_buf;
	DevMem key_sorted_buf;
	DevMem uniq_buf;
	DevMem edge_buf;
	DevMem deg_buf;
	DevMem off_buf;
	DevMem vf_key_buf;
	DevMem vf_key_sorted_buf;
	DevMem adj_buf;
	DevMem face_key_buf;
	DevMem sel_buf;
	DevMem picked_key_buf;
	DevMem picked_sorted_buf;
	DevMem picked_info_buf;
	DevMem lock_buf;
	DevMem write_buf;
	DevMem remap_buf;
	DevMem face_valid_buf;
	DevMem face_scan_buf;
	DevMem live_vert_flags_buf;
	DevMem scalar_u32_buf;
	DevMem scalar_u32_b_buf;
	DevMem cub_temp;

	std::vector<float> host_pos_tight;
	std::vector<float> host_slen;
	std::vector<unsigned int> host_live;
	std::vector<diffsimp_PickedInfo> host_picked;
	std::vector<diffsimp_CollapseWrite> host_writes;
	std::vector<unsigned int> host_deg_cur;
	std::vector<unsigned int> host_deg_stamp;
	unsigned int deg_stamp = 1;
};

static ForwardWorkspace& get_forward_workspace()
{
	thread_local ForwardWorkspace ws;
	return ws;
}

static const float* host_pos(const float* positions, size_t stride_bytes, unsigned int index)
{
	return reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(positions) + stride_bytes * index);
}

static float* host_pos_mut(float* positions, size_t stride_bytes, unsigned int index)
{
	return reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(positions) + stride_bytes * index);
}

static bool is_locked(const unsigned char* vertex_lock, unsigned int v)
{
	return vertex_lock && (vertex_lock[v] & 1);
}

static bool triangle_contains(unsigned int a, unsigned int b, unsigned int c, unsigned int v)
{
	return a == v || b == v || c == v;
}

static void copy_vertex_positions(float* dst, size_t dst_stride, const float* src, size_t src_stride, size_t vertex_count)
{
	if (dst_stride == sizeof(float) * 3 && src_stride == sizeof(float) * 3)
	{
		std::memcpy(dst, src, vertex_count * sizeof(float) * 3);
		return;
	}
	for (size_t v = 0; v < vertex_count; ++v)
	{
		const float* in = host_pos(src, src_stride, (unsigned int)v);
		float* out = host_pos_mut(dst, dst_stride, (unsigned int)v);
		std::memcpy(out, in, sizeof(float) * 3);
	}
}

static size_t count_live_vertices(const unsigned int* indices, size_t index_count, size_t vertex_count)
{
	std::vector<unsigned char> live(vertex_count, 0);
	for (size_t i = 0; i < index_count; ++i)
	{
		if (indices[i] < vertex_count)
			live[indices[i]] = 1;
	}
	size_t n = 0;
	for (size_t v = 0; v < vertex_count; ++v)
		n += live[v] ? 1 : 0;
	return n;
}

static bool budgets_satisfied(size_t live_vertices, size_t index_count, const diffsimp_Config* config)
{
	if (live_vertices == 0 || index_count == 0)
		return true;
	if (config->target_index_count == 0)
		return live_vertices <= config->target_vertex_count;
	if (config->target_vertex_count == 0)
		return index_count <= config->target_index_count;
	return live_vertices <= config->target_vertex_count || index_count <= config->target_index_count;
}

static size_t copy_indices(unsigned int* destination, const std::vector<unsigned int>& live)
{
	if (live.empty())
		return 0;
	std::memcpy(destination, live.data(), live.size() * sizeof(unsigned int));
	return live.size();
}

static void remove_degenerate_triangles(std::vector<unsigned int>* indices)
{
	size_t write = 0;
	for (size_t t = 0; t + 2 < indices->size(); t += 3)
	{
		const unsigned int a = (*indices)[t + 0];
		const unsigned int b = (*indices)[t + 1];
		const unsigned int c = (*indices)[t + 2];
		if (a == b || b == c || c == a)
			continue;
		(*indices)[write + 0] = a;
		(*indices)[write + 1] = b;
		(*indices)[write + 2] = c;
		write += 3;
	}
	indices->resize(write);
}

static void count_vertex_faces(
    std::vector<size_t>* face_count,
    const unsigned int* indices,
    size_t index_count,
    size_t vertex_count)
{
	face_count->assign(vertex_count, 0);
	for (size_t t = 0; t + 2 < index_count; t += 3)
	{
		const unsigned int a = indices[t + 0];
		const unsigned int b = indices[t + 1];
		const unsigned int c = indices[t + 2];
		if (a == b || b == c || c == a)
			continue;
		if (a < vertex_count)
			(*face_count)[a]++;
		if (b < vertex_count)
			(*face_count)[b]++;
		if (c < vertex_count)
			(*face_count)[c]++;
	}
}

static bool collapse_would_orphan_locked_host(
    const std::vector<unsigned int>& live,
    const std::vector<size_t>& face_count,
    unsigned int i,
    unsigned int j,
    unsigned int survivor,
    unsigned int removed,
    const unsigned char* vertex_lock,
    size_t vertex_count)
{
	if (!vertex_lock)
		return false;

	size_t shared = 0;
	unsigned int third_verts[8];
	size_t third_counts[8];
	size_t third_n = 0;
	std::vector<std::pair<unsigned int, size_t>> extra_thirds;

	for (size_t t = 0; t + 2 < live.size(); t += 3)
	{
		const unsigned int a = live[t + 0];
		const unsigned int b = live[t + 1];
		const unsigned int c = live[t + 2];
		if (a == b || b == c || c == a)
			continue;
		const bool has_i = (a == i || b == i || c == i);
		const bool has_j = (a == j || b == j || c == j);
		if (!has_i || !has_j)
			continue;

		shared++;
		const unsigned int k = (a != i && a != j) ? a : ((b != i && b != j) ? b : c);
		if (k < vertex_count && is_locked(vertex_lock, k))
		{
			bool found = false;
			for (size_t m = 0; m < third_n; ++m)
			{
				if (third_verts[m] == k)
				{
					third_counts[m]++;
					found = true;
					break;
				}
			}
			if (!found)
			{
				if (third_n < 8)
				{
					third_verts[third_n] = k;
					third_counts[third_n] = 1;
					third_n++;
				}
				else
				{
					bool found_extra = false;
					for (auto& kv : extra_thirds)
					{
						if (kv.first == k)
						{
							kv.second++;
							found_extra = true;
							break;
						}
					}
					if (!found_extra)
						extra_thirds.push_back(std::make_pair(k, size_t(1)));
				}
			}
		}
	}

	if (survivor < vertex_count && is_locked(vertex_lock, survivor))
	{
		const size_t total = (survivor < face_count.size() ? face_count[survivor] : 0) +
		                     (removed < face_count.size() ? face_count[removed] : 0);
		if (total <= 2 * shared)
			return true;
	}

	for (size_t m = 0; m < third_n; ++m)
	{
		if (third_counts[m] >= face_count[third_verts[m]])
			return true;
	}
	for (size_t m = 0; m < extra_thirds.size(); ++m)
	{
		if (extra_thirds[m].second >= face_count[extra_thirds[m].first])
			return true;
	}
	return false;
}

static void retain_locked_faces(
    std::vector<unsigned int>* live,
    const unsigned int* indices,
    size_t index_count,
    const unsigned char* vertex_lock,
    size_t vertex_count)
{
	if (!vertex_lock || vertex_count == 0 || index_count < 3)
		return;

	std::vector<unsigned char> present(vertex_count, 0);
	for (size_t t = 0; t + 2 < index_count; t += 3)
	{
		const unsigned int a = indices[t];
		const unsigned int b = indices[t + 1];
		const unsigned int c = indices[t + 2];
		if (a == b || b == c || c == a)
			continue;
		if (a < vertex_count)
			present[a] = 1;
		if (b < vertex_count)
			present[b] = 1;
		if (c < vertex_count)
			present[c] = 1;
	}

	std::vector<unsigned char> covered(vertex_count, 0);
	for (unsigned int idx : *live)
		if (idx < vertex_count)
			covered[idx] = 1;

	for (size_t v = 0; v < vertex_count; ++v)
	{
		if (!is_locked(vertex_lock, (unsigned int)v) || !present[v] || covered[v])
			continue;
		for (size_t t = 0; t + 2 < index_count; t += 3)
		{
			const unsigned int a = indices[t];
			const unsigned int b = indices[t + 1];
			const unsigned int c = indices[t + 2];
			if (a == b || b == c || c == a)
				continue;
			if (!triangle_contains(a, b, c, (unsigned int)v))
				continue;
			live->push_back(a);
			live->push_back(b);
			live->push_back(c);
			if (a < vertex_count)
				covered[a] = 1;
			if (b < vertex_count)
				covered[b] = 1;
			if (c < vertex_count)
				covered[c] = 1;
			break;
		}
	}
}

static float mean_area_from_slens(const float* slen, size_t face_count)
{
	float area_sum = 0.f;
	size_t valid = 0;
	for (size_t f = 0; f < face_count; ++f)
	{
		if (slen[f] == 0.f)
			continue;
		area_sum += slen[f] * 0.5f;
		valid++;
	}
	if (valid == 0)
		return 1.f;
	return area_sum / static_cast<float>(valid);
}

static bool build_vertex_faces_gpu(
    ForwardWorkspace* ws,
    const unsigned int* d_indices,
    const float* d_slen,
    unsigned int face_count,
    unsigned int vertex_count)
{
	const unsigned int slots = face_count * 3u;
	if (!memset_bytes(&ws->deg_buf, 0, sizeof(unsigned int) * (vertex_count + 1u)))
		return false;
	if (!ws->off_buf.ensure(sizeof(unsigned int) * (vertex_count + 1u)))
		return false;
	if (!ws->vf_key_buf.ensure(sizeof(unsigned long long) * (slots ? slots : 1u)))
		return false;
	if (!ws->vf_key_sorted_buf.ensure(sizeof(unsigned long long) * (slots ? slots : 1u)))
		return false;
	if (!ws->adj_buf.ensure(sizeof(unsigned int) * (slots ? slots : 1u)))
		return false;

	if (face_count > 0u)
	{
		DIFFSIMP_LAUNCH_1D(
		    diffsimp_emitFaceVertexKeys,
		    face_count,
		    d_indices,
		    d_slen,
		    face_count,
		    vertex_count,
		    static_cast<unsigned int*>(ws->deg_buf.p),
		    static_cast<unsigned long long*>(ws->vf_key_buf.p));
		if (!launch_ok())
			return false;
	}

	if (!gpu_exclusive_sum_u32(
	        &ws->cub_temp,
	        static_cast<const unsigned int*>(ws->deg_buf.p),
	        static_cast<unsigned int*>(ws->off_buf.p),
	        vertex_count + 1u))
		return false;

	if (slots > 0u)
	{
		if (!gpu_sort_keys_u64(
		        &ws->cub_temp,
		        static_cast<const unsigned long long*>(ws->vf_key_buf.p),
		        static_cast<unsigned long long*>(ws->vf_key_sorted_buf.p),
		        slots))
			return false;

		DIFFSIMP_LAUNCH_1D(
		    diffsimp_extractFaceIds,
		    slots,
		    static_cast<const unsigned long long*>(ws->vf_key_sorted_buf.p),
		    static_cast<const unsigned int*>(ws->off_buf.p),
		    vertex_count,
		    static_cast<unsigned int*>(ws->adj_buf.p));
		if (!launch_ok())
			return false;
	}
	return true;
}

} // namespace

__global__ void diffsimp_computeFaceQuadrics(
    const unsigned int* __restrict__ indices,
    const float* __restrict__ positions,
    size_t stride_bytes,
    unsigned int face_count,
    float* __restrict__ slen,
    diffsimp_Quadric* __restrict__ face_q)
{
	const unsigned int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= face_count)
		return;

	const float* p0 = diffsimp_load_pos(positions, stride_bytes, indices[f * 3u + 0u]);
	const float* p1 = diffsimp_load_pos(positions, stride_bytes, indices[f * 3u + 1u]);
	const float* p2 = diffsimp_load_pos(positions, stride_bytes, indices[f * 3u + 2u]);
	const diffsimp_FaceGeom g = diffsimp_face_geom(p0, p1, p2);
	slen[f] = g.slen;
	const float w = g.valid ? g.slen * 0.5f : 0.f;
	diffsimp_quadric_weighted(&face_q[f], &g, w);
}

__global__ void diffsimp_scaleFaceQuadrics(
    const unsigned int* __restrict__ indices,
    const float* __restrict__ positions,
    size_t stride_bytes,
    unsigned int face_count,
    float mean_area,
    diffsimp_Quadric* __restrict__ face_q)
{
	const unsigned int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= face_count)
		return;

	const float* p0 = diffsimp_load_pos(positions, stride_bytes, indices[f * 3u + 0u]);
	const float* p1 = diffsimp_load_pos(positions, stride_bytes, indices[f * 3u + 1u]);
	const float* p2 = diffsimp_load_pos(positions, stride_bytes, indices[f * 3u + 2u]);
	const diffsimp_FaceGeom g = diffsimp_face_geom(p0, p1, p2);
	const float w = (!g.valid || mean_area == 0.f) ? 0.f : g.slen / (2.f * mean_area);
	diffsimp_quadric_weighted(&face_q[f], &g, w);
}

__global__ void diffsimp_emitFaceVertexKeys(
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

	if (slen != 0 && slen[f] == 0.f)
	{
		keys[f * 3u + 0u] = 0xffffffffffffffffull;
		keys[f * 3u + 1u] = 0xffffffffffffffffull;
		keys[f * 3u + 2u] = 0xffffffffffffffffull;
		return;
	}

	for (unsigned int c = 0; c < 3u; ++c)
	{
		const unsigned int v = indices[f * 3u + c];
		if (v < vertex_count)
		{
			atomicAdd(&vert_deg[v], 1u);
			keys[f * 3u + c] = (static_cast<unsigned long long>(v) << 32) | static_cast<unsigned long long>(f);
		}
		else
		{
			keys[f * 3u + c] = 0xffffffffffffffffull;
		}
	}
}

__global__ void diffsimp_extractFaceIds(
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

__global__ void diffsimp_scatterVertexQuadrics(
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

__global__ void diffsimp_enumerateEdges(
    const unsigned int* __restrict__ indices,
    unsigned int face_count,
    unsigned long long* __restrict__ keys,
    unsigned char* __restrict__ valid)
{
	const unsigned int nslot = face_count * 3u;
	const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= nslot)
		return;

	const unsigned int f = t / 3u;
	const unsigned int e = t - f * 3u;
	const unsigned int a = indices[f * 3u + e];
	const unsigned int b = indices[f * 3u + ((e + 1u) % 3u)];
	const unsigned int mn = a < b ? a : b;
	const unsigned int mx = a < b ? b : a;
	keys[t] = (static_cast<unsigned long long>(mn) << 32) | static_cast<unsigned long long>(mx);
	if (valid)
		valid[t] = (a != b) ? 1u : 0u;
}

__global__ void diffsimp_computeEdgeCost(
    const unsigned long long* __restrict__ keys,
    unsigned int edge_count,
    const float* __restrict__ positions,
    size_t stride_bytes,
    const diffsimp_Quadric* __restrict__ quadrics,
    const unsigned char* __restrict__ locks,
    float kappa,
    float eta,
    float epsilon_s,
    diffsimp_DeviceEdge* __restrict__ edges)
{
	const unsigned int e = blockIdx.x * blockDim.x + threadIdx.x;
	if (e >= edge_count)
		return;

	const unsigned long long key = keys[e];
	const unsigned int i = static_cast<unsigned int>(key >> 32);
	const unsigned int j = static_cast<unsigned int>(key);

	diffsimp_DeviceEdge edge;
	edge.i = i;
	edge.j = j;
	edge.ve[0] = 0.f;
	edge.ve[1] = 0.f;
	edge.ve[2] = 0.f;
	edge.cost = 0.f;
	edge.placement = diffsimp_Placement_Midpoint;
	edge.clamp = diffsimp_SegmentClamp_None;
	edge.k_e = 0;
	edge.eligible = 0;

	const float* vi = diffsimp_load_pos(positions, stride_bytes, i);
	const float* vj = diffsimp_load_pos(positions, stride_bytes, j);
	diffsimp_place_edge(
	    edge.ve,
	    &edge.cost,
	    &edge.placement,
	    &edge.clamp,
	    &edge.k_e,
	    vi,
	    vj,
	    &quadrics[i],
	    &quadrics[j],
	    kappa,
	    eta,
	    epsilon_s);

	const bool lock_i = locks && (locks[i] & 1u);
	const bool lock_j = locks && (locks[j] & 1u);
	edge.eligible = (lock_i && lock_j) ? 0u : 1u;
	if (edge.eligible && (lock_i != lock_j))
	{
		edge.placement = diffsimp_Placement_EdgeSegment;
		if (lock_i)
		{
			edge.ve[0] = vi[0];
			edge.ve[1] = vi[1];
			edge.ve[2] = vi[2];
			edge.clamp = diffsimp_SegmentClamp_Start;
		}
		else
		{
			edge.ve[0] = vj[0];
			edge.ve[1] = vj[1];
			edge.ve[2] = vj[2];
			edge.clamp = diffsimp_SegmentClamp_End;
		}
		diffsimp_Quadric Qe = quadrics[i];
		diffsimp_q_add(&Qe, &quadrics[j]);
		edge.cost = diffsimp_q_error(&Qe, edge.ve);
	}
	edges[e] = edge;
}

__global__ void diffsimp_markLockedOrphaningEdges(
    diffsimp_DeviceEdge* __restrict__ edges,
    unsigned int edge_count,
    const unsigned int* __restrict__ indices,
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ face_ids,
    const unsigned char* __restrict__ locks,
    unsigned int vertex_count)
{
	const unsigned int e = blockIdx.x * blockDim.x + threadIdx.x;
	if (e >= edge_count || !edges[e].eligible)
		return;

	const unsigned int i = edges[e].i;
	const unsigned int j = edges[e].j;
	if (i >= vertex_count || j >= vertex_count)
		return;

	const unsigned int deg_i = offsets[i + 1u] - offsets[i];
	const unsigned int deg_j = offsets[j + 1u] - offsets[j];

	// Walk the shorter incident face list to find all faces shared by (i, j).
	const unsigned int scan_v = deg_i <= deg_j ? i : j;
	const unsigned int other_v = deg_i <= deg_j ? j : i;

	unsigned int shared = 0u;
	unsigned int third_v[16];
	unsigned int third_cnt[16];
	unsigned int third_n = 0u;

	for (unsigned int k = offsets[scan_v]; k < offsets[scan_v + 1u]; ++k)
	{
		const unsigned int f = face_ids[k];
		const unsigned int a = indices[f * 3u + 0u];
		const unsigned int b = indices[f * 3u + 1u];
		const unsigned int c = indices[f * 3u + 2u];
		if (a != other_v && b != other_v && c != other_v)
			continue;

		shared++;
		const unsigned int opp = (a != i && a != j) ? a : ((b != i && b != j) ? b : c);
		if (opp < vertex_count && (locks[opp] & 1u))
		{
			bool found = false;
			for (unsigned int m = 0; m < third_n; ++m)
			{
				if (third_v[m] == opp)
				{
					third_cnt[m]++;
					found = true;
					break;
				}
			}
			if (!found && third_n < 16u)
			{
				third_v[third_n] = opp;
				third_cnt[third_n] = 1u;
				third_n++;
			}
		}
	}

	const bool lock_i = (locks[i] & 1u) != 0u;
	const bool lock_j = (locks[j] & 1u) != 0u;
	if (lock_i != lock_j)
	{
		if (deg_i + deg_j <= 2u * shared)
		{
			edges[e].eligible = 0u;
			return;
		}
	}

	for (unsigned int m = 0; m < third_n; ++m)
	{
		const unsigned int tv = third_v[m];
		const unsigned int deg_tv = offsets[tv + 1u] - offsets[tv];
		if (third_cnt[m] >= deg_tv)
		{
			edges[e].eligible = 0u;
			return;
		}
	}
}

__global__ void diffsimp_propagateFaceMinCost(
    const diffsimp_DeviceEdge* __restrict__ edges,
    unsigned int edge_count,
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ face_ids,
    unsigned long long* __restrict__ face_key)
{
	const unsigned int e = blockIdx.x * blockDim.x + threadIdx.x;
	if (e >= edge_count || !edges[e].eligible)
		return;

	const unsigned long long key =
	    (static_cast<unsigned long long>(diffsimp_ordered_cost(edges[e].cost)) << 32) |
	    static_cast<unsigned long long>(e);

	const unsigned int i = edges[e].i;
	const unsigned int j = edges[e].j;
	for (unsigned int k = offsets[i]; k < offsets[i + 1u]; ++k)
		atomicMin(&face_key[face_ids[k]], key);
	for (unsigned int k = offsets[j]; k < offsets[j + 1u]; ++k)
		atomicMin(&face_key[face_ids[k]], key);
}

__global__ void diffsimp_selectIndependentEdges(
    const diffsimp_DeviceEdge* __restrict__ edges,
    unsigned int edge_count,
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ face_ids,
    const unsigned long long* __restrict__ face_key,
    float tau,
    unsigned char* __restrict__ selected)
{
	const unsigned int e = blockIdx.x * blockDim.x + threadIdx.x;
	if (e >= edge_count)
		return;

	selected[e] = 0;
	if (!edges[e].eligible || edges[e].cost > tau)
		return;

	const unsigned int i = edges[e].i;
	const unsigned int j = edges[e].j;
	if (offsets[i + 1u] == offsets[i] && offsets[j + 1u] == offsets[j])
		return;

	for (unsigned int k = offsets[i]; k < offsets[i + 1u]; ++k)
	{
		if (static_cast<unsigned int>(face_key[face_ids[k]]) != e)
			return;
	}
	for (unsigned int k = offsets[j]; k < offsets[j + 1u]; ++k)
	{
		if (static_cast<unsigned int>(face_key[face_ids[k]]) != e)
			return;
	}
	selected[e] = 1;
}

__global__ void diffsimp_prepareCandidateKeys(
    const diffsimp_DeviceEdge* __restrict__ edges,
    unsigned int edge_count,
    unsigned long long* __restrict__ keys)
{
	const unsigned int e = blockIdx.x * blockDim.x + threadIdx.x;
	if (e >= edge_count)
		return;
	keys[e] = (static_cast<unsigned long long>(diffsimp_ordered_cost(edges[e].cost)) << 32) |
	          static_cast<unsigned long long>(e);
}

__global__ void diffsimp_buildPickedInfo(
    const unsigned long long* __restrict__ picked_keys,
    unsigned int keep_count,
    const diffsimp_DeviceEdge* __restrict__ edges,
    const unsigned int* __restrict__ indices,
    const float* __restrict__ positions,
    const unsigned int* __restrict__ offsets,
    const unsigned int* __restrict__ face_ids,
    const unsigned char* __restrict__ locks,
    unsigned int vertex_count,
    int snap_to_survivor,
    diffsimp_PickedInfo* __restrict__ out)
{
	const unsigned int p = blockIdx.x * blockDim.x + threadIdx.x;
	if (p >= keep_count)
		return;

	const unsigned int e = static_cast<unsigned int>(picked_keys[p]);
	const diffsimp_DeviceEdge edge = edges[e];
	const unsigned int i = edge.i;
	const unsigned int j = edge.j;
	const bool lock_i = locks && i < vertex_count && (locks[i] & 1u);
	const bool lock_j = locks && j < vertex_count && (locks[j] & 1u);

	unsigned int survivor = i;
	unsigned int removed = j;
	if (lock_i && !lock_j)
	{
		survivor = i;
		removed = j;
	}
	else if (lock_j && !lock_i)
	{
		survivor = j;
		removed = i;
	}

	diffsimp_PickedInfo info;
	info.i = i;
	info.j = j;
	info.survivor = survivor;
	info.removed = removed;
	if (snap_to_survivor)
	{
		const float* pre = diffsimp_load_pos(positions, sizeof(float) * 3u, survivor);
		info.ve[0] = pre[0];
		info.ve[1] = pre[1];
		info.ve[2] = pre[2];
		info.placement = diffsimp_Placement_EdgeSegment;
		info.clamp = (survivor == i) ? diffsimp_SegmentClamp_Start : diffsimp_SegmentClamp_End;
		info.k_e = 0u;
	}
	else
	{
		info.ve[0] = edge.ve[0];
		info.ve[1] = edge.ve[1];
		info.ve[2] = edge.ve[2];
		info.placement = edge.placement;
		info.clamp = edge.clamp;
		info.k_e = edge.k_e;
	}
	info.overflow = 0u;
	info.deg_surv = offsets[survivor + 1u] - offsets[survivor];
	info.deg_rem = offsets[removed + 1u] - offsets[removed];
	info.shared_tris = 0u;
	info.third_n = 0u;

	const unsigned int scan_v = info.deg_surv <= info.deg_rem ? survivor : removed;
	const unsigned int other_v = info.deg_surv <= info.deg_rem ? removed : survivor;

	for (unsigned int k = offsets[scan_v]; k < offsets[scan_v + 1u]; ++k)
	{
		const unsigned int f = face_ids[k];
		const unsigned int a = indices[f * 3u + 0u];
		const unsigned int b = indices[f * 3u + 1u];
		const unsigned int c = indices[f * 3u + 2u];
		if (a != other_v && b != other_v && c != other_v)
			continue;

		info.shared_tris++;
		const unsigned int opp = (a != i && a != j) ? a : ((b != i && b != j) ? b : c);
		if (opp < vertex_count)
		{
			bool found = false;
			for (unsigned int m = 0; m < info.third_n; ++m)
			{
				if (info.third_v[m] == opp)
				{
					info.third_cnt[m]++;
					found = true;
					break;
				}
			}
			if (!found)
			{
				if (info.third_n < 8u)
				{
					info.third_v[info.third_n] = opp;
					info.third_deg[info.third_n] = offsets[opp + 1u] - offsets[opp];
					info.third_cnt[info.third_n] = 1u;
					info.third_n++;
				}
				else
				{
					info.overflow = 1u;
				}
			}
		}
	}

	out[p] = info;
}

__global__ void diffsimp_checkAnyEligible(
    const diffsimp_DeviceEdge* __restrict__ edges,
    unsigned int edge_count,
    unsigned int* __restrict__ flag)
{
	const unsigned int e = blockIdx.x * blockDim.x + threadIdx.x;
	if (e < edge_count && edges[e].eligible)
		*flag = 1u;
}

__global__ void diffsimp_remapIndices(
    unsigned int* indices,
    unsigned int index_count,
    unsigned int removed,
    unsigned int survivor)
{
	const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= index_count)
		return;
	if (indices[t] == removed)
		indices[t] = survivor;
}

__global__ void diffsimp_applyCollapseWrites(
    float* __restrict__ positions,
    size_t stride_bytes,
    diffsimp_Quadric* __restrict__ quadrics,
    const diffsimp_CollapseWrite* __restrict__ writes,
    unsigned int write_count)
{
	const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= write_count)
		return;

	const diffsimp_CollapseWrite w = writes[t];
	float* p = diffsimp_store_pos(positions, stride_bytes, w.survivor);
	p[0] = w.ve[0];
	p[1] = w.ve[1];
	p[2] = w.ve[2];

	diffsimp_Quadric qe = quadrics[w.i];
	diffsimp_q_add(&qe, &quadrics[w.j]);
	quadrics[w.survivor] = qe;
	diffsimp_q_zero(&quadrics[w.removed]);
}

__global__ void diffsimp_setRemaps(
    unsigned int* __restrict__ remap,
    const diffsimp_CollapseWrite* __restrict__ writes,
    unsigned int write_count)
{
	const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= write_count)
		return;
	remap[writes[t].removed] = writes[t].survivor;
}

__global__ void diffsimp_remapAndMarkValidFaces(
    const unsigned int* __restrict__ indices_in,
    unsigned int* __restrict__ indices_tmp,
    unsigned int face_count,
    const unsigned int* __restrict__ remap,
    unsigned int vertex_count,
    unsigned int* __restrict__ face_valid)
{
	const unsigned int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= face_count)
		return;

	unsigned int a = indices_in[f * 3u + 0u];
	unsigned int b = indices_in[f * 3u + 1u];
	unsigned int c = indices_in[f * 3u + 2u];
	if (a < vertex_count)
	{
		const unsigned int ra = remap[a];
		if (ra != 0xffffffffu)
			a = ra;
	}
	if (b < vertex_count)
	{
		const unsigned int rb = remap[b];
		if (rb != 0xffffffffu)
			b = rb;
	}
	if (c < vertex_count)
	{
		const unsigned int rc = remap[c];
		if (rc != 0xffffffffu)
			c = rc;
	}

	if (a == b || b == c || c == a)
	{
		face_valid[f] = 0u;
		return;
	}

	indices_tmp[f * 3u + 0u] = a;
	indices_tmp[f * 3u + 1u] = b;
	indices_tmp[f * 3u + 2u] = c;
	face_valid[f] = 1u;
}

__global__ void diffsimp_scatterValidFaces(
    const unsigned int* __restrict__ indices_tmp,
    const unsigned int* __restrict__ face_valid,
    const unsigned int* __restrict__ face_scan,
    unsigned int face_count,
    unsigned int* __restrict__ indices_out,
    unsigned int* __restrict__ out_face_count)
{
	const unsigned int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= face_count)
		return;

	const unsigned int valid = face_valid[f];
	const unsigned int dst = face_scan[f];
	if (valid)
	{
		indices_out[dst * 3u + 0u] = indices_tmp[f * 3u + 0u];
		indices_out[dst * 3u + 1u] = indices_tmp[f * 3u + 1u];
		indices_out[dst * 3u + 2u] = indices_tmp[f * 3u + 2u];
	}
	if (f + 1u == face_count)
		*out_face_count = dst + valid;
}

__global__ void diffsimp_markLiveVertices(
    const unsigned int* __restrict__ indices,
    unsigned int index_count,
    unsigned int vertex_count,
    unsigned int* __restrict__ flags)
{
	const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= index_count)
		return;
	const unsigned int v = indices[t];
	if (v < vertex_count)
		flags[v] = 1u;
}

int diffsimp_cudaAvailable(void)
{
#ifdef DIFFSIMP_CUDA_EMULATE
	return 1;
#else
	int devices = 0;
	if (cudaGetDeviceCount(&devices) != cudaSuccess)
		return 0;
	return devices > 0 ? 1 : 0;
#endif
}

int diffsimp_cudaEmulated(void)
{
#ifdef DIFFSIMP_CUDA_EMULATE
	return 1;
#else
	return 0;
#endif
}

int diffsimp_cudaEmulateSetOrder(int order)
{
#ifdef DIFFSIMP_CUDA_EMULATE
	if (order < 0 || order > 2)
		return -1;
	diffsimp_emulate_order_slot() = order;
	return 0;
#else
	(void)order;
	return -1;
#endif
}

size_t diffsimp_simplifyCuda(
    unsigned int* destination,
    float* positions_out,
    diffsimp_History* history,
    const diffsimp_Mesh* mesh,
    const diffsimp_Config* config)
{
	diffsimp_clear_launch_error();

	if (mesh == nullptr || config == nullptr || destination == nullptr || positions_out == nullptr)
		return 0;
	if (mesh->index_count < 3 || mesh->vertex_count == 0)
		return 0;

	const size_t stride = mesh->vertex_positions_stride;
	const size_t vertex_count = mesh->vertex_count;
	copy_vertex_positions(positions_out, stride, mesh->vertex_positions, stride, vertex_count);

	ForwardWorkspace& ws = get_forward_workspace();
	std::vector<unsigned int>& live = ws.host_live;
	live.assign(mesh->indices, mesh->indices + mesh->index_count);
	remove_degenerate_triangles(&live);

	if (history)
	{
		diffsimp_historyClear(history);
		diffsimp_historyRecordInput(
		    history,
		    mesh->indices,
		    mesh->index_count,
		    mesh->vertex_positions,
		    vertex_count,
		    stride,
		    mesh->vertex_lock,
		    config->eta);
	}

	const size_t K = config->target_vertex_count;
	const bool track_live_verts = (K > 0 || config->target_index_count == 0);
	size_t live_vertices = count_live_vertices(live.data(), live.size(), vertex_count);

	if (budgets_satisfied(live_vertices, live.size(), config))
	{
		retain_locked_faces(&live, mesh->indices, mesh->index_count, mesh->vertex_lock, vertex_count);
		const size_t n = copy_indices(destination, live);
		if (history)
			diffsimp_historyRecordFinal(history, live.data(), live.size());
		return n;
	}

	ws.host_pos_tight.resize(vertex_count * 3);
	if (stride == sizeof(float) * 3)
	{
		std::memcpy(ws.host_pos_tight.data(), positions_out, vertex_count * 3 * sizeof(float));
	}
	else
	{
		for (size_t v = 0; v < vertex_count; ++v)
		{
			const float* src = host_pos(positions_out, stride, (unsigned int)v);
			ws.host_pos_tight[v * 3 + 0] = src[0];
			ws.host_pos_tight[v * 3 + 1] = src[1];
			ws.host_pos_tight[v * 3 + 2] = src[2];
		}
	}

	const size_t tight_pos_bytes = vertex_count * 3 * sizeof(float);
	const size_t tight_stride = sizeof(float) * 3;
	if (!copy_up(&ws.index_buf, live.empty() ? 0 : live.data(), live.size() * sizeof(unsigned int)))
		return 0;
	if (!ws.index_tmp_buf.ensure(live.size() * sizeof(unsigned int)))
		return 0;
	if (!copy_up(&ws.pos_buf, ws.host_pos_tight.data(), tight_pos_bytes))
		return 0;
	if (!ws.quad_buf.ensure(sizeof(diffsimp_Quadric) * vertex_count))
		return 0;

	const unsigned char* lock_ptr = 0;
	if (mesh->vertex_lock)
	{
		if (!copy_up(&ws.lock_buf, mesh->vertex_lock, vertex_count))
			return 0;
		lock_ptr = static_cast<const unsigned char*>(ws.lock_buf.p);
	}

	if (ws.host_deg_cur.size() < vertex_count)
	{
		ws.host_deg_cur.resize(vertex_count, 0u);
		ws.host_deg_stamp.resize(vertex_count, 0u);
	}

	unsigned int faces_now = (unsigned int)(live.size() / 3);
	float tau = config->tau1;

	for (;;)
	{
		if (budgets_satisfied(live_vertices, (size_t)faces_now * 3u, config))
			break;

		if (!ws.face_buf.ensure(sizeof(diffsimp_Quadric) * (faces_now ? faces_now : 1u)))
			return 0;
		if (!ws.slen_buf.ensure(sizeof(float) * (faces_now ? faces_now : 1u)))
			return 0;

		DIFFSIMP_LAUNCH_1D(
		    diffsimp_computeFaceQuadrics,
		    faces_now,
		    static_cast<const unsigned int*>(ws.index_buf.p),
		    static_cast<const float*>(ws.pos_buf.p),
		    tight_stride,
		    faces_now,
		    static_cast<float*>(ws.slen_buf.p),
		    static_cast<diffsimp_Quadric*>(ws.face_buf.p));
		if (!launch_ok())
			return 0;

		ws.host_slen.resize(faces_now);
		if (faces_now && !copy_down(ws.host_slen.data(), &ws.slen_buf, faces_now * sizeof(float)))
			return 0;

		const float mean_area = mean_area_from_slens(ws.host_slen.data(), faces_now);

		DIFFSIMP_LAUNCH_1D(
		    diffsimp_scaleFaceQuadrics,
		    faces_now,
		    static_cast<const unsigned int*>(ws.index_buf.p),
		    static_cast<const float*>(ws.pos_buf.p),
		    tight_stride,
		    faces_now,
		    mean_area,
		    static_cast<diffsimp_Quadric*>(ws.face_buf.p));
		if (!launch_ok())
			return 0;

		if (!build_vertex_faces_gpu(
		        &ws,
		        static_cast<const unsigned int*>(ws.index_buf.p),
		        static_cast<const float*>(ws.slen_buf.p),
		        faces_now,
		        (unsigned int)vertex_count))
			return 0;

		DIFFSIMP_LAUNCH_1D(
		    diffsimp_scatterVertexQuadrics,
		    vertex_count,
		    static_cast<const diffsimp_Quadric*>(ws.face_buf.p),
		    static_cast<const unsigned int*>(ws.adj_buf.p),
		    static_cast<const unsigned int*>(ws.off_buf.p),
		    static_cast<diffsimp_Quadric*>(ws.quad_buf.p),
		    (unsigned int)vertex_count);
		if (!launch_ok())
			return 0;

		if (history)
		{
			if (!history->passes.empty())
			{
				live.resize((size_t)faces_now * 3u);
				if (faces_now && !copy_down(live.data(), &ws.index_buf, live.size() * sizeof(unsigned int)))
					return 0;
				if (!copy_down(ws.host_pos_tight.data(), &ws.pos_buf, tight_pos_bytes))
					return 0;
			}
			diffsimp_historyBeginPass(
			    history,
			    live.data(),
			    (size_t)faces_now * 3u,
			    ws.host_pos_tight.data(),
			    vertex_count,
			    tight_stride,
			    mean_area);
		}

		size_t pass_collapses = 0;
		unsigned int last_edge_count = 0;

		for (;;)
		{
			if (budgets_satisfied(live_vertices, (size_t)faces_now * 3u, config))
				break;

			const unsigned int slots = faces_now * 3u;
			if (slots == 0u)
				break;

			if (!ws.key_buf.ensure(sizeof(unsigned long long) * slots))
				return 0;
			if (!ws.key_sorted_buf.ensure(sizeof(unsigned long long) * slots))
				return 0;
			if (!ws.uniq_buf.ensure(sizeof(unsigned long long) * slots))
				return 0;
			if (!ws.scalar_u32_buf.ensure(sizeof(unsigned int)))
				return 0;

			DIFFSIMP_LAUNCH_1D(
			    diffsimp_enumerateEdges,
			    slots,
			    static_cast<const unsigned int*>(ws.index_buf.p),
			    faces_now,
			    static_cast<unsigned long long*>(ws.key_buf.p),
			    nullptr);
			if (!launch_ok())
				return 0;

			if (!gpu_sort_keys_u64(
			        &ws.cub_temp,
			        static_cast<const unsigned long long*>(ws.key_buf.p),
			        static_cast<unsigned long long*>(ws.key_sorted_buf.p),
			        slots))
				return 0;

			if (!gpu_unique_u64(
			        &ws.cub_temp,
			        static_cast<const unsigned long long*>(ws.key_sorted_buf.p),
			        static_cast<unsigned long long*>(ws.uniq_buf.p),
			        static_cast<unsigned int*>(ws.scalar_u32_buf.p),
			        slots))
				return 0;

			unsigned int edge_count = 0u;
			if (!copy_down(&edge_count, &ws.scalar_u32_buf, sizeof(unsigned int)))
				return 0;
			last_edge_count = edge_count;

			if (edge_count == 0u)
				break;

			if (!ws.edge_buf.ensure(sizeof(diffsimp_DeviceEdge) * edge_count))
				return 0;

			DIFFSIMP_LAUNCH_1D(
			    diffsimp_computeEdgeCost,
			    edge_count,
			    static_cast<const unsigned long long*>(ws.uniq_buf.p),
			    edge_count,
			    static_cast<const float*>(ws.pos_buf.p),
			    tight_stride,
			    static_cast<const diffsimp_Quadric*>(ws.quad_buf.p),
			    lock_ptr,
			    config->kappa,
			    config->eta,
			    config->epsilon_s,
			    static_cast<diffsimp_DeviceEdge*>(ws.edge_buf.p));
			if (!launch_ok())
				return 0;

			if (!build_vertex_faces_gpu(
			        &ws,
			        static_cast<const unsigned int*>(ws.index_buf.p),
			        nullptr,
			        faces_now,
			        (unsigned int)vertex_count))
				return 0;

			if (lock_ptr)
			{
				DIFFSIMP_LAUNCH_1D(
				    diffsimp_markLockedOrphaningEdges,
				    edge_count,
				    static_cast<diffsimp_DeviceEdge*>(ws.edge_buf.p),
				    edge_count,
				    static_cast<const unsigned int*>(ws.index_buf.p),
				    static_cast<const unsigned int*>(ws.off_buf.p),
				    static_cast<const unsigned int*>(ws.adj_buf.p),
				    lock_ptr,
				    (unsigned int)vertex_count);
				if (!launch_ok())
					return 0;
			}

			if (!memset_bytes(&ws.face_key_buf, 0xff, sizeof(unsigned long long) * faces_now))
				return 0;

			DIFFSIMP_LAUNCH_1D(
			    diffsimp_propagateFaceMinCost,
			    edge_count,
			    static_cast<const diffsimp_DeviceEdge*>(ws.edge_buf.p),
			    edge_count,
			    static_cast<const unsigned int*>(ws.off_buf.p),
			    static_cast<const unsigned int*>(ws.adj_buf.p),
			    static_cast<unsigned long long*>(ws.face_key_buf.p));
			if (!launch_ok())
				return 0;

			if (!ws.sel_buf.ensure(edge_count))
				return 0;

			DIFFSIMP_LAUNCH_1D(
			    diffsimp_selectIndependentEdges,
			    edge_count,
			    static_cast<const diffsimp_DeviceEdge*>(ws.edge_buf.p),
			    edge_count,
			    static_cast<const unsigned int*>(ws.off_buf.p),
			    static_cast<const unsigned int*>(ws.adj_buf.p),
			    static_cast<const unsigned long long*>(ws.face_key_buf.p),
			    tau,
			    static_cast<unsigned char*>(ws.sel_buf.p));
			if (!launch_ok())
				return 0;

			if (!ws.picked_key_buf.ensure(sizeof(unsigned long long) * edge_count))
				return 0;
			if (!ws.picked_sorted_buf.ensure(sizeof(unsigned long long) * edge_count))
				return 0;

			DIFFSIMP_LAUNCH_1D(
			    diffsimp_prepareCandidateKeys,
			    edge_count,
			    static_cast<const diffsimp_DeviceEdge*>(ws.edge_buf.p),
			    edge_count,
			    static_cast<unsigned long long*>(ws.key_buf.p));
			if (!launch_ok())
				return 0;

			if (!gpu_flagged_u64(
			        &ws.cub_temp,
			        static_cast<const unsigned long long*>(ws.key_buf.p),
			        static_cast<const unsigned char*>(ws.sel_buf.p),
			        static_cast<unsigned long long*>(ws.picked_key_buf.p),
			        static_cast<unsigned int*>(ws.scalar_u32_buf.p),
			        edge_count))
				return 0;

			unsigned int nsel = 0u;
			if (!copy_down(&nsel, &ws.scalar_u32_buf, sizeof(unsigned int)))
				return 0;
			if (nsel == 0u)
				break;

			size_t max_keep = (size_t)nsel;
			if (config->target_vertex_count > 0 || config->target_index_count == 0)
			{
				const size_t vertex_cap = live_vertices > K ? live_vertices - K : 0;
				max_keep = std::min(max_keep, vertex_cap);
			}
			const size_t cur_index_count = (size_t)faces_now * 3u;
			if (config->target_index_count > 0 && cur_index_count > config->target_index_count)
			{
				const size_t index_cap = (cur_index_count - config->target_index_count + 2) / 3;
				max_keep = std::min(max_keep, index_cap);
			}
			if (max_keep == 0)
				break;

			if (!gpu_sort_keys_u64(
			        &ws.cub_temp,
			        static_cast<const unsigned long long*>(ws.picked_key_buf.p),
			        static_cast<unsigned long long*>(ws.picked_sorted_buf.p),
			        nsel))
				return 0;

			const unsigned int keep_count = (unsigned int)max_keep;
			if (!ws.picked_info_buf.ensure(sizeof(diffsimp_PickedInfo) * keep_count))
				return 0;

			DIFFSIMP_LAUNCH_1D(
			    diffsimp_buildPickedInfo,
			    keep_count,
			    static_cast<const unsigned long long*>(ws.picked_sorted_buf.p),
			    keep_count,
			    static_cast<const diffsimp_DeviceEdge*>(ws.edge_buf.p),
			    static_cast<const unsigned int*>(ws.index_buf.p),
			    static_cast<const float*>(ws.pos_buf.p),
			    static_cast<const unsigned int*>(ws.off_buf.p),
			    static_cast<const unsigned int*>(ws.adj_buf.p),
			    lock_ptr,
			    (unsigned int)vertex_count,
			    config->snap_to_survivor,
			    static_cast<diffsimp_PickedInfo*>(ws.picked_info_buf.p));
			if (!launch_ok())
				return 0;

			ws.host_picked.resize(keep_count);
			if (!copy_down(ws.host_picked.data(), &ws.picked_info_buf, sizeof(diffsimp_PickedInfo) * keep_count))
				return 0;

			bool any_overflow = false;
			for (unsigned int p = 0; p < keep_count; ++p)
			{
				if (ws.host_picked[p].overflow)
				{
					any_overflow = true;
					break;
				}
			}

			std::vector<size_t> fallback_face_count;
			if (any_overflow)
			{
				live.resize((size_t)faces_now * 3u);
				if (faces_now && !copy_down(live.data(), &ws.index_buf, live.size() * sizeof(unsigned int)))
					return 0;
				count_vertex_faces(&fallback_face_count, live.data(), live.size(), vertex_count);
			}

			ws.deg_stamp++;
			if (ws.deg_stamp == 0u)
			{
				std::fill(ws.host_deg_stamp.begin(), ws.host_deg_stamp.end(), 0u);
				ws.deg_stamp = 1u;
			}
			const unsigned int stamp = ws.deg_stamp;

			auto get_deg = [&](unsigned int v, unsigned int gpu_deg) -> unsigned int {
				if (ws.host_deg_stamp[v] != stamp)
				{
					ws.host_deg_stamp[v] = stamp;
					ws.host_deg_cur[v] = gpu_deg;
				}
				return ws.host_deg_cur[v];
			};

			diffsimp_Round* round = 0;
			size_t round_collapses = 0;
			ws.host_writes.clear();
			ws.host_writes.reserve(keep_count);
			bool stop_round = false;
			size_t sim_faces = faces_now;
			size_t sim_live_verts = live_vertices;

			for (unsigned int p = 0; p < keep_count; ++p)
			{
				const diffsimp_PickedInfo& info = ws.host_picked[p];
				const unsigned int i = info.i;
				const unsigned int j = info.j;
				const unsigned int survivor = info.survivor;
				const unsigned int removed = info.removed;

				if (any_overflow && info.overflow)
				{
					if (mesh->vertex_lock &&
					    collapse_would_orphan_locked_host(live, fallback_face_count, i, j, survivor, removed, mesh->vertex_lock, vertex_count))
						continue;
				}
				else if (mesh->vertex_lock)
				{
					const unsigned int ds = get_deg(survivor, info.deg_surv);
					const unsigned int dr = get_deg(removed, info.deg_rem);
					if (is_locked(mesh->vertex_lock, survivor) && ds + dr <= 2u * info.shared_tris)
						continue;
					bool orphan = false;
					for (unsigned int m = 0; m < info.third_n; ++m)
					{
						const unsigned int tv = info.third_v[m];
						if (is_locked(mesh->vertex_lock, tv) && info.third_cnt[m] >= get_deg(tv, info.third_deg[m]))
						{
							orphan = true;
							break;
						}
					}
					if (orphan)
						continue;
				}

				if (history && round == 0)
					round = diffsimp_historyBeginRound(history);

				diffsimp_CollapseWrite w;
				w.i = i;
				w.j = j;
				w.survivor = survivor;
				w.removed = removed;
				w.ve[0] = info.ve[0];
				w.ve[1] = info.ve[1];
				w.ve[2] = info.ve[2];
				ws.host_writes.push_back(w);

				if (round)
				{
					diffsimp_Collapse col = {};
					col.i = i;
					col.j = j;
					col.survivor = survivor;
					col.removed = removed;
					col.placement = info.placement;
					col.clamp = info.clamp;
					col.k_e = info.k_e;
					round->collapses.push_back(col);
				}

				if (any_overflow)
				{
					for (unsigned int& idx : live)
						if (idx == removed)
							idx = survivor;
					remove_degenerate_triangles(&live);
					if (mesh->vertex_lock)
						count_vertex_faces(&fallback_face_count, live.data(), live.size(), vertex_count);
					sim_faces = live.size() / 3u;
					sim_live_verts = count_live_vertices(live.data(), live.size(), vertex_count);
				}
				else
				{
					const unsigned int ds = get_deg(survivor, info.deg_surv);
					const unsigned int dr = get_deg(removed, info.deg_rem);
					const unsigned int new_surv_deg = (ds + dr > 2u * info.shared_tris) ? (ds + dr - 2u * info.shared_tris) : 0u;
					ws.host_deg_stamp[removed] = stamp;
					ws.host_deg_cur[removed] = 0u;
					ws.host_deg_cur[survivor] = new_surv_deg;
					if (sim_live_verts > 0u)
						sim_live_verts--;
					if (new_surv_deg == 0u && sim_live_verts > 0u)
						sim_live_verts--;

					for (unsigned int m = 0; m < info.third_n; ++m)
					{
						const unsigned int tv = info.third_v[m];
						const unsigned int td = get_deg(tv, info.third_deg[m]);
						const unsigned int ntd = td > info.third_cnt[m] ? td - info.third_cnt[m] : 0u;
						ws.host_deg_cur[tv] = ntd;
						if (ntd == 0u && sim_live_verts > 0u)
							sim_live_verts--;
					}
					sim_faces = sim_faces > info.shared_tris ? sim_faces - info.shared_tris : 0u;
				}

				round_collapses++;
				pass_collapses++;

				if (budgets_satisfied(sim_live_verts, sim_faces * 3u, config))
				{
					stop_round = true;
					break;
				}
			}

			if (!ws.host_writes.empty())
			{
				const unsigned int wc = (unsigned int)ws.host_writes.size();
				if (!copy_up(&ws.write_buf, ws.host_writes.data(), sizeof(diffsimp_CollapseWrite) * wc))
					return 0;

				DIFFSIMP_LAUNCH_1D(
				    diffsimp_applyCollapseWrites,
				    wc,
				    static_cast<float*>(ws.pos_buf.p),
				    tight_stride,
				    static_cast<diffsimp_Quadric*>(ws.quad_buf.p),
				    static_cast<const diffsimp_CollapseWrite*>(ws.write_buf.p),
				    wc);
				if (!launch_ok())
					return 0;

				if (!memset_bytes(&ws.remap_buf, 0xff, sizeof(unsigned int) * vertex_count))
					return 0;
				DIFFSIMP_LAUNCH_1D(
				    diffsimp_setRemaps,
				    wc,
				    static_cast<unsigned int*>(ws.remap_buf.p),
				    static_cast<const diffsimp_CollapseWrite*>(ws.write_buf.p),
				    wc);
				if (!launch_ok())
					return 0;

				if (!ws.face_valid_buf.ensure(sizeof(unsigned int) * faces_now))
					return 0;
				if (!ws.face_scan_buf.ensure(sizeof(unsigned int) * faces_now))
					return 0;
				if (!ws.scalar_u32_buf.ensure(sizeof(unsigned int)))
					return 0;
				if (!ws.scalar_u32_b_buf.ensure(sizeof(unsigned int)))
					return 0;

				DIFFSIMP_LAUNCH_1D(
				    diffsimp_remapAndMarkValidFaces,
				    faces_now,
				    static_cast<const unsigned int*>(ws.index_buf.p),
				    static_cast<unsigned int*>(ws.index_tmp_buf.p),
				    faces_now,
				    static_cast<const unsigned int*>(ws.remap_buf.p),
				    (unsigned int)vertex_count,
				    static_cast<unsigned int*>(ws.face_valid_buf.p));
				if (!launch_ok())
					return 0;

				if (!gpu_exclusive_sum_u32(
				        &ws.cub_temp,
				        static_cast<const unsigned int*>(ws.face_valid_buf.p),
				        static_cast<unsigned int*>(ws.face_scan_buf.p),
				        faces_now))
					return 0;

				DIFFSIMP_LAUNCH_1D(
				    diffsimp_scatterValidFaces,
				    faces_now,
				    static_cast<const unsigned int*>(ws.index_tmp_buf.p),
				    static_cast<const unsigned int*>(ws.face_valid_buf.p),
				    static_cast<const unsigned int*>(ws.face_scan_buf.p),
				    faces_now,
				    static_cast<unsigned int*>(ws.index_buf.p),
				    static_cast<unsigned int*>(ws.scalar_u32_buf.p));
				if (!launch_ok())
					return 0;

				unsigned int new_faces = 0u;
				if (!copy_down(&new_faces, &ws.scalar_u32_buf, sizeof(unsigned int)))
					return 0;
				faces_now = new_faces;

				if (track_live_verts)
				{
					if (!memset_bytes(&ws.live_vert_flags_buf, 0, sizeof(unsigned int) * vertex_count))
						return 0;
					if (faces_now > 0u)
					{
						DIFFSIMP_LAUNCH_1D(
						    diffsimp_markLiveVertices,
						    faces_now * 3u,
						    static_cast<const unsigned int*>(ws.index_buf.p),
						    faces_now * 3u,
						    (unsigned int)vertex_count,
						    static_cast<unsigned int*>(ws.live_vert_flags_buf.p));
						if (!launch_ok())
							return 0;
					}
					if (!gpu_reduce_sum_u32(
					        &ws.cub_temp,
					        static_cast<const unsigned int*>(ws.live_vert_flags_buf.p),
					        static_cast<unsigned int*>(ws.scalar_u32_b_buf.p),
					        vertex_count))
						return 0;
					unsigned int new_live_verts = 0u;
					if (!copy_down(&new_live_verts, &ws.scalar_u32_b_buf, sizeof(unsigned int)))
						return 0;
					live_vertices = (size_t)new_live_verts;
				}
				else
				{
					live_vertices = faces_now > 0u ? (sim_live_verts > 0u ? sim_live_verts : 1u) : 0u;
				}
			}

			if (round_collapses == 0)
				break;

			if (stop_round || budgets_satisfied(live_vertices, (size_t)faces_now * 3u, config))
				break;
		}

		if (history)
		{
			live.resize((size_t)faces_now * 3u);
			if (faces_now && !copy_down(live.data(), &ws.index_buf, live.size() * sizeof(unsigned int)))
				return 0;
			diffsimp_historyEndPass(history, live.data(), live.size());
		}

		if (budgets_satisfied(live_vertices, (size_t)faces_now * 3u, config))
			break;

		if (pass_collapses == 0)
		{
			bool any_eligible = false;
			if (last_edge_count > 0u)
			{
				if (!memset_bytes(&ws.scalar_u32_buf, 0, sizeof(unsigned int)))
					return 0;
				DIFFSIMP_LAUNCH_1D(
				    diffsimp_checkAnyEligible,
				    last_edge_count,
				    static_cast<const diffsimp_DeviceEdge*>(ws.edge_buf.p),
				    last_edge_count,
				    static_cast<unsigned int*>(ws.scalar_u32_buf.p));
				if (!launch_ok())
					return 0;
				unsigned int flag = 0u;
				if (!copy_down(&flag, &ws.scalar_u32_buf, sizeof(unsigned int)))
					return 0;
				any_eligible = flag != 0u;
			}
			if (!any_eligible || !std::isfinite(tau))
				break;
		}

		tau *= config->tau_scale;
	}

	live.resize((size_t)faces_now * 3u);
	if (faces_now && !copy_down(live.data(), &ws.index_buf, live.size() * sizeof(unsigned int)))
		return 0;
	if (!copy_down(ws.host_pos_tight.data(), &ws.pos_buf, tight_pos_bytes))
		return 0;
	copy_vertex_positions(positions_out, stride, ws.host_pos_tight.data(), tight_stride, vertex_count);

	if (live.size() < 3)
	{
		live.clear();
		for (size_t t = 0; t + 2 < mesh->index_count; t += 3)
		{
			const unsigned int a = mesh->indices[t];
			const unsigned int b = mesh->indices[t + 1];
			const unsigned int c = mesh->indices[t + 2];
			if (a == b || b == c || c == a)
				continue;
			live.push_back(a);
			live.push_back(b);
			live.push_back(c);
			break;
		}
		retain_locked_faces(&live, mesh->indices, mesh->index_count, mesh->vertex_lock, vertex_count);
		for (size_t k = 0; k < live.size(); ++k)
		{
			const unsigned int v = live[k];
			if (v >= vertex_count)
				continue;
			const float* in = host_pos(mesh->vertex_positions, stride, v);
			float* out = host_pos_mut(positions_out, stride, v);
			std::memcpy(out, in, sizeof(float) * 3);
		}
	}
	else
	{
		retain_locked_faces(&live, mesh->indices, mesh->index_count, mesh->vertex_lock, vertex_count);
	}

	const size_t n = copy_indices(destination, live);
	if (history)
		diffsimp_historyRecordFinal(history, live.data(), live.size());
	return n;
}
