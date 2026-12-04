// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

#include "../history_internal.h"

#include "kernels.cuh"

static_assert(sizeof(diffsimp_Quadric) == sizeof(float) * 10, "quadric is 10 floats");

#define DIFFSIMP_LAUNCH_1D(kernel, count, ...) \
	do \
	{ \
		const unsigned int diffsimp_n_ = (unsigned int)(count); \
		if (diffsimp_n_ > 0u) \
		{ \
			const unsigned int diffsimp_block_ = 128u; \
			const unsigned int diffsimp_grid_ = (diffsimp_n_ + diffsimp_block_ - 1u) / diffsimp_block_; \
			DIFFSIMP_LAUNCH(kernel, diffsimp_grid_, diffsimp_block_, __VA_ARGS__); \
		} \
	} while (0)

namespace
{

struct DevMem
{
	void* p;
	size_t cap;

	DevMem()
		: p(0)
		, cap(0)
	{
	}

	~DevMem()
	{
		reset();
	}

	void reset()
	{
		if (p)
			cudaFree(p);
		p = 0;
		cap = 0;
	}

	bool ensure(size_t bytes)
	{
		if (bytes <= cap && (p || bytes == 0))
			return true;
		reset();
		if (bytes == 0)
			return true;
		cudaError_t err = cudaMalloc(&p, bytes);
		if (err != cudaSuccess || !p)
		{
			p = 0;
			cap = 0;
			std::fprintf(stderr, "diffsimp CUDA alloc: %s\n", cudaGetErrorString(err));
			return false;
		}
		cap = bytes;
		return true;
	}

	DevMem(const DevMem&) = delete;
	DevMem& operator=(const DevMem&) = delete;
};

static bool launch_ok()
{
	const cudaError_t err = diffsimp_launch_status();
	if (err == cudaSuccess)
		return true;
	std::fprintf(stderr, "diffsimp CUDA: %s\n", cudaGetErrorString(err));
	return false;
}

static bool copy_up(DevMem* buf, const void* src, size_t bytes)
{
	if (!buf->ensure(bytes))
		return false;
	if (bytes == 0)
		return true;
	const cudaError_t err = cudaMemcpy(buf->p, src, bytes, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		std::fprintf(stderr, "diffsimp CUDA copy: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
}

static bool copy_down(void* dst, DevMem* buf, size_t bytes)
{
	if (bytes == 0)
		return true;
	const cudaError_t err = cudaMemcpy(dst, buf->p, bytes, cudaMemcpyDeviceToHost);
	if (err != cudaSuccess)
	{
		std::fprintf(stderr, "diffsimp CUDA copy: %s\n", cudaGetErrorString(err));
		return false;
	}
	return true;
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
	std::vector<unsigned int> out;
	out.reserve(indices->size());
	for (size_t t = 0; t + 2 < indices->size(); t += 3)
	{
		const unsigned int a = (*indices)[t + 0];
		const unsigned int b = (*indices)[t + 1];
		const unsigned int c = (*indices)[t + 2];
		if (a == b || b == c || c == a)
			continue;
		out.push_back(a);
		out.push_back(b);
		out.push_back(c);
	}
	*indices = std::move(out);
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

static bool mark_locked_orphaning_edges(
    std::vector<diffsimp_DeviceEdge>* edges,
    const std::vector<unsigned int>& live,
    const unsigned char* vertex_lock,
    size_t vertex_count)
{
	if (!vertex_lock || edges->empty())
		return false;

	std::vector<size_t> face_count;
	count_vertex_faces(&face_count, live.data(), live.size(), vertex_count);

	std::vector<size_t> shared_count(edges->size(), 0);
	std::vector<std::vector<unsigned int>> locked_thirds(edges->size());

	const auto find_edge = [&](unsigned int a, unsigned int b) -> size_t {
		const unsigned int lo = a < b ? a : b;
		const unsigned int hi = a < b ? b : a;
		size_t l = 0;
		size_t r = edges->size();
		while (l < r)
		{
			const size_t mid = l + (r - l) / 2;
			const diffsimp_DeviceEdge& e = (*edges)[mid];
			if (e.i < lo || (e.i == lo && e.j < hi))
				l = mid + 1;
			else
				r = mid;
		}
		if (l < edges->size() && (*edges)[l].i == lo && (*edges)[l].j == hi)
			return l;
		return edges->size();
	};

	for (size_t t = 0; t + 2 < live.size(); t += 3)
	{
		const unsigned int v[3] = {live[t], live[t + 1], live[t + 2]};
		if (v[0] == v[1] || v[1] == v[2] || v[2] == v[0])
			continue;
		for (int e = 0; e < 3; ++e)
		{
			const size_t idx = find_edge(v[e], v[(e + 1) % 3]);
			if (idx >= edges->size())
				continue;
			shared_count[idx]++;
			const unsigned int opp = v[(e + 2) % 3];
			if (opp < vertex_count && is_locked(vertex_lock, opp))
				locked_thirds[idx].push_back(opp);
		}
	}

	bool changed = false;
	for (size_t e = 0; e < edges->size(); ++e)
	{
		diffsimp_DeviceEdge& edge = (*edges)[e];
		if (!edge.eligible)
			continue;
		const bool lock_i = is_locked(vertex_lock, edge.i);
		const bool lock_j = is_locked(vertex_lock, edge.j);
		if (lock_i != lock_j)
		{
			const unsigned int surv = lock_i ? edge.i : edge.j;
			const unsigned int rem = lock_i ? edge.j : edge.i;
			if (face_count[surv] + face_count[rem] <= 2 * shared_count[e])
			{
				edge.eligible = 0;
				changed = true;
				continue;
			}
		}
		std::vector<unsigned int>& thirds = locked_thirds[e];
		if (thirds.empty())
			continue;
		std::sort(thirds.begin(), thirds.end());
		for (size_t m = 0; m < thirds.size();)
		{
			size_t end = m + 1;
			while (end < thirds.size() && thirds[end] == thirds[m])
				end++;
			if (end - m >= face_count[thirds[m]])
			{
				edge.eligible = 0;
				changed = true;
				break;
			}
			m = end;
		}
	}
	return changed;
}

static bool collapse_would_orphan_locked(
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

struct VertFaces
{
	std::vector<unsigned int> offsets;
	std::vector<unsigned int> faces;
};

// slen == NULL keeps every face. A non-NULL slen drops ||s|| = 0, matching the quadric skip.
static void build_vertex_faces(
    VertFaces* out,
    const std::vector<unsigned int>& indices,
    size_t vertex_count,
    const float* slen)
{
	const size_t face_count = indices.size() / 3;
	std::vector<std::pair<unsigned int, unsigned int>> pairs;
	pairs.reserve(face_count * 3);
	for (size_t f = 0; f < face_count; ++f)
	{
		if (slen && slen[f] == 0.f)
			continue;
		for (int c = 0; c < 3; ++c)
		{
			const unsigned int v = indices[f * 3 + c];
			if (v < vertex_count)
				pairs.push_back(std::make_pair(v, (unsigned int)f));
		}
	}
	std::sort(pairs.begin(), pairs.end());
	pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());

	out->offsets.assign(vertex_count + 1, 0);
	for (size_t k = 0; k < pairs.size(); ++k)
		out->offsets[pairs[k].first + 1]++;
	for (size_t v = 1; v <= vertex_count; ++v)
		out->offsets[v] += out->offsets[v - 1];

	out->faces.resize(out->offsets[vertex_count]);
	std::vector<unsigned int> cursor(out->offsets.begin(), out->offsets.end() - 1);
	for (size_t k = 0; k < pairs.size(); ++k)
	{
		const unsigned int v = pairs[k].first;
		out->faces[cursor[v]++] = pairs[k].second;
	}
}

static float mean_area_from_slens(const std::vector<float>& slen)
{
	float area_sum = 0.f;
	size_t valid = 0;
	for (size_t f = 0; f < slen.size(); ++f)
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

static bool edge_trim_less(const diffsimp_DeviceEdge& a, const diffsimp_DeviceEdge& b)
{
	if (a.cost != b.cost)
		return a.cost < b.cost;
	if (a.i != b.i)
		return a.i < b.i;
	return a.j < b.j;
}

static void trim_selection(std::vector<unsigned char>* selected, const std::vector<diffsimp_DeviceEdge>& edges, size_t max_keep)
{
	std::vector<size_t> picked;
	for (size_t e = 0; e < selected->size() && e < edges.size(); ++e)
	{
		if ((*selected)[e])
			picked.push_back(e);
	}
	if (picked.size() <= max_keep)
		return;

	std::sort(picked.begin(), picked.end(), [&](size_t a, size_t b) {
		return edge_trim_less(edges[a], edges[b]);
	});

	for (size_t k = max_keep; k < picked.size(); ++k)
		(*selected)[picked[k]] = 0;
}

static bool remap_live(DevMem* index_buf, std::vector<unsigned int>* live, unsigned int removed, unsigned int survivor)
{
	const size_t bytes = live->size() * sizeof(unsigned int);
	if (!copy_up(index_buf, live->empty() ? 0 : live->data(), bytes))
		return false;
	DIFFSIMP_LAUNCH_1D(diffsimp_remapIndices, live->size(), static_cast<unsigned int*>(index_buf->p), (unsigned int)live->size(), removed, survivor);
	if (!launch_ok())
		return false;
	if (!copy_down(live->empty() ? 0 : live->data(), index_buf, bytes))
		return false;
	return true;
}

} // namespace

__global__ void diffsimp_computeFaceQuadrics(
    const unsigned int* indices,
    const float* positions,
    size_t stride_bytes,
    unsigned int face_count,
    float* slen,
    diffsimp_Quadric* face_q)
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
    const unsigned int* indices,
    const float* positions,
    size_t stride_bytes,
    unsigned int face_count,
    float mean_area,
    diffsimp_Quadric* face_q)
{
	const unsigned int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= face_count)
		return;

	// w = ||s|| / (2 ā), the same expression as diffsimp_faceQuadric.
	// Scaling a quadric stored at weight ||s||/2 would divide after n_i n_j and round differently.
	const float* p0 = diffsimp_load_pos(positions, stride_bytes, indices[f * 3u + 0u]);
	const float* p1 = diffsimp_load_pos(positions, stride_bytes, indices[f * 3u + 1u]);
	const float* p2 = diffsimp_load_pos(positions, stride_bytes, indices[f * 3u + 2u]);
	const diffsimp_FaceGeom g = diffsimp_face_geom(p0, p1, p2);
	const float w = (!g.valid || mean_area == 0.f) ? 0.f : g.slen / (2.f * mean_area);
	diffsimp_quadric_weighted(&face_q[f], &g, w);
}

__global__ void diffsimp_scatterVertexQuadrics(
    const diffsimp_Quadric* face_q,
    const unsigned int* face_ids,
    const unsigned int* offsets,
    diffsimp_Quadric* vertex_q,
    unsigned int vertex_count)
{
	const unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
	if (v >= vertex_count)
		return;

	// Ascending face order is how the CPU adds into one vertex, and it does not
	// depend on which thread runs first. Float atomicAdd would.
	diffsimp_Quadric acc;
	diffsimp_q_zero(&acc);
	for (unsigned int k = offsets[v]; k < offsets[v + 1u]; ++k)
		diffsimp_q_add(&acc, &face_q[face_ids[k]]);
	vertex_q[v] = acc;
}

__global__ void diffsimp_enumerateEdges(
    const unsigned int* indices,
    unsigned int face_count,
    unsigned long long* keys,
    unsigned char* valid)
{
	const unsigned int nslot = face_count * 3u;
	const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= nslot)
		return;

	const unsigned int f = t / 3u;
	const unsigned int e = t - f * 3u;
	const unsigned int a = indices[f * 3u + e];
	const unsigned int b = indices[f * 3u + ((e + 1u) % 3u)];
	if (a == b)
	{
		keys[t] = 0ull;
		valid[t] = 0;
		return;
	}
	const unsigned int mn = a < b ? a : b;
	const unsigned int mx = a < b ? b : a;
	keys[t] = (static_cast<unsigned long long>(mn) << 32) | static_cast<unsigned long long>(mx);
	valid[t] = 1;
}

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
    diffsimp_DeviceEdge* edges)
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

__global__ void diffsimp_propagateFaceMinCost(
    const diffsimp_DeviceEdge* edges,
    unsigned int edge_count,
    const unsigned int* offsets,
    const unsigned int* face_ids,
    unsigned long long* face_key)
{
	const unsigned int e = blockIdx.x * blockDim.x + threadIdx.x;
	if (e >= edge_count || !edges[e].eligible)
		return;

	// High 32 bits order the float cost. Low 32 bits are the edge rank.
	// Edges are sorted by (min, max), so the smaller rank is the CPU tie-break.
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
    const diffsimp_DeviceEdge* edges,
    unsigned int edge_count,
    const unsigned int* offsets,
    const unsigned int* face_ids,
    const unsigned long long* face_key,
    float tau,
    unsigned char* selected)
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
    float* positions,
    size_t stride_bytes,
    diffsimp_Quadric* quadrics,
    const diffsimp_CollapseWrite* writes,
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

	std::vector<unsigned int> live(mesh->indices, mesh->indices + mesh->index_count);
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
	size_t live_vertices = count_live_vertices(live.data(), live.size(), vertex_count);

	if (budgets_satisfied(live_vertices, live.size(), config))
	{
		retain_locked_faces(&live, mesh->indices, mesh->index_count, mesh->vertex_lock, vertex_count);
		const size_t n = copy_indices(destination, live);
		if (history)
			diffsimp_historyRecordFinal(history, live.data(), live.size());
		return n;
	}

	std::vector<diffsimp_Quadric> quadrics(vertex_count);
	float tau = config->tau1;

	DevMem index_buf;
	DevMem pos_buf;
	DevMem quad_buf;
	DevMem face_buf;
	DevMem slen_buf;
	DevMem key_buf;
	DevMem valid_buf;
	DevMem edge_buf;
	DevMem off_buf;
	DevMem adj_buf;
	DevMem face_key_buf;
	DevMem sel_buf;
	DevMem lock_buf;
	DevMem write_buf;

	std::vector<diffsimp_DeviceEdge> edges;

	for (;;)
	{
		if (budgets_satisfied(live_vertices, live.size(), config))
			break;

		const unsigned int face_count = (unsigned int)(live.size() / 3);
		std::vector<float> slen(face_count, 0.f);
		const size_t pos_bytes = vertex_count * stride;

		if (!copy_up(&index_buf, live.empty() ? 0 : live.data(), live.size() * sizeof(unsigned int)))
			return 0;
		if (!copy_up(&pos_buf, positions_out, pos_bytes))
			return 0;
		if (!face_buf.ensure(sizeof(diffsimp_Quadric) * (face_count ? face_count : 1)))
			return 0;
		if (!slen_buf.ensure(sizeof(float) * (face_count ? face_count : 1)))
			return 0;

		DIFFSIMP_LAUNCH_1D(
		    diffsimp_computeFaceQuadrics,
		    face_count,
		    static_cast<const unsigned int*>(index_buf.p),
		    static_cast<const float*>(pos_buf.p),
		    stride,
		    face_count,
		    static_cast<float*>(slen_buf.p),
		    static_cast<diffsimp_Quadric*>(face_buf.p));
		if (!launch_ok())
			return 0;
		if (face_count && !copy_down(slen.data(), &slen_buf, slen.size() * sizeof(float)))
			return 0;

		const float mean_area = mean_area_from_slens(slen);

		DIFFSIMP_LAUNCH_1D(
		    diffsimp_scaleFaceQuadrics,
		    face_count,
		    static_cast<const unsigned int*>(index_buf.p),
		    static_cast<const float*>(pos_buf.p),
		    stride,
		    face_count,
		    mean_area,
		    static_cast<diffsimp_Quadric*>(face_buf.p));
		if (!launch_ok())
			return 0;

		VertFaces scatter_adj;
		build_vertex_faces(&scatter_adj, live, vertex_count, slen.empty() ? 0 : slen.data());
		if (!copy_up(&off_buf, scatter_adj.offsets.data(), scatter_adj.offsets.size() * sizeof(unsigned int)))
			return 0;
		if (!copy_up(&adj_buf, scatter_adj.faces.empty() ? 0 : scatter_adj.faces.data(), scatter_adj.faces.size() * sizeof(unsigned int)))
			return 0;
		if (!quad_buf.ensure(sizeof(diffsimp_Quadric) * vertex_count))
			return 0;

		DIFFSIMP_LAUNCH_1D(
		    diffsimp_scatterVertexQuadrics,
		    vertex_count,
		    static_cast<const diffsimp_Quadric*>(face_buf.p),
		    static_cast<const unsigned int*>(adj_buf.p),
		    static_cast<const unsigned int*>(off_buf.p),
		    static_cast<diffsimp_Quadric*>(quad_buf.p),
		    (unsigned int)vertex_count);
		if (!launch_ok())
			return 0;
		if (!copy_down(quadrics.data(), &quad_buf, quadrics.size() * sizeof(diffsimp_Quadric)))
			return 0;

		if (history)
		{
			diffsimp_historyBeginPass(
			    history,
			    live.data(),
			    live.size(),
			    positions_out,
			    vertex_count,
			    stride,
			    mean_area);
		}

		size_t pass_collapses = 0;
		edges.clear();

		for (;;)
		{
			if (budgets_satisfied(live_vertices, live.size(), config))
				break;

			const unsigned int faces_now = (unsigned int)(live.size() / 3);
			const unsigned int slots = faces_now * 3u;
			if (!copy_up(&index_buf, live.empty() ? 0 : live.data(), live.size() * sizeof(unsigned int)))
				return 0;

			std::vector<unsigned long long> raw_keys(slots);
			std::vector<unsigned char> raw_valid(slots);
			if (!key_buf.ensure(sizeof(unsigned long long) * (slots ? slots : 1)))
				return 0;
			if (!valid_buf.ensure(slots ? slots : 1))
				return 0;

			DIFFSIMP_LAUNCH_1D(
			    diffsimp_enumerateEdges,
			    slots,
			    static_cast<const unsigned int*>(index_buf.p),
			    faces_now,
			    static_cast<unsigned long long*>(key_buf.p),
			    static_cast<unsigned char*>(valid_buf.p));
			if (!launch_ok())
				return 0;
			if (slots && !copy_down(raw_keys.data(), &key_buf, raw_keys.size() * sizeof(unsigned long long)))
				return 0;
			if (slots && !copy_down(raw_valid.data(), &valid_buf, raw_valid.size()))
				return 0;

			std::vector<unsigned long long> uniq;
			uniq.reserve(raw_keys.size());
			for (size_t s = 0; s < raw_keys.size(); ++s)
			{
				if (raw_valid[s])
					uniq.push_back(raw_keys[s]);
			}
			std::sort(uniq.begin(), uniq.end());
			uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

			const unsigned int edge_count = (unsigned int)uniq.size();
			edges.assign(edge_count, diffsimp_DeviceEdge());
			std::vector<unsigned char> selected(edge_count, 0);

			if (edge_count > 0)
			{
				if (!copy_up(&key_buf, uniq.data(), uniq.size() * sizeof(unsigned long long)))
					return 0;
				if (!copy_up(&pos_buf, positions_out, pos_bytes))
					return 0;
				if (!copy_up(&quad_buf, quadrics.data(), quadrics.size() * sizeof(diffsimp_Quadric)))
					return 0;

				const unsigned char* lock_ptr = 0;
				if (mesh->vertex_lock)
				{
					if (!copy_up(&lock_buf, mesh->vertex_lock, vertex_count))
						return 0;
					lock_ptr = static_cast<const unsigned char*>(lock_buf.p);
				}

				if (!edge_buf.ensure(sizeof(diffsimp_DeviceEdge) * edge_count))
					return 0;

				DIFFSIMP_LAUNCH_1D(
				    diffsimp_computeEdgeCost,
				    edge_count,
				    static_cast<const unsigned long long*>(key_buf.p),
				    edge_count,
				    static_cast<const float*>(pos_buf.p),
				    stride,
				    static_cast<const diffsimp_Quadric*>(quad_buf.p),
				    lock_ptr,
				    config->kappa,
				    config->eta,
				    config->epsilon_s,
				    static_cast<diffsimp_DeviceEdge*>(edge_buf.p));
				if (!launch_ok())
					return 0;
				if (!copy_down(edges.data(), &edge_buf, edges.size() * sizeof(diffsimp_DeviceEdge)))
					return 0;

				if (mesh->vertex_lock && mark_locked_orphaning_edges(&edges, live, mesh->vertex_lock, vertex_count))
				{
					if (!copy_up(&edge_buf, edges.data(), edges.size() * sizeof(diffsimp_DeviceEdge)))
						return 0;
				}

				VertFaces adj;
				build_vertex_faces(&adj, live, vertex_count, 0);
				if (!copy_up(&off_buf, adj.offsets.data(), adj.offsets.size() * sizeof(unsigned int)))
					return 0;
				if (!copy_up(&adj_buf, adj.faces.empty() ? 0 : adj.faces.data(), adj.faces.size() * sizeof(unsigned int)))
					return 0;
				if (!face_key_buf.ensure(sizeof(unsigned long long) * (faces_now ? faces_now : 1)))
					return 0;
				if (faces_now)
				{
					const cudaError_t err = cudaMemset(face_key_buf.p, 0xff, sizeof(unsigned long long) * faces_now);
					if (err != cudaSuccess)
					{
						std::fprintf(stderr, "diffsimp CUDA memset: %s\n", cudaGetErrorString(err));
						return 0;
					}
				}

				DIFFSIMP_LAUNCH_1D(
				    diffsimp_propagateFaceMinCost,
				    edge_count,
				    static_cast<const diffsimp_DeviceEdge*>(edge_buf.p),
				    edge_count,
				    static_cast<const unsigned int*>(off_buf.p),
				    static_cast<const unsigned int*>(adj_buf.p),
				    static_cast<unsigned long long*>(face_key_buf.p));
				if (!launch_ok())
					return 0;

				if (!sel_buf.ensure(edge_count))
					return 0;
				DIFFSIMP_LAUNCH_1D(
				    diffsimp_selectIndependentEdges,
				    edge_count,
				    static_cast<const diffsimp_DeviceEdge*>(edge_buf.p),
				    edge_count,
				    static_cast<const unsigned int*>(off_buf.p),
				    static_cast<const unsigned int*>(adj_buf.p),
				    static_cast<const unsigned long long*>(face_key_buf.p),
				    tau,
				    static_cast<unsigned char*>(sel_buf.p));
				if (!launch_ok())
					return 0;
				if (!copy_down(selected.data(), &sel_buf, selected.size()))
					return 0;
			}

			size_t nsel = 0;
			for (unsigned char s : selected)
				nsel += s ? 1 : 0;
			if (nsel == 0)
				break;

			size_t max_keep = nsel;
			if (config->target_vertex_count > 0 || config->target_index_count == 0)
			{
				const size_t vertex_cap = live_vertices > K ? live_vertices - K : 0;
				max_keep = std::min(max_keep, vertex_cap);
			}
			if (config->target_index_count > 0 && live.size() > config->target_index_count)
			{
				const size_t index_cap = (live.size() - config->target_index_count + 2) / 3;
				max_keep = std::min(max_keep, index_cap);
			}

			if (max_keep == 0)
				break;

			trim_selection(&selected, edges, max_keep);

			std::vector<size_t> picked;
			picked.reserve(max_keep);
			for (size_t e = 0; e < edges.size(); ++e)
			{
				if (selected[e])
					picked.push_back(e);
			}
			if (picked.empty())
				break;

			std::sort(picked.begin(), picked.end(), [&](size_t a, size_t b) {
				return edge_trim_less(edges[a], edges[b]);
			});

			std::vector<size_t> vert_face_count;
			if (mesh->vertex_lock)
				count_vertex_faces(&vert_face_count, live.data(), live.size(), vertex_count);

			diffsimp_Round* round = 0;
			size_t round_collapses = 0;
			std::vector<diffsimp_CollapseWrite> writes;
			std::vector<unsigned char> seen(vertex_count, 0);
			bool stop_round = false;

			for (size_t p = 0; p < picked.size(); ++p)
			{
				const size_t e = picked[p];
				const diffsimp_DeviceEdge& edge = edges[e];
				const unsigned int i = edge.i;
				const unsigned int j = edge.j;
				const bool lock_i = is_locked(mesh->vertex_lock, i);
				const bool lock_j = is_locked(mesh->vertex_lock, j);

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

				if (mesh->vertex_lock &&
				    collapse_would_orphan_locked(live, vert_face_count, i, j, survivor, removed, mesh->vertex_lock, vertex_count))
					continue;

				if (history && round == 0)
					round = diffsimp_historyBeginRound(history);

				if ((i < vertex_count && seen[i]) || (j < vertex_count && seen[j]))
					std::fprintf(stderr, "diffsimp CUDA: overlapping collapse %u %u\n", i, j);
				if (i < vertex_count)
					seen[i] = 1;
				if (j < vertex_count)
					seen[j] = 1;

				const float* pre = host_pos(positions_out, stride, survivor);
				unsigned char rec_placement = edge.placement;
				unsigned char rec_clamp = edge.clamp;
				unsigned char rec_ke = edge.k_e;
				float ve0, ve1, ve2;
				if (config->snap_to_survivor)
				{
					ve0 = pre[0];
					ve1 = pre[1];
					ve2 = pre[2];
					rec_placement = diffsimp_Placement_EdgeSegment;
					rec_clamp = (survivor == i) ? diffsimp_SegmentClamp_Start : diffsimp_SegmentClamp_End;
					rec_ke = 0;
				}
				else
				{
					ve0 = edge.ve[0];
					ve1 = edge.ve[1];
					ve2 = edge.ve[2];
				}

				diffsimp_CollapseWrite w;
				w.i = i;
				w.j = j;
				w.survivor = survivor;
				w.removed = removed;
				w.ve[0] = ve0;
				w.ve[1] = ve1;
				w.ve[2] = ve2;
				writes.push_back(w);

				if (!remap_live(&index_buf, &live, removed, survivor))
					return 0;
				remove_degenerate_triangles(&live);
				if (mesh->vertex_lock)
					count_vertex_faces(&vert_face_count, live.data(), live.size(), vertex_count);

				if (round)
				{
					diffsimp_Collapse col = {};
					col.i = i;
					col.j = j;
					col.survivor = survivor;
					col.removed = removed;
					col.placement = rec_placement;
					col.clamp = rec_clamp;
					col.k_e = rec_ke;
					round->collapses.push_back(col);
				}

				round_collapses++;
				pass_collapses++;
				live_vertices = count_live_vertices(live.data(), live.size(), vertex_count);

				if (budgets_satisfied(live_vertices, live.size(), config))
				{
					stop_round = true;
					break;
				}
			}

			if (!writes.empty())
			{
				if (!copy_up(&pos_buf, positions_out, pos_bytes))
					return 0;
				if (!copy_up(&quad_buf, quadrics.data(), quadrics.size() * sizeof(diffsimp_Quadric)))
					return 0;
				if (!copy_up(&write_buf, writes.data(), writes.size() * sizeof(diffsimp_CollapseWrite)))
					return 0;

				DIFFSIMP_LAUNCH_1D(
				    diffsimp_applyCollapseWrites,
				    writes.size(),
				    static_cast<float*>(pos_buf.p),
				    stride,
				    static_cast<diffsimp_Quadric*>(quad_buf.p),
				    static_cast<const diffsimp_CollapseWrite*>(write_buf.p),
				    (unsigned int)writes.size());
				if (!launch_ok())
					return 0;
				if (!copy_down(positions_out, &pos_buf, pos_bytes))
					return 0;
				if (!copy_down(quadrics.data(), &quad_buf, quadrics.size() * sizeof(diffsimp_Quadric)))
					return 0;
			}

			if (round_collapses == 0)
				break;

			if (stop_round || budgets_satisfied(live_vertices, live.size(), config))
				break;
		}

		if (history)
			diffsimp_historyEndPass(history, live.data(), live.size());

		if (budgets_satisfied(live_vertices, live.size(), config))
			break;

		if (pass_collapses == 0)
		{
			bool any_eligible = false;
			for (size_t e = 0; e < edges.size(); ++e)
			{
				if (edges[e].eligible)
				{
					any_eligible = true;
					break;
				}
			}
			if (!any_eligible || !std::isfinite(tau))
				break;
		}

		tau *= config->tau_scale;
	}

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
