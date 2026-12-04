// SPDX-License-Identifier: MIT

#include "diffsimp.h"
#include "forward.h"
#include "history_internal.h"
#include "placement.h"
#include "quadric.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

namespace
{

static const float* vertexPos(const float* positions, size_t stride_bytes, unsigned int index)
{
	return reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(positions) + stride_bytes * index);
}

static bool isLocked(const unsigned char* vertex_lock, unsigned int v)
{
	return vertex_lock && (vertex_lock[v] & 1);
}

static float dot3(const float* a, const float* b)
{
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static float quadricErrorAt(const diffsimp_Quadric& Qe, const float v[3])
{
	float A[9], b[3], c;
	diffsimp_quadricBlocks(&Qe, A, b, &c);
	const float Av0 = A[0] * v[0] + A[1] * v[1] + A[2] * v[2];
	const float Av1 = A[3] * v[0] + A[4] * v[1] + A[5] * v[2];
	const float Av2 = A[6] * v[0] + A[7] * v[1] + A[8] * v[2];
	const float vAv = v[0] * Av0 + v[1] * Av1 + v[2] * Av2;
	const float err = vAv + 2.f * dot3(b, v) + c;
	return err < 0.f ? 0.f : (err == 0.f ? 0.f : err);
}

#ifndef NDEBUG
static void debugAssertLockedPreserved(
    const unsigned char* vertex_lock,
    const std::vector<unsigned char>& initial_live_locked,
    const float* input_positions,
    const float* output_positions,
    size_t stride_bytes,
    const std::vector<unsigned int>& live,
    size_t vertex_count)
{
	if (!vertex_lock)
		return;

	std::vector<unsigned char> still_live(vertex_count, 0);
	for (size_t t = 0; t + 2 < live.size(); t += 3)
	{
		const unsigned int a = live[t + 0];
		const unsigned int b = live[t + 1];
		const unsigned int c = live[t + 2];
		assert(a != b && b != c && c != a && "degenerate triangle in live buffer");
		if (a < vertex_count)
			still_live[a] = 1;
		if (b < vertex_count)
			still_live[b] = 1;
		if (c < vertex_count)
			still_live[c] = 1;
	}

	for (size_t v = 0; v < vertex_count; ++v)
	{
		if (!isLocked(vertex_lock, (unsigned int)v))
			continue;
		if (!live.empty() && v < initial_live_locked.size() && initial_live_locked[v])
			assert(still_live[v] && "locked vertex was removed from the mesh");
		const float* in = vertexPos(input_positions, stride_bytes, (unsigned int)v);
		const float* out = vertexPos(output_positions, stride_bytes, (unsigned int)v);
		for (int k = 0; k < 3; ++k)
			assert(std::fabs(in[k] - out[k]) <= 1e-5f);
	}
}
#endif

static std::pair<unsigned int, unsigned int> undirectedKey(unsigned int a, unsigned int b)
{
	if (a < b)
		return {a, b};
	return {b, a};
}

static bool lexEdgeLess(unsigned int ai, unsigned int aj, unsigned int bi, unsigned int bj)
{
	if (ai != bi)
		return ai < bi;
	return aj < bj;
}

struct FaceCandidate
{
	float cost = 1e30f;
	size_t edge = SIZE_MAX;
	unsigned int i = 0;
	unsigned int j = 0;
};

static bool betterEdgeCandidate(float cost_a, unsigned int ia, unsigned int ja, float cost_b, unsigned int ib, unsigned int jb)
{
	if (cost_a < cost_b)
		return true;
	if (cost_b < cost_a)
		return false;
	return lexEdgeLess(ia, ja, ib, jb);
}

static float* vertexPosMut(float* positions, size_t stride_bytes, unsigned int index)
{
	return reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(positions) + stride_bytes * index);
}

static void copyVertexPositions(float* dst, size_t dst_stride, const float* src, size_t src_stride, size_t vertex_count)
{
	for (size_t v = 0; v < vertex_count; ++v)
	{
		const float* in = vertexPos(src, src_stride, (unsigned int)v);
		float* out = vertexPosMut(dst, dst_stride, (unsigned int)v);
		std::memcpy(out, in, sizeof(float) * 3);
	}
}

static size_t countLiveVertices(const unsigned int* indices, size_t index_count, size_t vertex_count)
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

static bool triangleContains(unsigned int a, unsigned int b, unsigned int c, unsigned int v)
{
	return a == v || b == v || c == v;
}

static void removeDegenerateTriangles(std::vector<unsigned int>* indices)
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

static void countVertexFaces(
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

static bool collapseWouldOrphanLocked(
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
		if (k < vertex_count && isLocked(vertex_lock, k))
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
						extra_thirds.push_back({k, 1});
				}
			}
		}
	}

	if (survivor < vertex_count && isLocked(vertex_lock, survivor))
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
	for (const auto& kv : extra_thirds)
	{
		if (kv.second >= face_count[kv.first])
			return true;
	}
	return false;
}

// After a short-mesh replacement, put back a non-degenerate face for every locked
// vertex that had a non-degenerate face in the input mesh.
static void retainLockedFaces(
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
		if (!isLocked(vertex_lock, (unsigned int)v) || !present[v] || covered[v])
			continue;
		for (size_t t = 0; t + 2 < index_count; t += 3)
		{
			const unsigned int a = indices[t];
			const unsigned int b = indices[t + 1];
			const unsigned int c = indices[t + 2];
			if (a == b || b == c || c == a)
				continue;
			if (!triangleContains(a, b, c, (unsigned int)v))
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

static void replaceVertexInIndices(std::vector<unsigned int>* indices, unsigned int removed, unsigned int survivor)
{
	for (size_t i = 0; i < indices->size(); ++i)
	{
		if ((*indices)[i] == removed)
			(*indices)[i] = survivor;
	}
}

static bool budgetsSatisfied(
    size_t live_vertices,
    size_t index_count,
    const diffsimp_Config* config)
{
	if (live_vertices == 0 || index_count == 0)
		return true;
	if (config->target_index_count == 0)
		return live_vertices <= config->target_vertex_count;
	if (config->target_vertex_count == 0)
		return index_count <= config->target_index_count;
	return live_vertices <= config->target_vertex_count || index_count <= config->target_index_count;
}

static size_t copyIndicesToDestination(unsigned int* destination, const std::vector<unsigned int>& live)
{
	if (live.empty())
		return 0;
	std::memcpy(destination, live.data(), live.size() * sizeof(unsigned int));
	return live.size();
}

} // namespace

void diffsimp_buildEdges(
    std::vector<diffsimp_Edge>* edges,
    const unsigned int* indices,
    size_t index_count,
    const float* positions,
    size_t stride_bytes,
    const diffsimp_Quadric* vertex_quadrics,
    const unsigned char* vertex_lock,
    const diffsimp_Config* config)
{
	edges->clear();
	if (index_count < 3)
		return;

	std::map<std::pair<unsigned int, unsigned int>, size_t> edge_index;
	unsigned int max_vertex = 0;

	for (size_t t = 0; t + 2 < index_count; t += 3)
	{
		const unsigned int v[3] = {indices[t], indices[t + 1], indices[t + 2]};
		if (v[0] == v[1] || v[1] == v[2] || v[2] == v[0])
			continue;
		for (int e = 0; e < 3; ++e)
		{
			if (v[e] > max_vertex)
				max_vertex = v[e];
			const unsigned int a = v[e];
			const unsigned int b = v[(e + 1) % 3];
			edge_index[undirectedKey(a, b)] = 0;
		}
	}

	edges->reserve(edge_index.size());
	for (auto& entry : edge_index)
	{
		entry.second = edges->size();
		const unsigned int i = entry.first.first;
		const unsigned int j = entry.first.second;

		diffsimp_Edge edge = {};
		edge.i = i;
		edge.j = j;

		const bool lock_i = isLocked(vertex_lock, i);
		const bool lock_j = isLocked(vertex_lock, j);
		edge.eligible = !(lock_i && lock_j);

		const float* vi = vertexPos(positions, stride_bytes, i);
		const float* vj = vertexPos(positions, stride_bytes, j);
		edge.place = diffsimp_placeEdge(vi, vj, &vertex_quadrics[i], &vertex_quadrics[j], config);

		if (edge.eligible && lock_i != lock_j)
		{
			edge.place.placement = diffsimp_Placement_EdgeSegment;
			if (lock_i)
			{
				std::memcpy(edge.place.ve, vi, sizeof(edge.place.ve));
				edge.place.clamp = diffsimp_SegmentClamp_Start;
			}
			else
			{
				std::memcpy(edge.place.ve, vj, sizeof(edge.place.ve));
				edge.place.clamp = diffsimp_SegmentClamp_End;
			}
			diffsimp_Quadric Qe = vertex_quadrics[i];
			diffsimp_quadricAdd(&Qe, &vertex_quadrics[j]);
			edge.place.cost = quadricErrorAt(Qe, edge.place.ve);
		}

		edges->push_back(edge);
	}

	if (vertex_lock && !edges->empty())
	{
		const size_t vc = static_cast<size_t>(max_vertex) + 1;
		std::vector<size_t> face_count;
		countVertexFaces(&face_count, indices, index_count, vc);

		std::vector<size_t> shared_count(edges->size(), 0);
		std::vector<std::vector<unsigned int>> locked_thirds(edges->size());

		for (size_t t = 0; t + 2 < index_count; t += 3)
		{
			const unsigned int v[3] = {indices[t], indices[t + 1], indices[t + 2]};
			if (v[0] == v[1] || v[1] == v[2] || v[2] == v[0])
				continue;
			for (int e = 0; e < 3; ++e)
			{
				const unsigned int a = v[e];
				const unsigned int b = v[(e + 1) % 3];
				const unsigned int opp = v[(e + 2) % 3];
				const auto it = edge_index.find(undirectedKey(a, b));
				if (it == edge_index.end())
					continue;
				const size_t idx = it->second;
				shared_count[idx]++;
				if (isLocked(vertex_lock, opp))
					locked_thirds[idx].push_back(opp);
			}
		}

		for (size_t e = 0; e < edges->size(); ++e)
		{
			diffsimp_Edge& edge = (*edges)[e];
			if (!edge.eligible)
				continue;
			const bool lock_i = isLocked(vertex_lock, edge.i);
			const bool lock_j = isLocked(vertex_lock, edge.j);
			if (lock_i != lock_j)
			{
				const unsigned int surv = lock_i ? edge.i : edge.j;
				const unsigned int rem = lock_i ? edge.j : edge.i;
				if (face_count[surv] + face_count[rem] <= 2 * shared_count[e])
				{
					edge.eligible = false;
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
					edge.eligible = false;
					break;
				}
				m = end;
			}
		}
	}
}

void diffsimp_selectIndependent(
    std::vector<unsigned char>* selected,
    const std::vector<diffsimp_Edge>& edges,
    const unsigned int* indices,
    size_t index_count,
    float tau)
{
	const size_t face_count = index_count / 3;
	selected->assign(edges.size(), 0);
	if (face_count == 0 || edges.empty())
		return;

	std::vector<std::vector<size_t>> edge_faces(edges.size());

	unsigned int max_vertex = 0;
	for (size_t f = 0; f < face_count; ++f)
	{
		for (int k = 0; k < 3; ++k)
			max_vertex = std::max(max_vertex, indices[f * 3 + k]);
	}

	std::vector<std::vector<size_t>> vertex_faces(max_vertex + 1);
	for (size_t f = 0; f < face_count; ++f)
	{
		for (int k = 0; k < 3; ++k)
			vertex_faces[indices[f * 3 + k]].push_back(f);
	}

	// N1(e) = N1(vi) ∪ N1(vj): all faces incident to either endpoint (Sec. 3.2).
	for (size_t e = 0; e < edges.size(); ++e)
	{
		const unsigned int i = edges[e].i;
		const unsigned int j = edges[e].j;
		std::vector<size_t> faces;
		faces.reserve(vertex_faces[i].size() + vertex_faces[j].size());
		for (size_t f : vertex_faces[i])
			faces.push_back(f);
		for (size_t f : vertex_faces[j])
			faces.push_back(f);
		std::sort(faces.begin(), faces.end());
		faces.erase(std::unique(faces.begin(), faces.end()), faces.end());
		edge_faces[e] = std::move(faces);
	}

	std::vector<FaceCandidate> face_best(face_count);

	for (size_t e = 0; e < edges.size(); ++e)
	{
		if (!edges[e].eligible)
			continue;

		const float cost = edges[e].place.cost;
		const unsigned int i = edges[e].i;
		const unsigned int j = edges[e].j;

		for (size_t f : edge_faces[e])
		{
			FaceCandidate& best = face_best[f];
			if (best.edge == SIZE_MAX ||
			    betterEdgeCandidate(cost, i, j, best.cost, best.i, best.j))
			{
				best.cost = cost;
				best.edge = e;
				best.i = i;
				best.j = j;
			}
		}
	}

	for (size_t e = 0; e < edges.size(); ++e)
	{
		if (!edges[e].eligible || edges[e].place.cost > tau)
			continue;

		bool wins_all = true;
		for (size_t f : edge_faces[e])
		{
			if (face_best[f].edge != e)
			{
				wins_all = false;
				break;
			}
		}
		if (wins_all && !edge_faces[e].empty())
			(*selected)[e] = 1;
	}
}

void diffsimp_trimSelection(
    std::vector<unsigned char>* selected,
    const std::vector<diffsimp_Edge>& edges,
    size_t max_keep)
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
		const float ca = edges[a].place.cost;
		const float cb = edges[b].place.cost;
		if (ca != cb)
			return ca < cb;
		if (edges[a].i != edges[b].i)
			return edges[a].i < edges[b].i;
		return edges[a].j < edges[b].j;
	});

	for (size_t k = max_keep; k < picked.size(); ++k)
		(*selected)[picked[k]] = 0;
}

size_t diffsimp_simplify(
	unsigned int* destination,
	float* positions_out,
	diffsimp_History* history,
	const diffsimp_Mesh* mesh,
	const diffsimp_Config* config)
{
	if (mesh == nullptr || config == nullptr || destination == nullptr || positions_out == nullptr)
		return 0;
	if (mesh->index_count < 3 || mesh->vertex_count == 0)
		return 0;

	const size_t stride = mesh->vertex_positions_stride;
	copyVertexPositions(positions_out, stride, mesh->vertex_positions, stride, mesh->vertex_count);

	std::vector<unsigned int> live(mesh->indices, mesh->indices + mesh->index_count);
	removeDegenerateTriangles(&live);

#ifndef NDEBUG
	std::vector<unsigned char> initial_live_locked(mesh->vertex_count, 0);
	if (mesh->vertex_lock)
	{
		for (unsigned int idx : live)
		{
			if (idx < mesh->vertex_count && isLocked(mesh->vertex_lock, idx))
				initial_live_locked[idx] = 1;
		}
	}
#endif

	if (history)
	{
		diffsimp_historyClear(history);
		diffsimp_historyRecordInput(
		    history,
		    mesh->indices,
		    mesh->index_count,
		    mesh->vertex_positions,
		    mesh->vertex_count,
		    stride,
		    mesh->vertex_lock,
		    config->eta);
	}

	const size_t K = config->target_vertex_count;
	size_t live_vertices = countLiveVertices(live.data(), live.size(), mesh->vertex_count);

	if (budgetsSatisfied(live_vertices, live.size(), config))
	{
		retainLockedFaces(&live, mesh->indices, mesh->index_count, mesh->vertex_lock, mesh->vertex_count);
		const size_t n = copyIndicesToDestination(destination, live);
		if (history)
			diffsimp_historyRecordFinal(history, live.data(), live.size());
		return n;
	}

	std::vector<diffsimp_Quadric> vertex_quadrics(mesh->vertex_count);
	float tau = config->tau1;

	for (;;)
	{
		if (budgetsSatisfied(live_vertices, live.size(), config))
			break;

		for (diffsimp_Quadric& q : vertex_quadrics)
			diffsimp_quadricZero(&q);

		const float mean_area = diffsimp_computeQuadrics(
		    vertex_quadrics.data(),
		    live.data(),
		    live.size(),
		    positions_out,
		    mesh->vertex_count,
		    stride);

		if (history)
		{
			diffsimp_historyBeginPass(
			    history,
			    live.data(),
			    live.size(),
			    positions_out,
			    mesh->vertex_count,
			    stride,
			    mean_area);
		}

		size_t pass_collapses = 0;

		for (;;)
		{
			if (budgetsSatisfied(live_vertices, live.size(), config))
				break;

			std::vector<diffsimp_Edge> edges;
			diffsimp_buildEdges(
			    &edges,
			    live.data(),
			    live.size(),
			    positions_out,
			    stride,
			    vertex_quadrics.data(),
			    mesh->vertex_lock,
			    config);

			std::vector<unsigned char> selected;
			diffsimp_selectIndependent(&selected, edges, live.data(), live.size(), tau);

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
				// Upper bound: each collapse removes at least 1 triangle (interior collapses
				// remove 2), so we apply picked edges in cost order and stop once satisfied.
				const size_t index_cap = (live.size() - config->target_index_count + 2) / 3;
				max_keep = std::min(max_keep, index_cap);
			}

			if (max_keep == 0)
				break;

			diffsimp_trimSelection(&selected, edges, max_keep);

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
				const float ca = edges[a].place.cost;
				const float cb = edges[b].place.cost;
				if (ca != cb)
					return ca < cb;
				return lexEdgeLess(edges[a].i, edges[a].j, edges[b].i, edges[b].j);
			});

			std::vector<size_t> face_count;
			if (mesh->vertex_lock)
				countVertexFaces(&face_count, live.data(), live.size(), mesh->vertex_count);

			diffsimp_Round* round = nullptr;
			size_t round_collapses = 0;

			for (size_t p = 0; p < picked.size(); ++p)
			{
				const size_t e = picked[p];
				const diffsimp_Edge& edge = edges[e];
				const unsigned int i = edge.i;
				const unsigned int j = edge.j;
				const bool lock_i = isLocked(mesh->vertex_lock, i);
				const bool lock_j = isLocked(mesh->vertex_lock, j);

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
				    collapseWouldOrphanLocked(live, face_count, i, j, survivor, removed, mesh->vertex_lock, mesh->vertex_count))
					continue;

				if (history && round == nullptr)
					round = diffsimp_historyBeginRound(history);

				const float* pre_collapse = vertexPos(positions_out, stride, survivor);
				const float pre[3] = {pre_collapse[0], pre_collapse[1], pre_collapse[2]};
				unsigned char rec_placement = edge.place.placement;
				unsigned char rec_clamp = edge.place.clamp;
				unsigned char rec_ke = edge.place.k_e;

				float* surv_pos = vertexPosMut(positions_out, stride, survivor);
				if (config->snap_to_survivor)
				{
					// Subset mode: keep the survivor where it already is. Record an
					// endpoint clamp so backward uses eq. S12 instead of the paper point.
					surv_pos[0] = pre[0];
					surv_pos[1] = pre[1];
					surv_pos[2] = pre[2];
					rec_placement = diffsimp_Placement_EdgeSegment;
					rec_clamp = (survivor == i) ? diffsimp_SegmentClamp_Start : diffsimp_SegmentClamp_End;
					rec_ke = 0;
				}
				else
					std::memcpy(surv_pos, edge.place.ve, sizeof(float) * 3);

				replaceVertexInIndices(&live, removed, survivor);
				removeDegenerateTriangles(&live);
				if (mesh->vertex_lock)
					countVertexFaces(&face_count, live.data(), live.size(), mesh->vertex_count);

				diffsimp_Quadric Qe = vertex_quadrics[i];
				diffsimp_quadricAdd(&Qe, &vertex_quadrics[j]);
				vertex_quadrics[survivor] = Qe;
				diffsimp_quadricZero(&vertex_quadrics[removed]);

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
				live_vertices = countLiveVertices(live.data(), live.size(), mesh->vertex_count);

#ifndef NDEBUG
				debugAssertLockedPreserved(
				    mesh->vertex_lock,
				    initial_live_locked,
				    mesh->vertex_positions,
				    positions_out,
				    stride,
				    live,
				    mesh->vertex_count);
#endif

				if (budgetsSatisfied(live_vertices, live.size(), config))
					break;
			}

			if (round_collapses == 0)
				break;

			if (budgetsSatisfied(live_vertices, live.size(), config))
				break;
		}

		if (history)
			diffsimp_historyEndPass(history, live.data(), live.size());

		if (budgetsSatisfied(live_vertices, live.size(), config))
			break;

		if (pass_collapses == 0)
		{
			std::vector<diffsimp_Edge> probe;
			diffsimp_buildEdges(
			    &probe,
			    live.data(),
			    live.size(),
			    positions_out,
			    stride,
			    vertex_quadrics.data(),
			    mesh->vertex_lock,
			    config);
			bool any_eligible = false;
			for (const diffsimp_Edge& edge : probe)
			{
				if (edge.eligible)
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
		// Degenerate guard: keep the first non-degenerate input triangle plus any
		// locked vertex not covered by it, restoring positions for the referenced vertices.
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
		retainLockedFaces(&live, mesh->indices, mesh->index_count, mesh->vertex_lock, mesh->vertex_count);
		for (unsigned int v : live)
		{
			if (v >= mesh->vertex_count)
				continue;
			const float* in = vertexPos(mesh->vertex_positions, stride, v);
			float* out = vertexPosMut(positions_out, stride, v);
			std::memcpy(out, in, sizeof(float) * 3);
		}
	}
	else
	{
		retainLockedFaces(&live, mesh->indices, mesh->index_count, mesh->vertex_lock, mesh->vertex_count);
	}

#ifndef NDEBUG
	debugAssertLockedPreserved(
	    mesh->vertex_lock,
	    initial_live_locked,
	    mesh->vertex_positions,
	    positions_out,
	    stride,
	    live,
	    mesh->vertex_count);
#endif

	const size_t n = copyIndicesToDestination(destination, live);
	if (history)
		diffsimp_historyRecordFinal(history, live.data(), live.size());
	return n;
}

void diffsimp_replayPasses(
    float* positions_out,
    size_t stride_bytes_out,
    std::vector<diffsimp_PassReplay>* pass_replay,
    const float* positions_in,
    size_t stride_bytes_in,
    size_t vertex_count,
    float eta,
    const std::vector<diffsimp_Pass>& passes)
{
	if (pass_replay)
		pass_replay->clear();
	if (positions_out == nullptr || positions_in == nullptr || vertex_count == 0)
		return;

	const size_t n = vertex_count;
	std::vector<float> pos(n * 3);
	for (size_t v = 0; v < n; ++v)
	{
		const float* in = vertexPos(positions_in, stride_bytes_in, (unsigned int)v);
		pos[3 * v + 0] = in[0];
		pos[3 * v + 1] = in[1];
		pos[3 * v + 2] = in[2];
	}

	diffsimp_Config config = diffsimp_defaultConfig(0);
	config.eta = eta;
	std::vector<diffsimp_Quadric> quadrics(n);

	for (const diffsimp_Pass& pass : passes)
	{
		diffsimp_PassReplay prec;
		if (pass_replay)
			prec.input_positions = pos;

		diffsimp_accumulateQuadrics(
		    quadrics.data(),
		    pass.input_indices.data(),
		    pass.input_indices.size(),
		    pos.data(),
		    n,
		    sizeof(float) * 3,
		    pass.mean_area);

		for (const diffsimp_Round& round : pass.rounds)
		{
			diffsimp_RoundReplay rrep;
			rrep.collapses.reserve(round.collapses.size());
			for (const diffsimp_Collapse& col : round.collapses)
			{
				diffsimp_CollapseReplay cr = {};
				for (int k = 0; k < 3; ++k)
				{
					cr.vi[k] = pos[3 * col.i + k];
					cr.vj[k] = pos[3 * col.j + k];
				}
				cr.Qi = quadrics[col.i];
				cr.Qj = quadrics[col.j];
				diffsimp_placeEdgeApply(
				    cr.ve,
				    cr.vi,
				    cr.vj,
				    &cr.Qi,
				    &cr.Qj,
				    col.placement,
				    col.clamp,
				    col.k_e,
				    &config);
				rrep.collapses.push_back(cr);
			}

			// Round collapses are simultaneous: endpoints are disjoint, so each
			// update reads the round-start quadrics captured above.
			for (size_t c = 0; c < round.collapses.size(); ++c)
			{
				const diffsimp_Collapse& col = round.collapses[c];
				const diffsimp_CollapseReplay& cr = rrep.collapses[c];
				for (int k = 0; k < 3; ++k)
					pos[3 * col.survivor + k] = cr.ve[k];

				diffsimp_Quadric Qe = cr.Qi;
				diffsimp_quadricAdd(&Qe, &cr.Qj);
				quadrics[col.survivor] = Qe;
				diffsimp_quadricZero(&quadrics[col.removed]);
			}
			if (pass_replay)
				prec.rounds.push_back(std::move(rrep));
		}

		if (pass_replay)
			pass_replay->push_back(std::move(prec));
	}

	for (size_t v = 0; v < n; ++v)
	{
		float* out = vertexPosMut(positions_out, stride_bytes_out, (unsigned int)v);
		out[0] = pos[3 * v + 0];
		out[1] = pos[3 * v + 1];
		out[2] = pos[3 * v + 2];
	}
}

void diffsimp_replayCollect(
    float* positions_out,
    std::vector<diffsimp_PassReplay>* pass_replay,
    const diffsimp_History* history,
    const diffsimp_Mesh* mesh)
{
	if (pass_replay)
		pass_replay->clear();
	if (positions_out == nullptr || history == nullptr || mesh == nullptr || mesh->vertex_count == 0)
		return;

	const size_t n = mesh->vertex_count;
	const size_t stride = mesh->vertex_positions_stride;

	if (pass_replay == nullptr &&
	    !history->compact_l2g.empty() &&
	    history->compact_passes.size() == history->passes.size() &&
	    n == history->vertex_count)
	{
		const size_t local_n = history->compact_l2g.size();
		std::vector<float> local_in(local_n * 3);
		std::vector<float> local_out(local_n * 3);
		for (size_t lv = 0; lv < local_n; ++lv)
		{
			const float* in = vertexPos(mesh->vertex_positions, stride, history->compact_l2g[lv]);
			local_in[3 * lv + 0] = in[0];
			local_in[3 * lv + 1] = in[1];
			local_in[3 * lv + 2] = in[2];
		}
		diffsimp_replayPasses(
		    local_out.data(),
		    sizeof(float) * 3,
		    nullptr,
		    local_in.data(),
		    sizeof(float) * 3,
		    local_n,
		    history->eta,
		    history->compact_passes);
		for (size_t v = 0; v < n; ++v)
		{
			const float* in = vertexPos(mesh->vertex_positions, stride, (unsigned int)v);
			float* out = vertexPosMut(positions_out, stride, (unsigned int)v);
			out[0] = in[0];
			out[1] = in[1];
			out[2] = in[2];
		}
		for (size_t lv = 0; lv < local_n; ++lv)
		{
			float* out = vertexPosMut(positions_out, stride, history->compact_l2g[lv]);
			out[0] = local_out[3 * lv + 0];
			out[1] = local_out[3 * lv + 1];
			out[2] = local_out[3 * lv + 2];
		}
		return;
	}

	// Branch decisions stay on the recorded history. Use the recorded eta and pass mean area.
	diffsimp_replayPasses(
	    positions_out,
	    stride,
	    pass_replay,
	    mesh->vertex_positions,
	    stride,
	    n,
	    history->eta,
	    history->passes);
}

void diffsimp_replayForward(
    float* positions_out,
    unsigned int* destination,
    size_t* index_count,
    const diffsimp_History* history,
    const diffsimp_Mesh* mesh)
{
	diffsimp_replayCollect(positions_out, nullptr, history, mesh);

	if (destination == nullptr || index_count == nullptr || history == nullptr)
		return;

	const size_t n = history->final_indices.size();
	const size_t cap = *index_count;
	const size_t write = n < cap ? n : cap;
	if (write > 0)
		std::memcpy(destination, history->final_indices.data(), write * sizeof(unsigned int));
	*index_count = n;
}