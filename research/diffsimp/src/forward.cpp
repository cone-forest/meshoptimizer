// SPDX-License-Identifier: MIT

#include "diffsimp.h"
#include "forward.h"
#include "placement.h"

#include <algorithm>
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

	std::map<std::pair<unsigned int, unsigned int>, bool> unique;

	for (size_t t = 0; t + 2 < index_count; t += 3)
	{
		const unsigned int v[3] = {indices[t], indices[t + 1], indices[t + 2]};
		for (int e = 0; e < 3; ++e)
		{
			const unsigned int a = v[e];
			const unsigned int b = v[(e + 1) % 3];
			if (a == b)
				continue;
			unique[undirectedKey(a, b)] = true;
		}
	}

	edges->reserve(unique.size());
	for (const auto& entry : unique)
	{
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
			// TODO(Task 7): recompute place.cost = E(ve) after snapping to locked endpoint.
		}

		edges->push_back(edge);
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
	(void)destination;
	(void)positions_out;
	(void)history;
	(void)mesh;
	(void)config;
	return 0;
}