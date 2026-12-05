// SPDX-License-Identifier: MIT

#include "test_harness.h"
#include "diffsimp.h"
#include "../src/quadric.h"
#include "../src/forward.h"
#include "../src/history_internal.h"
#include <vector>

TEST(default_config_uses_paper_constants)
{
	diffsimp_Config config = diffsimp_defaultConfig(2);
	CHECK(config.target_vertex_count == 2);
	CHECK(config.target_index_count == 0);
	CHECK(config.tau1 == kDiffsimpTau1);
	CHECK(config.tau_scale == kDiffsimpTauScale);
	CHECK(config.kappa == kDiffsimpKappa);
	CHECK(config.eta == kDiffsimpEta);
	CHECK(config.epsilon_s == kDiffsimpEpsilonS);
}

TEST(simplify_stops_at_vertex_budget)
{
	std::vector<float> pos = {
		-1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1,
		-1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1,
	};
	std::vector<unsigned int> idx = {
		0, 1, 2, 0, 2, 3,
		4, 6, 5, 4, 7, 6,
		0, 4, 5, 0, 5, 1,
		2, 6, 7, 2, 7, 3,
		0, 3, 7, 0, 7, 4,
		1, 5, 6, 1, 6, 2,
	};
	for (size_t i = 0; i < pos.size(); ++i)
		pos[i] = float(pos[i]);

	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 8;
	mesh.vertex_positions_stride = 12;
	mesh.vertex_lock = 0;

	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size());
	diffsimp_History* history = diffsimp_historyCreate();
	diffsimp_Config config = diffsimp_defaultConfig(4);
	size_t n = diffsimp_simplify(dest.data(), out.data(), history, &mesh, &config);

	CHECK(n % 3 == 0);
	CHECK(n > 0);
	CHECK(n <= idx.size());
	std::vector<int> used(8, 0);
	size_t unique = 0;
	for (size_t i = 0; i < n; ++i)
	{
		CHECK(dest[i] < 8);
		if (!used[dest[i]])
		{
			used[dest[i]] = 1;
			unique++;
		}
	}
	CHECK(unique <= 4);
	CHECK(diffsimp_historyCollapseCount(history) >= 1);
	CHECK(diffsimp_historyPassCount(history) >= 1);
	diffsimp_historyDestroy(history);
}

TEST(simplify_is_noop_when_already_at_budget)
{
	std::vector<float> pos = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
	std::vector<unsigned int> idx = {0, 1, 2};
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = 3;
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 3;
	mesh.vertex_positions_stride = 12;
	std::vector<unsigned int> dest(3, 99);
	std::vector<float> out(9, 0.f);
	diffsimp_Config config = diffsimp_defaultConfig(3);
	size_t n = diffsimp_simplify(dest.data(), out.data(), 0, &mesh, &config);
	CHECK(n == 3);
	CHECK(dest[0] == 0 && dest[1] == 1 && dest[2] == 2);
	CHECK_NEAR(out[0], 0.f, 1e-8);
	CHECK_NEAR(out[3], 1.f, 1e-8);
}

TEST(index_budget_stops_simplify)
{
	std::vector<float> pos = {
		-1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1,
		-1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1,
	};
	for (size_t i = 0; i < pos.size(); ++i)
		pos[i] = float(pos[i]);
	std::vector<unsigned int> idx = {
		0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6,
		0, 4, 5, 0, 5, 1, 2, 6, 7, 2, 7, 3,
		0, 3, 7, 0, 7, 4, 1, 5, 6, 1, 6, 2,
	};
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 8;
	mesh.vertex_positions_stride = 12;
	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size());
	diffsimp_Config config = diffsimp_defaultConfig(1);
	config.target_index_count = 18;
	size_t n = diffsimp_simplify(dest.data(), out.data(), 0, &mesh, &config);
	CHECK(n <= 18);
	CHECK(n % 3 == 0);
	CHECK(n > 0);
}

TEST(history_records_branch_and_endpoints)
{
	std::vector<float> pos = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 1.f, 1.f, 0.f};
	std::vector<unsigned int> idx = {0, 1, 2, 2, 1, 3};
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 4;
	mesh.vertex_positions_stride = 12;
	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size());
	diffsimp_History* history = diffsimp_historyCreate();
	diffsimp_Config config = diffsimp_defaultConfig(3);
	diffsimp_simplify(dest.data(), out.data(), history, &mesh, &config);
	CHECK(diffsimp_historyCollapseCount(history) >= 1);
	bool valid_collapse = false;
	for (const diffsimp_Pass& pass : history->passes)
	{
		for (const diffsimp_Round& round : pass.rounds)
		{
			for (const diffsimp_Collapse& col : round.collapses)
			{
				CHECK(col.i < mesh.vertex_count);
				CHECK(col.j < mesh.vertex_count);
				CHECK(col.i != col.j);
				if (col.survivor == col.removed)
					continue;
				if (col.survivor >= mesh.vertex_count || col.removed >= mesh.vertex_count)
					continue;
				if (col.placement != diffsimp_Placement_RegularizedQem &&
				    col.placement != diffsimp_Placement_EdgeSegment &&
				    col.placement != diffsimp_Placement_Midpoint)
					continue;
				CHECK(col.survivor == col.i || col.survivor == col.j);
				CHECK(col.removed == col.i || col.removed == col.j);
				valid_collapse = true;
			}
		}
	}
	CHECK(valid_collapse);
	diffsimp_historyDestroy(history);
}

TEST(history_create_destroy_and_clear)
{
	diffsimp_History* history = diffsimp_historyCreate();
	CHECK(history != 0);
	CHECK(diffsimp_historyPassCount(history) == 0);
	CHECK(diffsimp_historyCollapseCount(history) == 0);
	diffsimp_historyClear(history);
	CHECK(diffsimp_historyPassCount(history) == 0);
	diffsimp_historyDestroy(history);
}

TEST(independent_region_selects_non_adjacent_edges)
{
	// Two disjoint triangles (six vertices). Regions are face-disjoint and vertex-disjoint.
	// Each triangle has three edges; the cheapest eligible edge in each 1-ring can collapse
	// in the same round because the regions are face-disjoint and vertex-disjoint.
	std::vector<float> pos = {
		0.f, 0.f, 0.f,  1.f, 0.f, 0.f,  0.f, 1.f, 0.f,
		5.f, 0.f, 0.f,  6.f, 0.f, 0.f,  5.f, 1.f, 0.f,
	};
	std::vector<unsigned int> idx = {0, 1, 2, 3, 4, 5};
	diffsimp_Quadric qs[6];
	diffsimp_computeQuadrics(qs, idx.data(), idx.size(), pos.data(), 6, 12);
	diffsimp_Config config = diffsimp_defaultConfig(4);
	std::vector<diffsimp_Edge> edges;
	diffsimp_buildEdges(&edges, idx.data(), idx.size(), pos.data(), 12, qs, 0, &config);
	CHECK(edges.size() == 6);

	std::vector<unsigned char> selected;
	diffsimp_selectIndependent(&selected, edges, idx.data(), idx.size(), 1e6f);
	size_t nsel = 0;
	for (size_t e = 0; e < selected.size(); ++e)
		nsel += selected[e] ? 1 : 0;
	CHECK(nsel == 2);
	// The two selected edges must not share a vertex.
	std::vector<int> used(6, 0);
	for (size_t e = 0; e < edges.size(); ++e)
	{
		if (!selected[e])
			continue;
		CHECK(used[edges[e].i] == 0);
		CHECK(used[edges[e].j] == 0);
		used[edges[e].i] = used[edges[e].j] = 1;
	}
}

TEST(adjacent_edges_do_not_collapse_in_the_same_round)
{
	// A single triangle: all three edges share faces, so at most one edge is selected.
	std::vector<float> pos = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
	std::vector<unsigned int> idx = {0, 1, 2};
	diffsimp_Quadric qs[3];
	diffsimp_computeQuadrics(qs, idx.data(), 3, pos.data(), 3, 12);
	diffsimp_Config config = diffsimp_defaultConfig(2);
	std::vector<diffsimp_Edge> edges;
	diffsimp_buildEdges(&edges, idx.data(), 3, pos.data(), 12, qs, 0, &config);
	std::vector<unsigned char> selected;
	diffsimp_selectIndependent(&selected, edges, idx.data(), 3, 1e6f);
	size_t nsel = 0;
	for (size_t e = 0; e < selected.size(); ++e)
		nsel += selected[e] ? 1 : 0;
	CHECK(nsel == 1);
}

TEST(cost_threshold_rejects_expensive_edges)
{
	std::vector<float> pos = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
	std::vector<unsigned int> idx = {0, 1, 2};
	diffsimp_Quadric qs[3];
	diffsimp_computeQuadrics(qs, idx.data(), 3, pos.data(), 3, 12);
	diffsimp_Config config = diffsimp_defaultConfig(2);
	std::vector<diffsimp_Edge> edges;
	diffsimp_buildEdges(&edges, idx.data(), 3, pos.data(), 12, qs, 0, &config);
	std::vector<unsigned char> selected;
	diffsimp_selectIndependent(&selected, edges, idx.data(), 3, /*tau=*/-1.f);
	for (size_t e = 0; e < selected.size(); ++e)
		CHECK(selected[e] == 0);
}

static size_t findEdge(const std::vector<diffsimp_Edge>& edges, unsigned int a, unsigned int b)
{
	const unsigned int i = a < b ? a : b;
	const unsigned int j = a < b ? b : a;
	for (size_t e = 0; e < edges.size(); ++e)
		if (edges[e].i == i && edges[e].j == j)
			return e;
	return SIZE_MAX;
}

TEST(shared_vertex_uses_endpoint_union_n1)
{
	// Two triangles share only vertex 0 (no shared edge).
	//   F0: (0,1,2)   F1: (0,3,4)
	// N1 for e=(0,1) is {F0,F1}, not {F0} alone: (0,1) must beat every other edge
	// whose endpoints' 1-rings cover each face in that union.
	//
	// With equal quadric costs, lex tie-break picks (0,1) as winner on F0 and F1
	// because every edge incident to vtx 0 competes on both faces under union N1.
	// Expected selected set: {(0,1)} only.
	// Bug (edge-only N1): would select {(1,2),(3,4)} — two collapses ignoring cross-triangle
	// competition at the shared vertex.
	std::vector<float> pos = {
		0.f, 0.f, 0.f,
		1.f, 0.f, 0.f,
		0.f, 1.f, 0.f,
		-1.f, 0.f, 0.f,
		0.f, -1.f, 0.f,
	};
	std::vector<unsigned int> idx = {0, 1, 2, 0, 3, 4};
	diffsimp_Quadric qs[5];
	diffsimp_computeQuadrics(qs, idx.data(), idx.size(), pos.data(), 5, 12);
	diffsimp_Config config = diffsimp_defaultConfig(4);
	std::vector<diffsimp_Edge> edges;
	diffsimp_buildEdges(&edges, idx.data(), idx.size(), pos.data(), 12, qs, 0, &config);
	CHECK(edges.size() == 6);

	std::vector<unsigned char> selected;
	diffsimp_selectIndependent(&selected, edges, idx.data(), idx.size(), 1e6f);

	CHECK(selected[findEdge(edges, 0, 1)] == 1);
	CHECK(selected[findEdge(edges, 1, 2)] == 0);
	CHECK(selected[findEdge(edges, 3, 4)] == 0);

	size_t nsel = 0;
	for (size_t e = 0; e < selected.size(); ++e)
		nsel += selected[e] ? 1 : 0;
	CHECK(nsel == 1);
}

TEST(trim_keeps_lowest_cost_candidates)
{
	// Reuse two disjoint triangles (six edges, two selected at tau = +inf).
	std::vector<float> pos = {
		0.f, 0.f, 0.f,  1.f, 0.f, 0.f,  0.f, 1.f, 0.f,
		5.f, 0.f, 0.f,  6.f, 0.f, 0.f,  5.f, 1.f, 0.f,
	};
	std::vector<unsigned int> idx = {0, 1, 2, 3, 4, 5};
	diffsimp_Quadric qs[6];
	diffsimp_computeQuadrics(qs, idx.data(), idx.size(), pos.data(), 6, 12);
	diffsimp_Config config = diffsimp_defaultConfig(5);
	std::vector<diffsimp_Edge> edges;
	diffsimp_buildEdges(&edges, idx.data(), idx.size(), pos.data(), 12, qs, 0, &config);
	std::vector<unsigned char> selected;
	diffsimp_selectIndependent(&selected, edges, idx.data(), idx.size(), 1e6f);
	diffsimp_trimSelection(&selected, edges, /*max_keep=*/1);
	size_t nsel = 0;
	float kept_cost = 0.f;
	float min_cost = 1e30f;
	for (size_t e = 0; e < edges.size(); ++e)
	{
		if (edges[e].place.cost < min_cost)
			min_cost = edges[e].place.cost;
		if (selected[e])
		{
			nsel++;
			kept_cost = edges[e].place.cost;
		}
	}
	CHECK(nsel == 1);
	CHECK_NEAR(kept_cost, min_cost, 1e-6);
}

TEST(snap_to_survivor_keeps_input_positions)
{
	// Non-planar fan: paper placement moves the survivor; snap must not.
	std::vector<float> pos = {
		0.f, 0.f, 0.f,
		1.f, 0.f, 0.f,
		0.15f, 1.f, 0.2f,
		0.35f, 0.25f, 1.f,
	};
	std::vector<unsigned int> idx = {0, 1, 2, 0, 1, 3, 1, 2, 3, 2, 0, 3};

	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 4;
	mesh.vertex_positions_stride = 12;

	diffsimp_Config defaults = diffsimp_defaultConfig(3);
	CHECK(defaults.snap_to_survivor == 0);

	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size(), -100.f);
	diffsimp_History* history = diffsimp_historyCreate();
	diffsimp_Config config = diffsimp_defaultConfig(3);
	config.snap_to_survivor = 1;
	size_t n = diffsimp_simplify(dest.data(), out.data(), history, &mesh, &config);

	CHECK(n % 3 == 0);
	CHECK(n > 0);
	CHECK(n < idx.size());
	CHECK(diffsimp_historyCollapseCount(history) >= 1);

	std::vector<int> used(4, 0);
	for (size_t i = 0; i < n; ++i)
	{
		CHECK(dest[i] < 4);
		used[dest[i]] = 1;
	}
	for (int v = 0; v < 4; ++v)
	{
		if (!used[v])
			continue;
		CHECK_NEAR(out[v * 3 + 0], pos[v * 3 + 0], 1e-6);
		CHECK_NEAR(out[v * 3 + 1], pos[v * 3 + 1], 1e-6);
		CHECK_NEAR(out[v * 3 + 2], pos[v * 3 + 2], 1e-6);
	}

	bool recorded_endpoint = false;
	for (const diffsimp_Pass& pass : history->passes)
	{
		for (const diffsimp_Round& round : pass.rounds)
		{
			for (const diffsimp_Collapse& col : round.collapses)
			{
				CHECK(col.placement == diffsimp_Placement_EdgeSegment);
				if (col.survivor == col.i)
					CHECK(col.clamp == diffsimp_SegmentClamp_Start);
				else
					CHECK(col.clamp == diffsimp_SegmentClamp_End);
				CHECK(col.survivor == col.i || col.survivor == col.j);
				recorded_endpoint = true;
			}
		}
	}
	CHECK(recorded_endpoint);
	diffsimp_historyDestroy(history);
}

TEST(index_budget_only_does_not_thrash_passes)
{
	std::vector<float> pos;
	std::vector<unsigned int> idx;
	const int cells = 3;
	const int n = cells + 1;
	pos.reserve(size_t(n * n * 3));
	for (int y = 0; y < n; ++y)
	{
		for (int x = 0; x < n; ++x)
		{
			pos.push_back(float(x));
			pos.push_back(float(y));
			pos.push_back(0.f);
		}
	}
	for (int y = 0; y < cells; ++y)
	{
		for (int x = 0; x < cells; ++x)
		{
			unsigned int a = (unsigned int)(y * n + x);
			unsigned int b = a + 1u;
			unsigned int c = a + (unsigned int)n;
			unsigned int d = c + 1u;
			idx.push_back(a);
			idx.push_back(b);
			idx.push_back(c);
			idx.push_back(b);
			idx.push_back(d);
			idx.push_back(c);
		}
	}

	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = pos.size() / 3;
	mesh.vertex_positions_stride = 12;

	diffsimp_Config config = diffsimp_defaultConfig(0);
	config.target_index_count = 24;
	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size());
	diffsimp_History* history = diffsimp_historyCreate();
	size_t nout = diffsimp_simplify(dest.data(), out.data(), history, &mesh, &config);

	CHECK(nout > 0);
	CHECK(nout <= 24);
	// Flat grid satisfies the index budget in pass 0; no empty thrashing passes.
	CHECK(diffsimp_historyPassCount(history) == 1);
	diffsimp_historyDestroy(history);
}

TEST(mid_round_index_budget_picks_lowest_cost_edges)
{
	// Component A (low vertex IDs 0..7): unit cube where every edge merges two opposite
	// parallel faces, so every collapse has strictly positive QEM cost.
	// Component B (high vertex IDs 8..11): flat coplanar quad in z=0 with zero cost.
	// Total indices = 36 + 6 = 42. With target_index_count = 36, index_cap = (42-36+2)/3 = 2,
	// so both components have a selected edge surviving trimSelection. Iterating in cost
	// order must collapse the zero-cost quad diagonal (removing 2 triangles -> 36 indices)
	// rather than a lower-ID positive-cost cube edge.
	std::vector<float> pos = {
	    // Component A: cube (0..7)
	    -1.f, -1.f, -1.f,  1.f, -1.f, -1.f,  1.f, 1.f, -1.f,  -1.f, 1.f, -1.f,
	    -1.f, -1.f,  1.f,  1.f, -1.f,  1.f,  1.f, 1.f,  1.f,  -1.f, 1.f,  1.f,
	    // Component B: flat quad (8..11)
	    10.f, 0.f, 0.f,   11.f, 0.f, 0.f,   10.f, 1.f, 0.f,   11.f, 1.f, 0.f,
	};

	std::vector<unsigned int> idx = {
	    // Cube (12 triangles = 36 indices)
	    0, 1, 2,  0, 2, 3,  4, 6, 5,  4, 7, 6,
	    0, 4, 5,  0, 5, 1,  2, 6, 7,  2, 7, 3,
	    0, 3, 7,  0, 7, 4,  1, 5, 6,  1, 6, 2,
	    // Flat quad (2 triangles = 6 indices; interior diagonal is (9, 10))
	    8, 9, 10,  9, 11, 10,
	};

	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = pos.size() / 3;
	mesh.vertex_positions_stride = 12;

	diffsimp_Config config = diffsimp_defaultConfig(0);
	config.target_index_count = 36;
	config.tau1 = 1e6f;
	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size());
	diffsimp_History* history = diffsimp_historyCreate();
	size_t n = diffsimp_simplify(dest.data(), out.data(), history, &mesh, &config);

	CHECK(n <= 36);
	CHECK(diffsimp_historyCollapseCount(history) >= 1);
	const diffsimp_Collapse& first = history->passes[0].rounds[0].collapses[0];
	CHECK(first.i >= 8 && first.j >= 8);
	diffsimp_historyDestroy(history);
}

TEST(short_mesh_fallback_restores_referenced_vertices)
{
	// Leading degenerate triangle on vertices 0..1; only real triangle uses vertices 3, 4, 5.
	std::vector<float> pos = {
	    9.f, 9.f, 9.f,   // 0
	    8.f, 8.f, 8.f,   // 1
	    7.f, 7.f, 7.f,   // 2
	    1.f, 2.f, 3.f,   // 3
	    4.f, 5.f, 6.f,   // 4
	    1.f, 6.f, 3.f,   // 5
	};
	std::vector<unsigned int> idx = {0, 0, 1, 3, 4, 5};

	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 6;
	mesh.vertex_positions_stride = 12;

	diffsimp_Config config = diffsimp_defaultConfig(1);
	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size(), -99.f);
	size_t n = diffsimp_simplify(dest.data(), out.data(), 0, &mesh, &config);

	CHECK(n == 3);
	CHECK(dest[0] == 3 && dest[1] == 4 && dest[2] == 5);
	for (int v = 3; v < 6; ++v)
	{
		CHECK_NEAR(out[v * 3 + 0], pos[v * 3 + 0], 1e-6);
		CHECK_NEAR(out[v * 3 + 1], pos[v * 3 + 1], 1e-6);
		CHECK_NEAR(out[v * 3 + 2], pos[v * 3 + 2], 1e-6);
	}
}