// SPDX-License-Identifier: MIT

#include "test_harness.h"
#include "diffsimp.h"
#include <vector>

TEST(locked_vertices_do_not_move_and_are_not_removed)
{
	std::vector<float> pos = {
		0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 1.f, 1.f, 0.f,
	};
	std::vector<unsigned int> idx = {0, 1, 2, 2, 1, 3};
	unsigned char locks[4] = {1, 1, 0, 0}; // lock the base edge
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 4;
	mesh.vertex_positions_stride = 12;
	mesh.vertex_lock = locks;
	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size(), 0.f);
	diffsimp_Config config = diffsimp_defaultConfig(2);
	size_t n = diffsimp_simplify(dest.data(), out.data(), 0, &mesh, &config);
	CHECK(n % 3 == 0);
	CHECK(n > 0);
	bool saw0 = false, saw1 = false;
	for (size_t i = 0; i < n; ++i)
	{
		CHECK(dest[i] < 4);
		if (dest[i] == 0) saw0 = true;
		if (dest[i] == 1) saw1 = true;
	}
	CHECK(saw0);
	CHECK(saw1);
	CHECK_NEAR(out[0], 0.f, 1e-8);
	CHECK_NEAR(out[1], 0.f, 1e-8);
	CHECK_NEAR(out[2], 0.f, 1e-8);
	CHECK_NEAR(out[3], 1.f, 1e-8);
	CHECK_NEAR(out[4], 0.f, 1e-8);
	CHECK_NEAR(out[5], 0.f, 1e-8);
}

TEST(all_locked_mesh_is_unchanged)
{
	std::vector<float> pos = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
	std::vector<unsigned int> idx = {0, 1, 2};
	unsigned char locks[3] = {1, 1, 1};
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = 3;
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 3;
	mesh.vertex_positions_stride = 12;
	mesh.vertex_lock = locks;
	std::vector<unsigned int> dest(3);
	std::vector<float> out(9);
	diffsimp_Config config = diffsimp_defaultConfig(1);
	size_t n = diffsimp_simplify(dest.data(), out.data(), 0, &mesh, &config);
	CHECK(n == 3);
	CHECK(dest[0] == 0 && dest[1] == 1 && dest[2] == 2);
	CHECK_NEAR(out[0], 0.f, 1e-8);
	CHECK_NEAR(out[3], 1.f, 1e-8);
	CHECK_NEAR(out[7], 1.f, 1e-8);
}

static bool indicesContain(const unsigned int* idx, size_t n, unsigned int v)
{
	for (size_t i = 0; i < n; ++i)
		if (idx[i] == v)
			return true;
	return false;
}

// A locked vertex whose only face is degenerate must stay in the index buffer.
// Dropping that triangle used to remove the lock (debug: "locked vertex was removed").
TEST(locked_vertex_survives_degenerate_triangle_cleanup)
{
	std::vector<float> pos = {
	    0.f, 0.f, 0.f,
	    1.f, 0.f, 0.f,
	    0.f, 1.f, 0.f,
	    2.f, 3.f, 4.f,
	    5.f, 0.f, 0.f,
	};
	std::vector<unsigned int> idx = {0, 1, 2, 3, 4, 4};
	unsigned char locks[5] = {0, 0, 0, 1, 0};
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 5;
	mesh.vertex_positions_stride = 12;
	mesh.vertex_lock = locks;
	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size(), -1.f);
	diffsimp_Config config = diffsimp_defaultConfig(5);
	size_t n = diffsimp_simplify(dest.data(), out.data(), 0, &mesh, &config);
	CHECK(n >= 3);
	CHECK(n % 3 == 0);
	CHECK(indicesContain(dest.data(), n, 3));
	CHECK_NEAR(out[9], 2.f, 1e-6);
	CHECK_NEAR(out[10], 3.f, 1e-6);
	CHECK_NEAR(out[11], 4.f, 1e-6);
}

// Collapsing the unlocked edge opposite a locked vertex degenerates its only
// face. The <3 guard used to replace the mesh with the first input triangle,
// which does not contain the lock.
TEST(locked_vertex_survives_collapse_and_short_mesh_guard)
{
	std::vector<float> pos = {
	    0.f, 0.f, 0.f,
	    1.f, 0.f, 0.f,
	    0.5f, 0.02f, 0.f,
	    0.25f, 0.25f, 1.f,
	};
	std::vector<unsigned int> idx = {0, 1, 2, 3, 1, 2};
	unsigned char locks[4] = {0, 0, 0, 1};
	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 4;
	mesh.vertex_positions_stride = 12;
	mesh.vertex_lock = locks;
	std::vector<unsigned int> dest(idx.size());
	std::vector<float> out(pos.size(), -1.f);
	diffsimp_Config config = diffsimp_defaultConfig(2);
	size_t n = diffsimp_simplify(dest.data(), out.data(), 0, &mesh, &config);
	CHECK(n >= 3);
	CHECK(n % 3 == 0);
	CHECK(indicesContain(dest.data(), n, 3));
	CHECK_NEAR(out[9], 0.25f, 1e-5);
	CHECK_NEAR(out[10], 0.25f, 1e-5);
	CHECK_NEAR(out[11], 1.f, 1e-5);
}