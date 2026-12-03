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