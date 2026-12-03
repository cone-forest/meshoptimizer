// SPDX-License-Identifier: MIT

#include "test_harness.h"
#include "diffsimp.h"
#include <vector>

static void makeTriangle(std::vector<float>& pos, std::vector<unsigned int>& idx)
{
	pos = {
		0.f, 0.f, 0.f,
		1.f, 0.f, 0.f,
		0.f, 1.f, 0.f,
	};
	idx = {0, 1, 2};
}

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

TEST(simplify_stub_returns_zero_until_implemented)
{
	std::vector<float> pos;
	std::vector<unsigned int> idx;
	makeTriangle(pos, idx);

	diffsimp_Mesh mesh = {};
	mesh.indices = idx.data();
	mesh.index_count = idx.size();
	mesh.vertex_positions = pos.data();
	mesh.vertex_count = 3;
	mesh.vertex_positions_stride = 12;
	mesh.vertex_lock = 0;

	std::vector<unsigned int> dest(idx.size(), 0xFFFFFFFFu);
	std::vector<float> out = pos;
	diffsimp_Config config = diffsimp_defaultConfig(3);

	size_t n = diffsimp_simplify(dest.data(), out.data(), 0, &mesh, &config);
	// Until Task 6 implements the forward, the stub must not pretend to succeed.
	CHECK(n == 0);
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