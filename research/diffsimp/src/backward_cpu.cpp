// SPDX-License-Identifier: MIT

#include "diffsimp.h"

#include <cstring>

void diffsimp_backwardCpu(
	float* g_positions_in,
	const float* g_positions_out,
	const diffsimp_History* history,
	const diffsimp_Mesh* mesh)
{
	if (g_positions_in == nullptr || g_positions_out == nullptr || mesh == nullptr)
	{
		return;
	}
	(void)history;
	const size_t n = mesh->vertex_count * 3;
	std::memset(g_positions_in, 0, n * sizeof(float));
}