#pragma once
#include "clusterlod.h"
#include "diffsimp.h"

#include <vector>

struct clodDiffsimpContext
{
	// 0 = place with the paper’s three-branch rule (may move unlocked interiors).
	// 1 = “subset” mode: after DiffSimp chooses a collapse, snap ve to the
	//     survivor’s pre-collapse position so indices remain a subset of the
	//     original (or working) vertex buffer *and* positions of survivors
	//     stay at their incoming coordinates. Used to check the classical
	//     indexing model, not to match meshopt connectivity.
	int snap_to_survivor;
	// If non-NULL, each hook invocation appends a history the caller owns
	// (destroy with diffsimp_historyDestroy). Approach 1.5 reads these.
	// The hook does not see simplify_threshold, so a group clusterlod later
	// marks terminal is still recorded. Zip with clodChainBindHistories:
	// entry i is emitted group i, not the i-th non-terminal group. The final
	// root cluster is emitted with no entry.
	std::vector<diffsimp_History*>* group_histories; // C++ test/baker only
};

// Install hook fields on config. The caller must keep ctx alive for the clodBuild call.
void clodUseDiffsimp(clodConfig* config, clodDiffsimpContext* ctx);

size_t clodDiffsimpSimplify(void* simplify_context, unsigned int* destination, const unsigned int* indices, size_t index_count, float* vertex_positions, size_t vertex_count, size_t vertex_positions_stride, const unsigned char* vertex_lock, size_t target_index_count, float* result_error);
