#pragma once
#include "diffsimp.h"
#include "clusterlod.h"
#include <vector>

// One emitted clusterlod group, zipped to the simplify hook.
//
// group_histories is append-only in hook-call order. clodBuild calls the
// hook once per partitioned group and only afterwards may mark that group
// terminal (simplified index count > simplify_threshold * input). The hook
// does not see simplify_threshold, so a terminal attempt is still stored.
// Sloppy fallback does not run on the hook path and does not add a history.
// After the level loop, one leftover cluster may be emitted with no hook call.
//
// clodChainBindHistories writes one record per emitted group, in output
// order (the same order as the output callback). Record i lines up with
// hook call i:
//   - history is group_histories[i] when i < history_count and group i
//     was kept (finite error);
//   - history is NULL when group i is terminal, even if group_histories[i]
//     holds the discarded attempt. That object stays owned by the caller,
//     who must still destroy it. The stuck decision is not differentiated,
//     and the discarded collapses are not a step of the frozen chain;
//   - history is NULL when i >= history_count (the trailing root, or a mesh
//     that never called the hook).
//
// This is not a packing of histories onto the non-terminal subset. A
// terminal hook call occupies slot i and does not shift later groups.
// Leaves of the DAG that never ran DiffSimp (the final root) stay NULL.
struct clodGroupRecord
{
	int depth;
	int group_id;
	// Non-NULL when this emitted group ran DiffSimp and clusterlod kept the
	// simplify. NULL for a terminal attempt, for a group with no hook call,
	// and for the trailing root. Owned by the baker / clodDiffsimpContext.
	diffsimp_History* history;
	// Levels share one working buffer of the original vertex count, so the
	// id map is the identity. Removed vertices carry gradients through
	// C_sigma onto the same ids. vertex_count is that shared buffer size.
	size_t vertex_count;
};

// depths and errors are parallel to the emitted groups (length emitted_count).
// errors[i] == FLT_MAX marks a terminal group. histories may be NULL when
// history_count is 0. records must hold emitted_count entries.
void clodChainBindHistories(
    clodGroupRecord* records,
    const int* depths,
    const float* errors,
    size_t emitted_count,
    diffsimp_History* const* histories,
    size_t history_count,
    size_t vertex_count);

// dL/d positions of a cut (tight xyz per working-buffer vertex, zeros on
// vertices not in the cut) is pulled back to g_input (length 3 * original
// vertex count).
//
// Groups must be in clodBuild emission order. Histories are applied from
// the last emitted group back to the first, which is coarse-to-fine and,
// within a depth, the reverse of the forward hook order. Each non-NULL
// history is differentiated with diffsimp_backwardCpu at the positions the
// hook recorded for that call. Vertices a history does not move keep their
// incoming gradient, so locked seams pass the cut gradient through.
// Clusterize, partition, lockBoundary, and the stuck-group test are not
// differentiated.
void clodChainBackward(
    float* g_input,
    const float* g_cut,
    const clodGroupRecord* groups,
    size_t group_count,
    const diffsimp_Mesh* original_mesh);
