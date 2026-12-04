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

// Replay each non-NULL group history in emission order from base_positions
// (tight xyz, length 3 * vertex_count) without re-clustering.
//
// snapshots, when non-NULL, has group_count pointers each of length
// 3 * vertex_count; snapshots[i] receives the pre-hook positions rendered by
// group i's clusters. final_positions, when non-NULL (length 3 * vertex_count),
// receives the working buffer after the last group's history.
void clodChainReplay(
    float* const* snapshots,
    float* final_positions,
    const float* base_positions,
    const clodGroupRecord* groups,
    size_t group_count,
    size_t vertex_count);

// Reverse-mode VJP of clodChainReplay for a loss evaluated on one or more
// emitted groups' pre-hook snapshots.
//
// g_groups (optional) has group_count pointers (NULL or length 3 * vertex_count)
// giving dL/d(snapshots[i]). g_final (optional, length 3 * vertex_count) gives
// dL/d(final_positions). group_snapshots (optional) has group_count pointers
// giving the current replayed pre-hook positions for each group; a NULL entry
// falls back to history->original_positions.
void clodChainBackwardSnapshots(
    float* g_input,
    const float* const* g_groups,
    const float* g_final,
    const float* const* group_snapshots,
    const clodGroupRecord* groups,
    size_t group_count,
    const diffsimp_Mesh* original_mesh);

// Cut-loss callback for clodChainOptimize.
// snapshots has group_count pointers (tight xyz, length 3 * vertex_count).
// When g_groups is non-NULL, the callback writes dL/d(snapshots[i]) into each
// pre-zeroed g_groups[i] buffer it uses.
typedef float (*clodChainLossFn)(
    void* context,
    const float* const* snapshots,
    size_t group_count,
    float* const* g_groups);

typedef void (*clodChainStepFn)(
    void* context,
    int step,
    float loss,
    float step_scale,
    int accepted);

struct clodChainOptimizeConfig
{
	int steps;
	float learning_rate;
	// Per-vertex maximum displacement per step (0 = unlimited).
	float max_vertex_step;
	// L2 anchor weight pulling base_positions toward their starting values (0 = off).
	float anchor_weight;
	// Maximum step-halving trials per step when loss does not decrease (0 = fixed step).
	int max_backtracks;
	// Non-zero: write final replayed parent snapshots into snapshots on exit.
	int replay_parents;
	clodChainStepFn on_step;
	void* on_step_context;
};

inline clodChainOptimizeConfig clodChainOptimizeDefaultConfig(int steps, float learning_rate)
{
	clodChainOptimizeConfig cfg = {};
	cfg.steps = steps;
	cfg.learning_rate = learning_rate;
	cfg.max_vertex_step = 0.f;
	cfg.anchor_weight = 0.f;
	cfg.max_backtracks = 4;
	cfg.replay_parents = 1;
	cfg.on_step = NULL;
	cfg.on_step_context = NULL;
	return cfg;
}

struct clodChainOptimizeStats
{
	float loss_initial;
	float loss_final;
	int steps_taken;
	int steps_accepted;
	float max_vertex_displacement;
	float rms_vertex_displacement;
};

// Closed-loop approach 1.5 optimiser on a frozen DAG and recorded histories:
// replay forward -> cut loss -> clodChainBackwardSnapshots -> step unlocked
// base_positions -> optional diffsimp_replayForward onto parent snapshots.
//
// base_positions (tight xyz, length 3 * vertex_count) is updated in-place.
// vertex_lock (optional, length vertex_count; bit 0 locks) keeps locked vertices
// fixed. position_remap (optional, length vertex_count) sums gradients across
// welded seam duplicates so coincident vertices stay watertight.
clodChainOptimizeStats clodChainOptimize(
    float* base_positions,
    float* const* snapshots,
    const clodGroupRecord* groups,
    size_t group_count,
    const diffsimp_Mesh* original_mesh,
    const unsigned char* vertex_lock,
    const unsigned int* position_remap,
    clodChainLossFn loss_fn,
    void* loss_context,
    const clodChainOptimizeConfig* config);
