// SPDX-License-Identifier: MIT

#pragma once

#include <stddef.h>
#include <stdint.h>

// Paper constants, Appendix B.1–B.2 (arXiv:2611.31018v1).
static const float kDiffsimpTau1 = 1.0e-4f;
static const float kDiffsimpTauScale = 3.16227766f; // sqrt(10)
static const float kDiffsimpKappa = 1.0e-3f;
static const float kDiffsimpEta = 1.0e-6f;
static const float kDiffsimpEpsilonS = 1.0e-7f;

enum diffsimp_Placement
{
	diffsimp_Placement_RegularizedQem = 0,
	diffsimp_Placement_EdgeSegment = 1,
	diffsimp_Placement_Midpoint = 2
};

enum diffsimp_SegmentClamp
{
	diffsimp_SegmentClamp_None = 0,
	diffsimp_SegmentClamp_Interior = 1,
	diffsimp_SegmentClamp_Start = 2, // gamma = 0, ve = vi
	diffsimp_SegmentClamp_End = 3    // gamma = 1, ve = vj
};

struct diffsimp_Mesh
{
	const unsigned int* indices;
	size_t index_count;
	const float* vertex_positions; // three floats at the start of each vertex
	size_t vertex_count;
	size_t vertex_positions_stride; // bytes, at least 12
	// May be NULL. Bit 0 is lock, matching meshopt_SimplifyVertex_Lock.
	const unsigned char* vertex_lock;
};

struct diffsimp_Config
{
	// Simplification stops once either active budget is satisfied (or no eligible
	// edges remain). Setting a budget to 0 disables it when the other is non-zero;
	// target_index_count = 0 means vertex budget only.
	size_t target_vertex_count;
	size_t target_index_count;
	float tau1;
	float tau_scale;
	float kappa;
	float eta;
	float epsilon_s;
	// 0 = paper three-branch placement. Non-zero: after an edge is chosen, write
	// the survivor's pre-collapse position and record EdgeSegment clamped to that
	// endpoint so a later backward uses eq. S12.
	int snap_to_survivor;
};

inline diffsimp_Config diffsimp_defaultConfig(size_t target_vertex_count)
{
	diffsimp_Config config;
	config.target_vertex_count = target_vertex_count;
	config.target_index_count = 0;
	config.tau1 = kDiffsimpTau1;
	config.tau_scale = kDiffsimpTauScale;
	config.kappa = kDiffsimpKappa;
	config.eta = kDiffsimpEta;
	config.epsilon_s = kDiffsimpEpsilonS;
	config.snap_to_survivor = 0;
	return config;
}

struct diffsimp_Collapse
{
	unsigned int i;
	unsigned int j;
	unsigned int survivor;
	unsigned int removed;
	unsigned char placement; // diffsimp_Placement
	unsigned char clamp;     // diffsimp_SegmentClamp
	unsigned char k_e;       // 0..2, RegularizedQem only
};

struct diffsimp_History; // defined in history.cpp

diffsimp_History* diffsimp_historyCreate(void);
void diffsimp_historyDestroy(diffsimp_History* history);
void diffsimp_historyClear(diffsimp_History* history);
size_t diffsimp_historyPassCount(const diffsimp_History* history);
size_t diffsimp_historyCollapseCount(const diffsimp_History* history);
// Tightly packed float32 dump for replay_history.py: see Task 10 for the layout.
int diffsimp_historySave(const diffsimp_History* history, const char* path);
diffsimp_History* diffsimp_historyLoad(const char* path);

// destination has capacity index_count.
// positions_out has vertex_count entries at vertex_positions_stride (same as input).
// Locked vertices keep their input positions. Removed vertices leave stale positions;
// destination indices only reference survivors.
// history may be NULL when the caller only needs the forward mesh.
// Returns the simplified index count (a multiple of 3).
size_t diffsimp_simplify(
	unsigned int* destination,
	float* positions_out,
	diffsimp_History* history,
	const diffsimp_Mesh* mesh,
	const diffsimp_Config* config);

// Factorized CPU backward. g_positions_out and g_positions_in are tightly packed
// xyz per input vertex (length 3 * mesh->vertex_count). Vertices that did not
// survive still receive a gradient. Locked vertices get a computed gradient but
// the caller must not move them.
void diffsimp_backwardCpu(
	float* g_positions_in,
	const float* g_positions_out,
	const diffsimp_History* history,
	const diffsimp_Mesh* mesh);

#ifdef DIFFSIMP_CUDA
// 1 when a CUDA device is present, or when the library was built with CPU emulation.
int diffsimp_cudaAvailable(void);
// 1 when kernels run through the CPU emulator. Thread order is meaningful only then.
int diffsimp_cudaEmulated(void);
// Emulator order: 0 forward, 1 reverse, 2 fixed-seed shuffle. Returns -1 on a real device.
int diffsimp_cudaEmulateSetOrder(int order);

size_t diffsimp_simplifyCuda(
	unsigned int* destination,
	float* positions_out,
	diffsimp_History* history,
	const diffsimp_Mesh* mesh,
	const diffsimp_Config* config);

void diffsimp_backwardCuda(
	float* g_positions_in,
	const float* g_positions_out,
	const diffsimp_History* history,
	const diffsimp_Mesh* mesh);
#endif