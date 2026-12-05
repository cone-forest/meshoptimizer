// SPDX-License-Identifier: MIT

#pragma once

#include "diffsimp.h"
#include "quadric.h"
#include "placement.h"
#include <vector>

struct diffsimp_Edge
{
	unsigned int i;
	unsigned int j; // i < j in the undirected key, but i and j are the endpoint ids as stored
	diffsimp_PlacementResult place;
	bool eligible;
};

// Build the unique undirected edge list of the live triangle mesh and evaluate placement.
void diffsimp_buildEdges(
    std::vector<diffsimp_Edge>* edges,
    const unsigned int* indices,
    size_t index_count,
    const float* positions,
    size_t stride_bytes,
    const diffsimp_Quadric* vertex_quadrics,
    const unsigned char* vertex_lock,
    const diffsimp_Config* config);

// Independent-region selection (Sec. 3.2). N1(e) is N1(vi) ∪ N1(vj), not only
// faces containing e. Writes 1 into selected[e] iff edge e is the unique
// min-cost candidate on every face in N1(e) and C_e <= tau
// and the edge is eligible (not both endpoints locked).
// Tie-break when costs compare equal: smaller (min(i,j), max(i,j)) wins.
void diffsimp_selectIndependent(
    std::vector<unsigned char>* selected,
    const std::vector<diffsimp_Edge>& edges,
    const unsigned int* indices,
    size_t index_count,
    float tau);

// If more than max_keep edges are selected, keep the max_keep lowest-cost ones
// (Appendix B.1 overshoot guard). Tie-break as above.
void diffsimp_trimSelection(
    std::vector<unsigned char>* selected,
    const std::vector<diffsimp_Edge>& edges,
    size_t max_keep);

// Reapply the recorded collapse history to mesh->vertex_positions.
// Does not re-run discrete selection. Writes stride-aware positions_out
// (capacity mesh->vertex_count) and destination indices; *index_count is
// an in/out capacity on entry and the simplified count on exit.
void diffsimp_replayForward(
    float* positions_out,
    unsigned int* destination,
    size_t* index_count,
    const diffsimp_History* history,
    const diffsimp_Mesh* mesh);

// One recorded collapse, evaluated on the round-start positions and quadrics.
struct diffsimp_CollapseReplay
{
	float vi[3];
	float vj[3];
	diffsimp_Quadric Qi;
	diffsimp_Quadric Qj;
	float ve[3];
};

struct diffsimp_RoundReplay
{
	std::vector<diffsimp_CollapseReplay> collapses;
};

// Pass-input positions (tight xyz) and per-round primals of C_σ.
struct diffsimp_PassReplay
{
	std::vector<float> input_positions;
	std::vector<diffsimp_RoundReplay> rounds;
};

struct diffsimp_Pass;

// Replay C_σ from mesh->vertex_positions. Writes stride-aware positions_out.
// If pass_replay is non-NULL, appends one entry per history pass (round-start primals).
void diffsimp_replayCollect(
    float* positions_out,
    std::vector<diffsimp_PassReplay>* pass_replay,
    const diffsimp_History* history,
    const diffsimp_Mesh* mesh);

void diffsimp_replayPasses(
    float* positions_out,
    size_t stride_bytes_out,
    std::vector<diffsimp_PassReplay>* pass_replay,
    const float* positions_in,
    size_t stride_bytes_in,
    size_t vertex_count,
    float eta,
    const std::vector<diffsimp_Pass>& passes);