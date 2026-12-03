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