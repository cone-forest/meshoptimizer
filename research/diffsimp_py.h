// SPDX-License-Identifier: MIT
#pragma once

#include <stddef.h>

#ifdef _WIN32
#define DS_PY_API __declspec(dllexport)
#else
#define DS_PY_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

struct diffsimp_History;
typedef struct ds_ClodBake ds_ClodBake;

DS_PY_API int ds_cuda_available(void);

DS_PY_API void ds_position_remap(
    const float* positions_xyz,
    size_t vertex_count,
    unsigned int* out_remap);

DS_PY_API float ds_simplify_error(
    const float* pos_a_xyz,
    size_t va,
    const unsigned int* idx_a,
    size_t ia,
    const float* pos_b_xyz,
    size_t vb,
    const unsigned int* idx_b,
    size_t ib);

DS_PY_API struct diffsimp_History* ds_simplify(
    const float* pos_xyz,
    size_t vertex_count,
    const unsigned int* indices,
    size_t index_count,
    const unsigned char* vertex_lock_or_null,
    size_t target_vertex_count,
    size_t target_index_count,
    int snap_to_survivor,
    int use_cuda,
    float* out_pos_xyz,
    unsigned int* out_indices,
    size_t* out_index_count);

DS_PY_API int ds_replay_forward(
    const struct diffsimp_History* history,
    const float* pos_xyz,
    size_t vertex_count,
    float* out_pos_xyz,
    unsigned int* out_indices,
    size_t* out_index_count);

DS_PY_API void ds_backward(
    const struct diffsimp_History* history,
    const float* pos_xyz,
    size_t vertex_count,
    const float* g_out_xyz,
    float* g_in_xyz,
    int use_cuda);

DS_PY_API void ds_history_destroy(struct diffsimp_History* history);
DS_PY_API size_t ds_history_pass_count(const struct diffsimp_History* history);
DS_PY_API size_t ds_history_collapse_count(const struct diffsimp_History* history);

// CLOD bake + frozen-history chain API.
// mode: 0 = stock meshopt, 1 = diffsimp, 2 = diffsimp snap_to_survivor
DS_PY_API ds_ClodBake* ds_clod_bake_create(
    const float* pos_xyz,
    size_t vertex_count,
    const unsigned int* indices,
    size_t index_count,
    int mode,
    size_t max_triangles);

DS_PY_API void ds_clod_bake_destroy(ds_ClodBake* bake);
DS_PY_API size_t ds_clod_bake_vertex_count(const ds_ClodBake* bake);
DS_PY_API size_t ds_clod_bake_group_count(const ds_ClodBake* bake);

DS_PY_API void ds_clod_bake_group_meta(
    const ds_ClodBake* bake,
    int* depths_out,
    float* errors_out,
    float* radii_out,
    float* centers_xyz_out,
    int* has_snapshot_out,
    int* has_history_out,
    size_t* cluster_counts_out);

DS_PY_API size_t ds_clod_bake_group_total_indices(
    const ds_ClodBake* bake,
    size_t group_id);

DS_PY_API void ds_clod_bake_group_clusters(
    const ds_ClodBake* bake,
    size_t group_id,
    int* cluster_refined_out,
    size_t* cluster_index_counts_out,
    unsigned int* flat_indices_out);

DS_PY_API int ds_clod_bake_get_snapshot(
    const ds_ClodBake* bake,
    size_t group_id,
    float* out_pos_xyz);

// Replays all groups in emission order.
// out_all_snapshots_xyz: optional, length group_count * vertex_count * 3.
// out_final_pos_xyz: optional, length vertex_count * 3.
DS_PY_API void ds_clod_bake_chain_replay(
    const ds_ClodBake* bake,
    const float* base_pos_xyz,
    float* out_all_snapshots_xyz,
    float* out_final_pos_xyz);

// Reverse-mode VJP of ds_clod_bake_chain_replay.
// active_group_ids: length active_count, unique indices in [0, group_count).
// g_active_snapshots_xyz: length active_count * vertex_count * 3.
// g_final_or_null: optional, length vertex_count * 3.
DS_PY_API void ds_clod_bake_chain_backward(
    const ds_ClodBake* bake,
    const float* base_pos_xyz,
    const float* all_snapshots_xyz,
    const size_t* active_group_ids,
    const float* g_active_snapshots_xyz,
    size_t active_count,
    const float* g_final_or_null,
    float* g_base_pos_xyz);

// Updates bake->snapshots and DAG simplified bounds/errors from base_pos_xyz.
DS_PY_API void ds_clod_bake_update_snapshots_and_errors(
    ds_ClodBake* bake,
    const float* base_pos_xyz);

#ifdef __cplusplus
}
#endif
