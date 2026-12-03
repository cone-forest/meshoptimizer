// SPDX-License-Identifier: MIT
// Silhouette-and-depth appearance loss on a frozen triangle mesh.
// Depth is camera-space z of the closest ray hit. The only differentiable
// paths are that depth and, when the cut covers a ray the reference misses,
// a pull of the hit point toward the ray's intersection with a fixed plane.

#pragma once

#include <stddef.h>

struct ClodLossRay
{
	float origin[3];
	float direction[3];
	// z_cam = view_z[0] * x + view_z[1] * y + view_z[2] * z + view_z[3]
	float view_z[4];
	// Focal plane used by the silhouette term (point + normal, normal need not be unit).
	float plane_point[3];
	float plane_normal[3];
};

struct ClodLossCamera
{
	float eye[3];
	float center[3];
	float up[3];
	float fovy_deg;
	int resolution;
};

// Hard reference hit for one ray. z is camera-space depth; unused when hit is 0.
struct ClodRayHit
{
	unsigned char hit;
	float z;
};

// Mean over rays of the silhouette-and-depth proxy.
// grad, when non-NULL, receives dL/d(cut vertex positions), length vertex_count * 3.
// ref_hits, when non-NULL, is a per-ray cache of the reference intersection (length ray_count).
float clodAppearanceLossRays(
    const float* cut_positions,
    size_t vertex_count,
    const unsigned int* cut_indices,
    size_t cut_index_count,
    const float* ref_positions,
    const unsigned int* ref_indices,
    size_t ref_index_count,
    const ClodLossRay* rays,
    int ray_count,
    float* grad,
    const ClodRayHit* ref_hits = 0);

// Pixel-centre rays for one camera. Returns the number written (resolution^2), or 0 if capacity is short.
int clodLossWriteCameraRays(const ClodLossCamera* camera, ClodLossRay* rays, int capacity);

// Reference intersections for a fixed ray list. hits must hold ray_count entries.
void clodAppearanceReference(
    const float* ref_positions,
    const unsigned int* ref_indices,
    size_t ref_index_count,
    const ClodLossRay* rays,
    int ray_count,
    ClodRayHit* hits);

//  resolution x resolution pixel-centre rays per camera, then the same mean.
float clodAppearanceLoss(
    const float* cut_positions,
    size_t vertex_count,
    const unsigned int* cut_indices,
    size_t cut_index_count,
    const float* ref_positions,
    const unsigned int* ref_indices,
    size_t ref_index_count,
    const ClodLossCamera* cameras,
    int camera_count,
    float* grad);
