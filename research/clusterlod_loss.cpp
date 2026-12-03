// SPDX-License-Identifier: MIT
// Differentiable silhouette-and-depth proxy (Task 17).
//
// For each ray the forward loss is one of:
//   both hit:              |z_cut - z_ref|
//   reference only:        w_miss = 1          (no vertex gradient)
//   cut only:              w_miss + λ ||p_hit - p_plane||^2
//   neither:               0
// with λ = 0.1. z is camera-space z. p_plane is where the same ray crosses
// the camera focal plane (through the look-at point, normal = view direction).
// That term is zero only when the hit already lies on the focal plane; its
// gradient moves the hit along the ray toward that crossing.
//
// p_hit = origin + t * direction, and t is the Möller–Trumbore hit on the
// plane of the closest triangle. Differentiating t w.r.t. the three vertices
// includes the dependence of the barycentric coordinates on those vertices.

#include "clusterlod_loss.h"

#include <math.h>
#include <string.h>

#include <vector>

namespace
{

const float kMiss = 1.f;
const float kSil = 0.1f;
const float kDetEps = 1e-12f;
const float kTEps = 1e-7f;
const float kBaryEps = 1e-5f;

struct Vec3
{
	double x, y, z;
};

static Vec3 v3(double x, double y, double z)
{
	return {x, y, z};
}

static Vec3 add(Vec3 a, Vec3 b)
{
	return {a.x + b.x, a.y + b.y, a.z + b.z};
}

static Vec3 sub(Vec3 a, Vec3 b)
{
	return {a.x - b.x, a.y - b.y, a.z - b.z};
}

static Vec3 scale(Vec3 a, double s)
{
	return {a.x * s, a.y * s, a.z * s};
}

static double dot(Vec3 a, Vec3 b)
{
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

static Vec3 cross(Vec3 a, Vec3 b)
{
	return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

static double len(Vec3 a)
{
	return sqrt(dot(a, a));
}

static Vec3 norm(Vec3 a)
{
	double l = len(a);
	if (l <= 1e-20)
		return {0.0, 0.0, 1.0};
	return scale(a, 1.0 / l);
}

static Vec3 at(const float* positions, unsigned index)
{
	const float* p = positions + size_t(index) * 3;
	return {p[0], p[1], p[2]};
}

struct Tri
{
	unsigned i0, i1, i2;
	float bmin[3];
	float bmax[3];
};

struct Hit
{
	bool hit;
	double t;
	double z;
	unsigned i0, i1, i2;
};

static void buildTris(const float* positions, size_t vertex_count, const unsigned int* indices, size_t index_count, std::vector<Tri>& tris)
{
	tris.clear();
	if (!positions || !indices)
		return;
	for (size_t i = 0; i + 2 < index_count; i += 3)
	{
		unsigned i0 = indices[i];
		unsigned i1 = indices[i + 1];
		unsigned i2 = indices[i + 2];
		if (i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count)
			continue;
		Vec3 a = at(positions, i0);
		Vec3 b = at(positions, i1);
		Vec3 c = at(positions, i2);
		Tri tri;
		tri.i0 = i0;
		tri.i1 = i1;
		tri.i2 = i2;
		tri.bmin[0] = float(fmin(a.x, fmin(b.x, c.x)));
		tri.bmin[1] = float(fmin(a.y, fmin(b.y, c.y)));
		tri.bmin[2] = float(fmin(a.z, fmin(b.z, c.z)));
		tri.bmax[0] = float(fmax(a.x, fmax(b.x, c.x)));
		tri.bmax[1] = float(fmax(a.y, fmax(b.y, c.y)));
		tri.bmax[2] = float(fmax(a.z, fmax(b.z, c.z)));
		tris.push_back(tri);
	}
}

static bool rayAabb(Vec3 O, Vec3 D, const float bmin[3], const float bmax[3], double tcap)
{
	double tmin = 0.0;
	double tmax = tcap;
	double o[3] = {O.x, O.y, O.z};
	double d[3] = {D.x, D.y, D.z};
	for (int a = 0; a < 3; ++a)
	{
		if (fabs(d[a]) < 1e-12)
		{
			if (o[a] < bmin[a] || o[a] > bmax[a])
				return false;
			continue;
		}
		double inv = 1.0 / d[a];
		double t1 = (bmin[a] - o[a]) * inv;
		double t2 = (bmax[a] - o[a]) * inv;
		if (t1 > t2)
		{
			double tmp = t1;
			t1 = t2;
			t2 = tmp;
		}
		if (t1 > tmin)
			tmin = t1;
		if (t2 < tmax)
			tmax = t2;
		if (tmin > tmax)
			return false;
	}
	return true;
}

// Möller–Trumbore. u,v are barycentrics of vertices 1 and 2. t is the ray parameter.
static bool rayTriangle(Vec3 O, Vec3 D, Vec3 v0, Vec3 v1, Vec3 v2, double& t, double& u, double& v)
{
	Vec3 e1 = sub(v1, v0);
	Vec3 e2 = sub(v2, v0);
	Vec3 h = cross(D, e2);
	double a = dot(e1, h);
	if (fabs(a) < kDetEps)
		return false;
	double f = 1.0 / a;
	Vec3 s = sub(O, v0);
	u = f * dot(s, h);
	if (u < -kBaryEps || u > 1.0 + kBaryEps)
		return false;
	Vec3 q = cross(s, e1);
	v = f * dot(D, q);
	if (v < -kBaryEps || u + v > 1.0 + kBaryEps)
		return false;
	t = f * dot(e2, q);
	return t > kTEps;
}

static double cameraZ(const float view_z[4], Vec3 p)
{
	return view_z[0] * p.x + view_z[1] * p.y + view_z[2] * p.z + view_z[3];
}

static Hit closestHit(const float* positions, const std::vector<Tri>& tris, Vec3 O, Vec3 D, const float view_z[4])
{
	Hit best = {};
	best.hit = false;
	best.t = 1e30;
	for (size_t i = 0; i < tris.size(); ++i)
	{
		const Tri& tri = tris[i];
		if (!rayAabb(O, D, tri.bmin, tri.bmax, best.t))
			continue;
		Vec3 v0 = at(positions, tri.i0);
		Vec3 v1 = at(positions, tri.i1);
		Vec3 v2 = at(positions, tri.i2);
		double t, u, v;
		if (!rayTriangle(O, D, v0, v1, v2, t, u, v))
			continue;
		if (t >= best.t)
			continue;
		best.hit = true;
		best.t = t;
		best.i0 = tri.i0;
		best.i1 = tri.i1;
		best.i2 = tri.i2;
		best.z = cameraZ(view_z, add(O, scale(D, t)));
	}
	return best;
}

// dL/dt scattered onto the three vertices. t = numer/denom with
// N = e1 × e2, denom = D · N, numer = (x0 - O) · N.
static void accumulateDt(Vec3 x0, Vec3 x1, Vec3 x2, Vec3 O, Vec3 D, double dL_dt, double* g0, double* g1, double* g2)
{
	Vec3 e1 = sub(x1, x0);
	Vec3 e2 = sub(x2, x0);
	Vec3 N = cross(e1, e2);
	double denom = dot(D, N);
	double numer = dot(sub(x0, O), N);
	double denom2 = denom * denom;
	if (denom2 < 1e-30)
		return;

	double* gs[3] = {g0, g1, g2};
	for (int vi = 0; vi < 3; ++vi)
	{
		for (int ax = 0; ax < 3; ++ax)
		{
			Vec3 dx[3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
			(&dx[vi].x)[ax] = 1.0;
			Vec3 de1 = sub(dx[1], dx[0]);
			Vec3 de2 = sub(dx[2], dx[0]);
			Vec3 dN = add(cross(de1, e2), cross(e1, de2));
			double ddenom = dot(D, dN);
			double dnumer = dot(dx[0], N) + dot(sub(x0, O), dN);
			double dt = (dnumer * denom - numer * ddenom) / denom2;
			gs[vi][ax] += dL_dt * dt;
		}
	}
}

static bool planeT(Vec3 O, Vec3 D, Vec3 point, Vec3 normal, double& t_plane)
{
	double denom = dot(D, normal);
	if (fabs(denom) < 1e-12)
		return false;
	t_plane = dot(sub(point, O), normal) / denom;
	return true;
}

static void basis(Vec3 eye, Vec3 center, Vec3 up, Vec3& s, Vec3& u, Vec3& f)
{
	f = norm(sub(center, eye));
	s = norm(cross(f, up));
	u = cross(s, f);
}

static void buildCameraRays(const ClodLossCamera& cam, std::vector<ClodLossRay>& rays)
{
	rays.clear();
	if (cam.resolution < 1)
		return;
	Vec3 eye = v3(cam.eye[0], cam.eye[1], cam.eye[2]);
	Vec3 center = v3(cam.center[0], cam.center[1], cam.center[2]);
	Vec3 up = v3(cam.up[0], cam.up[1], cam.up[2]);
	Vec3 s, u, f;
	basis(eye, center, up, s, u, f);

	double fovy = cam.fovy_deg * M_PI / 180.0;
	double cot_half = 1.0 / tan(fovy * 0.5);
	float view_z[4] = {float(-f.x), float(-f.y), float(-f.z), float(dot(f, eye))};
	int res = cam.resolution;
	rays.reserve(size_t(res * res));
	for (int py = 0; py < res; ++py)
	{
		for (int px = 0; px < res; ++px)
		{
			double ndc_x = ((px + 0.5) / double(res)) * 2.0 - 1.0;
			double ndc_y = 1.0 - ((py + 0.5) / double(res)) * 2.0;
			Vec3 dir = add(f, add(scale(s, ndc_x / cot_half), scale(u, ndc_y / cot_half)));
			ClodLossRay ray = {};
			ray.origin[0] = float(eye.x);
			ray.origin[1] = float(eye.y);
			ray.origin[2] = float(eye.z);
			ray.direction[0] = float(dir.x);
			ray.direction[1] = float(dir.y);
			ray.direction[2] = float(dir.z);
			ray.view_z[0] = view_z[0];
			ray.view_z[1] = view_z[1];
			ray.view_z[2] = view_z[2];
			ray.view_z[3] = view_z[3];
			ray.plane_point[0] = float(center.x);
			ray.plane_point[1] = float(center.y);
			ray.plane_point[2] = float(center.z);
			ray.plane_normal[0] = float(f.x);
			ray.plane_normal[1] = float(f.y);
			ray.plane_normal[2] = float(f.z);
			rays.push_back(ray);
		}
	}
}

} // namespace

int clodLossWriteCameraRays(const ClodLossCamera* camera, ClodLossRay* rays, int capacity)
{
	if (!camera || !rays || capacity <= 0)
		return 0;
	std::vector<ClodLossRay> built;
	buildCameraRays(*camera, built);
	if (int(built.size()) > capacity)
		return 0;
	if (!built.empty())
		memcpy(rays, built.data(), sizeof(ClodLossRay) * built.size());
	return int(built.size());
}

void clodAppearanceReference(
    const float* ref_positions,
    const unsigned int* ref_indices,
    size_t ref_index_count,
    const ClodLossRay* rays,
    int ray_count,
    ClodRayHit* hits)
{
	if (!hits || !rays || ray_count <= 0)
		return;
	size_t ref_count = 0;
	for (size_t i = 0; i < ref_index_count; ++i)
		if (ref_indices && ref_indices[i] + 1 > ref_count)
			ref_count = ref_indices[i] + 1;
	std::vector<Tri> ref_tris;
	buildTris(ref_positions, ref_count, ref_indices, ref_index_count, ref_tris);
	for (int r = 0; r < ray_count; ++r)
	{
		Vec3 O = v3(rays[r].origin[0], rays[r].origin[1], rays[r].origin[2]);
		Vec3 D = v3(rays[r].direction[0], rays[r].direction[1], rays[r].direction[2]);
		Hit hit = {};
		if (dot(D, D) >= 1e-20)
			hit = closestHit(ref_positions, ref_tris, O, D, rays[r].view_z);
		hits[r].hit = hit.hit ? 1 : 0;
		hits[r].z = float(hit.z);
	}
}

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
    const ClodRayHit* ref_hits)
{
	if (grad && vertex_count)
		memset(grad, 0, sizeof(float) * vertex_count * 3);
	if (!rays || ray_count <= 0 || !cut_positions || !ref_positions)
		return 0.f;

	std::vector<Tri> cut_tris;
	std::vector<Tri> ref_tris;
	buildTris(cut_positions, vertex_count, cut_indices, cut_index_count, cut_tris);
	// Reference positions are indexed on their own buffer; vertex count is the max index + 1
	// only if the caller packed them densely. Scan the index buffer.
	size_t ref_count = 0;
	if (!ref_hits)
	{
		for (size_t i = 0; i < ref_index_count; ++i)
			if (ref_indices && ref_indices[i] + 1 > ref_count)
				ref_count = ref_indices[i] + 1;
		buildTris(ref_positions, ref_count, ref_indices, ref_index_count, ref_tris);
	}

	std::vector<double> gacc;
	if (grad)
		gacc.assign(vertex_count * 3, 0.0);
	double loss_sum = 0.0;

	for (int r = 0; r < ray_count; ++r)
	{
		const ClodLossRay& ray = rays[r];
		Vec3 O = v3(ray.origin[0], ray.origin[1], ray.origin[2]);
		Vec3 D = v3(ray.direction[0], ray.direction[1], ray.direction[2]);
		if (dot(D, D) < 1e-20)
			continue;

		Hit ref = {};
		if (ref_hits)
		{
			ref.hit = ref_hits[r].hit != 0;
			ref.z = ref_hits[r].z;
		}
		else
			ref = closestHit(ref_positions, ref_tris, O, D, ray.view_z);
		Hit cut = closestHit(cut_positions, cut_tris, O, D, ray.view_z);

		if (ref.hit && cut.hit)
		{
			double dz = cut.z - ref.z;
			loss_sum += fabs(dz);
			if (grad && dz != 0.0)
			{
				double sgn = dz > 0.0 ? 1.0 : -1.0;
				double dzdt = ray.view_z[0] * D.x + ray.view_z[1] * D.y + ray.view_z[2] * D.z;
				Vec3 x0 = at(cut_positions, cut.i0);
				Vec3 x1 = at(cut_positions, cut.i1);
				Vec3 x2 = at(cut_positions, cut.i2);
				accumulateDt(x0, x1, x2, O, D, sgn * dzdt, &gacc[cut.i0 * 3], &gacc[cut.i1 * 3], &gacc[cut.i2 * 3]);
			}
		}
		else if (ref.hit && !cut.hit)
		{
			loss_sum += kMiss;
		}
		else if (cut.hit && !ref.hit)
		{
			loss_sum += kMiss;
			double t_plane = 0.0;
			Vec3 plane_p = v3(ray.plane_point[0], ray.plane_point[1], ray.plane_point[2]);
			Vec3 plane_n = v3(ray.plane_normal[0], ray.plane_normal[1], ray.plane_normal[2]);
			if (planeT(O, D, plane_p, plane_n, t_plane))
			{
				double delta = cut.t - t_plane;
				double d2 = dot(D, D);
				loss_sum += double(kSil) * delta * delta * d2;
				if (grad)
				{
					double dL_dt = double(kSil) * 2.0 * delta * d2;
					Vec3 x0 = at(cut_positions, cut.i0);
					Vec3 x1 = at(cut_positions, cut.i1);
					Vec3 x2 = at(cut_positions, cut.i2);
					accumulateDt(x0, x1, x2, O, D, dL_dt, &gacc[cut.i0 * 3], &gacc[cut.i1 * 3], &gacc[cut.i2 * 3]);
				}
			}
		}
	}

	double inv = 1.0 / double(ray_count);
	if (grad)
	{
		for (size_t i = 0; i < gacc.size(); ++i)
			grad[i] = float(gacc[i] * inv);
	}
	return float(loss_sum * inv);
}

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
    float* grad)
{
	if (grad && vertex_count)
		memset(grad, 0, sizeof(float) * vertex_count * 3);
	if (!cameras || camera_count <= 0)
		return 0.f;

	std::vector<double> gacc;
	if (grad)
		gacc.assign(vertex_count * 3, 0.0);
	std::vector<float> tmp;
	if (grad)
		tmp.resize(vertex_count * 3);

	double loss_sum = 0.0;
	double ray_sum = 0.0;
	for (int c = 0; c < camera_count; ++c)
	{
		std::vector<ClodLossRay> rays;
		buildCameraRays(cameras[c], rays);
		if (rays.empty())
			continue;
		float part = clodAppearanceLossRays(
		    cut_positions, vertex_count, cut_indices, cut_index_count,
		    ref_positions, ref_indices, ref_index_count,
		    rays.data(), int(rays.size()), grad ? tmp.data() : NULL);
		loss_sum += double(part) * double(rays.size());
		ray_sum += double(rays.size());
		if (grad)
		{
			for (size_t i = 0; i < tmp.size(); ++i)
				gacc[i] += double(tmp[i]) * double(rays.size());
		}
	}
	if (ray_sum <= 0.0)
		return 0.f;
	if (grad)
	{
		for (size_t i = 0; i < gacc.size(); ++i)
			grad[i] = float(gacc[i] / ray_sum);
	}
	return float(loss_sum / ray_sum);
}
