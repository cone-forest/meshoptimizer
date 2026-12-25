// CUDA target pass for cluster LOD cuts imported from this fork.
// Depth is a positive view-space z, stored as IEEE bits and reduced with atomicMin.
#include <cuda_runtime.h>

#include <stdint.h>

struct GpuCluster
{
	int vert_offset;
	int vert_count;
	int index_offset;
	int index_count;
};

struct GpuSelected
{
	int cluster;
	int scratch_offset;
};

struct GpuCamera
{
	float view[16];
	float cot_half;
	float znear;
	int width;
	int height;
};

__global__ void clearDepthKernel(unsigned int* depth, int n)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n)
		depth[i] = 0x7f800000u;
}

__global__ void transformSelectedKernel(const float* positions, const GpuCluster* clusters, const GpuSelected* selected, int nsel, GpuCamera cam, float* screen)
{
	int s = blockIdx.x;
	if (s >= nsel)
		return;
	GpuSelected sel = selected[s];
	GpuCluster cl = clusters[sel.cluster];
	for (int i = threadIdx.x; i < cl.vert_count; i += blockDim.x)
	{
		const float* p = positions + (cl.vert_offset + i) * 3;
		float x = p[0], y = p[1], z = p[2];
		float vx = cam.view[0] * x + cam.view[4] * y + cam.view[8] * z + cam.view[12];
		float vy = cam.view[1] * x + cam.view[5] * y + cam.view[9] * z + cam.view[13];
		float vz = cam.view[2] * x + cam.view[6] * y + cam.view[10] * z + cam.view[14];
		float depth = -vz;
		float sx = 0.f, sy = 0.f, sz = depth;
		if (depth > cam.znear)
		{
			float ndc_x = cam.cot_half * vx / depth;
			float ndc_y = cam.cot_half * vy / depth;
			sx = (ndc_x * 0.5f + 0.5f) * float(cam.width);
			sy = (1.f - (ndc_y * 0.5f + 0.5f)) * float(cam.height);
		}
		else
		{
			sz = -1.f;
		}
		float* o = screen + (sel.scratch_offset + i) * 3;
		o[0] = sx;
		o[1] = sy;
		o[2] = sz;
	}
}

__device__ float edgeFn(float ax, float ay, float bx, float by, float cx, float cy)
{
	return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
}

__device__ bool topLeft(float ax, float ay, float bx, float by)
{
	return (by > ay) || (by == ay && bx < ax);
}

__global__ void rasterSelectedKernel(const float* screen, const unsigned int* indices, const GpuCluster* clusters, const GpuSelected* selected, const int* tri_cluster, const int* tri_local, int ntri, GpuCamera cam, unsigned int* depth)
{
	int tri = blockIdx.x;
	if (tri >= ntri)
		return;
	int s = tri_cluster[tri];
	GpuSelected sel = selected[s];
	GpuCluster cl = clusters[sel.cluster];
	int local = tri_local[tri] * 3;
	unsigned int i0 = indices[cl.index_offset + local + 0];
	unsigned int i1 = indices[cl.index_offset + local + 1];
	unsigned int i2 = indices[cl.index_offset + local + 2];
	const float* a = screen + (sel.scratch_offset + int(i0)) * 3;
	const float* b = screen + (sel.scratch_offset + int(i1)) * 3;
	const float* c = screen + (sel.scratch_offset + int(i2)) * 3;
	if (a[2] <= cam.znear || b[2] <= cam.znear || c[2] <= cam.znear)
		return;

	float minx = fminf(a[0], fminf(b[0], c[0]));
	float maxx = fmaxf(a[0], fmaxf(b[0], c[0]));
	float miny = fminf(a[1], fminf(b[1], c[1]));
	float maxy = fmaxf(a[1], fmaxf(b[1], c[1]));
	int x0 = (int)floorf(minx), x1 = (int)ceilf(maxx), y0 = (int)floorf(miny), y1 = (int)ceilf(maxy);
	x0 = x0 < 0 ? 0 : x0;
	y0 = y0 < 0 ? 0 : y0;
	x1 = x1 > cam.width ? cam.width : x1;
	y1 = y1 > cam.height ? cam.height : y1;
	if (x0 >= x1 || y0 >= y1)
		return;
	float area = edgeFn(a[0], a[1], b[0], b[1], c[0], c[1]);
	if (fabsf(area) < 1e-8f)
		return;
	float inv = 1.f / area;
	int bw = x1 - x0;
	int bh = y1 - y0;
	int pixels = bw * bh;
	for (int p = threadIdx.x; p < pixels; p += blockDim.x)
	{
		int x = x0 + (p % bw);
		int y = y0 + (p / bw);
		float px = float(x) + 0.5f;
		float py = float(y) + 0.5f;
		float w0 = edgeFn(b[0], b[1], c[0], c[1], px, py);
		float w1 = edgeFn(c[0], c[1], a[0], a[1], px, py);
		float w2 = edgeFn(a[0], a[1], b[0], b[1], px, py);
		bool pass0 = (w0 > 0.f) || (w0 == 0.f && topLeft(b[0], b[1], c[0], c[1]));
		bool pass1 = (w1 > 0.f) || (w1 == 0.f && topLeft(c[0], c[1], a[0], a[1]));
		bool pass2 = (w2 > 0.f) || (w2 == 0.f && topLeft(a[0], a[1], b[0], b[1]));
		if (!(pass0 && pass1 && pass2))
			continue;
		float z = (w0 * a[2] + w1 * b[2] + w2 * c[2]) * inv;
		atomicMin(depth + y * cam.width + x, __float_as_uint(z));
	}
}

extern "C" int clodGpuClear(unsigned int* depth, int n, cudaStream_t stream)
{
	int threads = 256;
	int blocks = (n + threads - 1) / threads;
	clearDepthKernel<<<blocks, threads, 0, stream>>>(depth, n);
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

extern "C" int clodGpuTransform(const float* positions, const GpuCluster* clusters, const GpuSelected* selected, int nsel, GpuCamera cam, float* screen, cudaStream_t stream)
{
	if (nsel <= 0)
		return 0;
	transformSelectedKernel<<<nsel, 64, 0, stream>>>(positions, clusters, selected, nsel, cam, screen);
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

extern "C" int clodGpuRaster(const float* screen, const unsigned int* indices, const GpuCluster* clusters, const GpuSelected* selected, const int* tri_cluster, const int* tri_local, int ntri, GpuCamera cam, unsigned int* depth, cudaStream_t stream)
{
	if (ntri <= 0)
		return 0;
	rasterSelectedKernel<<<ntri, 128, 0, stream>>>(screen, indices, clusters, selected, tri_cluster, tri_local, ntri, cam, depth);
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
