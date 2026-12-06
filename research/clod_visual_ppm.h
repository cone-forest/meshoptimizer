#pragma once
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>
#include <string>
#include <vector>

struct SoftFrame
{
	int w, h;
	std::vector<float> z;
	std::vector<uint8_t> rgb;
	SoftFrame(int W, int H) : w(W), h(H), z(size_t(W * H), 1e30f), rgb(size_t(W * H * 3), 0)
	{
		for (int i = 0; i < W * H; ++i)
		{
			rgb[i * 3 + 0] = 20;
			rgb[i * 3 + 1] = 22;
			rgb[i * 3 + 2] = 28;
		}
	}
};

inline void softLookAt(float eyex, float eyey, float eyez, float cx, float cy, float cz, float m[16])
{
	float fx = cx - eyex, fy = cy - eyey, fz = cz - eyez;
	float fl = sqrtf(fx * fx + fy * fy + fz * fz);
	fx /= fl; fy /= fl; fz /= fl;
	float upx = 0, upy = 1, upz = 0;
	float sx = fy * upz - fz * upy, sy = fz * upx - fx * upz, sz = fx * upy - fy * upx;
	float sl = sqrtf(sx * sx + sy * sy + sz * sz);
	if (sl < 1e-8f)
	{
		upx = 0; upy = 0; upz = 1;
		sx = fy * upz - fz * upy; sy = fz * upx - fx * upz; sz = fx * upy - fy * upx;
		sl = sqrtf(sx * sx + sy * sy + sz * sz);
	}
	sx /= sl; sy /= sl; sz /= sl;
	float ux = sy * fz - sz * fy, uy = sz * fx - sx * fz, uz = sx * fy - sy * fx;
	m[0] = sx; m[1] = ux; m[2] = -fx; m[3] = 0;
	m[4] = sy; m[5] = uy; m[6] = -fy; m[7] = 0;
	m[8] = sz; m[9] = uz; m[10] = -fz; m[11] = 0;
	m[12] = -(sx * eyex + sy * eyey + sz * eyez);
	m[13] = -(ux * eyex + uy * eyey + uz * eyez);
	m[14] = (fx * eyex + fy * eyey + fz * eyez);
	m[15] = 1;
}

inline void softRasterCut(SoftFrame& frame, const float* pos, size_t vcount, const unsigned int* idx, size_t icount,
    float eyex, float eyey, float eyez, float lx, float ly, float lz, float fovy_deg, float znear,
    const uint8_t* tex, int tw, int th)
{
	float view[16];
	softLookAt(eyex, eyey, eyez, lx, ly, lz, view);
	float f = 1.f / tanf(fovy_deg * 3.14159265f / 180.f * 0.5f);
	float aspect = float(frame.w) / float(frame.h);

	std::vector<float> scr(vcount * 3);
	float minx = pos[0], maxx = pos[0], miny = pos[1], maxy = pos[1], minz = pos[2], maxz = pos[2];
	for (size_t i = 0; i < vcount; ++i)
	{
		float x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
		minx = fminf(minx, x); maxx = fmaxf(maxx, x);
		miny = fminf(miny, y); maxy = fmaxf(maxy, y);
		minz = fminf(minz, z); maxz = fmaxf(maxz, z);
		float X = view[0] * x + view[4] * y + view[8] * z + view[12];
		float Y = view[1] * x + view[5] * y + view[9] * z + view[13];
		float Z = view[2] * x + view[6] * y + view[10] * z + view[14];
		float zneg = -Z;
		if (zneg < znear * 0.5f)
			zneg = znear * 0.5f;
		float sx = (f / aspect) * X / zneg;
		float sy = f * Y / zneg;
		scr[i * 3 + 0] = (sx * 0.5f + 0.5f) * (frame.w - 1);
		scr[i * 3 + 1] = (1.f - (sy * 0.5f + 0.5f)) * (frame.h - 1);
		scr[i * 3 + 2] = zneg;
	}
	float ex = fmaxf(1e-6f, maxx - minx), ez = fmaxf(1e-6f, maxz - minz);
	float Lx = 0.35f, Ly = 0.85f, Lz = 0.4f;
	float Ll = sqrtf(Lx * Lx + Ly * Ly + Lz * Lz);
	Lx /= Ll; Ly /= Ll; Lz /= Ll;

	auto sample = [&](float u, float v, float& r, float& g, float& b) {
		u = u - floorf(u);
		v = v - floorf(v);
		int tx = int(u * (tw - 1));
		int ty = int((1.f - v) * (th - 1));
		const uint8_t* p = tex + (ty * tw + tx) * 3;
		r = p[0] / 255.f; g = p[1] / 255.f; b = p[2] / 255.f;
	};

	for (size_t t = 0; t + 2 < icount; t += 3)
	{
		unsigned i0 = idx[t], i1 = idx[t + 1], i2 = idx[t + 2];
		float *a = &scr[i0 * 3], *b = &scr[i1 * 3], *c = &scr[i2 * 3];
		if (a[2] <= znear * 0.25f || b[2] <= znear * 0.25f || c[2] <= znear * 0.25f)
			continue;
		int minpx = int(floorf(fminf(a[0], fminf(b[0], c[0]))));
		int maxpx = int(ceilf(fmaxf(a[0], fmaxf(b[0], c[0]))));
		int minpy = int(floorf(fminf(a[1], fminf(b[1], c[1]))));
		int maxpy = int(ceilf(fmaxf(a[1], fmaxf(b[1], c[1]))));
		minpx = std::max(0, minpx); maxpx = std::min(frame.w - 1, maxpx);
		minpy = std::max(0, minpy); maxpy = std::min(frame.h - 1, maxpy);
		if (minpx > maxpx || minpy > maxpy)
			continue;
		float area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
		if (fabsf(area) < 1e-8f)
			continue;
		float wx0 = pos[i0 * 3], wy0 = pos[i0 * 3 + 1], wz0 = pos[i0 * 3 + 2];
		float wx1 = pos[i1 * 3], wy1 = pos[i1 * 3 + 1], wz1 = pos[i1 * 3 + 2];
		float wx2 = pos[i2 * 3], wy2 = pos[i2 * 3 + 1], wz2 = pos[i2 * 3 + 2];
		float nx = (wy1 - wy0) * (wz2 - wz0) - (wz1 - wz0) * (wy2 - wy0);
		float ny = (wz1 - wz0) * (wx2 - wx0) - (wx1 - wx0) * (wz2 - wz0);
		float nz = (wx1 - wx0) * (wy2 - wy0) - (wy1 - wy0) * (wx2 - wx0);
		float nl = sqrtf(nx * nx + ny * ny + nz * nz);
		if (nl < 1e-12f)
			continue;
		nx /= nl; ny /= nl; nz /= nl;
		float ndl = fmaxf(0.f, nx * Lx + ny * Ly + nz * Lz);
		float shade = 0.22f + 0.78f * ndl;
		float u0 = (wx0 - minx) / ex, v0 = (wz0 - minz) / ez;
		float u1 = (wx1 - minx) / ex, v1 = (wz1 - minz) / ez;
		float u2 = (wx2 - minx) / ex, v2 = (wz2 - minz) / ez;

		for (int y = minpy; y <= maxpy; ++y)
		{
			for (int x = minpx; x <= maxpx; ++x)
			{
				float b0 = ((b[0] - x) * (c[1] - y) - (c[0] - x) * (b[1] - y)) / area;
				float b1 = ((c[0] - x) * (a[1] - y) - (a[0] - x) * (c[1] - y)) / area;
				float b2 = 1.f - b0 - b1;
				if (b0 < 0 || b1 < 0 || b2 < 0)
					continue;
				float z = b0 * a[2] + b1 * b[2] + b2 * c[2];
				int pi = y * frame.w + x;
				if (z >= frame.z[pi])
					continue;
				frame.z[pi] = z;
				float uu = b0 * u0 + b1 * u1 + b2 * u2;
				float vv = b0 * v0 + b1 * v1 + b2 * v2;
				float r, g, bl;
				sample(uu, vv, r, g, bl);
				frame.rgb[pi * 3 + 0] = uint8_t(std::min(255.f, r * shade * 255.f));
				frame.rgb[pi * 3 + 1] = uint8_t(std::min(255.f, g * shade * 255.f));
				frame.rgb[pi * 3 + 2] = uint8_t(std::min(255.f, bl * shade * 255.f));
			}
		}
	}
}

inline bool writePPM(const char* path, const SoftFrame& frame)
{
	FILE* f = fopen(path, "wb");
	if (!f)
		return false;
	fprintf(f, "P6\n%d %d\n255\n", frame.w, frame.h);
	fwrite(frame.rgb.data(), 1, frame.rgb.size(), f);
	fclose(f);
	return true;
}

inline void makeCheckerTex(std::vector<uint8_t>& tex, int n, int cells)
{
	tex.resize(size_t(n * n * 3));
	int cell = n / cells;
	for (int y = 0; y < n; ++y)
		for (int x = 0; x < n; ++x)
		{
			int c = ((x / cell) + (y / cell)) & 1;
			uint8_t* p = &tex[(y * n + x) * 3];
			float g = 0.85f + 0.15f * (y / float(n));
			if (c)
			{
				p[0] = uint8_t(0.92f * g * 255); p[1] = uint8_t(0.88f * g * 255); p[2] = uint8_t(0.78f * g * 255);
			}
			else
			{
				p[0] = uint8_t(0.22f * g * 255); p[1] = uint8_t(0.35f * g * 255); p[2] = uint8_t(0.55f * g * 255);
			}
		}
}
