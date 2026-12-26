struct Slope {
    float h, x, z;
};

static __device__ __forceinline__ unsigned scramble(unsigned v) {
    v = v * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28) + 4)) ^ v) * 277803737u;
    return (v >> 22) ^ v;
}

static __device__ __forceinline__ float chance(int x, int z, int seed) { return scramble(x + scramble(z + scramble(seed))) / 4294967296.0f; }

static __device__ Slope waves(float x, float z, int seed) {
    int i = (int)floorf(x), j = (int)floorf(z);
    float fx = x - i, fz = z - j, corners[4][2];
    for (int k = 0; k < 4; k++) {
        float a = 6.2831853f * chance(i + (k & 1), j + (k >> 1), seed);
        corners[k][0] = cosf(a);
        corners[k][1] = sinf(a);
    }
    float ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10), uz = fz * fz * fz * (fz * (fz * 6 - 15) + 10);
    float dux = 30 * fx * fx * (fx * (fx - 2) + 1), duz = 30 * fz * fz * (fz * (fz - 2) + 1);
    float a = corners[0][0] * fx + corners[0][1] * fz, b = corners[1][0] * (fx - 1) + corners[1][1] * fz;
    float c = corners[2][0] * fx + corners[2][1] * (fz - 1), d = corners[3][0] * (fx - 1) + corners[3][1] * (fz - 1), twist = a - b - c + d;
    return {
        1.5f * (a + ux * (b - a) + uz * (c - a) + ux * uz * twist),
        1.5f * (corners[0][0] + ux * (corners[1][0] - corners[0][0]) + uz * (corners[2][0] - corners[0][0]) + ux * uz * (corners[0][0] - corners[1][0] - corners[2][0] + corners[3][0]) + dux * (b - a + uz * twist)),
        1.5f * (corners[0][1] + ux * (corners[1][1] - corners[0][1]) + uz * (corners[2][1] - corners[0][1]) + ux * uz * (corners[0][1] - corners[1][1] - corners[2][1] + corners[3][1]) + duz * (c - a + ux * twist)),
    };
}

static __device__ float layered(float x, float z, int seed, int octaves) {
    float total = 0, amplitude = 0.55f;
    for (int k = 0; k < octaves; k++) {
        total += amplitude * waves(x, z, seed + k).h;
        x *= 2.03f;
        z *= 2.03f;
        amplitude *= 0.5f;
    }
    return total;
}

static __device__ Slope gullies(float x, float z, float down_x, float down_z, int seed) {
    const float turn = 6.2831853f;
    int i = (int)floorf(x), j = (int)floorf(z);
    float fx = x - i, fz = z - j, total = 0;
    Slope result = {0, 0, 0};
    for (int v = -1; v <= 2; v++) {
        for (int u = -1; u <= 2; u++) {
            float px = fx - u + 0.5f * chance(i + u, j + v, seed), pz = fz - v + 0.5f * chance(i + u, j + v, seed + 1);
            float weight = expf(-2 * (px * px + pz * pz)), phase = turn * (px * down_x + pz * down_z);
            total += weight;
            result.h += weight * cosf(phase);
            result.x -= weight * sinf(phase) * down_x * turn;
            result.z -= weight * sinf(phase) * down_z * turn;
        }
    }
    return {result.h / total, result.x / total, result.z / total};
}

static __device__ float uplift(float x, float z, Image peaks, int count) {
    float wx = x + 520 * layered(x / 3100, z / 3100, 11, 4), wz = z + 520 * layered(x / 3100, z / 3100, 23, 4), total = GROUND;
    for (int p = 0; p < count; p++) {
        Image peak = peaks + 6 * p;
        float dx = wx - peak[0], dz = wz - peak[1], away = 0;
        for (int k = 0; k < 5; k++) {
            float a = peak[5] + 1.2566f * k + 0.7f * (chance(p, k, 5) - 0.5f);
            away = fmaxf(away, (dx * cosf(a) + dz * sinf(a)) * (0.88f + 0.34f * chance(p, k, 9)));
        }
        float h = peak[2] - peak[3] * peak[4] * (1 - expf(-away / peak[4]));
        float gap = 130, blend = saturate(0.5f + 0.5f * (h - total) / gap);
        total = mix(total, h, blend) + gap * blend * (1 - blend);
    }
    float ridges = 0, amplitude = 1, u = x / 3300, v = z / 3300, carry = 1;
    for (int k = 0; k < 4; k++) {
        float r = 1 - fabsf(waves(u, v, 40 + k).h);
        r *= r * carry;
        ridges += r * amplitude;
        carry = saturate(r * 1.6f);
        amplitude *= 0.46f;
        u = u * 2.1f + 3.7f;
        v = v * 2.1f - 1.9f;
    }
    float body = smoothstep(GROUND, GROUND + 1500.0f, total);
    float summit = expf(-square(x / 900) - square((z - SUMMIT_DISTANCE) / 900));
    return total + (ridges - 0.95f) * 430 * mix(0.25f, 1.0f, body) * (1 - 0.85f * summit) + 260 * expf(-sqrtf(square(x / 420) + square((z - SUMMIT_DISTANCE) / 420)));
}

extern "C" __global__ void rise(float* output, Image peaks, int count, int first, int rows, int columns) {
    PIXEL(rows, columns)
    float x = (column - columns / 2) * CELL, z = (row + first) * CELL + NEAR, e = 14;
    float h = uplift(x, z, peaks, count);
    float gx = (uplift(x + e, z, peaks, count) - uplift(x - e, z, peaks, count)) / (2 * e), gz = (uplift(x, z + e, peaks, count) - uplift(x, z - e, peaks, count)) / (2 * e);
    float steep = smoothstep(0.12f, 0.75f, sqrtf(gx * gx + gz * gz)), length = 1250, amplitude = 135;
    for (int k = 0; k < 7; k++) {
        float slope = sqrtf(gx * gx + gz * gz) + 1e-4f, pull = fminf(1.0f, slope * 1.6f) / slope;
        Slope g = gullies(x / length, z / length, gz * pull, -gx * pull, 70 + 3 * k);
        float a = amplitude * steep;
        h += a * (g.h - 0.15f);
        gx += a * g.x / length;
        gz += a * g.z / length;
        amplitude *= 0.48f;
        length *= 0.50f;
    }
    output[index] = h + 5 * layered(x / 60, z / 60, 90, 3);
}

static __device__ __forceinline__ float ground(Image map, int cells, float x, float z) {
    float u = clamp(x / CELL + cells / 2, 0.0f, cells - 1.001f), v = clamp((z - NEAR) / CELL, 0.0f, cells - 1.001f);
    int i = (int)u, j = (int)v;
    return bilinear(map + j * cells + i, cells, 1, 1, u - i, v - j);
}

static __device__ float smooth_ground(Image map, int cells, float x, float z) {
    float u = clamp(x / CELL + cells / 2, 1.0f, cells - 3.0f), v = clamp((z - NEAR) / CELL, 1.0f, cells - 3.0f), total = 0, across[4], down[4];
    int i = (int)u, j = (int)v;
    float* weights[2] = {across, down};
    for (int k = 0; k < 2; k++) {
        float a = k ? v - j : u - i, b = 1 - a;
        weights[k][0] = b * b * b / 6;
        weights[k][1] = (3 * a * a * a - 6 * a * a + 4) / 6;
        weights[k][2] = (3 * b * b * b - 6 * b * b + 4) / 6;
        weights[k][3] = a * a * a / 6;
    }
    for (int q = 0; q < 4; q++)
        for (int p = 0; p < 4; p++) total += across[p] * down[q] * map[(j + q - 1) * cells + i + p - 1];
    return total;
}

static __device__ float sunlit(Image map, int cells, float x, float y, float z, float lx, float ly, float lz, float softness) {
    float light = 1, flat = sqrtf(lx * lx + lz * lz);
    for (float s = 1.5f * CELL; s < 7000; s *= 1.07f) {
        float gap = y + ly / flat * s - ground(map, cells, x + lx / flat * s, z + lz / flat * s);
        light = fminf(light, 0.5f + 0.5f * gap / (softness * s));
        if (light <= 0) return 0;
    }
    return light * light * (3 - 2 * light);
}

extern "C" __global__ void light(float* output, Image map, int first, int rows, int cells, double kx, double ky, double kz, double fx, double fy, double fz) {
    PIXEL(rows, cells)
    float x = (column - cells / 2) * CELL, z = (row + first) * CELL + NEAR, y = ground(map, cells, x, z) + 1.5f, open = 0;
    for (int k = 0; k < 12; k++) {
        float a = 0.5235988f * (k + chance(column, row, k)), sine = 0;
        for (float s = 2 * CELL; s < 2600; s *= 1.45f) {
            float rise = (ground(map, cells, x + cosf(a) * s, z + sinf(a) * s) - y) / s;
            sine = fmaxf(sine, rise / sqrtf(1 + rise * rise));
        }
        open += 1 - sine;
    }
    output[index] = sunlit(map, cells, x, y, z, kx, ky, kz, 0.05f);
    output[size + index] = sunlit(map, cells, x, y, z, fx, fy, fz, 0.10f);
    output[2 * size + index] = open / 12;
}

struct Sample {
    float key, fill, sky, distance, snow;
};

static __device__ float snowfield(Image n1, Image n3, float x, float z, bool fine) {
    float side = fabsf(x + 6), bank = 5.4f * smoothstep(12.0f, 62.0f, side) + 1.1f * sample_noise(n1, x / 340 + 0.21f, z / 260 + 0.4f);
    float h = -2.1f - 0.030f * z + bank * smoothstep(8.0f, 60.0f, z) - 0.0011f * square(fmaxf(z - 74, 0.0f));
    h += 0.34f * sample_noise(n1, x / 95 + 0.6f, z / 52) * smoothstep(4.0f, 16.0f, z);
    if (fine) {
        float bend = z + 1.6f * sample_noise(n1, x / 70, z / 70), crest = sample_noise(n1, x / 120 + 0.004f * bend, bend / 30);
        h += 0.085f * crest - 0.034f * fabsf(sample_noise(n1, x / 44 + 0.5f, bend / 13)) + 0.0014f * sample_noise(n3, x / 14, bend / 5);
    }
    return h;
}

static __device__ bool trace_field(Image n1, Image n3, float dx, float dy, const float* key, const float* fill, Sample* s) {
    float before = 2.5f;
    for (float z = 2.5f; z < 190; z *= 1.018f) {
        if (dy * z > snowfield(n1, n3, dx * z, z, true)) {
            before = z;
            continue;
        }
        for (int k = 0; k < 9; k++) {
            float m = 0.5f * (before + z);
            if (dy * m > snowfield(n1, n3, dx * m, m, true)) before = m;
            else z = m;
        }
        float x = dx * z, e = fmaxf(0.025f, z * 0.0016f), h = snowfield(n1, n3, x, z, true);
        float gx = (snowfield(n1, n3, x + e, z, true) - snowfield(n1, n3, x - e, z, true)) / (2 * e), gz = (snowfield(n1, n3, x, z + e, true) - snowfield(n1, n3, x, z - e, true)) / (2 * e);
        float n = 1 / sqrtf(1 + gx * gx + gz * gz), light = 1;
        for (float d = 0.12f; d < 14; d *= 1.35f) light = fminf(light, 0.5f + 6 * (h + key[1] / key[2] * d - snowfield(n1, n3, x + key[0] / key[2] * d, z + d, d < 3)) / d);
        s->key = 0.88f * saturate(light) * fmaxf(0.0f, n * (key[1] - gx * key[0] - gz * key[2]));
        s->fill = 0.88f * fmaxf(0.0f, n * (fill[1] - gx * fill[0] - gz * fill[2]));
        s->sky = 0.88f * (0.5f + 0.5f * n);
        s->distance = z;
        return true;
    }
    return false;
}

static __device__ bool trace_range(Image map, Image lights, int cells, float dx, float dy, const float* key, const float* fill, Sample* s) {
    float before = NEAR;
    for (float z = NEAR; z < NEAR + (cells - 4) * CELL;) {
        float gap = dy * z - ground(map, cells, dx * z, z);
        if (gap > 0) {
            before = z;
            z += fmaxf(0.22f * gap, 0.00035f * z);
            continue;
        }
        for (int k = 0; k < 9; k++) {
            float m = 0.5f * (before + z);
            if (dy * m > ground(map, cells, dx * m, m)) before = m;
            else z = m;
        }
        float x = dx * z, e = fmaxf(CELL * 0.8f, z / LONG_FOCAL / DENSITY * 0.7f), wide = 26, h = smooth_ground(map, cells, x, z);
        float gx = (smooth_ground(map, cells, x + e, z) - smooth_ground(map, cells, x - e, z)) / (2 * e), gz = (smooth_ground(map, cells, x, z + e) - smooth_ground(map, cells, x, z - e)) / (2 * e);
        float right = ground(map, cells, x + wide, z), left = ground(map, cells, x - wide, z), far = ground(map, cells, x, z + wide), near = ground(map, cells, x, z - wide);
        float steep = sqrtf(square((right - left) / (2 * wide)) + square((far - near) / (2 * wide))), hollow = (right + left + far + near - 4 * h) / wide;
        float strata = waves(x / 900 + 7, h / 46 + 0.22f * z / 46, 31).h, patch = layered(x / 130, z / 130, 57, 4);
        float snow = smoothstep(2.15f, 1.60f, steep - 0.50f * hollow + 0.50f * patch + 0.18f * strata);
        float albedo = mix(0.075f + 0.035f * strata, 0.88f, snow), n = 1 / sqrtf(1 + gx * gx + gz * gz);
        float u = clamp(x / CELL + cells / 2, 0.0f, cells - 1.001f), v = clamp((z - NEAR) / CELL, 0.0f, cells - 1.001f), shade[3];
        for (int k = 0; k < 3; k++) shade[k] = bilinear(lights + (k * cells + (int)v) * cells + (int)u, cells, 1, 1, u - (int)u, v - (int)v);
        s->key = albedo * shade[0] * fmaxf(0.0f, n * (key[1] - gx * key[0] - gz * key[2]));
        s->fill = albedo * shade[1] * fmaxf(0.0f, n * (fill[1] - gx * fill[0] - gz * fill[2]));
        s->sky = albedo * shade[2] * (0.35f + 0.65f * n);
        s->snow = snow;
        s->distance = z;
        return true;
    }
    return false;
}

extern "C" __global__ void survey(
    float* output, Image map, Image lights, int cells, Image n1, Image n3, int near, int first, int rows, int total_rows, int columns, double left, double top, int grid,
    double kx, double ky, double kz, double fx, double fy, double fz
) {
    PIXEL(rows, columns)
    const float key[3] = {(float)kx, (float)ky, (float)kz}, fill[3] = {(float)fx, (float)fy, (float)fz};
    float sum[6] = {0, 0, 0, 0, 0, 0};
    for (int k = 0; k < grid * grid; k++) {
        float x = (float)left + (column + (k % grid + 0.5f) / grid) / DENSITY, h = (float)top - (row + first + (k / grid + 0.5f) / grid) / DENSITY;
        Sample s;
        bool hit = near ? trace_field(n1, n3, x / FOCAL, h / FOCAL, key, fill, &s) : trace_range(map, lights, cells, x / LONG_FOCAL, h / LONG_FOCAL, key, fill, &s);
        if (!hit) continue;
        sum[0] += 1;
        sum[1] += s.key;
        sum[2] += s.fill;
        sum[3] += s.sky;
        sum[4] += logf(s.distance);
        if (!near) sum[5] += s.snow;
    }
    int place = (row + first) * columns + column;
    for (int k = 0; k < (near ? 5 : 6); k++) output[k * total_rows * columns + place] = k ? sum[k] / fmaxf(sum[0], 1.0f) : sum[0] / (grid * grid);
}
