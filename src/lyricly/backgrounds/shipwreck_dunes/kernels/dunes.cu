#define SLIP 0.62f
#define MOUNDS 10

static __device__ __forceinline__ float profile(float p, float brink) {
    if (p < brink) {
        float s = p / brink;
        return s * sqrtf(s) * (1.7f - 0.7f * s);
    }
    float r = (1 - p) / (1 - brink);
    return r * r / (r + 0.15f) * 1.15f;
}

static __device__ __forceinline__ float swell(float p, float lean) { return square(sinf(3.14159265f * powf(p, lean))); }

static __device__ __forceinline__ float merge(float a, float b, float gap) {
    float u = saturate(0.5f + 0.5f * (a - b) / gap);
    return mix(b, a, u) + gap * u * (1 - u);
}

static __device__ float distant(float x, float z) {
    float a = 0.88f * x - 0.47f * z, b = 0.47f * x + 0.88f * z, away = sqrtf(square(x / 1.25f) + square(z - 24));
    float clear = smoothstep(52.0f, 190.0f, away), total = 0;
    if (clear > 0) {
        float p = (a + 105 * layered(a / 430, b / 310, 201, 2)) / 265, f = p - floorf(p);
        total = clear * 34 * saturate(0.62f + 0.62f * layered(a / 640, b / 330, 211, 2)) * profile(f, 0.80f);
        float q = (a + 26 * layered(a / 135, b / 96, 231, 2)) / 71, g = q - floorf(q);
        total += clear * 5.6f * saturate(0.42f + 0.75f * layered(a / 210, b / 120, 241, 2)) * profile(g, 0.84f) * (0.45f + 0.55f * smoothstep(0.95f, 0.45f, f));
        float great = smoothstep(620.0f, 1700.0f, z);
        if (great > 0) {
            float r = (a + 330 * layered(a / 1500, b / 1000, 251, 2)) / 980, h = r - floorf(r);
            total += great * 105 * saturate(0.55f + 0.55f * layered(a / 2100, b / 1200, 261, 2)) * profile(h, 0.80f);
        }
    }
    return total;
}

static __device__ __forceinline__ float bed(float x, float z) {
    return 0.42f * smoothstep(6.0f, 22.0f, z) * layered(x / 46, z / 40, 221, 2) + 0.05f * waves(x / 7, z / 9, 229).h;
}

static __device__ float ridges(float x, float z, float advance, float gathered) {
    float shown = smoothstep(5.0f, 14.0f, z) * smoothstep(130.0f, 70.0f, z);
    if (shown <= 0) return 0;
    float u = (x - advance + 6.5f * layered(z / 30, x / 70, 301, 2)) / 20, id = floorf(u);
    float size = 0.30f + 1.05f * saturate(0.42f + 0.75f * waves(z / 24 + 17.3f * id, 0.7f * id + 0.5f, 311).h);
    return shown * size * mix(0.45f, 1.0f, gathered) * swell(u - id, 1.7f);
}

static __device__ float barchan(float x, float z, float crest, float tall, float run) {
    const float middle = 78, half = 42, length = 56;
    float w = (z - middle) / half;
    if (fabsf(w) >= 1 || tall <= 0) return 0;
    float h = tall * powf(1 - w * w, 1.15f), d = x - crest - 20 * w * w - 2.3f * waves(z / 14, 0.02f * crest, 321).h - 0.45f * waves(z / 3.7f, 0.05f * crest, 323).h;
    if (d < -length || d > 30) return 0;
    float back = h * square(1 - square((d - 2.2f) / (length + 2.2f))), brink = h * square(1 - square(2.2f / (length + 2.2f)));
    float climb = smoothstep(-length, -0.55f * length, d) * smoothstep(-0.5f, -7.0f, d);
    if (climb > 0) {
        float u = (x - 0.020f * run + 2.6f * layered(z / 11, x / 24, 341, 2)) / 6.4f, id = floorf(u);
        back += climb * 0.040f * h * ((0.45f + 0.9f * saturate(0.5f + 0.7f * waves(z / 9 + 5.3f * id, 0.5f, 351).h)) * swell(u - id, 2.1f) - 0.35f);
    }
    float lee = brink - SLIP / sqrtf(1 + square(40 * w / half)) * d;
    float r = lee / (0.10f * h + 0.05f);
    lee = r < 1 ? 0.25f * square(fmaxf(r + 1, 0.0f)) * (0.10f * h + 0.05f) : lee;
    return fmaxf(fminf(back, lee), 0.0f);
}

static __device__ float bare(Image state, float x, float z) {
    float h = merge(ridges(x, z, state[0], state[5]), barchan(x, z, state[1], state[2], state[6]), 0.25f);
    return bed(x, z) + distant(x, z) + h;
}

static __device__ float sand(Image hull, Image ship, Image state, float x, float z) {
    float h = bare(state, x, z);
    if (fabsf(x - ship[0]) > 18 || fabsf(z - ship[2]) > 11) return h;
    Vec p = board(ship, vec(x, h, z));
    float top = sheer(p.x), c = clamp(p.z, 0.3f, top), out = (fabsf(p.y) - hull_value(hull, 0, p.x, c)) * hull_value(hull, 1, p.x, c);
    float rim = land(ship, vec(p.x, clamp(p.y, -BEAM, BEAM), top)).y;
    float inside = smoothstep(0.05f, -0.28f, out), level = state[3] + 0.22f * layered(x / 3.4f, z / 2.6f, 331, 2) + 0.05f * (x - ship[0]);
        float gathered = state[5], exposed = smoothstep(rim + 0.4f, rim - 1.2f, h), beyond = fmaxf(fmaxf(stern(c / top) - p.x, p.x - bow(c / top)), 0.0f), aside = fmaxf(fabsf(p.y) - fmaxf(hull_value(hull, 0, p.x, c), 0.0f), 0.0f), near = sqrtf(aside * aside + beyond * beyond), upwind = smoothstep(4.0f, -11.0f, p.x);
    h += exposed * (0.20f + gathered * mix(0.25f, 0.62f, upwind)) * expf(-square((near - 0.35f * upwind) / (1.1f + 0.9f * gathered)));
    h -= exposed * 0.16f * expf(-square((near - 2.9f) / 0.9f)) * (1 - upwind);
    float past = p.x - 0.86f * HALF, wake = 1.0f + 0.14f * fmaxf(past, 0.0f);
    h += exposed * gathered * 1.05f * smoothstep(-1.5f, 1.2f, past) * expf(-fmaxf(past, 0.0f) / 6) * expf(-square((p.y - 0.25f * past) / wake));
    for (int k = 0; k < MOUNDS; k++) {
        Image spout = state + 8 + 4 * k;
        float near = spout[3] * smoothstep(0.10f, 0.70f, spout[1] - h) - sqrtf(square(x - spout[0]) + square(z - spout[2]));
        if (near > 0) h += 0.58f * near * near / (near + 0.12f);
    }
    float heap = merge(level, h + 0.60f * fmaxf(-out, 0.0f), -0.35f), held = mix(fminf(fmaxf(heap, state[4]), rim - 0.12f), h, smoothstep(rim - 0.10f, rim + 0.65f, h));
    return mix(h, held, inside);
}

static __device__ __forceinline__ void locate(float x, float z, float* u, float* v) {
    float w = fmaxf(z + SHIFT, NEAREST);
    *u = (x / (w * REACH) * 0.5f + 0.5f) * MAP_COLUMNS;
    *v = logf(w / NEAREST) * (MAP_ROWS / DECADES);
}

static __device__ __forceinline__ void place(int row, int column, int rows, int columns, float* x, float* z) {
    float w = NEAREST * expf((row + 0.5f) / rows * DECADES);
    *z = w - SHIFT;
    *x = ((column + 0.5f) / columns * 2 - 1) * REACH * w;
}

static __device__ __forceinline__ float ground(Image map, float x, float z) {
    float u, v;
    locate(x, z, &u, &v);
    return sample_plane(map, MAP_ROWS, MAP_COLUMNS, u, v);
}

static __device__ __forceinline__ float read_map(Image map, int rows, int columns, float x, float z) {
    float u, v;
    locate(x, z, &u, &v);
    return sample_plane(map, rows, columns, u * columns / MAP_COLUMNS, v * rows / MAP_ROWS);
}

static __device__ float smooth_ground(Image map, float x, float z) {
    float u, v, total = 0, across[4], down[4];
    locate(x, z, &u, &v);
    u = clamp(u - 0.5f, 1.0f, MAP_COLUMNS - 3.0f);
    v = clamp(v - 0.5f, 1.0f, MAP_ROWS - 3.0f);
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
        for (int p = 0; p < 4; p++) total += across[p] * down[q] * map[(j + q - 1) * MAP_COLUMNS + i + p - 1];
    return total;
}
