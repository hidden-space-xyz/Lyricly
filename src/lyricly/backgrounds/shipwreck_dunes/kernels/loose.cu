#define LOOSE_VALUES 33
#define CAPPED 4
#define EXPOSED 0.010f

struct Strike {
    float k;
    Vec at, normal;
};

static __device__ __forceinline__ Vec cross(Vec a, Vec b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static __device__ __forceinline__ Vec within(Image piece, Vec v) {
    return {dot(v, vec(piece[3], piece[4], piece[5])), dot(v, vec(piece[6], piece[7], piece[8])), dot(v, vec(piece[9], piece[10], piece[11]))};
}

static __device__ float chunk(Image piece, Vec p) {
    float hx = piece[12], hy = piece[13], hz = piece[14], u = p.x / hx, seed = piece[24], z = p.z - piece[16] * (0.3333f - u * u) - piece[30] * square(square(saturate(0.5f + 0.5f * u * piece[31])));
    float jagged = 0.5f + 0.30f * sinf(23 * p.y + seed) + 0.20f * sinf(67 * p.y + 2.3f * seed), end = p.x > 0 ? p.x - hx + piece[18] * jagged : -p.x - hx + piece[17] * jagged;
    if (piece[21] == 6) return fmaxf(end, sqrtf(p.y * p.y + z * z) - hy);
    float d = fmaxf(end, fmaxf(fabsf(p.y) - hy, fabsf(z) - hz));
    if (piece[22] == CAPPED) d = fminf(d, fmaxf(end, fmaxf(fabsf(p.y - hy) - 0.042f, fabsf(z) - 0.115f)));
    if (piece[22] == 1) d = fmaxf(d, -fmaxf(fabsf(fabsf(p.x) - 0.58f) - 0.24f, fabsf(p.y - 0.20f) - 0.22f));
    if (piece[22] == 2) d = fmaxf(d, -fmaxf(fabsf(p.x) - 0.36f, p.y - 0.53f));
    return d;
}

static __device__ bool strike(Image piece, Vec o, Vec d, float moment, float limit, Strike* found) {
    Vec from = o + vec(piece[0] + piece[23] * moment, piece[1] + piece[25] * moment, piece[2] + piece[26] * moment) * -1.0f;
    float whole = dot(d, d), middle = -dot(from, d) / whole, reach = piece[12] + piece[13];
    Vec nearest = from + d * middle, turn = vec(piece[27], piece[28], piece[29]) * -moment;
    if (dot(nearest, nearest) > reach * reach || middle * sqrtf(whole) < -reach) return false;
    Vec p = within(piece, from + cross(turn, from)), v = within(piece, d + cross(turn, d));
    bool capped = piece[22] == CAPPED;
    const float sizes[3] = {piece[12], piece[13] + (capped ? 0.042f : 0.0f), (piece[21] == 6 ? piece[13] : capped ? 0.115f : piece[14]) + 0.667f * fabsf(piece[16]) + fabsf(piece[30])}, start[3] = {p.x, p.y, p.z}, way[3] = {v.x, v.y, v.z};
    float enter = 0, leave = limit, length = sqrtf(whole);
    for (int j = 0; j < 3; j++) {
        float inverse = 1 / (fabsf(way[j]) < 1e-6f ? 1e-6f : way[j]), t0 = (-sizes[j] - 0.002f - start[j]) * inverse, t1 = (sizes[j] + 0.002f - start[j]) * inverse;
        enter = fmaxf(enter, fminf(t0, t1));
        leave = fminf(leave, fmaxf(t0, t1));
    }
    for (int j = 0; j < 40 && enter < leave; j++) {
        float gap = chunk(piece, p + v * enter);
        if (gap < 0.0015f) {
            found->k = enter;
            found->at = p + v * enter;
            return true;
        }
        enter += fmaxf(0.85f * gap, 0.003f) / length;
    }
    return false;
}

static __device__ Vec outward(Image piece, Vec at) {
    const float e = 0.004f, signs[4][3] = {{1, -1, -1}, {-1, -1, 1}, {-1, 1, -1}, {1, 1, 1}};
    Vec m = vec(0, 0, 0);
    for (int j = 0; j < 4; j++) {
        Vec v = vec(signs[j][0], signs[j][1], signs[j][2]);
        m = m + v * chunk(piece, at + v * e);
    }
    return unit(vec(piece[3], piece[4], piece[5]) * m.x + vec(piece[6], piece[7], piece[8]) * m.y + vec(piece[9], piece[10], piece[11]) * m.z);
}

static __device__ float loose_shade(Image loose, int count, Vec o, Vec d, int except) {
    Strike found;
    for (int j = 0; j < count; j++)
        if (j != except && strike(loose + LOOSE_VALUES * j, o, d, 0, 60, &found)) return 0;
    return 1;
}

static __device__ float loose_open(Image loose, int count, Vec p, int except) {
    float open = 1;
    for (int j = 0; j < count; j++) {
        Image piece = loose + LOOSE_VALUES * j;
        Vec from = p + vec(piece[0], piece[1], piece[2]) * -1.0f;
        if (j == except || dot(from, from) > square(piece[12] + piece[13] + 0.5f)) continue;
        open *= 1 - 0.62f * expf(-fmaxf(chunk(piece, within(piece, from)), 0.0f) / 0.11f);
    }
    return open;
}
