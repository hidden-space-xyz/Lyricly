#define SHELL 0.075f
#define RIB_GAP 0.62f
#define PLANK_VALUES 6

struct Vec {
    float x, y, z;
};

static __device__ __forceinline__ Vec vec(float x, float y, float z) { return {x, y, z}; }
static __device__ __forceinline__ Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static __device__ __forceinline__ Vec operator*(Vec a, float k) { return {a.x * k, a.y * k, a.z * k}; }
static __device__ __forceinline__ float dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static __device__ __forceinline__ Vec unit(Vec a) { return a * (1 / sqrtf(fmaxf(dot(a, a), 1e-12f))); }
static __device__ __forceinline__ Vec moon() { return unit(vec(LIGHT_X / FOCAL, LIGHT_H / FOCAL, 1)); }
static __device__ __forceinline__ Vec aboard(Image ship, Vec v) { return {ship[3] * v.x + ship[4] * v.y + ship[5] * v.z, ship[6] * v.x + ship[7] * v.y + ship[8] * v.z, ship[9] * v.x + ship[10] * v.y + ship[11] * v.z}; }
static __device__ __forceinline__ Vec ashore(Image ship, Vec v) { return {ship[3] * v.x + ship[6] * v.y + ship[9] * v.z, ship[4] * v.x + ship[7] * v.y + ship[10] * v.z, ship[5] * v.x + ship[8] * v.y + ship[11] * v.z}; }
static __device__ __forceinline__ Vec board(Image ship, Vec p) { return aboard(ship, vec(p.x - ship[0], p.y - ship[1], p.z - ship[2])); }
static __device__ __forceinline__ Vec land(Image ship, Vec p) { return ashore(ship, p) + vec(ship[0], ship[1], ship[2]); }

static __device__ __forceinline__ float sheer(float a) {
    float s = a / HALF;
    return DEPTH * (1 + 0.17f * s * s + 0.09f * s);
}

static __device__ __forceinline__ float bow(float w) { return HALF * (0.83f + 0.17f * sqrtf(saturate(w))); }
static __device__ __forceinline__ float stern(float w) { return -HALF * (0.92f + 0.08f * saturate(w)); }

static __device__ float breadth(float a, float c) {
    float w = clamp(c / sheer(a), 0.0f, 1.15f), end = a > 0 ? bow(w) : stern(w), s = a / end;
    if (s >= 1) return -0.6f * fabsf(a - end);
    float full = a > 0 ? mix(1.9f, 3.1f, w) : mix(2.0f, 4.2f, w), plan = powf(1 - powf(s, full), a > 0 ? 0.92f : 0.72f);
    return BEAM * plan * powf(fmaxf(w, 1e-4f), mix(0.34f, 0.80f, s * s)) * (1 - 0.05f * smoothstep(0.70f, 1.0f, w)) - (c < 0 ? -2 * c : 0.0f);
}

static __device__ __forceinline__ float hull_value(Image hull, int plane, float a, float c) {
    return sample_plane(hull + plane * HULL_ROWS * HULL_COLUMNS, HULL_ROWS, HULL_COLUMNS, (a - HULL_LEFT) / HULL_STEP, (c - HULL_BASE) / HULL_RISE);
}

struct Wood {
    float d, gap, tone, along, across, kind;
};

static __device__ __forceinline__ void nearer(Wood* w, float d, float tone, float along, float across, float kind) {
    float gap = fminf(w->gap, d);
    if (d < w->d) *w = {d, gap, tone, along, across, kind};
    else w->gap = gap;
}

static __device__ __forceinline__ float stick(Vec p, Vec from, Vec to, float r0, float r1, float* u) {
    Vec axis = to + from * -1.0f, at = p + from * -1.0f;
    *u = saturate(dot(at, axis) / dot(axis, axis));
    Vec off = at + axis * -*u;
    return sqrtf(dot(off, off)) - mix(r0, r1, *u);
}

static __device__ float rope(Vec p, Vec from, Vec to, float sag, float sway) {
    float u = saturate((p.x - from.x) / (to.x - from.x)), hang = 4 * u * (1 - u), slope = (to.z - from.z) / (to.x - from.x) - 4 * sag * (1 - 2 * u) / (to.x - from.x);
    float dx = p.x - (from.x + (to.x - from.x) * u), dy = p.y - mix(from.y, to.y, u) - sway * hang, dz = p.z - mix(from.z, to.z, u) + sag * hang;
    return sqrtf(dx * dx + dy * dy + dz * dz / (1 + slope * slope)) - 0.016f;
}

static __device__ Wood timber(Image hull, Image planks, Image ship, Vec p) {
    float a = p.x, b = p.y, c = p.z, top = sheer(a), renewed = ship[12], sway = ship[14];
    Wood wood = {1e3f, 1e3f, 0, 0, 0, 0};
    int side = b > 0;
    float broad = hull_value(hull, 0, a, c), scale = hull_value(hull, 1, a, c), girth = hull_value(hull, 2, a, c), length = hull_value(hull, 3, a, c);
    float f = (fabsf(b) - broad) * scale;

    float line = girth * STRAKES, strake = clamp(floorf(line), 0.0f, STRAKES - 1.0f), across = line - strake, width = length / STRAKES;
    float run = (a + HALF) / PLANK + wrap(0.38f * strake), piece = clamp(floorf(run), 0.0f, PIECES - 1.0f), along = run - piece;
    Image q = planks + PLANK_VALUES * ((side * STRAKES + (int)strake) * PIECES + (int)piece);
    float edge = fminf(fabsf(across), fabsf(1 - across)) * width, end = fminf(fabsf(along), fabsf(1 - along)) * PLANK;
    float ragged = 0.20f * q[5] * (chance((int)(across * 7 + 40), (int)strake, (int)piece) - 0.3f);
    float inside = fminf((along - q[0]) * PLANK - (q[0] > 0.01f ? ragged : 0.004f), (q[1] - along) * PLANK - (q[1] < 0.99f ? ragged : 0.004f));
    float spring = 2 * along - 1, lift = q[3] + q[4] * spring * spring * spring * spring, out = f - lift + 0.008f * q[5] * sinf(a * 9 + strake * 4);
    float belt = strake == STRAKES - 2 ? 0.05f : 0.0f;
    float board = fmaxf(fmaxf(fmaxf(out - belt, -out - SHELL), 0.007f - edge), fmaxf(-inside, c - top));
    float shell = fmaxf(fabsf(f + 0.5f * SHELL) - 0.5f * SHELL - 0.10f, 0.0f), safe = sqrtf(shell * shell + square(fminf(edge, end))) + 0.016f;
    wood = {fminf(board, safe), inside > -0.05f ? board : 1e3f, q[2], a + 7 * strake, girth * length, 1};

    float index = floorf(a / RIB_GAP + 0.5f), da = a - index * RIB_GAP, deep = -f - SHELL, luck = chance((int)index + 64, side, 31);
    float reach = top * (luck < 0.22f ? 0.50f + 1.1f * luck : 0.86f + 0.26f * luck);
    float rib = fmaxf(fmaxf(fabsf(da + 0.02f * sinf(c * 3 + index)) - 0.072f, fabsf(deep - 0.10f) - 0.11f), fmaxf(c - reach - (luck - 0.5f) * 2.6f * da - 0.045f * sinf(deep * 46 + 5 * index), fabsf(a) - 0.93f * HALF));
    nearer(&wood, rib, renewed, c + 3 * index, da + 0.7f * index, 2);

    float shelf = fmaxf(fmaxf(fabsf((girth - 0.875f) * length) - 0.085f, fabsf(deep - 0.27f) - 0.055f), fmaxf(a - 7.4f, -8.6f - a));
    nearer(&wood, shelf, renewed, a, c, 3);

    float number = clamp(floorf(a / (4 * RIB_GAP) + 0.5f), -3.0f, 3.0f), hold = chance((int)number + 9, 3, 41), half = broad - 0.10f;
    float beam = fmaxf(fmaxf(fabsf(a - number * 4 * RIB_GAP - 0.14f) - 0.085f, fabsf(c - top + 0.46f + 0.018f * b * b) - 0.095f), fmaxf(b - half, -b - (hold < 0.45f ? -0.9f + 2 * hold : half)));
    nearer(&wood, beam, renewed, b, a, 4);

    float w = saturate(c / top), stem = fmaxf(fmaxf(fabsf(a - bow(w) - 0.08f) * 0.86f - 0.15f, fabsf(b) - 0.11f), fmaxf(c - sheer(HALF) - 0.85f, -c - 0.4f));
    nearer(&wood, stem, renewed, c, a + b, 5);
    float post = fmaxf(fmaxf(fabsf(a - stern(w) + 0.08f) - 0.14f, fabsf(b) - 0.10f), fmaxf(c - sheer(-HALF) - 0.35f, -c - 0.4f));
    nearer(&wood, post, renewed, c, a + b, 5);

    float u, thick = 0.20f - 0.0125f * c, lean = MAST_A - 0.03f * c, angle = atan2f(b, a - lean);
    float mast = fmaxf(sqrtf(square(a - lean) + b * b) - thick, c - MAST_TOP - 0.16f * sinf(3 * angle + 1) - 0.07f * sinf(8 * angle));
    nearer(&wood, mast, ship[13], c, angle * 0.2f, 6);
    float yard = stick(p, vec(MAST_A - 1.26f, -0.52f, MAST_TOP - 1.02f), vec(MAST_A + 0.86f, 0.40f, MAST_TOP - 0.80f), 0.062f, 0.075f, &u);
    nearer(&wood, yard, ship[13], u * 2.4f, b, 6);
    float stump = fmaxf(sqrtf(square(a + 5.2f + 0.02f * c) + b * b) - 0.17f, c - 5.0f - 0.22f * sinf(2 * atan2f(b, a + 5.3f)) - 0.09f * sinf(7 * atan2f(b, a + 5.3f)));
    nearer(&wood, stump, renewed, c, a + b, 6);
    float sprit = stick(p, vec(HALF - 2.4f, 0, sheer(HALF) - 0.30f), vec(HALF + 3.5f, 0, sheer(HALF) + 1.15f), 0.14f, 0.095f, &u);
    nearer(&wood, sprit, renewed, u * 6, b, 6);

    if (c > 2.2f) {
        nearer(&wood, rope(p, vec(MAST_A - 0.22f, 0, MAST_TOP - 0.7f), vec(HALF + 2.6f, 0, sheer(HALF) + 0.95f), 0.85f, 0.55f * sway) * 0.8f, 0, a, 0, 7);
        nearer(&wood, rope(p, vec(MAST_A - 0.28f, 0, MAST_TOP - 1.0f), vec(-5.2f, 0, 4.7f), 1.25f, 0.8f * sway) * 0.8f, 0, a, 0, 7);
    }
    return wood;
}

static __device__ bool enclose(Vec o, Vec d, float* near, float* far) {
    const float low[3] = {-13.6f, -4.2f, 0.2f}, high[3] = {16.6f, 4.2f, MAST_TOP + 0.4f}, from[3] = {o.x, o.y, o.z}, to[3] = {d.x, d.y, d.z};
    for (int k = 0; k < 3; k++) {
        float inverse = 1 / (fabsf(to[k]) < 1e-6f ? 1e-6f : to[k]), t0 = (low[k] - from[k]) * inverse, t1 = (high[k] - from[k]) * inverse;
        *near = fmaxf(*near, fminf(t0, t1));
        *far = fminf(*far, fmaxf(t0, t1));
    }
    return *near < *far;
}

static __device__ float ship_shade(Image hull, Image planks, Image ship, Vec o, Vec d, float softness) {
    float s = 0.05f, far = 60, light = 1;
    if (!enclose(o, d, &s, &far)) return 1;
    for (int k = 0; k < 64 && s < far; k++) {
        Wood wood = timber(hull, planks, ship, o + d * s);
        light = fminf(light, 0.5f + 0.5f * wood.gap / (softness * s + 0.004f));
        if (light <= 0) return 0;
        s += clamp(0.8f * wood.d, 0.025f, 1.5f);
    }
    return light * light * (3 - 2 * light);
}
