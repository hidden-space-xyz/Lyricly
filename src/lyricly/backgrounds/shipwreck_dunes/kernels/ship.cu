#define PLANK_VALUES 6
#define DECK_AT (SIDES * STRAKES * PIECES * PLANK_VALUES)
#define RIBS_AT (DECK_AT + DECK_ROWS * DECK_PIECES * PLANK_VALUES)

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

static __device__ __forceinline__ void approach(Wood* w, float d) { w->d = fminf(w->d, d); }

static __device__ __forceinline__ float sprung(float lift, float along) { return fabsf(lift) * square(square(saturate(lift > 0 ? along : 1 - along))); }

static __device__ __forceinline__ float inside_piece(Image q, float along, float length, float ragged) {
    return fminf((along - q[0]) * length - (q[0] > 0.01f ? ragged : 0.004f), (q[1] - along) * length - (q[1] < 0.99f ? ragged : 0.004f));
}

static __device__ void cabin(Image ship, Vec p, float deck, Wood* wood) {
    float x = p.x + 8.7f, z = p.z - deck, tone = ship[12], bound = fmaxf(fmaxf(fabsf(x) - 1.6f, fabsf(p.y) - 1.45f), fmaxf(z - 1.65f, -z));
    if (bound > 0.4f) return approach(wood, bound - 0.05f);
    int standing = (int)ship[16];
    float tall = fmaxf(z - 1.45f, -z), window = fmaxf(fabsf(fabsf(x) - 0.58f) - 0.24f, fabsf(z - 0.92f) - 0.22f), door = fmaxf(fabsf(p.y) - 0.36f, z - 1.25f), board = 0.006f - fabsf(wrap(x / 0.27f) - 0.5f) * 0.27f;
    if (standing & 1) nearer(wood, fmaxf(fmaxf(fabsf(p.y + 1.22f) - 0.035f, fabsf(x) - 1.35f), fmaxf(tall, fmaxf(-window, board))), tone, z + 1.7f * floorf(x / 0.27f + 0.5f), x, 1);
    if (standing & 2) nearer(wood, fmaxf(fmaxf(fabsf(x - 1.32f) - 0.035f, fabsf(p.y) - 1.25f), fmaxf(tall, -door)), tone, z, p.y, 1);
    if (standing & 4) nearer(wood, fmaxf(fmaxf(fabsf(p.y - 1.22f) - 0.035f, fabsf(x) - 1.35f), fmaxf(tall, -window)), tone, z, x, 1);
    if (standing & 32) nearer(wood, fmaxf(fmaxf(fabsf(x + 1.32f) - 0.035f, fabsf(p.y) - 1.25f), tall), tone, z, p.y, 1);
    if (standing & 8) nearer(wood, fmaxf(fmaxf(fabsf(x) - 1.56f, fabsf(p.y) - 1.42f), fabsf(z - 1.50f - 0.05f * (1 - square(p.y / 1.4f))) - 0.045f), 0.85f * tone, x, p.y, 9);
}

static __device__ __forceinline__ float strand(Image ship, Vec p, Vec from, float length, float phase) {
    float u = saturate((from.z - p.z) / length), wind = fminf(ship[15], 1.1f), beat = ship[14], blown = length * u * u * (0.75f * wind + 0.10f * wind * sinf(1.3f * beat + phase - 2.6f * u) + 0.03f * sinf(0.4f * beat + phase));
    return (sqrtf(square(p.x - from.x - blown) + square(p.y - from.y - 0.06f * u * sinf(0.9f * beat + 2 * phase - 3 * u)) + square(fmaxf(fmaxf(p.z - from.z, from.z - length - p.z), 0.0f))) - 0.015f) * 0.6f;
}

static __device__ void rigging(Image ship, Vec p, Wood* wood) {
    float a = p.x, b = p.y, c = p.z, u, tone = ship[12], lean = MAST_A - 0.03f * c, angle = atan2f(b, a - lean);
    nearer(wood, fmaxf(sqrtf(square(a - lean) + b * b) - (0.20f - 0.0125f * c), c - MAST_TOP), tone, c, angle * 0.2f, 6);
    float stay = rope(p, vec(MAST_A - 0.10f, 0, MAST_TOP - 0.55f), vec(ship[18], ship[19], ship[20]), ship[21], 0.5f * ship[13]) * 0.8f;
    if (c < 3.3f) {
        if (ship[17] < 0.9f) nearer(wood, stay, 0, a, 0, 7);
        return approach(wood, 3.6f - c);
    }
    const Vec from = vec(MAST_A - 3.20f, -1.10f, MAST_TOP - 2.05f), to = vec(MAST_A + 2.95f, 0.95f, MAST_TOP - 0.85f);
    float yard = stick(p, from, to, 0, 0, &u) - 0.088f + 0.046f * square(2 * u - 1), at = u * 7 - 0.5f, knot = clamp(floorf(at + 0.5f), 0.0f, 6.0f);
    nearer(wood, yard, tone, u * 6.6f, b, 6);
    nearer(wood, fmaxf(yard - 0.009f, fabsf(at - knot - 0.35f * chance((int)knot, 4, 71)) * 0.94f - 0.03f - 0.05f * chance((int)knot, 3, 71)), 0, u, 0, 7);
    if (c < MAST_TOP - 0.6f && c > MAST_TOP - 4.1f && fabsf(b) < 1.5f)
        for (int k = 0; k < 4; k++) {
            float way = (0.5f + 2 * k) / 7;
            nearer(wood, strand(ship, p, from + (to + from * -1.0f) * way, 0.45f + 1.35f * chance(k, 5, 72), 2.1f * k), 0, c, 0, 7);
        }
    else approach(wood, fmaxf(fmaxf(fmaxf(c - MAST_TOP + 0.6f, MAST_TOP - 4.1f - c), fabsf(b) - 1.5f), 0.0f) + 0.25f);
    float side = fabsf(b);
    for (int k = 0; k < 3; k++) nearer(wood, stick(vec(a, side, c), vec(MAST_A - 0.15f, 0.08f, MAST_TOP - 1.7f), vec(MAST_A - 1.35f + 0.80f * k, 3.33f, 3.95f), 0.011f, 0.013f, &u), 0, u, 0, 7);
    nearer(wood, stay, 0, a, 0, 7);
    nearer(wood, rope(p, vec(-0.93f * HALF, 0, sheer(-HALF) + 0.25f), vec(MAST_A - 0.28f, 0, MAST_TOP - 0.8f), 0.55f, 0.7f * ship[13]) * 0.8f, 0, a, 0, 7);
}

static __device__ void upper_works(Image ship, Vec p, float top, float level, Wood* wood) {
    float a = p.x, b = p.y, c = p.z, sound = ship[12], u;
    cabin(ship, p, level, wood);
    float w = saturate(c / top), stem = fmaxf(fmaxf(fabsf(a - bow(w) - 0.08f) * 0.86f - 0.15f, fabsf(b) - 0.11f), fmaxf(c - sheer(HALF) - 0.85f, -c - 0.4f));
    nearer(wood, stem, sound, c, a + b, 5);
    float post = fmaxf(fmaxf(fabsf(a - stern(w) + 0.08f) - 0.14f, fabsf(b) - 0.10f), fmaxf(c - sheer(-HALF) - 0.35f, -c - 0.4f));
    nearer(wood, post, sound, c, a + b, 5);
    float sprit = ship[17];
    nearer(wood, stick(p, vec(HALF - 2.4f, 0, sheer(HALF) - 0.30f), vec(HALF - 2.4f + 5.9f * sprit, 0, sheer(HALF) - 0.30f + 1.45f * sprit), 0.14f, mix(0.14f, 0.095f, sprit), &u), sound, u * 6, b, 6);
    rigging(ship, p, wood);
}

static __device__ Wood timber(Image hull, Image planks, Image ship, Vec p) {
    float a = p.x, b = p.y, c = p.z, top = sheer(a), sound = ship[12], level = top - DECK_DROP + 0.05f * (1 - square(b / BEAM)), above = c - top;
    if (above > CLEAR_OF_HULL) {
        float past = fmaxf(fabsf(b) - BEAM, 0.0f), low = sqrtf(square(0.96f * above - 0.08f) + past * past);
        Wood wood = {low, low, sound, 0, 0, 1};
        upper_works(ship, p, top, level, &wood);
        return wood;
    }
    int side = b > 0;
    float broad = hull_value(hull, 0, a, c), scale = hull_value(hull, 1, a, c), girth = hull_value(hull, 2, a, c), length = hull_value(hull, 3, a, c);
    float f = (fabsf(b) - broad) * scale;

    float line = girth * STRAKES, strake = clamp(floorf(line), 0.0f, STRAKES - 1.0f), across = line - strake, width = length / STRAKES;
    float run = (a + HALF) / PLANK + wrap(0.38f * strake), piece = clamp(floorf(run), 0.0f, PIECES - 1.0f), along = run - piece;
    Image q = planks + PLANK_VALUES * ((side * STRAKES + (int)strake) * PIECES + (int)piece);
    float edge = fminf(fabsf(across), fabsf(1 - across)) * width, end = fminf(fabsf(along), fabsf(1 - along)) * PLANK;
    float inside = inside_piece(q, along, PLANK, 0.22f * q[5] * (chance((int)(across * 7 + 40), (int)strake, (int)piece) - 0.3f));
    float lift = q[3] + sprung(q[4], along), out = f - lift + 0.008f * q[5] * sinf(a * 9 + strake * 4);
    bool wale = strake == STRAKES - 2;
    float board = fmaxf(fmaxf(fmaxf(out - (wale ? 0.05f : 0.0f), -out - SHELL), 0.010f - edge), fmaxf(-inside, c - top));
    float shell = fmaxf(fabsf(f + 0.5f * SHELL) - 0.5f * SHELL - 0.10f, 0.0f), safe = sqrtf(shell * shell + square(fminf(edge, end))) + 0.016f;
    Wood wood = {fminf(board, safe), inside > -0.05f ? board : 1e3f, q[2], a + 7 * strake, girth * length, wale ? 9.0f : 1.0f};

    float number = clamp(floorf((a + HALF) / PLANK + wrap(0.38f * (STRAKES - 1))), 0.0f, PIECES - 1.0f), place = (a + HALF) / PLANK + wrap(0.38f * (STRAKES - 1)) - number;
    Image cap = planks + PLANK_VALUES * ((side * STRAKES + STRAKES - 1) * PIECES + (int)number);
    nearer(&wood, fmaxf(fmaxf(fabsf(f + 0.03f) - 0.115f, fabsf(c - top) - 0.042f), -inside_piece(cap, place, PLANK, 0.03f)), cap[2], a, b, 1);

    float deep = -f - SHELL;
    if (deep < 0.6f && deep > -0.5f) {
        float index = floorf(a / RIB_GAP + 0.5f), da = a - index * RIB_GAP, reach = top * planks[RIBS_AT + side * RIBS + min(max((int)index + RIBS / 2, 0), RIBS - 1)], luck = chance((int)index + 64, side, 31);
        float rib = fmaxf(fmaxf(fabsf(da + 0.02f * sinf(c * 3 + index)) - 0.072f, fabsf(deep - 0.10f) - 0.11f), fmaxf(c - reach - (luck - 0.5f) * 2.2f * da - 0.045f * sinf(deep * 46 + 5 * index), fabsf(a) - 0.93f * HALF));
        nearer(&wood, rib, sound, c + 3 * index, da + 0.7f * index, 2);
        nearer(&wood, fmaxf(fmaxf(fabsf(c - top + DECK_DROP + 0.14f) - 0.075f, fabsf(deep - 0.27f) - 0.055f), fabsf(a) - 0.88f * HALF), sound, a, c, 3);
    } else approach(&wood, fabsf(deep - 0.05f) - 0.45f);

    float over = c - level, room = broad - 0.09f;
    if (fabsf(over) < 0.7f) {
        float beam_at = clamp(floorf(a / (3 * RIB_GAP) + 0.5f), -5.0f, 5.0f) * 3 * RIB_GAP;
        nearer(&wood, fmaxf(fmaxf(fabsf(a - beam_at - 0.14f) - 0.085f, fabsf(over + 0.13f) - 0.095f), fabsf(b) - room), sound, b, a, 4);
        float row = clamp(floorf(b / DECK_WIDTH + 0.5f * DECK_ROWS), 0.0f, DECK_ROWS - 1.0f), shift = b / DECK_WIDTH + 0.5f * DECK_ROWS - row;
        float far = (a + HALF) / PLANK + wrap(0.43f * row), part = clamp(floorf(far), 0.0f, DECK_PIECES - 1.0f), way = far - part;
        Image d = planks + DECK_AT + PLANK_VALUES * ((int)row * DECK_PIECES + (int)part);
        float rise = sprung(d[4], way), border = fminf(shift, 1 - shift) * DECK_WIDTH, tail = fminf(fabsf(way), fabsf(1 - way)) * PLANK, held = inside_piece(d, way, PLANK, 0.12f * d[5]);
        float slab = fmaxf(fmaxf(fabsf(over - rise) - 0.028f, 0.009f - border), fmaxf(-held, fmaxf(fabsf(b) - room, fabsf(a) - 0.93f * HALF)));
        nearer(&wood, slab, d[2], a + 5 * row, b, 11);
        wood.d = fminf(wood.d, sqrtf(square(fmaxf(fabsf(over) - 0.12f, 0.0f)) + square(fminf(border, tail))) + 0.018f);
        float curb = fmaxf(fabsf(a + 0.7f) - 1.1f, fabsf(b) - 0.9f);
        nearer(&wood, fmaxf(fmaxf(curb, -curb - 0.09f), fabsf(over - 0.14f) - 0.14f), sound, a, b, 1);
        if ((int)ship[16] & 16) nearer(&wood, fmaxf(curb, fabsf(over - 0.325f) - 0.04f), sound, a, b, 1);
    } else approach(&wood, fabsf(over) - 0.45f);
    upper_works(ship, p, top, level, &wood);
    return wood;
}

static __device__ bool enclose(Image ship, Vec o, Vec d, float* near, float* far) {
    const float low[3] = {-13.6f, -4.2f, 0.2f}, high[3] = {16.6f, 4.2f, MAST_TOP + 0.6f}, from[3] = {o.x, o.y, o.z}, to[3] = {d.x, d.y, d.z};
    for (int k = 0; k < 3; k++) {
        float inverse = 1 / (fabsf(to[k]) < 1e-6f ? 1e-6f : to[k]), t0 = (low[k] - from[k]) * inverse, t1 = (high[k] - from[k]) * inverse;
        *near = fmaxf(*near, fminf(t0, t1));
        *far = fminf(*far, fmaxf(t0, t1));
    }
    return *near < *far;
}

static __device__ float ship_shade(Image hull, Image planks, Image ship, Vec o, Vec d, float softness) {
    float s = 0.05f, far = 60, light = 1;
    if (!enclose(ship, o, d, &s, &far)) return 1;
    for (int k = 0; k < 64 && s < far; k++) {
        Wood wood = timber(hull, planks, ship, o + d * s);
        light = fminf(light, 0.5f + 0.5f * wood.gap / (softness * s + 0.004f));
        if (light <= 0) return 0;
        s += clamp(0.8f * wood.d, 0.025f, 1.5f);
    }
    return light * light * (3 - 2 * light);
}
