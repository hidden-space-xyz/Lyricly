#define POINTS 10
#define PANELS 8
#define MOST 30
#define NEARBY 6
#define GRAVITY 9.81f
#define AIR 0.6f
#define PLATE 1.5f
#define SKIN 0.10f

enum Mode { WAITING, MOVING, RESTING, GONE };
enum State { MODE = 0, PLACE = 1, SPEED = 4, TURN = 7, SPIN = 11, STILL = 14, HELD = 15, LAST_BLOW = 16, TOLD = 17, FREED = 18, LEANS = 19, SPARED = 22, SUNK = 32, HOLDS = 42, NAILS = 52, FREED_AT = 58 };
enum Body { START = 0, CENTER = 1, FRAME = 4, SIZES = 13, MASS = 16, BEND = 17, PINS = 18, PIN_A = 19, PIN_B = 21, HOLD = 23, STRENGTH = 24, KICK_X = 25, KICK_Y = 26, PUSH = 27, SEED = 28, TURNED = 29, GUST = 33, OPENED = 34 };

struct Pose {
    Vec x, y, z;
};

struct Contact {
    Vec r, n, slide;
    float target, grip, push;
};

static __device__ __forceinline__ Vec read(const float* v) { return {v[0], v[1], v[2]}; }
static __device__ __forceinline__ void write(float* to, Vec v) {
    to[0] = v.x;
    to[1] = v.y;
    to[2] = v.z;
}
static __device__ __forceinline__ Vec cross(Vec a, Vec b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static __device__ __forceinline__ float size_of(Vec a) { return sqrtf(dot(a, a)); }
static __device__ __forceinline__ Vec minus(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

static __device__ Pose posed(const float* q) {
    float w = q[0], x = q[1], y = q[2], z = q[3];
    return {
        vec(1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
        vec(2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
        vec(2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)),
    };
}

static __device__ void turn(float* q, Vec w, float h) {
    float a = 0.5f * h * w.x, b = 0.5f * h * w.y, c = 0.5f * h * w.z, was[4] = {q[0], q[1], q[2], q[3]};
    q[0] = was[0] - a * was[1] - b * was[2] - c * was[3];
    q[1] = was[1] + a * was[0] + b * was[3] - c * was[2];
    q[2] = was[2] - a * was[3] + b * was[0] + c * was[1];
    q[3] = was[3] + a * was[2] - b * was[1] + c * was[0];
    float length = 1 / sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (int k = 0; k < 4; k++) q[k] *= length;
}

static __device__ __forceinline__ Vec twist(const Pose& f, Vec ease, Vec torque) { return f.x * (dot(f.x, torque) * ease.x) + f.y * (dot(f.y, torque) * ease.y) + f.z * (dot(f.z, torque) * ease.z); }

static __device__ __forceinline__ Vec spot(const Pose& f, Image body, int k) {
    float u = 0.5f * (k % 5) - 1, side = k < 5 ? -0.95f : 0.95f;
    return f.x * (u * body[SIZES]) + f.y * (side * body[SIZES + 1]) + f.z * (body[BEND] * (0.3333f - u * u));
}

static __device__ __forceinline__ void strike_at(Vec at, Vec impulse, const Pose& f, Vec ease, float light, Vec* v, Vec* w) {
    *v = *v + impulse * light;
    *w = *w + twist(f, ease, cross(at, impulse));
}

static __device__ __forceinline__ float yielding(Vec r, Vec n, const Pose& f, Vec ease, float light) { return light + dot(n, cross(twist(f, ease, cross(r, n)), r)); }

static __device__ __noinline__ void press(Contact* c, const Pose& f, Vec ease, float light, Vec* v, Vec* w) {
    Vec u = *v + cross(*w, c->r);
    float next = fmaxf(c->push + (c->target - dot(u, c->n)) / yielding(c->r, c->n, f, ease, light), 0.0f);
    strike_at(c->r, c->n * (next - c->push), f, ease, light, v, w);
    c->push = next;
    u = *v + cross(*w, c->r);
    Vec along = minus(u, c->n * dot(u, c->n));
    float speed = size_of(along);
    if (speed < 1e-5f) return;
    along = along * (1 / speed);
    Vec slide = minus(c->slide, along * (speed / yielding(c->r, along, f, ease, light)));
    float most = c->grip * c->push, now = size_of(slide);
    if (now > most) slide = slide * (most / now);
    strike_at(c->r, minus(slide, c->slide), f, ease, light, v, w);
    c->slide = slide;
}

static __device__ __noinline__ Vec solve(Vec r, Vec wanted, const Pose& f, Vec ease, float light) {
    Vec columns[3];
    const Vec units[3] = {vec(1, 0, 0), vec(0, 1, 0), vec(0, 0, 1)};
    for (int k = 0; k < 3; k++) columns[k] = units[k] * light + cross(twist(f, ease, cross(r, units[k])), r);
    Vec a = cross(columns[1], columns[2]), b = cross(columns[2], columns[0]), c = cross(columns[0], columns[1]);
    float whole = 1 / dot(columns[0], a);
    return vec(dot(a, wanted), dot(b, wanted), dot(c, wanted)) * whole;
}

struct Place {
    float height, slope_x, slope_z, inside, rail, near;
};

static __device__ Vec breeze(Image body, float speed, float t, float over, float near) {
    float age = t - body[START] / 60, seed = body[SEED], level = speed * (1 + body[GUST] * expf(-age / 1.4f)) * (1 + 0.15f * near) * clamp(powf((fmaxf(over, 0.0f) + 0.15f) / 3, 0.20f), 0.45f, 1.25f), a = 6.2831853f * t, s = 6.2831853f * seed;
    float along = 0.55f * sinf(0.63f * a + s) + 0.45f * sinf(1.9f * a + 2.7f * s), up = 0.5f * sinf(0.81f * a + 3.1f * s) + 0.5f * sinf(2.3f * a + 1.3f * s), aside = 0.6f * sinf(0.47f * a + 5.3f * s) + 0.4f * sinf(1.6f * a + 0.7f * s);
    return vec(level * (1 + 0.20f * along), level * (0.03f + 0.13f * near + 0.15f * up), level * (-0.06f + 0.16f * aside));
}

static __device__ __noinline__ void blow(Image body, const Pose& f, Vec at, Vec v, Vec w, Vec wind, const Place& place, Vec* force, Vec* torque) {
    const float along[4] = {-0.861f, -0.340f, 0.340f, 0.861f}, shares[4] = {0.174f, 0.326f, 0.326f, 0.174f};
    float area = 4 * body[SIZES] * body[SIZES + 1];
    *force = *torque = vec(0, 0, 0);
    for (int k = 0; k < PANELS; k++) {
        float a = along[k & 3], b = k < 4 ? -0.577f : 0.577f;
        Vec r = f.x * (a * body[SIZES]) + f.y * (b * body[SIZES + 1]);
        float bare = saturate((at.y + r.y - place.height - place.slope_x * r.x - place.slope_z * r.z) / 0.10f + 0.3f);
        if (bare <= 0) continue;
        Vec u = minus(minus(wind * (1 - 0.75f * place.inside * smoothstep(place.rail + 0.25f, place.rail - 0.35f, at.y + r.y)), v), cross(w, r));
        float rate = size_of(u) + 1e-4f, square_on = dot(u, f.z), sine = fabsf(square_on) / rate, ahead = -(dot(u, f.x) * a + dot(u, f.y) * b) / rate;
        float weight = AIR * area * shares[k & 3] * rate * bare;
        Vec push = f.z * (weight * PLATE * square_on * (1 + 0.9f * (1 - sine) * ahead)) + minus(u, f.z * square_on) * (weight * SKIN);
        *force = *force + push;
        *torque = *torque + cross(r, push);
    }
}

static __device__ __noinline__ float sanded(Image hull, Image ship, Image state, float x, float z) { return sand(hull, ship, state, x, z); }

static __device__ __noinline__ Wood wooden_at(Image hull, Image planks, Image ship, Vec q) { return timber(hull, planks, ship, q); }

static __device__ __noinline__ Place survey(Image hull, Image ship, Image state, Vec at) {
    const float e = 0.45f;
    float h = sanded(hull, ship, state, at.x, at.z);
    Vec q = board(ship, at);
    float broad = hull_value(hull, 0, q.x, clamp(q.z, 0.3f, sheer(q.x))), inside = smoothstep(0.05f, -0.25f, fabsf(q.y) - broad) * smoothstep(HALF + 0.5f, HALF - 1, fabsf(q.x));
    return {
        h, clamp((sanded(hull, ship, state, at.x + e, at.z) - sanded(hull, ship, state, at.x - e, at.z)) / (2 * e), -1.2f, 1.2f), clamp((sanded(hull, ship, state, at.x, at.z + e) - sanded(hull, ship, state, at.x, at.z - e)) / (2 * e), -1.2f, 1.2f),
        inside, land(ship, vec(q.x, q.y, sheer(q.x))).y, smoothstep(4.0f, 0.5f, fmaxf(fabsf(q.y) - BEAM, fabsf(q.x) - HALF)),
    };
}

static __device__ __noinline__ bool solid(Image hull, Image planks, Image ship, Vec p, float* gap, float* far) {
    Wood wood = wooden_at(hull, planks, ship, board(ship, p));
    *gap = wood.gap;
    *far = wood.d;
    return wood.kind != 7 || wood.d < wood.gap - 1e-5f;
}

static __device__ __noinline__ Vec against(Image hull, Image planks, Image ship, Vec p) {
    const float e = 0.010f, signs[4][3] = {{1, -1, -1}, {-1, -1, 1}, {-1, 1, -1}, {1, 1, 1}};
    Vec q = board(ship, p), m = vec(0, 0, 0);
    for (int j = 0; j < 4; j++) {
        Vec v = vec(signs[j][0], signs[j][1], signs[j][2]);
        m = m + v * fminf(wooden_at(hull, planks, ship, q + v * e).gap, 10.0f);
    }
    return unit(ashore(ship, m));
}

static __device__ __noinline__ int touch_boards(Image before, Image bodies, const int* near, int nearly, Image body, const Pose& f, Vec at, float margin, float h, Contact* contacts, int count) {
    for (int k = 0; k < nearly; k++) {
        Image other = before + STATES * near[k], shape = bodies + VALUES * near[k];
        Pose g = posed(other + TURN);
        Vec center = read(other + PLACE);
        float thick = shape[SIZES + 2] + body[SIZES + 2];
        for (int side = -1; side <= 1; side += 2) {
            Vec start = minus(at + f.y * (0.9f * side * body[SIZES + 1]) + f.x * -body[SIZES], center), way = f.x * (2 * body[SIZES]);
            float s0 = 0, s1 = 1;
            const float from[2] = {dot(start, g.x), dot(start, g.y)}, to[2] = {dot(way, g.x), dot(way, g.y)};
            for (int j = 0; j < 2; j++) {
                float inverse = 1 / (fabsf(to[j]) < 1e-6f ? 1e-6f : to[j]), t0 = (-shape[SIZES + j] - from[j]) * inverse, t1 = (shape[SIZES + j] - from[j]) * inverse;
                s0 = fmaxf(s0, fminf(t0, t1));
                s1 = fminf(s1, fmaxf(t0, t1));
            }
            if (s0 >= s1) continue;
            for (int j = 0; j < 2 && count < MOST; j++) {
                Vec p = start + way * (j ? s1 : s0);
                float high = dot(p, g.z), over = high > 0 ? 1.0f : -1.0f, clear = fabsf(high) - thick;
                if (clear > margin) continue;
                contacts[count++] = {minus(p + center, at), g.z * over, vec(0, 0, 0), clear > 0 ? -clear / h : fminf(0.15f * fmaxf(-clear - 0.004f, 0.0f) / h, 0.5f), 0.5f, 0};
            }
        }
    }
    return count;
}

extern "C" __global__ void tumble(
    float* states, float* samples, float* blows, Image before, Image bodies, Image winds, Image hull, Image planks, Image ship_from, Image ship_to, Image sand_from, Image sand_to, int count, int first, int ticks
) {
    POINT(count)
    float *s = states + STATES * index, ship[AFLOAT], state[GROUND];
    Image body = bodies + VALUES * index;
    if (s[MODE] == GONE)
        for (int tick = 0; tick < ticks; tick++) samples[SAMPLE * (count * tick + index) + 7] = -9;
    if (s[MODE] == GONE || first + ticks < body[START]) return;
    const float h = 1.0f / (60 * SUBSTEPS), light = 1 / body[MASS], hx = body[SIZES], hy = body[SIZES + 1], hz = body[SIZES + 2], soft = 0.3f * hz;
    const Vec ease = vec(3 * light / (hy * hy + hz * hz), 3 * light / (hx * hx + hz * hz), 3 * light / (hx * hx + hy * hy));
    int near[NEARBY], nearly = 0;
    Vec at = read(s + PLACE);
    if (s[MODE] == WAITING) at = read(body + CENTER);
    for (int k = 0; k < count && nearly < NEARBY; k++) {
        Image other = before + STATES * k;
        bool still = other[MODE] == RESTING || (other[MODE] == MOVING && other[HELD] == 0 && size_of(read(other + SPEED)) < 0.35f && first - bodies[VALUES * k + START] > 60);
        if (k != index && still && size_of(minus(read(other + PLACE), at)) < hx + bodies[VALUES * k + SIZES] + 1.5f) near[nearly++] = k;
    }
    float room[POINTS];
    for (int j = 0; j < POINTS; j++) room[j] = 0;
    for (int tick = first; tick < first + ticks; tick++) {
        float u = (float)(tick - first) / ticks, t = tick / 60.0f, wind = winds[tick];
        for (int k = 0; k < AFLOAT; k++) ship[k] = mix(ship_from[k], ship_to[k], u);
        for (int k = 0; k < GROUND; k++) state[k] = mix(sand_from[k], sand_to[k], u);
        float* sample = samples + SAMPLE * (count * (tick - first) + index);
        if (s[MODE] == WAITING && tick >= body[START]) {
            s[MODE] = MOVING;
            write(s + PLACE, read(body + CENTER));
            for (int k = 0; k < 4; k++) s[TURN + k] = body[TURNED + k];
            s[HELD] = body[PINS];
            s[LAST_BLOW] = -9;
            Pose f = posed(s + TURN);
            at = read(s + PLACE);
            for (int j = 0; j < POINTS; j++) {
                Vec p = at + spot(f, body, j);
                float gap, far;
                solid(hull, planks, ship, p, &gap, &far);
                s[SPARED + j] = gap < hz + 0.02f ? -1 : 0;
                s[SUNK + j] = fmaxf(sanded(hull, ship, state, p.x, p.z) - p.y + soft, 0.0f);
            }
            for (int k = 0; k < 2; k++) write(s + NAILS + 3 * k, board(ship, at + f.x * body[PIN_A + 2 * k] + f.y * body[PIN_A + 2 * k + 1]));
        } else if (s[MODE] == MOVING || (s[MODE] == RESTING && tick == first)) {
            Pose f = posed(s + TURN);
            Vec v = read(s + SPEED), w = read(s + SPIN), force, torque;
            at = read(s + PLACE);
            Place place = survey(hull, ship, state, at);
            float heights[POINTS], age = t - body[START] / 60;
            for (int j = 0; j < POINTS; j++) {
                Vec p = at + spot(f, body, j);
                heights[j] = at.y - place.height < hx + 1 ? sanded(hull, ship, state, p.x, p.z) - place.slope_x * p.x - place.slope_z * p.z : -1e3f;
                if (s[MODE] == MOVING) s[SUNK + j] = fminf(s[SUNK + j], fmaxf(heights[j] + place.slope_x * p.x + place.slope_z * p.z - p.y + soft, 0.0f));
            }
            if (s[MODE] == RESTING) {
                bool falls = false;
                float bare = 0;
                for (int j = 0; j < POINTS; j++) {
                    Vec p = at + spot(f, body, j);
                    float over = p.y - soft - heights[j] - place.slope_x * p.x - place.slope_z * p.z, gap, far;
                    bare += saturate(over / 0.05f + 1) / POINTS;
                    if (s[HOLDS + j] == 1) falls = falls || over > 0.010f;
                    if (s[HOLDS + j] == 2) {
                        bool wooden = solid(hull, planks, ship, p, &gap, &far);
                        falls = falls || !wooden || gap - hz + fmaxf(s[SPARED + j], 0.0f) > 0.014f || gap - hz + fmaxf(s[SPARED + j], 0.0f) < -0.025f;
                    }
                }
                if (s[LEANS] > 0) {
                    Contact contacts[MOST];
                    falls = falls || touch_boards(before, bodies, near, nearly, body, f, at, 0.014f, h, contacts, 0) < s[LEANS];
                }
                blow(body, f, at, vec(0, 0, 0), vec(0, 0, 0), breeze(body, wind, t, at.y - place.height, place.near), place, &force, &torque);
                falls = falls || size_of(force) * bare > 0.5f * body[MASS] * GRAVITY;
                if (falls) {
                    s[MODE] = MOVING;
                    s[STILL] = 0;
                    for (int j = 0; j < POINTS; j++) {
                        Vec p = at + spot(f, body, j);
                        s[SUNK + j] = fmaxf(heights[j] + place.slope_x * p.x + place.slope_z * p.z - p.y + soft, 0.0f);
                        room[j] = 0;
                    }
                }
            }
            if (s[MODE] == MOVING) {
                Vec up = unit(vec(-place.slope_x, 1, -place.slope_z)), nails[2];
                int leaning = 0, holds[POINTS], touching = 0;
                float hardest = 1.3f;
                Vec where = at;
                for (int k = 0; k < 2; k++) nails[k] = land(ship, read(s + NAILS + 3 * k));
                for (int step = 0; step < SUBSTEPS; step++) {
                    f = posed(s + TURN);
                    Contact contacts[MOST];
                    int touches = 0;
                    blow(body, f, at, v, w, breeze(body, wind, t + step * h, at.y - place.height, place.near), place, &force, &torque);
                    v = v + force * (light * h) + vec(0, -GRAVITY * h, 0);
                    w = w + twist(f, ease, torque) * h;
                    if (age < body[PUSH] && s[HELD] > 0) {
                        Vec kick = (f.x * body[KICK_X] + f.y * body[KICK_Y]) * (h / body[PUSH]);
                        w = w + kick;
                        v = v + cross(kick, minus(at, (nails[0] + nails[(int)s[HELD] - 1]) * 0.5f));
                    }
                    float pace = size_of(v) + size_of(w) * hx, margin = 1.5f * pace * h + 0.004f, edge = 1 - fabsf(dot(f.z, up));
                    leaning = 0;
                    for (int j = 0; j < POINTS; j++) {
                        Vec r = spot(f, body, j), p = at + r;
                        float over = (p.y - soft - heights[j] - place.slope_x * p.x - place.slope_z * p.z + s[SUNK + j]) * up.y;
                        holds[j] = 0;
                        if (over < margin) {
                            float falling = -dot(v + cross(w, r), up);
                            contacts[touches++] = {r, up, vec(0, 0, 0), over > 0 ? -over / h : fmaxf(fminf(0.12f * fmaxf(-over - 0.004f, 0.0f) / h, 0.6f), falling > 1 ? 0.06f * falling : 0.0f), 0.62f + 0.75f * edge, 0};
                            holds[j] = over < 0.006f ? 1 : 0;
                            if (over < 0.01f && falling > hardest && s[SUNK + j] < 0.02f) {
                                hardest = falling;
                                where = p;
                            }
                        }
                        room[j] -= size_of(v + cross(w, r)) * h;
                        if (room[j] > 0) continue;
                        float gap, far;
                        bool wooden = solid(hull, planks, ship, p, &gap, &far);
                        room[j] = far - hz - 0.02f;
                        if (!wooden) continue;
                        if (s[SPARED + j] < 0) {
                            if (gap < hz + 0.02f && age < 2) continue;
                            s[SPARED + j] = fmaxf(hz - gap, 0.0f);
                        }
                        s[SPARED + j] = fminf(s[SPARED + j], fmaxf(hz - gap, 0.0f));
                        float clear = gap - hz + s[SPARED + j];
                        if (clear > margin) continue;
                        Vec n = against(hull, planks, ship, p);
                        float falling = -dot(v + cross(w, r), n);
                        contacts[touches++] = {r, n, vec(0, 0, 0), clear > 0 ? -clear / h : fmaxf(fminf(0.15f * fmaxf(-clear - 0.004f, 0.0f) / h, 0.8f), falling > 1 ? 0.16f * falling : 0.0f), age < 0.5f ? 0.05f : 0.45f, 0};
                        if (clear < 0.008f && !holds[j]) holds[j] = 2;
                    }
                    if (s[HELD] == 0) {
                        leaning = touches;
                        touches = touch_boards(before, bodies, near, nearly, body, f, at, margin, h, contacts, touches);
                        leaning = touches - leaning;
                    }
                    Vec pulls[2] = {vec(0, 0, 0), vec(0, 0, 0)};
                    for (int round = 0; round < 8; round++) {
                        for (int k = 0; k < (int)s[HELD]; k++) {
                            Vec r = f.x * body[PIN_A + 2 * k] + f.y * body[PIN_A + 2 * k + 1], pull = solve(r, minus(minus(nails[k], at + r) * (0.2f / h), v + cross(w, r)), f, ease, light);
                            strike_at(r, pull, f, ease, light, &v, &w);
                            pulls[k] = pulls[k] + pull;
                        }
                        for (int k = 0; k < touches; k++) press(contacts + k, f, ease, light, &v, &w);
                    }
                    touching = touches;
                    if (s[HELD] > 0 && (age > body[HOLD] || dot(f.x, read(body + FRAME)) + dot(f.y, read(body + FRAME + 3)) + dot(f.z, read(body + FRAME + 6)) < 1 + 2 * cosf(fminf(body[OPENED], 3.1f)) - (body[OPENED] > 3.1f ? 9 : 0) || size_of(pulls[0]) + size_of(pulls[1]) > body[STRENGTH] * body[MASS] * GRAVITY * h)) {
                        s[HELD] = 0;
                        s[FREED] = t;
                        write(s + FREED_AT, nails[0]);
                    }
                    if (touches) {
                        float calm = s[HELD] == 0 ? smoothstep(0.50f, 0.15f, pace) : 0;
                        v = v * (1 - (0.5f + 7 * calm) * h);
                        w = w * (1 - (1.6f + 9 * calm) * h);
                    }
                    float rate = size_of(w);
                    if (rate > 28) w = w * (28 / rate);
                    at = at + v * h;
                    turn(s + TURN, w, h);
                }
                f = posed(s + TURN);
                write(s + PLACE, at);
                write(s + SPEED, v);
                write(s + SPIN, w);
                if (hardest > 1.3f && t - s[LAST_BLOW] > 0.12f && s[TOLD] < BLOWS) {
                    float* told = blows + 8 * (BLOWS * index + (int)s[TOLD]);
                    told[0] = t;
                    write(told + 1, where);
                    told[4] = hardest;
                    told[5] = v.x;
                    told[6] = v.z;
                    told[7] = body[MASS];
                    s[TOLD] += 1;
                    s[LAST_BLOW] = t;
                }
                float patience = 1 + 0.10f * fmaxf(age - 6, 0.0f);
                s[STILL] = touching > 1 && s[HELD] == 0 && size_of(v) < 0.045f * patience && size_of(w) < 0.06f * patience ? s[STILL] + 1 : 0;
                if (s[STILL] > 15) {
                    s[MODE] = RESTING;
                    write(s + SPEED, vec(0, 0, 0));
                    write(s + SPIN, vec(0, 0, 0));
                    for (int j = 0; j < POINTS; j++) s[HOLDS + j] = holds[j];
                    s[LEANS] = leaning;
                }
                if (fabsf(at.x - ship[0]) > 75 || at.y < -30 || at.z < -4 || at.z > 160) s[MODE] = GONE;
            }
        }
        if (s[MODE] == WAITING) continue;
        for (int k = 0; k < 3; k++) sample[k] = s[PLACE + k];
        for (int k = 0; k < 4; k++) sample[3 + k] = s[TURN + k];
        if (tick == first || s[MODE] == MOVING) {
            Pose f = posed(s + TURN);
            float bare = -9;
            at = read(s + PLACE);
            for (int j = 0; j < POINTS; j += 2) {
                Vec p = at + spot(f, body, j);
                bare = fmaxf(bare, p.y + hz - sanded(hull, ship, state, p.x, p.z));
            }
            sample[7] = bare;
        } else sample[7] = samples[SAMPLE * (count * (tick - first - 1) + index) + 7];
    }
}
