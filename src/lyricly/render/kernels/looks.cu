#define EMBER_GLOW rgb(2.6f, 0.80f, 0.16f)
#define FROST rgb(0.86f, 1.10f, 1.30f)
#define STRIKE_INK rgb(1.25f, 0.34f, 0.10f)
#define WHITE_HOT rgb(3.4f, 2.2f, 1.1f)
#define SAND_LIT rgb(0.66f, 0.53f, 0.40f)
#define SAND_SHADE rgb(0.24f, 0.18f, 0.14f)
#define THREAD rgb(0.92f, 0.60f, 0.30f)
#define TRAIL 16
#define CURRENTS 6

struct Word {
    float width, height, x_height, unit, base, pivot, seed;
};

#define LOOK(name, ...) \
    extern "C" __global__ void name(float* place, float* ink, float* color, const Word* word, Image n1, Image n3, int rows, int columns, double time, __VA_ARGS__)

#define PATCH \
    PIXEL(rows, columns) \
    const Word p = *word; \
    float x = place[index], y = place[size + index], t = time, u = amount;

static __device__ __forceinline__ void spin(float& x, float& y, float cosine, float sine) {
    x = x * LENS / (LENS * cosine - x * sine);
    y = y * (LENS + x * sine) / LENS;
}

extern "C" __global__ void warp(
    float* place, float* ink, float* color, const Word* word, Image tone, int rows, int columns, double left, double top, double cosine, double sine,
    int axis, double turn_cosine, double turn_sine, double skew, double scale_x, double scale_y, double light
) {
    PIXEL(rows, columns)
    float ex = (column + 0.5f) / DENSITY - (float)left, ey = (row + 0.5f) / DENSITY - (float)top;
    float x = ex * (float)cosine + ey * (float)sine, y = ey * (float)cosine - ex * (float)sine;
    if (axis == 1) spin(y, x, turn_cosine, turn_sine);
    if (axis == 2) spin(x, y, turn_cosine, turn_sine);
    place[index] = (x + (float)skew * y) / (float)scale_x + word->width / 2;
    place[size + index] = y / (float)scale_y + word->base - word->pivot;
    ink[index] = 1;
    store(color, size, index, load(tone) * (float)light);
}

LOOK(cover_bend, double amount) {
    PATCH
    ink[index] *= smoothstep(p.height + 1, p.height - 1, y);
    place[size + index] = y - u * p.height;
}

LOOK(ripple_bend, double amount) {
    PATCH
    float n = sample_noise(n1, x / 1500 + p.seed, y / 900 + t * 0.07f), phase = y / (0.40f * p.x_height) + 4.2f * t + 1.3f * n;
    place[index] = x + u * (0.85f * sinf(phase) + 0.5f * n);
    place[size + index] = y + 0.55f * u * sinf(x / (0.85f * p.x_height) - 3.1f * t + n);
}

LOOK(plume_bend, double amount) {
    PATCH
    float wave = 2.0f / p.x_height, reach = 0.72f * p.x_height * u, angle = 1.1f + 6.28f * p.seed;
    for (int k = 0; k < CURRENTS; k++) {
        float cosine = cosf(angle), sine = sinf(angle), shift = reach * sinf((x * cosine + y * sine) * wave + 1.6f * u + 4 * k);
        x -= shift * sine;
        y += shift * cosine;
        wave *= 1.6f;
        reach /= 1.8f;
        angle += 2.4f;
    }
    place[index] = x;
    place[size + index] = y;
}

LOOK(wave_bend, double amount) {
    PATCH
    place[size + index] = y - u * sinf(x / (0.62f * p.x_height) - 6.2f * t) * (0.35f + 0.65f * saturate(x / p.width));
}

LOOK(drip_bend, double amount) {
    PATCH
    float cut = p.base - 0.48f * p.x_height, n = clamp(sample_noise(n3, x / 380 + p.seed, p.seed) * 0.5f + 0.35f, 0.0f, 1.6f);
    if (y > cut) place[size + index] = cut + (y - cut) / (1 + u * 3.4f * n * n);
}

LOOK(cut_bend, double amount) {
    PATCH
    float side = y - p.base + p.pivot - (x - p.width / 2) * 0.16f;
    place[index] = x + (side > 0 ? u : side < 0 ? -u : 0.0f);
}

LOOK(open_bend, double amount) {
    PATCH
    float middle = p.width / 2, leaf = (x < middle ? x : p.width - x) / cosf(u), bottom = p.base - p.pivot;
    place[index] = leaf > middle ? -99.0f : x < middle ? leaf : p.width - leaf;
    place[size + index] = (y - bottom) * (1 + 0.42f * sinf(u) * saturate(leaf / middle)) + bottom;
}

extern "C" __global__ void shatter(int* labels, float* fissures, Image seeds, int count, int rows, int columns) {
    PIXEL(rows, columns)
    float x = (column + 0.5f) / DENSITY, y = (row + 0.5f) / DENSITY, nearest = 1e30f, second = 1e30f;
    int label = 0;
    for (int k = 0; k < count; k++) {
        float distance = sqrtf(square(x - seeds[2 * k]) + square(y - seeds[2 * k + 1]));
        if (distance < nearest) {
            second = nearest;
            nearest = distance;
            label = k;
        } else if (distance < second) second = distance;
    }
    labels[index] = label;
    fissures[index] = second - nearest;
}

LOOK(crack_bend, double amount, const int* labels, Image fissures, Image jumps, int ink_rows, int ink_columns) {
    PATCH
    int label = labels[min(max((int)(y * DENSITY), 0), ink_rows - 1) * ink_columns + min(max((int)(x * DENSITY), 0), ink_columns - 1)];
    float fissure = sample_plane(fissures, ink_rows, ink_columns, x * DENSITY, y * DENSITY), wide = fmaxf(p.unit, 1.25f);
    x += jumps[2 * label] * 2.4f * p.unit * u;
    y += jumps[2 * label + 1] * 2.4f * p.unit * u;
    float radius = sqrtf(square(x - 0.46f * p.width) + square(1.5f * (y - 0.55f * p.height)));
    float reached = smoothstep(0.0f, 0.5f * p.x_height, u * (0.62f * p.width + p.x_height) - radius);
    place[index] = x;
    place[size + index] = y;
    ink[index] *= 1 - reached * smoothstep(4.4f * wide, 2.2f * wide, fissure);
}

static __device__ __forceinline__ float claw_spacing(const Word& p) { return fmaxf(0.72f * p.x_height, 0.24f * p.width); }

LOOK(claw_bend, double amount, double wound) {
    PATCH
    float side = clamp(floorf((x - p.width / 2 + 0.42f * (y - p.base + p.pivot)) / claw_spacing(p) + 1.5f), 0.0f, 3.0f);
    place[size + index] = y + ((int)side % 2 * 2 - 1) * 3.4f * p.unit * u;
}

LOOK(claw_tint, double amount, double wound) {
    PATCH
    Color c = pixel(color, size, index);
    float v = saturate(y / p.height), a = ink[index];
    for (int k = -1; k <= 1; k++) {
        float reach = saturate(u * 1.5f - 0.25f * (k + 1)), d = fabsf(x - p.width / 2 - claw_spacing(p) * k + 0.42f * (y - p.base + p.pivot));
        float thickness = 0.095f * p.x_height * sqrtf(v * (1 - v) * 4) * smoothstep(reach * 1.1f, reach * 1.1f - 0.12f, v);
        a *= 1 - smoothstep(thickness + 1, thickness - 1, d);
        if (thickness > 1) c = mix(c, EMBER_GLOW, expf(-square((d - thickness) / (0.17f * p.x_height))) * (float)wound);
    }
    ink[index] = a;
    store(color, size, index, c);
}

LOOK(ink_read, double amount, Image image, int ink_rows, int ink_columns) {
    PATCH
    ink[index] *= sample_ink(image, ink_rows, ink_columns, x * DENSITY, y * DENSITY);
}

static __device__ __forceinline__ float sample_piece(Image image, const int* labels, int label, int height, int width, float x, float y) {
    x -= 0.5f;
    y -= 0.5f;
    if (!(x > -1 && y > -1 && x < width && y < height)) return 0;
    int i = (int)floorf(x), j = (int)floorf(y);
    float a = x - i, b = y - j, total = 0;
    for (int k = 0; k < 4; k++) {
        int u = i + (k & 1), v = j + (k >> 1);
        if (u >= 0 && v >= 0 && u < width && v < height && labels[v * width + u] == label) total += image[v * width + u] * (k & 1 ? a : 1 - a) * (k >> 1 ? b : 1 - b);
    }
    return total;
}

LOOK(shards_read, double amount, Image image, int ink_rows, int ink_columns, const int* labels, Image pieces, int count) {
    PATCH
    float px = (column + 0.5f) / DENSITY, py = (row + 0.5f) / DENSITY, a = 0, light = 1;
    for (int k = 0; k < count; k++) {
        Image q = pieces + 11 * k;
        float dx = px - q[0], dy = py - q[1];
        if (dx * dx + dy * dy > q[2]) continue;
        float v = sample_piece(image, labels, (int)q[10], ink_rows, ink_columns, (q[7] + dx * q[3] + dy * q[4]) * DENSITY, (q[8] + dy * q[5] - dx * q[6]) * DENSITY);
        if (v > a) {
            a = v;
            light = q[9];
        }
    }
    ink[index] *= a;
    store(color, size, index, pixel(color, size, index) * light);
}

LOOK(smear_read, double amount, Image image, int ink_rows, int ink_columns) {
    PATCH
    float length = 165 * p.unit * u * (0.22f + 0.78f * saturate(0.5f + 0.42f * sample_noise(n3, p.seed, y / 210))), streak = 0;
    for (int k = 0; k < SMEAR_STEPS; k++) {
        float far = (float)k / SMEAR_STEPS;
        streak += powf(1 - far, 1.5f) * sample_ink(image, ink_rows, ink_columns, (x - length * far) * DENSITY, y * DENSITY);
    }
    ink[index] *= fmaxf(sample_ink(image, ink_rows, ink_columns, x * DENSITY, y * DENSITY) * (1 - 0.62f * u), streak * 2.5f / SMEAR_STEPS * u * 1.15f);
}

LOOK(threads_read, double amount, Image image, int ink_rows, int ink_columns, double phase) {
    PATCH
    float border = p.width * (1 - 1.05f * u), outside = fmaxf((x - border) / p.width, 0.0f);
    y += 11 * p.unit * u * outside * sinf(x / (1.5f * p.x_height) + 2.0f);
    float strand = y / (0.066f * p.x_height), chance = sinf(floorf(strand) * 12.9898f + (float)phase) * 43758.5f, r = fabsf(chance - truncf(chance));
    if (x > border) x = border + (x - border) / (1 + (1.0f + 6.5f * r) * fminf(1.0f, 1.6f * u));
    float loose = smoothstep(0.0f, 0.10f, outside) * fminf(1.0f, u * 2.2f), gap = smoothstep(0.16f, 0.34f, fabsf(strand - truncf(strand) - 0.5f));
    ink[index] *= sample_ink(image, ink_rows, ink_columns, x * DENSITY, y * DENSITY) * (1 - loose * gap) * (1 - smoothstep(0.10f, 0.55f + 0.75f * r, outside));
}

LOOK(hide_read, double amount, Image image, int ink_rows, int ink_columns) {
    PATCH
    ink[index] *= sample_ink(image, ink_rows, ink_columns, x * DENSITY, (y - u * 0.80f * p.x_height) * DENSITY) * smoothstep(p.base + 3, p.base - 2, y);
}

LOOK(bars_tint, double amount) {
    PATCH
    float cell = fmaxf(x / (0.92f * p.x_height) + 0.25f, 0.0f), d = fabsf(wrap(cell) - 0.5f) * 0.92f * p.x_height;
    float falls = x > -0.10f * p.x_height && x < p.width + 0.10f * p.x_height ? smoothstep(0.0f, -14.0f, y - (p.height + 20) * u * 1.05f) : 0;
    float gap = smoothstep(0.135f * p.x_height, 0.105f * p.x_height, d), bar = smoothstep(0.070f * p.x_height, 0.045f * p.x_height, d);
    ink[index] = fmaxf(ink[index] * (1 - falls * gap), 0.60f * bar * falls);
}

extern "C" __global__ void follow(float* values, Image ink, int rows, int columns, double cost) {
    PIXEL(rows, columns)
    if (ink[index] == 0) return;
    float smallest = values[index];
    for (int j = max(row - 1, 0); j <= min(row + 1, rows - 1); j++)
        for (int i = max(column - 1, 0); i <= min(column + 1, columns - 1); i++)
            if (ink[j * columns + i] > 0) smallest = fminf(smallest, values[j * columns + i] + (float)cost * (i != column && j != row ? 1.414f : 1.0f));
    values[index] = smallest;
}

LOOK(write_tint, double amount, double finish, Image strokes, int stroke_rows, int stroke_columns, double edge) {
    PATCH
    float e = edge, tip = finish, moment = sample_plane(strokes, stroke_rows, stroke_columns, x / p.width * stroke_columns, y / p.height * stroke_rows);
    float fresh = tip * (1 + e) - moment;
    ink[index] *= smoothstep(0.0f, e, fresh) * smoothstep(0.0f, e, moment + e - u * (1 + e));
    store(color, size, index, pixel(color, size, index) * (1 + 1.1f * expf(-square(fresh / (3 * e))) * smoothstep(1.0f, 0.8f, tip)));
}

LOOK(burn_tint, double amount) {
    PATCH
    float n = sample_noise(n3, x / 520 + p.seed, y / 520) * 0.30f + 0.5f, f = u * 1.30f - 0.12f;
    ink[index] *= smoothstep(f - 0.03f, f + 0.03f, n);
    store(color, size, index, mix(pixel(color, size, index) * (1 - 0.60f * smoothstep(0.26f, 0.08f, n - f)), EMBER_GLOW, expf(-square((n - f - 0.03f) / 0.05f))));
}

LOOK(hollow_tint, double amount, Image halo) {
    PATCH
    float level = (p.height + 30) * u - 15, surface = y - 0.05f * p.x_height * sinf(x / (0.5f * p.x_height) + 7 * t);
    ink[index] *= 1 - 0.94f * smoothstep(0.70f, 0.95f, halo[index]) * smoothstep(level + 5, level - 5, surface);
}

LOOK(freeze_tint, double amount, Image halo) {
    PATCH
    float crystal = 1 - fminf(fabsf(sample_noise(n3, x / 210 + p.seed, y / 210)), 1.0f), near = halo[index];
    if (near > 0.02f) ink[index] = fmaxf(ink[index], 0.62f * smoothstep(1.02f - 0.72f * u, 1.18f - 0.72f * u, near + 0.55f * crystal) * u);
    float frozen = u * smoothstep(1.1f - 1.1f * u, 1.4f - 1.1f * u, y / p.height + 0.35f * crystal);
    store(color, size, index, mix(pixel(color, size, index), FROST * (0.62f + 0.75f * crystal * crystal * crystal), frozen));
}

LOOK(ember_tint, double amount) {
    PATCH
    float n = sample_noise(n3, x / 430 + p.seed, y / 430 - t * 0.06f) + 0.7f * sinf(t * 3.4f + 6 * p.seed);
    store(color, size, index, mix(pixel(color, size, index), mix(rgb(0.34f, 0.07f, 0.03f), EMBER_GLOW * 0.85f, smoothstep(-0.9f, 1.5f, n)), u));
}

LOOK(strike_tint, double amount) {
    PATCH
    float begin = -0.30f * p.x_height, finish = p.width + 0.24f * p.x_height, tip = mix(begin, finish, u), v = saturate((x - begin) / (finish - begin));
    float axis = p.base - 0.44f * p.x_height - 0.05f * (x - p.width / 2) + 0.05f * p.x_height * sample_noise(n1, x / 900 + p.seed, p.seed), d = fabsf(y - axis);
    float thickness = 0.080f * p.x_height * clamp(0.72f + 0.28f * sample_noise(n3, x / 700, 0.3f + p.seed), 0.45f, 1.3f) * (1 - 0.55f * v * v * v);
    float present = smoothstep(begin, begin + 8, x) * smoothstep(tip + 3, tip - 5, x);
    float dry = 1 - 0.65f * smoothstep(0.35f, 1.0f, v) * smoothstep(0.1f, 1.2f, sample_noise(n3, x / 1500, y / 95 + p.seed));
    float stroke = smoothstep(thickness + 1.2f, thickness - 1.2f, d) * present * dry;
    float a = ink[index] * (1 - smoothstep(thickness + 0.07f * p.x_height, thickness, d) * present) * (1 - 0.28f * u);
    store(color, size, index, mix(pixel(color, size, index), STRIKE_INK, saturate(stroke / (stroke + a + 1e-4f))));
    ink[index] = fmaxf(a, stroke);
}

LOOK(shine_tint, double amount) {
    PATCH
    float band = (x + 0.35f * (y - p.base)) / p.width - u;
    float gleam = 2.6f * expf(-square(band * p.width / (0.62f * p.x_height))) + 0.35f * smoothstep(0.0f, -0.5f, band) * smoothstep(1.4f, 1.0f, u);
    store(color, size, index, pixel(color, size, index) * (1 + gleam));
}

static __device__ __forceinline__ float dissolve(Image n3, const Word& p, float x, float y) {
    return 0.60f * x / p.width + 0.40f * saturate(0.5f + 0.25f * sample_noise(n3, x / 620 + p.seed, y / 620));
}

extern "C" __global__ void fly(
    float* canvas, const Word* word, Image n1, Image n3, Image points, int count, int rows, int columns, double amount, double weight,
    double left, double top, double cosine, double sine, double scale_x, double scale_y
) {
    POINT(count)
    const Word p = *word;
    float x = points[index], y = points[count + index], r1 = points[2 * count + index], r2 = points[3 * count + index];
    float k = ((float)amount - dissolve(n3, p, x, y)) / 0.55f, e = sqrtf(p.unit);
    if (k <= 0 || k >= 1) return;
    float across = sample_noise(n1, x / 340 + 0.5f * k, y / 340 + p.seed), down = sample_noise(n1, x / 340 + 0.37f, y / 340 - 0.5f * k);
    float gx = (x - p.width / 2) * (float)scale_x + e * powf(k, 1.35f) * (120 + 210 * r1 + 46 * across);
    float gy = (y - p.base + p.pivot) * (float)scale_y + e * (powf(k, 1.5f) * (-70 * r2 - 18) + k * 44 * down);
    float power = powf(1 - k, 1.4f) * (float)weight * (0.55f + 0.9f * r2);
    splat(canvas, rows, columns, (float)left + gx * (float)cosine - gy * (float)sine, (float)top + gx * (float)sine + gy * (float)cosine, &power, 1);
}

LOOK(dust_tint, double amount, Image canvas) {
    PATCH
    ink[index] = fmaxf(ink[index] * smoothstep(u - 0.012f, u + 0.012f, dissolve(n3, p, x, y)), fminf(canvas[index], 1.0f));
}

extern "C" __global__ void blast(
    float* canvas, const Word* word, Image points, int count, int rows, int columns, double amount, double grit, double weight,
    double left, double top, double cosine, double sine, double scale_x, double scale_y
) {
    POINT(count)
    const Word p = *word;
    float x = points[index], y = points[count + index], r1 = points[2 * count + index], r2 = points[3 * count + index], e = sqrtf(p.unit), u = amount, wind = (float)grit * e * (150 + 210 * r2);
    float gx = (x - p.width / 2) * (float)scale_x, gy = (y - p.base + p.pivot) * (float)scale_y;
    float chance = wrap(91.7f * r1 + 37.3f * r2), spread = mix(6.28f, 1.3f, smoothstep(0.0f, 0.9f * p.x_height, sqrtf(gx * gx + gy * gy)));
    float angle = atan2f(1.7f * gy, gx) + spread * (chance - 0.5f), reach = e * (12 + 400 * r1 * r1);
    float power = powf(1 - u, 1.6f) * (float)weight * (0.55f + 0.9f * r2) / TRAIL;
    for (int k = 0; k < TRAIL; k++) {
        float v = fmaxf(u - 0.004f * (k + chance), 0.0f), travel = reach * (1 - (1 - v) * (1 - v) * (1 - v));
        float px = gx + travel * cosf(angle) * (1 - 0.35f * (float)grit) + wind * v * v, py = gy + travel * sinf(angle) * (1 - 0.35f * (float)grit) + 60 * e * v * v;
        splat(canvas, rows, columns, (float)left + px * (float)cosine - py * (float)sine, (float)top + px * (float)sine + py * (float)cosine, &power, 1);
    }
}

LOOK(blast_tint, double amount, double grit, Image canvas) {
    PATCH
    ink[index] = fmaxf(ink[index] * smoothstep(0.10f, 0.0f, u), fminf(canvas[index], 1.0f));
    store(color, size, index, mix(pixel(color, size, index), mix(mix(WHITE_HOT, EMBER_GLOW, saturate(1.6f * u)), SAND_LIT, (float)grit), smoothstep(0.0f, 0.10f, u)));
}

LOOK(stain_finish, double amount, Image halo) {
    PATCH
    float spread = halo[index] * (1 + 0.45f * sample_noise(n3, x / 300 + p.seed, y / 300));
    ink[index] = fmaxf(ink[index], 0.80f * smoothstep(0.60f - 0.46f * u, 0.74f - 0.46f * u, spread) * u);
}


#define SNOW rgb(1.00f, 1.07f, 1.16f)
#define SNOW_SHADE rgb(0.26f, 0.33f, 0.44f)
#define RED_INK rgb(0.92f, 0.105f, 0.075f)
#define BEAM rgb(0.72f, 1.02f, 1.24f)
#define STEEL rgb(0.80f, 0.88f, 0.98f)
#define PEN_INK rgb(0.24f, 0.46f, 1.10f)

static __device__ __forceinline__ float toss(float k) {
    float v = sinf(k * 127.1f + 311.7f) * 43758.547f;
    return v - floorf(v);
}

static __device__ __forceinline__ float inside(const Word& p, float x, float reach) { return smoothstep(-reach, 0.0f, x) * smoothstep(p.width + reach, p.width, x); }

LOOK(arc_bend, double amount) {
    PATCH
    float s = clamp((x - p.width / 2) / (p.width / 2), -1.2f, 1.2f);
    place[size + index] = y + u * (s * s - 0.33f);
}

LOOK(hop_bend, double amount) {
    PATCH
    float lift = fmaxf(sinf(x / (0.95f * p.x_height) - 8.5f * t), 0.0f);
    place[size + index] = y + u * lift * lift;
}

LOOK(voice_bend, double amount) {
    PATCH
    float k = x / p.x_height, wave = sinf(2.6f * k + 9 * t) * sinf(1.1f * k - 5.3f * t + 1) + 0.30f * sinf(4.7f * k - 13 * t);
    float middle = p.base - 0.48f * p.x_height;
    place[size + index] = middle + (y - middle) / (1 + 0.62f * u * wave);
}

LOOK(jaws_bend, double amount) {
    PATCH
    float tooth = fabsf(wrap(x / (0.42f * p.x_height)) - 0.5f) * 2, middle = p.base - (0.38f + 0.20f * tooth) * p.x_height;
    place[size + index] = y < middle - u ? y + u : y > middle + u ? y - u : -999.0f;
}

LOOK(tiles_bend, double amount, int locking) {
    PATCH
    float cell = 0.52f * p.x_height, k = floorf(x / cell), count = ceilf(p.width / cell);
    if (locking) {
        float v = saturate(u * (count + 2.5f) / 2.5f - k / 2.5f), rest = (1 - v) * (1 - v);
        place[size + index] = y + (toss(k + 3) > 0.5f ? 1.0f : -1.0f) * (0.30f + 0.45f * toss(k)) * p.x_height * rest;
        return;
    }
    float beat = 6 * t + toss(k), now = floorf(beat), ease = smoothstep(0.0f, 0.45f, beat - now);
    float shift = mix(toss(k * 7 + now - 1), toss(k * 7 + now), ease) - 0.5f;
    place[index] = x + cell * roundf(1.4f * (toss(k + 11) - 0.5f) * 2) * (u > 0.45f ? 1.0f : 0.0f);
    place[size + index] = y + 0.85f * u * p.x_height * shift;
}

static __device__ __forceinline__ float surface(const Word& p, float x, float t, float u) {
    return mix(p.base + 0.42f * p.x_height, p.base - 1.45f * p.x_height, u) + 0.055f * p.x_height * (sinf(x / (0.42f * p.x_height) + 3.4f * t) + 0.6f * sinf(x / (0.19f * p.x_height) - 4.7f * t));
}

LOOK(flood_bend, double amount) {
    PATCH
    float under = smoothstep(0.0f, 0.25f * p.x_height, y - surface(p, x, t, u));
    place[index] = x + under * p.unit * (2.6f * sinf(y / (0.17f * p.x_height) + 5.2f * t) + 1.5f * sinf(y / (0.09f * p.x_height) - 3.7f * t));
}

LOOK(flood_tint, double amount) {
    PATCH
    float depth = y - surface(p, x, t, u), under = smoothstep(-1.0f, 1.5f, depth), film = expf(-square(depth / (0.018f * p.x_height))) * inside(p, x, 0.35f * p.x_height);
    float caustic = 0.75f + 0.45f * smoothstep(0.2f, 1.6f, sample_noise(n1, x / 260 + 0.06f * t, y / 180 - 0.11f * t));
    Color c = pixel(color, size, index);
    c = mix(c, c * rgb(0.24f, 0.38f, 0.52f) * caustic, under);
    float a = ink[index] * (1 - 0.30f * under * saturate(depth / p.x_height)), line = film * (0.20f + 0.55f * a) * smoothstep(0.0f, 0.12f, u);
    store(color, size, index, mix(c, SNOW, saturate(line / (line + a * (1 - film) + 1e-4f))));
    ink[index] = fmaxf(a, line);
}

LOOK(pierce_bend, double amount) {
    PATCH
    float head = mix(-1.3f * p.x_height, p.width + 2.6f * p.x_height, u), axis = p.base - 0.47f * p.x_height + 0.05f * (x - p.width / 2);
    float gap = 0.055f * p.x_height * saturate((head - x) / (0.6f * p.x_height));
    place[size + index] = y < axis - gap ? y + gap : y > axis + gap ? y - gap : gap > 0.2f ? -999.0f : y;
}

LOOK(pierce_tint, double amount) {
    PATCH
    float ey = (y < -900 ? 0.0f : y), head = mix(-1.3f * p.x_height, p.width + 2.6f * p.x_height, u), axis = p.base - 0.47f * p.x_height + 0.05f * (x - p.width / 2);
    float behind = head - x, trail = behind > 0 ? expf(-behind / (1.9f * p.x_height)) : 0.0f;
    float d = y < -900 ? 0.0f : fmaxf(fabsf(ey - axis) - 0.02f * p.x_height, 0.0f), beam = trail * expf(-square(d / (0.032f * p.x_height)));
    float glow = trail * expf(-d / (0.16f * p.x_height));
    store(color, size, index, mix(pixel(color, size, index) * (1 + 1.3f * glow), rgb(2.3f, 2.6f, 3.0f), saturate(1.2f * beam)));
    ink[index] = fmaxf(ink[index], fminf(beam, 1.0f));
}

LOOK(forget_tint, double amount) {
    PATCH
    float cell = x / (0.58f * p.x_height) + 9 * p.seed, k = floorf(cell), chance = mix(toss(k), toss(k + 1), smoothstep(0.25f, 0.75f, cell - k));
    ink[index] *= 1 - 0.97f * smoothstep(0.75f * chance, 0.75f * chance + 0.25f, u);
}

LOOK(snow_tint, double amount, Image before) {
    PATCH
    float a = before[index], thick = u * p.x_height * (0.185f + 0.060f * clamp(sample_noise(n1, x / 420 + p.seed, 0.3f), -1.0f, 1.0f));
    int reach = (int)ceilf(thick * DENSITY), side = max(1, (int)(0.045f * p.x_height * DENSITY));
    float cap = 0, crust = 0;
    for (int d = 1; d <= reach; d++) {
        int below = row + d, above = row - d;
        if (below < rows) {
            Image line = before + below * columns;
            float support = fminf(line[column], 0.5f * (line[max(column - side, 0)] + line[min(column + side, columns - 1)]) + 0.35f);
            cap = fmaxf(cap, support * smoothstep(1.0f, 0.75f, (float)d / reach));
        }
        if (above >= 0) crust = fmaxf(crust, (1 - before[above * columns + column]) * smoothstep(0.55f, 0.25f, (float)d / reach));
    }
    float white = saturate(fmaxf(cap * (1 - a), crust * a) * 1.3f), light = 1.05f + 0.08f * sample_noise(n3, x / 200, y / 200);
    store(color, size, index, mix(pixel(color, size, index) * mix(rgb(1, 1, 1), rgb(0.30f, 0.37f, 0.48f), fminf(u, 1.0f)), SNOW * light, white));
    ink[index] = fmaxf(ink[index], cap);
}

LOOK(bury_tint, double amount, double grit) {
    PATCH
    float s = (x - p.width / 2) / (p.width / 2 + 0.85f * p.x_height), ends = powf(saturate(1 - s * s), 0.8f), rough = 0.13f * p.x_height * sample_noise(n1, x / 760 + p.seed, 0.7f);
    float crest = p.base + 0.30f * p.x_height - ends * u * (0.86f * p.x_height + rough), depth = y - crest;
    float pile = smoothstep(-1.2f, 1.6f, depth) * smoothstep(p.base + 0.38f * p.x_height, p.base - 0.10f * p.x_height, y) * smoothstep(0.0f, 0.35f, u * ends);
    float grain = 0.05f * sample_noise(n3, x / 160, y / 160), a = ink[index] * (1 - pile);
    Color drift = mix(mix(rgb(0.46f, 0.53f, 0.63f), SAND_LIT * 0.62f, (float)grit) * (1 + grain), mix(SNOW_SHADE, SAND_SHADE, (float)grit) * (0.55f + grain), smoothstep(0.0f, 0.38f * p.x_height, depth));
    store(color, size, index, mix(pixel(color, size, index), drift, saturate(pile / (pile + a + 1e-4f))));
    ink[index] = a + pile * (1 - a);
}

static __device__ float link(float along, float across, float x_height) {
    float pitch = 0.66f * x_height, first = floorf(along / pitch), nearest = 1e9f;
    for (int n = -1; n <= 1; n++) {
        float k = first + n, a = fabsf(along - (k + 0.5f) * pitch);
        bool edge = (int)k & 1;
        float over = fmaxf(a - (edge ? 0.36f : 0.21f) * x_height, 0.0f), d = sqrtf(over * over + across * across);
        nearest = fminf(nearest, edge ? d : fabsf(d - 0.20f * x_height));
    }
    return nearest;
}

LOOK(chain_tint, double amount, double broken) {
    PATCH
    float b = broken, begin = -0.75f * p.x_height, finish = p.width + 0.75f * p.x_height, length = finish - begin, middle = p.base - 0.62f * p.x_height, wire = 0.068f * p.x_height;
    float best = 1e9f, lit = 0;
    for (int half = 0; half < 2; half++) {
        float flip = half ? -1.0f : 1.0f, dx = half ? finish - x : x - begin, dy = y - middle - 9.0f * p.x_height * b * b;
        dx += 0.8f * p.x_height * b;
        float g = 1.25f * smoothstep(0.0f, 0.75f, b), cosine = cosf(g), sine = sinf(g);
        float along = dx * cosine + dy * sine + (1 - u) * length * 0.62f, across = dy * cosine - dx * sine;
        float s = along / (0.5f * length);
        across -= (1 - b) * 0.17f * p.x_height * s * (2 - s);
        if (along < 0 || along > 0.5f * length) continue;
        float d = link(half ? length - along : along, across, p.x_height);
        if (d < best) {
            best = d;
            lit = link(half ? length - along : along, across - 0.02f * p.x_height * flip * flip, p.x_height) - d;
        }
    }
    float a = ink[index] * smoothstep(wire, wire + 0.055f * p.x_height, best) , metal = smoothstep(wire + 0.8f, wire - 0.8f, best);
    float ends = smoothstep(begin, begin + 0.55f * p.x_height, x) * smoothstep(finish, finish - 0.55f * p.x_height, x);
    metal *= mix(ends, 1.0f, smoothstep(0.0f, 0.2f, b)) * (1 - smoothstep(0.70f, 1.0f, b));
    a = mix(ink[index], a, fminf(1.0f, metal + ends * (1 - smoothstep(0.0f, 0.10f, b))));
    float round = sqrtf(fmaxf(1 - square(best / wire), 0.0f)), shine = saturate(0.42f + lit / (0.030f * p.x_height));
    Color steel = STEEL * (0.07f + 0.42f * round * shine + 0.80f * powf(round * shine, 7.0f));
    store(color, size, index, mix(pixel(color, size, index), steel, saturate(metal / (metal + a + 1e-4f))));
    ink[index] = fmaxf(a, metal);
}

LOOK(circle_tint, double amount) {
    PATCH
    const float turn = 6.2831853f;
    float rx = p.width / 2 + 0.50f * p.x_height, ry = 1.02f * p.x_height, dx = x - p.width / 2, dy = y - p.base + 0.52f * p.x_height;
    dy += 0.06f * dx;
    float rho = sqrtf(square(dx / rx) + square(dy / ry)), slope = sqrtf(square(dx / (rx * rx)) + square(dy / (ry * ry))) / fmaxf(rho, 1e-3f);
    float angle = wrap((atan2f(dy / ry, dx / rx) + 2.2f) / turn), stroke = 0;
    for (int k = 0; k < 2; k++) {
        float v = angle + k, along = v / 1.16f, reach = 0.95f + 0.085f * v + 0.025f * sinf(9 * v + 6 * p.seed);
        float thickness = p.x_height * (0.034f + 0.014f * sample_noise(n1, 0.7f * v, p.seed)) * (1 - 0.45f * smoothstep(0.85f, 1.0f, along));
        stroke = fmaxf(stroke, smoothstep(thickness + 1, thickness - 1, fabsf(rho - reach) / fmaxf(slope, 1e-4f)) * smoothstep(u, u - 0.012f, along));
    }
    store(color, size, index, mix(pixel(color, size, index), RED_INK, stroke));
    ink[index] = fmaxf(ink[index], 0.94f * stroke);
}

LOOK(stamp_tint, double amount) {
    PATCH
    float zoom = mix(1.9f, 1.0f, u * u), ex = (x - p.width / 2) / zoom, ey = (y - p.base + 0.42f * p.x_height) / zoom, corner = 0.13f * p.x_height;
    float hx = p.width / 2 + 0.34f * p.x_height - corner, hy = 0.92f * p.x_height - corner, ox = fabsf(ex) - hx, oy = fabsf(ey) - hy;
    float d = sqrtf(square(fmaxf(ox, 0.0f)) + square(fmaxf(oy, 0.0f))) + fminf(fmaxf(ox, oy), 0.0f) - corner;
    float outer = smoothstep(0.040f * p.x_height + 0.8f, 0.040f * p.x_height - 0.8f, fabsf(d)), inner = smoothstep(0.014f * p.x_height + 0.8f, 0.014f * p.x_height - 0.8f, fabsf(d + 0.115f * p.x_height));
    float worn = smoothstep(-1.75f, -0.75f, sample_noise(n3, x / 520 + p.seed, y / 520) + 0.5f * sample_noise(n3, x / 90, y / 90 + p.seed)), frame = fmaxf(outer, inner) * worn * smoothstep(0.0f, 0.5f, u);
    float struck = smoothstep(0.92f, 1.0f, u);
    store(color, size, index, mix(mix(pixel(color, size, index), RED_INK, 0.92f * struck), RED_INK, frame));
    ink[index] = fmaxf(ink[index] * mix(1.0f, 0.25f + 0.75f * worn, struck), 0.94f * frame);
}

LOOK(scan_tint, double amount) {
    PATCH
    float head = mix(-0.35f * p.x_height, p.width + 0.45f * p.x_height, u), behind = head - x, rule = p.base + 0.30f * p.x_height, step = 0.17f * p.x_height;
    float line = smoothstep(1.0f, 0.92f, u) * expf(-square(behind / (0.022f * p.x_height))) * smoothstep(p.base - 1.75f * p.x_height, p.base - 1.35f * p.x_height, y) * smoothstep(p.base + 0.62f * p.x_height, p.base + 0.42f * p.x_height, y);
    float k = roundf(x / step), tall = ((int)k % 5 ? 0.075f : 0.15f) * p.x_height, seen = behind > 0 ? 1.0f : 0.0f;
    float mark = smoothstep(0.013f * p.x_height + 0.6f, 0.013f * p.x_height - 0.6f, fabsf(x - k * step)) * (y > rule && y < rule + tall ? 1.0f : 0.0f);
    float ruler = fmaxf(mark, smoothstep(0.012f * p.x_height + 0.6f, 0.012f * p.x_height - 0.6f, fabsf(y - rule))) * seen * inside(p, x, 2.0f) * 0.70f;
    float glow = behind > 0 ? expf(-behind / (0.55f * p.x_height)) : expf(behind / (0.06f * p.x_height)), extra = fmaxf(line, ruler);
    store(color, size, index, mix(mix(pixel(color, size, index), BEAM * 1.5f, 0.75f * glow * (u < 1 ? 1.0f : 0.0f)), BEAM * (1 + line), saturate(extra * (1 - ink[index]) + line)));
    ink[index] = fmaxf(ink[index], extra);
}

LOOK(metal_tint, double amount) {
    PATCH
    float v = (y - p.base + p.x_height) / p.x_height, bend = 0.5f + 0.5f * sinf(4.4f * v + 0.9f + 0.7f * sinf(x / (1.5f * p.x_height) + 1.3f * t));
    float brushed = 0.10f * sample_noise(n3, x / 2600 + p.seed, y / 60), sheen = expf(-square((wrap(x / (5.5f * p.x_height) - 0.33f * t + 0.12f * v) - 0.5f) / 0.055f));
    Color steel = mix(rgb(0.10f, 0.12f, 0.15f), STEEL * 1.05f, saturate(bend * bend + brushed)) + STEEL * (1.1f * sheen);
    store(color, size, index, mix(pixel(color, size, index), steel, u));
}

LOOK(spotlight_tint, double amount, double position) {
    PATCH
    float r = sqrtf(square(x - (float)position * p.width) + square(0.85f * (y - p.base + 0.45f * p.x_height))) / p.x_height, lit = smoothstep(1.30f, 0.80f, r);
    float haze = 0.13f * u * lit * (0.8f + 0.2f * sample_noise(n1, x / 500 + 0.1f * t, y / 500));
    store(color, size, index, mix(rgb(0.95f, 0.98f, 1.0f), pixel(color, size, index) * mix(1.0f, 0.13f + 1.45f * lit, u), saturate(ink[index] / (haze + 1e-4f))));
    ink[index] = fmaxf(ink[index], haze);
}

LOOK(candle_tint, double amount) {
    PATCH
    float flame = 0.86f + 0.16f * sinf(9.3f * t + 5 * p.seed) * sinf(5.1f * t) + 0.08f * sinf(23 * t), v = saturate((y - p.base + 1.5f * p.x_height) / (1.7f * p.x_height));
    float side = expf(-square((x / p.width - 0.5f - 0.05f * sinf(3.1f * t)) / 0.62f));
    store(color, size, index, mix(pixel(color, size, index), rgb(1.75f, 0.95f, 0.38f) * (flame * (0.26f + 0.95f * v * side)), u));
}

LOOK(floors_bend, double amount) {
    PATCH
    const int count = 6;
    float tall = 0.33f * p.x_height, ground = p.base + 0.42f * p.x_height, seen = -999.0f;
    for (int k = 0; k < count; k++) {
        float v = saturate(u * (count + 1.0f) / 2 - 0.5f * k);
        float below = y + 1.3f * p.x_height * (1 - v * v), level = (ground - below) / tall;
        if (v > 0 && (level >= k || k == 0) && (level < k + 1 || k == count - 1)) seen = below;
    }
    place[size + index] = seen;
}

LOOK(flaps_bend, double amount) {
    PATCH
    float cell = 0.50f * p.x_height, count = fmaxf(ceilf(p.width / cell), 1.0f), k = clamp(floorf(x / cell), 0.0f, count - 1);
    float turns = 4 * saturate(u * 1.7f - 0.7f * k / count), now = floorf(turns + 0.5f), middle = p.base - 0.45f * p.x_height;
    if (now < 4) place[index] = x + cell * (floorf(toss(7 * k + now) * count) - k);
    place[size + index] = middle + (y - middle) / fmaxf(fabsf(cosf(3.14159f * turns)), 0.03f);
}

LOOK(part_bend, double amount, double finish, int kind) {
    PATCH
    float tooth = fabsf(wrap(x / (0.61f * p.x_height)) - 0.5f) + 0.6f * fabsf(wrap(x / (0.23f * p.x_height)) - 0.5f);
    float tear = p.base - (0.38f + 0.24f * tooth) * p.x_height, within = kind < 2 ? tear - y : fminf(x - u * p.width, (float)finish * p.width - x);
    ink[index] *= smoothstep(-0.7f, 0.7f, kind & 1 ? -within : within);
}

static __device__ __forceinline__ float flourish(const Word& p, float s) {
    return p.base + p.x_height * (0.40f - 0.13f * s + 0.30f * expf(-5.5f * s) * sinf(34 * s + 0.8f) + 0.05f * sinf(5 * s));
}

LOOK(marble_tint, double amount) {
    PATCH
    float k = 1 / (5.5f * p.x_height), wx = x * k + p.seed + 0.10f * sample_noise(n1, x * k * 0.21f, y * k * 0.30f + p.seed), wy = y * k + 0.10f * sample_noise(n1, x * k * 0.27f + 0.5f, y * k * 0.21f);
    float a = sample_noise(n1, wx * 0.33f, wy * 0.52f + 0.30f * wx), b = sample_noise(n1, wx * 0.80f + 0.4f, wy * 1.10f - 0.5f * wx);
    float vein = 0.85f * expf(-square(a / 0.055f)) + 0.45f * expf(-square(b / 0.045f)), cloud = 0.05f * a + 0.03f * sample_noise(n3, wx, wy);
    float v = (y - p.base + p.x_height) / p.x_height, polish = 0.90f + 0.16f * smoothstep(0.9f, -0.3f, v) + 0.35f * expf(-square((wrap(x / (6.0f * p.x_height) - 0.22f * t + 0.15f * v) - 0.5f) / 0.045f));
    Color stone = mix(rgb(0.93f, 0.94f, 0.96f) * (1 + cloud), rgb(0.27f, 0.30f, 0.36f), saturate(vein)) * polish;
    store(color, size, index, mix(pixel(color, size, index), stone, u));
}

static __device__ __forceinline__ float sewn(const Word& p, float x, float u) {
    float front = u * (p.width + 0.9f * p.x_height) - 0.25f * p.x_height;
    return smoothstep(front, front - 0.45f * p.x_height, x);
}

static __device__ __forceinline__ float cloth(const Word& p, float x) { return p.base - 0.50f * p.x_height + 0.03f * p.x_height * sinf(2.1f * x / p.x_height + 6.28f * p.seed) - 0.05f * (x - p.width / 2); }

LOOK(seam_bend, double amount, double progress) {
    PATCH
    float line = cloth(p, x), gap = 0.105f * p.x_height * u * (1 - 0.90f * sewn(p, x, progress)), away = fabsf(y - line) - gap;
    ink[index] *= smoothstep(-0.8f, 0.8f, away);
    place[size + index] = line + copysignf(fmaxf(away, 0.0f), y - line);
}

LOOK(seam_tint, double amount, double progress) {
    PATCH
    float period = 0.30f * p.x_height, reach = 0.19f * p.x_height, number = floorf(x / period), across = (y - cloth(p, x)) / reach;
    float lean = 0.30f * p.x_height * (wrap(43.7f * sinf(12.9f * number + 7.1f * p.seed)) - 0.5f) * 0.25f, off = fabsf(x - (number + 0.5f) * period + across * (0.075f * p.x_height + lean)) * 0.94f, wide = 0.030f * p.x_height;
    float tied = sewn(p, (number + 0.5f) * period, progress) * smoothstep(-0.05f, 0.0f, (number + 0.5f) * period / p.width) * smoothstep(1.02f, 0.98f, (number + 0.5f) * period / p.width);
    float thread = smoothstep(wide + 0.8f, wide - 0.8f, off) * smoothstep(1.0f, 0.88f, fabsf(across) / fmaxf(tied, 0.02f)) * smoothstep(0.02f, 0.20f, tied) * u;
    float under = smoothstep(2.6f * wide, wide, off) * smoothstep(1.15f, 0.90f, fabsf(across)) * tied * 0.45f;
    store(color, size, index, mix(pixel(color, size, index) * (1 - under), THREAD * (0.86f + 0.22f * sinf(across * 9 + off)), thread));
    ink[index] = fmaxf(ink[index], 0.96f * thread);
}

LOOK(sign_tint, double amount) {
    PATCH
    float length = p.width + 0.75f * p.x_height, s = (x + 0.25f * p.x_height) / length, line = flourish(p, s), slope = (flourish(p, s + 0.002f) - line) / (0.002f * length);
    float thickness = p.x_height * (0.034f + 0.016f * sinf(17 * s + 1)) * (1 - 0.7f * smoothstep(0.75f, 1.0f, s));
    float stroke = smoothstep(thickness + 1, thickness - 1, fabsf(y - line) / sqrtf(1 + slope * slope)) * smoothstep(u, u - 0.01f, s) * smoothstep(0.0f, 0.01f, s) * smoothstep(1.0f, 0.99f, s);
    store(color, size, index, mix(pixel(color, size, index), PEN_INK, stroke));
    ink[index] = fmaxf(ink[index], 0.95f * stroke);
}

static __device__ __forceinline__ float zigzag(float v, float seed) {
    float k = floorf(v);
    return mix(toss(k + seed), toss(k + 1 + seed), v - k) - 0.5f;
}

static __device__ __forceinline__ float zigzags(float v, float seed) { return (2.2f * zigzag(0.9f * v, seed) + 0.8f * zigzag(2.7f * v, seed + 40)) * saturate(0.8f * v); }

LOOK(bolt_tint, double amount) {
    PATCH
    float v = (p.base - 1.15f * p.x_height - y) / p.x_height, across = (x - p.width / 2) / p.x_height, seed = floorf(97 * p.seed), glow = 0, core = 0;
    if (v > 0) {
        float path = zigzags(v, seed), slope = (zigzags(v + 0.05f, seed) - path) / 0.05f, d = fabsf(across - path) / sqrtf(1 + slope * slope);
        core = smoothstep(0.055f, 0.020f, d);
        glow = 0.42f * expf(-d / 0.22f);
        float w = v - 2.6f, turned = zigzags(2.6f, seed) + 0.75f * w * (seed > 48 ? 1.0f : -1.0f) + zigzags(w, seed + 13);
        if (w > 0) core = fmaxf(core, 0.6f * smoothstep(0.035f, 0.010f, fabsf(across - turned) * 0.75f) * smoothstep(3.2f, 0.5f, w));
        glow *= smoothstep(9.0f, 6.0f, v);
    }
    float light = saturate(core + glow) * fminf(1.0f, 1.5f * u), a = ink[index];
    store(color, size, index, mix(pixel(color, size, index) + BEAM * (0.8f * u), rgb(2.5f, 2.9f, 3.6f), saturate(light / (light + a + 1e-4f))));
    ink[index] = a + light * (1 - a);
}

LOOK(dawn_tint, double amount) {
    PATCH
    float ex = (x - p.width / 2) / (p.width / 2 + 1.6f * p.x_height), ey = (p.base - 0.15f * p.x_height - y) / (2.5f * p.x_height), r = sqrtf(ex * ex + ey * ey);
    float up = smoothstep(-0.16f, 0.22f, ey), angle = atan2f(ey + 0.12f, ex);
    float ray = 0.62f + 0.38f * clamp(sample_noise(n1, 0.21f * angle + p.seed, 0.012f * t) + 0.6f * sinf(17 * angle + 0.5f * t), -1.0f, 1.0f);
    float glow = u * up * expf(-2.6f * r * r) * smoothstep(1.0f, 0.55f, r) * mix(1.0f, ray, smoothstep(0.05f, 0.45f, r)) * 0.62f, a = ink[index];
    Color sun = mix(rgb(1.75f, 1.18f, 0.62f), rgb(1.25f, 0.62f, 0.30f), smoothstep(0.1f, 0.9f, r));
    store(color, size, index, mix(sun, pixel(color, size, index) * (1 + 0.75f * u), saturate(a / (a + glow * (1 - a) + 1e-4f))));
    ink[index] = a + glow * (1 - a);
}

LOOK(alarm_tint, double amount, Image halo) {
    PATCH
    float turn = 6.2831853f * 1.45f * t, d = (x / p.width - 0.5f - 0.85f * sinf(turn)) / 0.42f, beam = expf(-d * d) * smoothstep(-0.35f, 0.35f, cosf(turn)), a = ink[index];
    float around = 0.55f * u * saturate(1.6f * halo[index]) * (0.12f + 0.88f * beam);
    Color lit = mix(pixel(color, size, index), rgb(0.95f, 0.10f, 0.06f) * (0.70f + 2.1f * beam), u * (0.82f + 0.18f * beam));
    store(color, size, index, mix(rgb(1.3f, 0.10f, 0.05f), lit, saturate(a / (a + around * (1 - a) + 1e-4f))));
    ink[index] = a + around * (1 - a);
}

LOOK(rust_tint, double amount) {
    PATCH
    float patches = 0.5f + 0.30f * sample_noise(n3, x / 460 + p.seed, y / 460), grain = saturate(0.5f + 0.35f * sample_noise(n3, x / 120, y / 120 + p.seed));
    float eaten = smoothstep(1.15f - 1.30f * u, 1.40f - 1.30f * u, patches + 0.25f * grain);
    Color crust = mix(rgb(0.045f, 0.018f, 0.011f), rgb(0.34f, 0.115f, 0.042f), grain * grain) + rgb(0.05f, 0.05f, 0.05f) * smoothstep(0.75f, 1.0f, grain);
    store(color, size, index, mix(pixel(color, size, index), crust, eaten));
    ink[index] *= 1 - 0.75f * eaten * smoothstep(0.55f, 0.80f, u) * smoothstep(0.30f, 0.12f, grain);
}

LOOK(shade_tint, double amount) {
    PATCH
    float side = fabsf(x - p.width / 2) / (p.width / 2 + 0.2f * p.x_height), edge = mix(1.25f, 0.06f, u), lit = smoothstep(edge + 0.20f, edge - 0.05f, side);
    store(color, size, index, pixel(color, size, index) * mix(1.0f, mix(0.10f, 1.15f, lit), smoothstep(0.0f, 0.12f, u)));
}

LOOK(fade_tint, double amount) {
    PATCH
    ink[index] *= square(saturate(1 - (p.base - y) / u));
}

LOOK(trace_tint, double amount, double strength, Image strokes, int stroke_rows, int stroke_columns) {
    PATCH
    float behind = u - sample_plane(strokes, stroke_rows, stroke_columns, x / p.width * stroke_columns, y / p.height * stroke_rows);
    float head = expf(-square(behind / 0.045f)), trail = behind > 0 ? expf(-behind / 0.16f) : 0.0f;
    store(color, size, index, pixel(color, size, index) * (1 + 0.9f * trail * (float)strength) + rgb(2.6f, 1.9f, 1.1f) * (head * (float)strength));
}
