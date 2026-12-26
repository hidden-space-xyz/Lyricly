#define EMBER_GLOW rgb(2.6f, 0.80f, 0.16f)
#define FROST rgb(0.86f, 1.10f, 1.30f)
#define STRIKE_INK rgb(1.25f, 0.34f, 0.10f)
#define WHITE_HOT rgb(3.4f, 2.2f, 1.1f)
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
    float* canvas, const Word* word, Image points, int count, int rows, int columns, double amount, double weight,
    double left, double top, double cosine, double sine, double scale_x, double scale_y
) {
    POINT(count)
    const Word p = *word;
    float x = points[index], y = points[count + index], r1 = points[2 * count + index], r2 = points[3 * count + index], e = sqrtf(p.unit), u = amount;
    float gx = (x - p.width / 2) * (float)scale_x, gy = (y - p.base + p.pivot) * (float)scale_y;
    float chance = wrap(91.7f * r1 + 37.3f * r2), spread = mix(6.28f, 1.3f, smoothstep(0.0f, 0.9f * p.x_height, sqrtf(gx * gx + gy * gy)));
    float angle = atan2f(1.7f * gy, gx) + spread * (chance - 0.5f), reach = e * (12 + 400 * r1 * r1);
    float power = powf(1 - u, 1.6f) * (float)weight * (0.55f + 0.9f * r2) / TRAIL;
    for (int k = 0; k < TRAIL; k++) {
        float v = fmaxf(u - 0.004f * (k + chance), 0.0f), travel = reach * (1 - (1 - v) * (1 - v) * (1 - v));
        float px = gx + travel * cosf(angle), py = gy + travel * sinf(angle) + 60 * e * v * v;
        splat(canvas, rows, columns, (float)left + px * (float)cosine - py * (float)sine, (float)top + px * (float)sine + py * (float)cosine, &power, 1);
    }
}

LOOK(blast_tint, double amount, Image canvas) {
    PATCH
    ink[index] = fmaxf(ink[index] * smoothstep(0.10f, 0.0f, u), fminf(canvas[index], 1.0f));
    store(color, size, index, mix(pixel(color, size, index), mix(WHITE_HOT, EMBER_GLOW, saturate(1.6f * u)), smoothstep(0.0f, 0.10f, u)));
}

LOOK(stain_finish, double amount, Image halo) {
    PATCH
    float spread = halo[index] * (1 + 0.45f * sample_noise(n3, x / 300 + p.seed, y / 300));
    ink[index] = fmaxf(ink[index], 0.80f * smoothstep(0.60f - 0.46f * u, 0.74f - 0.46f * u, spread) * u);
}
