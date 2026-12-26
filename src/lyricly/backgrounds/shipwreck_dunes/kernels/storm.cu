static __device__ float powdery(Image shape, float x, float y, float z, float drift, float span) {
    float along = (x - drift * 0.95f) / (span * 3.0f), up = (y + drift * 0.03f) / span, deep = (z + drift * 0.22f) / (span * 1.6f);
    float bend = sample_volume(shape, SHAPE_SIZE, along * 0.5f + 0.3f, up * 0.5f, deep * 0.5f + 0.6f);
    float a = sample_volume(shape, SHAPE_SIZE, along + 0.09f * bend, up + 0.16f * bend, deep);
    return a + 0.42f * sample_volume(shape, SHAPE_SIZE, along * 2.7f + 0.10f * a, up * 3.1f + 0.14f * a, deep * 2.7f + 0.4f);
}

extern "C" __global__ void march(float* output, Image shape, Image depth, int depth_rows, int depth_columns, Image rig, int rows, int columns, double drift, double storm_level) {
    PIXEL(rows, columns)
    const int steps = 32, close = 7;
    float storm = storm_level, step = (float)W / columns;
    View at = look(rig, (column + 0.5f) * step, (row + 0.5f) * step);
    float dx = at.x / FOCAL, dy = at.h / FOCAL, ray = sqrtf(dx * dx + dy * dy + 1), limit = 1e9f;
    for (int k = 0; k < 4; k++) limit = fminf(limit, depth[min((int)((row + 0.25f + 0.5f * (k >> 1)) * depth_rows / rows), depth_rows - 1) * depth_columns + min((int)((column + 0.25f + 0.5f * (k & 1)) * depth_columns / columns), depth_columns - 1)]);
    float seed = sinf(column * 12.9898f + row * 78.233f) * 43758.5453f, jitter = seed - truncf(seed);
    float height = 14 + 900 * storm * storm, coverage = mix(1.25f, -0.05f, saturate(storm)), thick = storm * (0.26f + 0.44f * storm);
    float lx = LIGHT_X / FOCAL - dx, ly = LIGHT_H / FOCAL - dy, toward = 1 / (sqrtf(lx * lx + ly * ly) + 0.05f);
    float transmittance = 1, light = 0, ambient = 0, near = 0;
    for (int k = 0; k < steps + close; k++) {
        bool front = k < close;
        float a = front ? 5.0f * powf(4.0f, (k + 0.5f + 0.35f * jitter) / close) : 20.0f * powf(150.0f, (k - close + 0.5f + 0.35f * jitter) / steps);
        if (a > limit) break;
        float octave = log2f(a / 5) * 0.5f, level = floorf(octave), part = octave - level, span = 6.5f * powf(4.0f, level);
        float px = rig[6] + dx * a, py = EYE + rig[7] + dy * a, pz = rig[8] + a, n = mix(powdery(shape, px, py, pz, (float)drift, span), powdery(shape, px, py, pz, (float)drift, span * 4), smoothstep(0.0f, 1.0f, part));
        float front_phase = 6.2831853f * (0.9f * px + 0.30f * pz - 0.95f * (float)drift) / 95 + 2.2f * n, wall = 0.5f + 0.5f * sinf(front_phase) * expf(-a / 700);
        float d = smoothstep(coverage, coverage + 1.35f, n) * expf(-fmaxf(py, 0.0f) / height) * mix(1.0f, 0.10f + 2.7f * wall * wall * wall, saturate(1.5f * storm - 0.2f));
        d += 0.70f * saturate(1.5f * storm - 0.3f) * saturate(0.75f + 0.45f * n) * expf(-fmaxf(py, 0.0f) / (0.6f + 2.4f * storm)) * smoothstep(260.0f, 60.0f, a);
        float weight = 1 - expf(-d * thick * ray * (front ? 0.075f : 0.085f));
        if (front) {
            near = 1 - (1 - near) * (1 - weight);
            continue;
        }
        float side = powdery(shape, px + lx * toward * 0.30f * span, py + ly * toward * 0.30f * span, pz, (float)drift, span * (part > 0.5f ? 4 : 1)), lit = saturate(0.40f + 0.85f * (n - side));
        light += transmittance * weight * lit * 1.5f;
        ambient += transmittance * weight * (0.14f + 1.65f * lit);
        transmittance *= 1 - weight;
    }
    output[index] = light;
    output[size + index] = ambient;
    output[2 * size + index] = transmittance;
    output[3 * size + index] = near;
}

extern "C" __global__ void smoke(float* output, Image depth, int depth_rows, int depth_columns, Image map, Image crests, Image n1, Image rig, int rows, int columns, double run_level, double time) {
    PIXEL(rows, columns)
    const int steps = 96;
    float step = (float)W / columns, run = run_level, t = time, total = 0, limit = 1e9f;
    View at = look(rig, (column + 0.5f) * step, (row + 0.5f) * step);
    float dx = at.x / FOCAL, dy = at.h / FOCAL, ray = sqrtf(dx * dx + dy * dy + 1);
    output[index] = 0;
    if (dy > 0.75f) return;
    for (int k = 0; k < 4; k++) limit = fminf(limit, depth[min((int)((row + 0.25f + 0.5f * (k >> 1)) * depth_rows / rows), depth_rows - 1) * depth_columns + min((int)((column + 0.25f + 0.5f * (k & 1)) * depth_columns / columns), depth_columns - 1)]);
    float jitter = chance(column, row, 7);
    for (int k = 0; k < steps; k++) {
        float a = 3.0f * powf(92.0f, (k + jitter) / steps);
        if (a > limit) break;
        float x = rig[6] + dx * a, y = EYE + rig[7] + dy * a, z = rig[8] + a, skim = read_map(crests, MAP_ROWS / 2, MAP_COLUMNS / 2, x, z), drop = skim - ground(map, x, z), lee = smoothstep(0.03f, 1.1f, drop);
        if (lee <= 0) continue;
        float high = 0.24f + 0.17f * drop, over = (y - skim) / high, d = over > 0 ? expf(-over) : expf(1.9f * over);
        if (d < 0.01f) continue;
        float curl = 0.55f * sample_noise(n1, (x - 0.7f * run) / 23, z / 14 + 0.06f * t), wave = (y + curl) / 2.4f;
        float wisp = sample_noise(n1, (x - run) / 46, z / 9 + wave) + 0.85f * sample_noise(n1, (x - 1.15f * run) / 21 + 0.4f, z / 4.1f + 1.9f * wave) + 0.60f * sample_noise(n1, (x - 1.3f * run) / 9, z / 1.9f + 3.7f * wave);
        total += lee * d * powf(smoothstep(-0.8f, 2.7f, wisp), 1.7f) * a * (4.5218f / steps) * ray * smoothstep(190.0f, 75.0f, a);
    }
    output[index] = total;
}

static __device__ __forceinline__ bool cast(Image rig, float cosine, float sine, Vec p, float* point, float* ahead) {
    Vec at = p + vec(-rig[6], -EYE - rig[7], -rig[8]);
    *ahead = at.z * cosine + at.y * sine;
    if (*ahead < 0.45f) return false;
    point[0] = CX + at.x / *ahead * FOCAL;
    point[1] = HORIZON - (at.y * cosine - at.z * sine) / *ahead * FOCAL;
    project(rig, point);
    return true;
}

static __device__ __forceinline__ bool hidden(Image depth, int rows, int columns, const float* point, float ahead) {
    int i = (int)(point[0] * DENSITY), j = (int)(point[1] * DENSITY);
    return i >= 0 && j >= 0 && i < columns && j < rows && ahead > depth[j * columns + i] + 0.05f;
}

static __device__ void streak(float* canvas, int rows, int columns, const float (*ends)[2], float power) {
    float mx = ends[1][0] - ends[0][0], my = ends[1][1] - ends[0][1], length = sqrtf(mx * mx + my * my);
    if (fmaxf(ends[0][0], ends[1][0]) < -20 || fminf(ends[0][0], ends[1][0]) > W + 20 || fmaxf(ends[0][1], ends[1][1]) < -20 || fminf(ends[0][1], ends[1][1]) > H + 20) return;
    int n = min(max((int)ceilf(length * DENSITY), 1), 260);
    float weight = power / n;
    for (int k = 0; k < n; k++) {
        float u = (k + 0.5f) / n;
        splat(canvas, rows, columns, ends[0][0] + mx * u, ends[0][1] + my * u, &weight, 1);
    }
}

extern "C" __global__ void grains(
    float* canvas, Image seeds, Image n1, Image depth, Image map, int first, int count, int rows, int columns, double box, double drift, double speed, double flow_level, double storm_level, double angle_cosine, double angle_sine, double time, Image rig
) {
    POINT(count)
    Image q = seeds + 6 * (first + index);
    float storm = storm_level, b = box, d = drift, t = time, flow = flow_level, presence = smoothstep(q[3], q[3] + 0.08f, 1.08f * saturate(fmaxf(1.05f * storm, 0.85f * flow) + 0.01f));
    if (presence <= 0) return;
    float size_x = 2.3f * b, size_y = 1.1f * b, size_z = 1.6f * b, pace = 0.80f + 0.40f * q[5], rate = 0.6f + 0.9f * q[4];
    float eye_y = EYE + rig[7], wx = q[0] * size_x + pace * d, wz = q[2] * size_z - 0.06f * pace * d, high = powf(q[1], mix(9.0f, 2.9f, saturate(storm))) * size_y;
    float cx = floorf((wx - rig[6]) / size_x + 0.5f) * size_x, cz = floorf((wz - rig[8]) / size_z + 0.14f) * size_z;
    float ends[2][2], ahead[2], reach = 0, base = ground(map, wx - cx, wz - cz), low = expf(-high / 0.5f);
    for (int k = 0; k < 2; k++) {
        float s = (k - 0.5f) * SHUTTER, a = t + s;
        Vec p = vec(wx - cx + pace * (float)speed * s, 0, wz - cz - 0.06f * pace * (float)speed * s);
        p.x += 0.12f * sinf(a * rate * 2.2f + q[5] * 6.28f);
        float hop = high * (0.90f + 0.10f * sinf(a * rate * 2.4f + q[0] * 50)) + 0.02f;
        p.y = mix(base, ground(map, p.x, p.z), low) + hop + storm * 0.20f * fminf(high, 2.0f) * sample_noise(n1, p.x / 60 + 0.05f * a, p.z / 60 + 0.4f);
        if (!cast(rig, angle_cosine, angle_sine, p, ends[k], &ahead[k])) return;
        reach += 0.5f * sqrtf(square(p.x - rig[6]) + square(p.y - eye_y) + square(p.z - rig[8]));
    }
    float away = 0.5f * (ahead[0] + ahead[1]);
    if (hidden(depth, rows, columns, ends[1], away)) return;
    float radius = (0.0009f + 0.0016f * q[4] * q[4]) * rig[0] * FOCAL / away, gust = sample_noise(n1, (wx - cx - 0.6f * d) / 70, (wz - cz) / 34 + 0.37f) + 0.6f * sample_noise(n1, (wx - cx - 0.8f * d) / 27, high / 9 + 0.7f);
    float power = (0.9f + 9.0f * flow * expf(-high / 0.7f) + 2.6f * flow + 6.0f * storm * storm) * mix(1.0f, 0.45f, smoothstep(0.8f, 4.0f, high)) * fmaxf(radius * radius, 0.10f * radius) * presence * smoothstep(b, 0.70f * b, reach) * smoothstep(1.6f, 4.0f, away) * mix(0.8f, 0.20f + 2.1f * smoothstep(-0.7f, 1.5f, gust), saturate(1.6f * storm));
    streak(canvas + (radius > 1.3f ? 2 : away > WORDS_DEPTH ? 0 : 1) * rows * columns, rows, columns, ends, power);
}

extern "C" __global__ void pour(
    float* canvas, Image seeds, Image spouts, int each, int count, Image depth, Image map, int rows, int columns, double time, double speed, double angle_cosine, double angle_sine, Image rig
) {
    POINT(count)
    const float gravity = 9.8f;
    Image spout = spouts + 6 * (index / each), q = seeds + 6 * index;
    float t = time, flow = spout[3];
    if (q[3] > flow) return;
    float drop = fmaxf(spout[1] - ground(map, spout[0], spout[2]), 0.0f);
    if (drop < 0.12f) return;
    float fall = sqrtf(2 * drop / gravity), cycle = fall * 1.02f, age = wrap(t / cycle + q[0]) * cycle, turn = floorf(t / cycle + q[0]), luck = wrap(q[1] * 91.7f + turn * 0.618f);
    float ends[2][2], ahead = 0, width = spout[4] * (0.35f + 0.65f * wrap(q[2] * 7.3f + turn * 0.37f));
    for (int k = 0; k < 2; k++) {
        float a = clamp(age + (k - 0.5f) * 0.016f, 0.0f, fall);
        Vec p = vec(spout[0] + (luck - 0.5f) * width + 0.045f * (float)speed * a * a * (0.6f + 0.8f * q[4]), spout[1] - 0.5f * gravity * a * a + 0.02f * (q[5] - 0.5f), spout[2] + (q[4] - 0.5f) * width * 0.5f - 0.10f * a);
        if (!cast(rig, angle_cosine, angle_sine, p, ends[k], &ahead)) return;
    }
    if (hidden(depth, rows, columns, ends[1], ahead - 0.35f)) return;
    streak(canvas, rows, columns, ends, (0.024f + 0.040f * q[5]) * smoothstep(flow, flow - 0.15f, q[3]) * square(26 / ahead));
}

extern "C" __global__ void splinters(
    float* canvas, Image seeds, Image breaks, int each, int count, Image depth, Image map, int rows, int columns, double speed, double angle_cosine, double angle_sine, Image rig
) {
    POINT(count)
    Image from = breaks + 6 * (index / each), q = seeds + 6 * ((index + 977 * (int)from[4]) % 400000);
    float age = from[3], ends[2][2], ahead = 0, wind = 0.35f * (float)speed, life = 0.45f + 0.65f * q[3];
    if (age > life) return;
    for (int k = 0; k < 2; k++) {
        float a = fmaxf(age + (k - 0.5f) * 0.012f, 0.0f);
        Vec p = vec(from[0] + 0.5f * (q[0] - 0.5f) * from[5] + (2.6f * (q[1] - 0.35f) * a + wind * a * a) , from[1] + (0.4f + 3.4f * q[2]) * a - 4.0f * a * a, from[2] + 0.4f * (q[4] - 0.5f) * from[5] - (0.4f + 2.2f * q[5]) * a);
        if (p.y < ground(map, p.x, p.z)) return;
        if (!cast(rig, angle_cosine, angle_sine, p, ends[k], &ahead)) return;
    }
    if (hidden(depth, rows, columns, ends[1], ahead - 0.5f)) return;
    streak(canvas + (ahead > WORDS_DEPTH ? 0 : 1) * rows * columns, rows, columns, ends, (1.6f + 5.0f * q[3] * q[3]) * smoothstep(life, 0.6f * life, age) * smoothstep(0.0f, 0.10f, age) * square(24 / ahead) * 0.22f);
}

extern "C" __global__ void splash(
    float* canvas, Image seeds, Image blows, int each, int count, Image depth, Image map, int rows, int columns, double speed, double angle_cosine, double angle_sine, Image rig
) {
    POINT(count)
    Image from = blows + 8 * (index / each), q = seeds + 6 * ((index + 1409 * (int)from[5]) % 400000);
    bool powder = q[0] < 0.55f;
    float age = from[3], force = from[4], life = powder ? 0.5f + 1.1f * q[3] : 0.25f + 0.6f * q[3], ends[2][2], ahead = 0, a = 6.2831853f * q[1], wide = 0.10f + 0.55f * q[2];
    if (age > life) return;
    float out = (powder ? 0.55f : 0.75f) * force * (0.25f + 0.75f * q[4]), rise = (powder ? 0.22f : 0.62f) * force * (0.15f + 0.85f * q[5] * q[5]), drag = powder ? 4.0f : 0.7f, wind = (powder ? 0.55f : 0.30f) * (float)speed;
    for (int k = 0; k < 2; k++) {
        float s = fmaxf(age + (k - 0.5f) * 0.012f, 0.0f), gone = (1 - expf(-drag * s)) / drag, carried = s - gone;
        Vec p = vec(from[0] + wide * cosf(a) + (out * cosf(a) + 0.35f * from[6]) * gone + wind * carried, from[1] + 0.03f + rise * gone - (powder ? 0.12f * s : 4.9f * s * s), from[2] + wide * sinf(a) + (out * sinf(a) + 0.35f * from[7]) * gone - 0.06f * wind * carried);
        float low = ground(map, p.x, p.z);
        if (p.y < low) {
            if (!powder) return;
            p.y = low + 0.02f;
        }
        if (!cast(rig, angle_cosine, angle_sine, p, ends[k], &ahead)) return;
    }
    if (hidden(depth, rows, columns, ends[1], ahead - 0.25f)) return;
    streak(canvas + (ahead > WORDS_DEPTH ? 0 : 1) * rows * columns, rows, columns, ends, (powder ? 0.75f : 1.0f) * (0.4f + q[4]) * smoothstep(life, 0.35f * life, age) * smoothstep(0.0f, 0.04f, age) * fminf(0.4f + 0.35f * force, 1.6f) * square(24 / ahead) * 0.10f);
}
