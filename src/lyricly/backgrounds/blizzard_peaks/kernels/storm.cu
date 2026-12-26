static __device__ float powdery(Image shape, float x, float y, float z, float drift, float span) {
    float along = (x - drift * 0.90f) / (span * 2.6f), up = (y + drift * 0.07f) / span, deep = (z + drift * 0.40f) / (span * 1.5f);
    float bend = sample_volume(shape, SHAPE_SIZE, along * 0.5f + 0.3f, up * 0.5f, deep * 0.5f + 0.6f);
    float a = sample_volume(shape, SHAPE_SIZE, along + 0.09f * bend, up + 0.16f * bend, deep);
    return a + 0.42f * sample_volume(shape, SHAPE_SIZE, along * 2.7f + 0.10f * a, up * 3.1f + 0.14f * a, deep * 2.7f + 0.4f);
}

extern "C" __global__ void march(
    float* output, Image shape, Image range, int range_rows, Image field, int field_rows, int layer_columns, double left, double top, double field_top, Image rig, int rows, int columns, double drift, double storm_level
) {
    PIXEL(rows, columns)
    const int steps = 34, close = 7;
    float storm = storm_level, step = (float)W / columns;
    View at = look(rig, (column + 0.5f) * step, (row + 0.5f) * step);
    float x = at.x, h = at.h, dx = x / FOCAL, dy = h / FOCAL, ray = sqrtf(dx * dx + dy * dy + 1);
    float gx = (x - (float)left) * DENSITY, gy = ((float)top - h) * DENSITY, fy = ((float)field_top - h) * DENSITY, limit = 7000;
    if (gy >= 0 && sample_plane(range, range_rows, layer_columns, gx, gy) > 0.5f)
        limit = fminf(limit, expf(sample_plane(range + 4 * range_rows * layer_columns, range_rows, layer_columns, gx, gy)));
    if (fy >= 0 && sample_plane(field, field_rows, layer_columns, gx, fy) > 0.5f)
        limit = fminf(limit, expf(sample_plane(field + 4 * field_rows * layer_columns, field_rows, layer_columns, gx, fy)));
    float seed = sinf(column * 12.9898f + row * 78.233f) * 43758.5453f, jitter = seed - truncf(seed);
    float height = 26 + 2100 * storm * storm, coverage = mix(1.25f, -0.10f, saturate(storm)), thick = storm * (0.30f + 0.40f * storm);
    float lx = LIGHT_X / FOCAL - dx, ly = LIGHT_H / FOCAL - dy, toward = 1 / (sqrtf(lx * lx + ly * ly) + 0.05f);
    float transmittance = 1, light = 0, ambient = 0, near = 0;
    for (int k = 0; k < steps + close; k++) {
        bool front = k < close;
        float a = front ? 7.0f * powf(4.2f, (k + 0.5f + 0.35f * jitter) / close) : 30.0f * powf(230.0f, (k - close + 0.5f + 0.35f * jitter) / steps);
        if (a > limit) break;
        float octave = log2f(a / 7) * 0.5f, level = floorf(octave), part = octave - level, span = 8.4f * powf(4.0f, level);
        float px = dx * a, py = dy * a, n = mix(powdery(shape, px, py, a, (float)drift, span), powdery(shape, px, py, a, (float)drift, span * 4), smoothstep(0.0f, 1.0f, part));
        float front_phase = 6.2831853f * (0.9f * px + 0.35f * a - 0.92f * (float)drift) / 150 + 1.6f * n, wall = 0.5f + 0.5f * sinf(front_phase) * expf(-a / 900);
        float d = smoothstep(coverage, coverage + 1.35f, n) * expf(-fmaxf(py + 3, 0.0f) / height) * mix(1.0f, 0.22f + 2.3f * wall * wall, saturate(1.3f * storm - 0.2f));
        d += 0.85f * saturate(1.5f * storm - 0.3f) * saturate(0.75f + 0.45f * n) * expf(-fmaxf(py + 2.2f + 0.03f * a, 0.0f) / (0.5f + 1.6f * storm)) * smoothstep(170.0f, 60.0f, a);
        float tau = d * thick * ray * (front ? 0.120f : 0.105f), weight = 1 - expf(-tau);
        if (front) {
            near = 1 - (1 - near) * (1 - weight);
            continue;
        }
        float side = powdery(shape, px + lx * toward * 0.30f * span, py + ly * toward * 0.30f * span, a, (float)drift, span * (part > 0.5f ? 4 : 1));
        float lit = saturate(0.40f + 0.85f * (n - side));
        light += transmittance * weight * lit * 1.5f;
        ambient += transmittance * weight * (0.14f + 1.65f * lit);
        transmittance *= 1 - weight;
    }
    output[index] = light;
    output[size + index] = ambient;
    output[2 * size + index] = transmittance;
    output[3 * size + index] = near;
}

static __device__ __forceinline__ float read_line(Image line, int count, float x) {
    x = clamp(x, 0.0f, count - 1.001f);
    int i = (int)x;
    return mix(line[i], line[i + 1], x - i);
}

extern "C" __global__ void plume(float* output, Image crest, Image source, Image n1, Image n3, int rows, int columns, double time, double drift, double storm_level) {
    PIXEL(rows, columns)
    const int steps = 48;
    float x = column + 0.5f, h = PLUME_TOP - (row + 0.5f) * PLUME_STEP, t = time, storm = storm_level, d = drift;
    float reach = (130 + 900 * storm) / PLUME_STEP, total = 0;
    float swell = 16 * sample_noise(n1, (x * PLUME_STEP - 4.2f * d) / 900, t * 0.012f) + 7 * sample_noise(n1, (x * PLUME_STEP - 5.0f * d) / 330 + 0.4f, t * 0.03f);
    for (int k = 0; k < steps; k++) {
        float u = (k + 0.5f) / steps, back = reach * powf(u, 1.7f), from = x - back;
        float base = read_line(crest, columns, from), pulse = 0.72f + 0.42f * sample_noise(n1, from * PLUME_STEP / 700 + 0.13f, t * (0.03f + 0.05f * storm));
        float center = base + 4 + (34 + 60 * storm) * powf(u, 0.8f) + swell * u, width = 3 + (20 + 105 * storm) * powf(u, 0.85f), e = (h - center) / (h > center ? width : 0.75f * width);
        total += fmaxf(pulse, 0.0f) * read_line(source, columns, from) * expf(-e * e) * powf(1 - u, 1.5f) * powf(u, 0.7f);
    }
    float fx = x * PLUME_STEP, threads = sample_noise(n1, (fx - 4.6f * d) / 640, (h + swell) / 210) + 0.55f * sample_noise(n3, (fx - 6.0f * d) / 420, (h + 1.6f * swell) / 120);
    output[index] = total * 1.7f / steps * (1 + 1.4f * storm) * 4.2f * smoothstep(-1.3f, 1.6f, threads) * 1.5f;
}

extern "C" __global__ void flakes(
    float* canvas, float* large, Image seeds, Image n1, int first, int count, int rows, int columns, int large_rows, int large_columns, double box, double drift, double fallen, double speed,
    double storm_level, double angle_cosine, double angle_sine, double time, Image rig
) {
    POINT(count)
    Image q = seeds + 6 * (first + index);
    float storm = storm_level, b = box, d = drift, t = time, cosine = angle_cosine, sine = angle_sine, shown = 0.10f + 0.90f * saturate(storm);
    float presence = smoothstep(q[3], q[3] + 0.06f, shown * 1.06f);
    if (presence <= 0) return;
    float size_x = 2.1f * b, size_y = 1.5f * b, size_z = 1.6f * b;
    float swing = 0.10f + 0.30f * storm, rate = 0.55f + 0.9f * q[4];
    float wx = q[0] * size_x - rig[6] + 0.90f * d * (0.86f + 0.28f * q[5]), wy = q[1] * size_y - rig[7] - (float)fallen * (0.70f + 0.6f * q[4]) - 0.05f * d, wz = q[2] * size_z - rig[8] - 0.40f * d * (0.86f + 0.28f * q[5]);
    float cx = floorf(wx / size_x) * size_x + 0.5f * size_x, cy = floorf(wy / size_y) * size_y + 0.3f * size_y, cz = floorf(wz / size_z) * size_z + 0.36f * size_z;
    float ends[2][2], depth = 0, reach = 0, above = 0;
    for (int k = 0; k < 2; k++) {
        float s = (k - 0.5f) * SHUTTER, a = t + s;
        float x = wx - cx + 0.90f * (float)speed * s * (0.86f + 0.28f * q[5]), y = wy - cy - (1.0f * (0.70f + 0.6f * q[4]) + 0.05f * (float)speed) * s, z = wz - cz - 0.40f * (float)speed * s * (0.86f + 0.28f * q[5]);
        x += swing * sinf(a * rate * 2.2f + q[5] * 6.28f) + 0.35f * swing * sinf(a * rate * 5.3f + q[4] * 6.28f);
        z += swing * cosf(a * rate * 1.9f + q[3] * 41.0f);
        y += storm * (0.9f * sample_noise(n1, x / 130 + 0.05f * a, z / 130 + 0.4f) + 0.5f * swing * sinf(a * rate * 3.1f + q[0] * 50));
        float ahead = z * cosine + y * sine;
        if (ahead < 0.45f) return;
        ends[k][0] = CX + x / ahead * FOCAL;
        ends[k][1] = HORIZON - (y * cosine - z * sine) / ahead * FOCAL;
        project(rig, ends[k]);
        depth += 0.5f * ahead;
        above += 0.5f * (y + 2.3f + 0.03f * z);
        reach += 0.5f * sqrtf(x * x + y * y + z * z);
    }
    float radius = (0.0016f + 0.0034f * q[4] * q[4] + 0.0003f * storm) * rig[0] * FOCAL / depth, power = (3.4f + 7.0f * storm * storm) * radius * radius * presence * smoothstep(b, 0.78f * b, reach) * smoothstep(0.45f, 0.9f, depth) * smoothstep(-0.2f, 0.3f, above);
    float ax = wx - cx - 0.90f * d, ay = wy - cy + 0.05f * d, az = wz - cz + 0.40f * d;
    float wave = sample_noise(n1, ax / 96 + 0.3f * ay / 96, az / 70 + 0.37f) + 0.7f * sample_noise(n1, ax / 38, (ay + 0.6f * az) / 30 + 0.7f);
    power *= mix(1.0f, 0.85f + 1.25f * smoothstep(-0.9f, 1.4f, wave), saturate(1.6f * storm));
    float luck = wrap(q[3] * 97.0f);
    power *= mix(1.0f, 0.42f + 2.6f * luck * luck * luck * luck, saturate(storm));
    float mx = ends[1][0] - ends[0][0], my = ends[1][1] - ends[0][1], length = sqrtf(mx * mx + my * my);
    if (fmaxf(ends[0][0], ends[1][0]) < -20 || fminf(ends[0][0], ends[1][0]) > W + 20 || fmaxf(ends[0][1], ends[1][1]) < -20 || fminf(ends[0][1], ends[1][1]) > H + 20) return;
    bool big = radius > 2.4f;
    float spacing = big ? 6.0f : 1.0f / DENSITY;
    int n = min(max((int)ceilf(length / spacing), 1), 260), channel = big ? 0 : radius > 1.1f ? 2 : depth > WORDS_DEPTH ? 0 : 1;
    float weight = power / n * (big ? 1.0f / 16 : 1.0f);
    for (int k = 0; k < n; k++) {
        float u = (k + 0.5f) / n, x = ends[0][0] + mx * u, y = ends[0][1] + my * u;
        if (big) splat(large, large_rows, large_columns, x / 4, y / 4, &weight, 1);
        else splat(canvas + channel * rows * columns, rows, columns, x, y, &weight, 1);
    }
}
