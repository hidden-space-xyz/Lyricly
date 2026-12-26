#define FAR_AWAY 3600.0f
#define DISC_LIGHT 1.55f

static __device__ __forceinline__ float astray(Image rig, View at, float* across, float* above) {
    float cosine = cosf(rig[5]), sine = sinf(rig[5]), ahead = FOCAL * cosine + LIGHT_H * sine;
    *across = at.u - CX - LIGHT_X / ahead * FOCAL;
    *above = HORIZON - at.v - (LIGHT_H * cosine - FOCAL * sine) / ahead * FOCAL;
    return sqrtf(square(*across) + square(*above));
}

static __device__ __forceinline__ float halo(float r) {
    r = fmaxf(r - DISC, 0.0f);
    return 0.24f * expf(-r / 24) + 0.145f * expf(-r / 90) + 0.080f * expf(-r / 300) + 0.030f * expf(-r / 850);
}

struct Weather {
    float time, light, storm, drift, flow, run;
};

struct Air {
    Color tone, zenith, horizon, fill, ambient, powder;
};

static __device__ float travel(Image map, Image crests, Image n1, Vec eye, Vec d, const Weather& w, float jitter, float limit, float* thick) {
    float k = 0.9f, before = k, flat = sqrtf(d.x * d.x + 1), ray = sqrtf(d.x * d.x + d.y * d.y + 1), reach = 0.07f + 0.20f * w.flow + 0.36f * w.storm, was = 30, last = 0;
    float raised = smoothstep(0.55f, 0.95f, w.storm);
    bool dusty = raised > 0;
    *thick = 0;
    for (int i = 0; i < 280 && k < limit; i++) {
        float x = eye.x + d.x * k, y = eye.y + d.y * k, z = eye.z + k, gap = y - ground(map, x, z);
        if (gap < 0) {
            for (int j = 0; j < 9; j++) {
                float m = 0.5f * (before + k);
                if (eye.y + d.y * m > ground(map, eye.x + d.x * m, eye.z + m)) before = m;
                else k = m;
            }
            return k;
        }
        before = k;
        float closing = 0.74f * flat - d.y, step = closing > 0.02f ? gap / closing : 0.2f * k + gap;
        if (closing <= 0 && gap > 12) return limit;
        step = clamp(step, 0.0009f * k + 0.004f, 0.16f * k + 0.4f);
        if (i == 0) step *= 0.4f + 0.6f * jitter;
        if (dusty && k < 140) {
            float skim = read_map(crests, MAP_ROWS / 2, MAP_COLUMNS / 2, x, z), over = clamp((y - skim) / (reach * (1 + 0.010f * k)), 0.0f, 30.0f), change = over - was;
            float near = (fabsf(change) > 0.01f ? (expf(-was) - expf(-over)) / change : expf(-over)) * smoothstep(140.0f, 40.0f, k) * smoothstep(1.1f, 0.25f, skim + gap - y) * smoothstep(4.0f, 1.5f, over);
            was = over;
            if (near > 0.002f) {
                float r = w.run, wisp = sample_noise(n1, (x - r) / 19 + 0.003f * z, z / 6.3f + 0.45f * y) + 0.75f * sample_noise(n1, (x - 1.3f * r) / 7.5f + 0.4f, z / 2.6f + 0.9f * y);
                *thick += raised * near * 1.7f * powf(smoothstep(-0.9f + 0.4f * (1 - w.storm), 2.1f, wisp), 2.1f) * last * ray;
            }
        }
        step = fminf(step, limit - k + 0.001f);
        k += step;
        last = step;
    }
    return k < limit ? k : limit;
}

static __device__ Color paint_wood(Image n1, Image n3, float tone, float along, float across, float kind, float seed) {
    float grain = sample_noise(n3, along / 5.2f + 0.37f * kind + seed, across * 1.55f + 0.13f * kind), vein = sample_noise(n3, along / 1.7f + seed, across * 5.5f + 0.2f);
    float split = smoothstep(1.3f, 2.3f, sample_noise(n1, along / 2.6f + 0.21f * kind, across * 9.0f + seed)), patch = sample_noise(n1, along / 9 + seed, across / 3 + 0.5f);
    Color old = mix(rgb(0.150f, 0.128f, 0.110f), rgb(0.255f, 0.232f, 0.208f), saturate(0.45f + 0.30f * patch)), fresh = mix(rgb(0.400f, 0.262f, 0.142f), rgb(0.560f, 0.392f, 0.230f), saturate(0.5f + 0.25f * patch));
    float worn = 1 - tone, level = 1 + (0.10f + 0.10f * worn) * grain + 0.07f * vein - 0.62f * split * (0.25f + 0.75f * worn);
    if (kind == 7) return rgb(0.115f, 0.098f, 0.080f);
    if (kind == 9) fresh = rgb(0.58f, 0.545f, 0.475f) * (1 + 0.05f * patch);
    if (kind == 11) fresh = fresh * rgb(0.92f, 0.98f, 1.06f);
    return mix(old, fresh, tone) * clamp(level, 0.12f, 1.6f);
}

static __device__ float moonlight(Image map, Image hull, Image planks, Image ship, Image loose, int loose_count, int except, Vec p, Vec q, Vec to) {
    float key = ship_shade(hull, planks, ship, q, aboard(ship, to), 0.02f), flat = sqrtf(to.x * to.x + to.z * to.z);
    if (key > 0) key *= loose_shade(loose, loose_count, p + to * 0.02f, to, except);
    for (float s = 0.4f; s < 60 && key > 0; s *= 1.28f) key *= smoothstep(-0.06f * s, 0.06f * s, p.y + to.y / flat * s - ground(map, p.x + to.x / flat * s, p.z + to.z / flat * s));
    return key;
}

static __device__ Color light_wood(const Air& air, const Weather& w, Color albedo, Vec n, float key, float open, float low, float dust) {
    Color c = air.tone * (key * w.light * 1.15f) + air.fill * (1.65f * open * (0.18f + 0.82f * fmaxf(0.0f, dot(n, unit(vec(-0.42f, 0.46f, -0.78f)))))) + air.ambient * (2.1f * open * (0.55f + 0.45f * n.y));
    c = c + (air.tone * (0.050f * w.light) + air.fill * 0.32f) * rgb(1.0f, 0.80f, 0.62f) * (open * saturate(0.5f - 0.5f * n.y) * (0.45f + 0.55f * (1 - low)));
    return mix(albedo, rgb(0.52f, 0.41f, 0.30f), saturate(dust)) * c;
}

static __device__ Color shade_wood(
    Image map, Image hull, Image planks, Image ship, Image loose, int loose_count, Image n1, Image n3, const Air& air, const Weather& w, Vec p, Vec n, Vec q, Vec m, Wood wood
) {
    Vec to = moon();
    float facing = dot(n, to), key = facing > 0 ? facing * moonlight(map, hull, planks, ship, loose, loose_count, -1, p, q + m * 0.035f, to) : 0, sum = 0;
    for (int k = 1; k <= 4; k++) {
        float s = 0.13f * k * k;
        sum += saturate(timber(hull, planks, ship, q + m * s).gap / s) * (1.0f / k);
    }
    float open = mix(0.10f, 1.0f, saturate(sum / 2.0833f)) * loose_open(loose, loose_count, p, -1), over = p.y - ground(map, p.x, p.z), low = saturate(over / 0.9f);
    float dust = smoothstep(0.50f, 0.86f, n.y + 0.10f * sample_noise(n1, p.x / 3, p.z / 3)) * mix(0.70f, 0.30f, ship[12]) * (wood.kind == 7 ? 0.0f : 1.0f) + 0.55f * (1 - smoothstep(0.0f, 0.35f, over + 0.08f * sample_noise(n3, p.x / 4, p.z / 4)));
    return light_wood(air, w, paint_wood(n1, n3, wood.tone, wood.along, wood.across, wood.kind, 0.0f), n, key, open, low, dust);
}

static __device__ Color shade_loose(
    Image map, Image hull, Image planks, Image ship, Image loose, int loose_count, int which, Image n1, Image n3, const Air& air, const Weather& w, Vec p, Vec at
) {
    Image piece = loose + LOOSE_VALUES * which;
    Vec n = outward(piece, at), to = moon(), q = board(ship, p), m = aboard(ship, n);
    float light = dot(n, to), key = light > 0 ? light * moonlight(map, hull, planks, ship, loose, loose_count, which, p + n * 0.02f, q + m * 0.05f, to) : 0, sum = 0;
    for (int k = 1; k <= 3; k++) sum += saturate(timber(hull, planks, ship, q + m * (0.22f * k * k)).gap / (0.22f * k * k)) * (1.0f / k);
    float over = p.y - ground(map, p.x, p.z), low = saturate(over / 0.9f), open = mix(0.15f, 1.0f, saturate(sum / 1.8333f)) * loose_open(loose, loose_count, p, which) * mix(1.0f, 0.55f + 0.45f * saturate(over / 0.25f), saturate(0.6f - n.y));
    float broken = smoothstep(0.30f, 0.0f, fminf(piece[17] > 0.02f ? piece[12] + at.x : 1.0f, piece[18] > 0.02f ? piece[12] - at.x : 1.0f)), dust = 0.62f * (1 - smoothstep(0.0f, 0.22f, over - 0.10f * saturate(n.y) + 0.07f * sample_noise(n3, p.x / 4, p.z / 4))) * (0.45f + 0.55f * saturate(n.y));
    dust += piece[32] * smoothstep(0.50f, 0.86f, n.y + 0.10f * sample_noise(n1, p.x / 3, p.z / 3)) * mix(0.70f, 0.30f, ship[12]);
    bool upright = piece[22] > 0 && piece[22] < CAPPED;
    Color albedo = paint_wood(n1, n3, saturate(piece[15] + 0.45f * broken), piece[19] + (upright ? at.y : at.x), piece[20] + (upright ? at.x : at.y) + at.z, piece[21], 0.0f);
    return light_wood(air, w, albedo, n, key, open, low, dust);
}

static __device__ float snakes(Image n1, float x, float z, float run) {
    float bend = sample_noise(n1, (x - 0.8f * run) / 27, z / 19), gust = smoothstep(-1.1f, 1.3f, sample_noise(n1, (x - 0.6f * run) / 85, z / 41 + 0.3f));
    float a = sample_noise(n1, (x - run) / 62, (z + 1.1f * bend) / 3.4f), b = sample_noise(n1, (x - 1.2f * run) / 31 + 0.4f, (z + 0.7f * bend) / 1.7f + 0.2f);
    return gust * (0.75f * smoothstep(0.0f, 1.5f, a) + 0.70f * smoothstep(0.1f, 1.6f, b) + 0.20f * expf(-square(a / 0.35f)));
}

static __device__ __forceinline__ float ripple(Image ripples, float x, float z) { return sample_tile(ripples, RIPPLES, x, z); }

static __device__ __forceinline__ float octave(float x) { return exp2f(floorf(log2f(x) + 0.5f)); }

static __device__ float speckled(Image speckle, float x, float z, float pixel, float stretch) {
    float level = log2f(fmaxf(pixel, 0.0011f) / 0.0011f), whole = floorf(level), total = 0;
    for (int k = 0; k < 2; k++) {
        float size = 0.0013f * exp2f(whole + k) * GRAINS;
        total += (k ? level - whole : 1 - level + whole) * sample_tile(speckle, GRAINS, x / size + 0.37f * k, z / (size * stretch) + 0.13f * k);
    }
    return total;
}

static __device__ Color shade_sand(
    Image map, Image lights, int light_rows, int light_columns, Image ripples, Image speckle, Image hull, Image planks, Image ship, Image loose, int loose_count, Image n1, Image n3, const Air& air, const Weather& w, Vec p, Vec view, float depth
) {
    const Vec fill = unit(vec(-0.55f, 0.50f, -0.67f));
    Vec to = moon();
    float width = p.z + SHIFT, pixel = depth / (FOCAL * DENSITY), ex = fmaxf(0.0016f * width, pixel), ez = fmaxf(0.0045f * width, pixel);
    float gx = (smooth_ground(map, p.x + ex, p.z) - smooth_ground(map, p.x - ex, p.z)) / (2 * ex), gz = (smooth_ground(map, p.x, p.z + ez) - smooth_ground(map, p.x, p.z - ez)) / (2 * ez);
    float slope = sqrtf(gx * gx + gz * gz), steep = smoothstep(0.40f, 0.56f, slope), facing_us = -dot(unit(vec(-gx, 1, -gz)), view), stretch = 1 / clamp(facing_us, 0.05f, 1.0f);
    float flat = sqrtf(view.x * view.x + view.z * view.z), ax = view.x / flat * pixel * stretch, az = view.z / flat * pixel * stretch;
    float swept = 0.75f + 0.30f * sample_noise(n1, p.x / 55 + 0.3f, p.z / 38), strength = (1 - steep) * saturate(swept), shape = 0;
    float wx = p.x + 0.9f * sample_noise(n1, p.x / 95, p.z / 61) + 0.5f * p.z * 0.08f, wz = p.z + 0.8f * sample_noise(n1, p.x / 73 + 0.5f, p.z / 73);
    const float sizes[2] = {11.7f, 86.0f}, heights[2] = {0.0019f, 0.0075f}, lengths[2] = {0.13f, 0.95f};
    for (int k = 0; k < 2; k++) {
        float shown = strength * smoothstep(0.42f, 0.15f, pixel / lengths[k]) * (k ? smoothstep(75.0f, 18.0f, depth) : 1.0f);
        if (shown <= 0) continue;
        float e = 0.11f * lengths[k], across = k ? 0.55f : 1.0f, creep = (k ? 0.0016f : 0.0045f) * w.run, sum_x = 0, sum_z = 0, sum = 0;
        for (int j = 0; j < 4; j++) {
            float s = (j - 1.5f) / 4, u = (wx + ax * s - creep) / sizes[k], v = (wz + az * s) / sizes[k] * across, h = e / sizes[k];
            float left = ripple(ripples, u - h, v), right = ripple(ripples, u + h, v);
            sum_x += right - left;
            sum_z += ripple(ripples, u, v + h) - ripple(ripples, u, v - h);
            sum += left + right;
        }
        gx += shown * heights[k] * sum_x / (8 * e);
        gz += shown * heights[k] * sum_z / (8 * e) * across;
        shape += shown * (k ? 0.35f : 1.0f) * sum / 8;
    }
    float slide = 0;
    if (steep > 0.02f) {
        float lane = p.z + 0.9f * sample_noise(n1, p.z / 24, p.y / 19), fall = p.y + (0.10f + 0.95f * w.flow) * w.time, e = 0.05f;
        float running = smoothstep(-0.4f, 1.2f, sample_noise(n1, p.z / 17 + 0.011f * w.time, p.y / 26 + 0.017f * w.time)) * w.flow, sides[2];
        for (int k = 0; k < 2; k++) {
            float at = lane + k * e;
            sides[k] = sample_noise(n1, at / 13, p.y / 60) + 0.35f * sample_noise(n1, at / 4.5f + 0.2f, p.y / 27) + running * (0.9f * sample_noise(n1, at / 6 + 0.4f, fall / 21) + 0.4f * sample_noise(n3, at / 9 + 0.1f, fall / 30));
        }
        float here = sides[0], visible = steep * smoothstep(0.45f, 0.10f, pixel * stretch);
        gz += visible * 0.019f * (sides[1] - sides[0]) / e;
        slide = visible * here;
    }
    Vec n = unit(vec(-gx, 1, -gz));
    float facing = fmaxf(0.0f, dot(n, to)), key = powf(facing, 0.88f) * read_map(lights, light_rows, light_columns, p.x, p.z), open = read_map(lights + light_rows * light_columns, light_rows, light_columns, p.x, p.z);
    if (fabsf(p.x - ship[0]) < 32 && p.z < ship[2] + 9 && p.z > 0) {
        Vec q = board(ship, p + vec(0, 0.03f, 0));
        if (key > 0.004f) key *= ship_shade(hull, planks, ship, q, aboard(ship, to), 0.018f);
        if (key > 0.004f) key *= loose_shade(loose, loose_count, p, to, -1);
        open *= loose_open(loose, loose_count, p, -1);
        Vec up = aboard(ship, vec(0, 1, 0));
        if (fabsf(q.x) < 17 && fabsf(q.y) < 6) {
            float shut = 0;
            for (int k = 1; k <= 3; k++) shut += (1 - saturate(timber(hull, planks, ship, q + up * (0.32f * k)).gap / (0.32f * k))) / 3;
            open *= 1 - 0.72f * shut;
        }
    }
    float speck = speckled(speckle, p.x, p.z, pixel, octave(fminf(stretch, 8.0f))), stain = sample_noise(n1, p.x / 26 + 0.15f, p.z / 60) + 0.5f * sample_noise(n1, p.x / 7.3f, p.z / 11);
    stain *= smoothstep(260.0f, 50.0f, depth);
    float grain = mix(0.085f, 0.022f, smoothstep(5.0f, 45.0f, depth)) * smoothstep(160.0f, 60.0f, depth);
    Color albedo = mix(rgb(0.560f, 0.435f, 0.322f), rgb(0.430f, 0.322f, 0.232f), saturate(0.38f + 0.20f * stain - 0.13f * shape - 0.05f * slide)) * (1 + grain * speck);
    open *= 1 + 0.10f * clamp(shape, -2.0f, 1.0f);
    Vec middle = unit(to + view * -1.0f);
    float shine = powf(saturate(dot(n, middle)), 20.0f) * key;
    Color c = albedo * (air.tone * (key * w.light * 0.80f) + air.fill * (0.33f * open * fmaxf(0.0f, dot(n, fill))) + air.ambient * (0.95f * open * (0.5f + 0.5f * n.y)));
    c = c + albedo * air.tone * (0.085f * steep * w.light * open * saturate(1 - 2 * key));
    c = c + air.tone * (0.050f * shine * w.light * (1 + 0.5f * speck * smoothstep(40.0f, 8.0f, depth)));
    if (pixel < 0.012f && key > 0.05f) {
        float cell = 0.055f * octave(fmaxf(1.0f, 240 * pixel));
        int i = (int)floorf(p.x / cell), j = (int)floorf(p.z / (cell * 2));
        float dx = p.x - (i + 0.15f + 0.7f * chance(i, j, 64)) * cell, dz = p.z - (j + 0.15f + 0.7f * chance(i, j, 65)) * cell * 2;
        float spot = expf(-1.6f * (square(dx / pixel) + square(dz / (pixel * stretch)))), beat = powf(0.5f + 0.5f * sinf(w.time * (0.5f + 0.9f * chance(i, j, 62)) + 6.28f * chance(i, j, 63)), 5.0f);
        if (chance(i, j, 61) > 0.72f) c = c + air.tone * (0.75f * key * w.light * beat * spot * smoothstep(0.012f, 0.005f, pixel));
    }
    float blur = fmaxf(smoothstep(0.20f, 1.4f, pixel * stretch), 0.85f * smoothstep(26.0f, 80.0f, depth)), thread = mix(snakes(n1, p.x, p.z, w.run), 0.24f, blur);
    float blown = saturate(w.flow * (0.05f + 1.35f * thread) + 0.55f * w.storm * w.storm * (0.35f + thread)) * mix(0.62f, 0.90f, smoothstep(4.0f, 16.0f, depth)) * (1 - 0.6f * steep) * mix(0.40f, 1.0f, smoothstep(0.45f, 0.90f, w.storm));
    return mix(c, air.powder * (0.95f + 0.70f * thread) + air.tone * rgb(1.0f, 0.86f, 0.70f) * (w.light * (0.060f + 0.290f * key)), blown);
}

static __device__ __forceinline__ bool alike(Color a, Color b) {
    float gap = fmaxf(fabsf(a.r - b.r), fmaxf(fabsf(a.g - b.g), fabsf(a.b - b.b)));
    return gap < 0.004f + 0.10f * fminf(a.g, b.g);
}

extern "C" __global__ void backdrop(
    float* output, Image stars, Image clouds, int sky_rows, Image trail, int has_trail, Image map, Image crests, Image lights, int light_rows, int light_columns, Image ripples, Image speckle,
    Image hull, Image planks, Image ship, Image loose, int loose_count, Image rig, Image palette, Image n1, Image n3, Image moon, int moon_size, int rows, int columns, int samples, double time, double light_level, double storm_level, double drift, double flow, double run
) {
    PIXEL(rows, columns)
    Weather w = {(float)time, (float)light_level, (float)storm_level, (float)drift, (float)flow, (float)run};
    Air air = {load(palette), load(palette + 3), load(palette + 6), load(palette + 9), load(palette + 12), load(palette + 15)};
    View at = look(rig, (column + 0.5f) / DENSITY, (row + 0.5f) / DENSITY);
    float h = at.h, mx, my, r = astray(rig, at, &mx, &my), glow = halo(r);
    Color sky = air.zenith + air.horizon * (expf(-fmaxf(h, 0.0f) / 330) + 0.30f * expf(-fmaxf(h, 0.0f) / 1100));
    float su = at.u * DENSITY, sv = at.v * DENSITY;
    if (sv < sky_rows) {
        Color cloud = sample_image(clouds, sky_rows, columns, su, sv);
        float cloudy = (1 - 0.80f * smoothstep(300.0f, 680.0f, h)) * smoothstep(20.0f, 230.0f, h) * (1 - 0.45f * saturate(w.storm)), clear = saturate(1 - 1.25f * w.storm);
        cloud = rgb(cloud.r * cloudy, cloud.g * cloudy, mix(1.0f, cloud.b, cloudy));
        sky = sky + sample_image(stars, sky_rows, columns, su, sv) * (smoothstep(30.0f, 380.0f, h) * clear * smoothstep(DISC, DISC + 60.0f, r));
        if (has_trail) sky = sky + sample_image(trail, sky_rows, columns, su, sv) * smoothstep(10.0f, 90.0f, h);
        sky = sky * mix(1.0f, cloud.b, 0.86f) + air.tone * (w.light * cloud.r * (0.05f + 1.25f * glow)) + air.ambient * (cloud.g * 0.80f);
        float across = (mx / (DISC * 1.02f) * 0.5f + 0.5f) * moon_size, down = (0.5f - my / (DISC * 1.02f) * 0.5f) * moon_size;
        float disc = r < 1.02f * DISC ? sample_plane(moon, moon_size, moon_size, across, down) : 0;
        float gray = (air.tone.r + air.tone.g + air.tone.b) / 3, hidden = 0.12f * smoothstep(DISC, DISC - 2.0f, r) + 0.62f * saturate(2.5f * disc);
        sky = sky + (air.tone * (glow * 0.62f * mix(0.60f, 1.0f, cloud.b) * (1 - hidden)) + mix(air.tone, rgb(1.02f, 1.00f, 0.95f) * gray, 0.65f) * (DISC_LIGHT * disc * mix(0.12f, 1.0f, cloud.b))) * w.light;
    }
    Vec eye = vec(rig[6], EYE + rig[7], rig[8]), eye_aboard = board(ship, eye);
    float jitter = chance(column, row, 11), nearest = FAR_AWAY, touched[2] = {0, 0}, reached[2] = {0, 0};
    Color total = rgb(0, 0, 0), seen[2];
    int taken = 0;
    bool edge = false;
    for (int j = 0; j < samples; j++) {
        if (j == 2 && !edge && touched[0] == touched[1] && fabsf(reached[0] - reached[1]) < 0.06f * reached[0] && alike(seen[0], seen[1])) break;
        int k = samples == 4 ? (j * 3) & 3 : j;
        float right = 0.25f + 0.5f * (k & 1), down = samples == 4 ? 0.25f + 0.5f * (k >> 1) : right, closest = 1;
        View to = look(rig, (column + right) / DENSITY, (row + down) / DENSITY);
        Vec d = vec(to.x / FOCAL, to.h / FOCAL, 1), straight = unit(d);
        float ray = sqrtf(dot(d, d)), thick = 0, reach;
        Color c = sky;
        bool wooden = false;
        Vec direction = aboard(ship, straight);
        float s = 0.3f, far = 90;
        Wood wood;
        if (enclose(ship, eye_aboard, direction, &s, &far)) {
            for (int m = 0; m < 130 && s < far; m++) {
                wood = timber(hull, planks, ship, eye_aboard + direction * s);
                if (wood.d < 0.0025f + 0.00022f * s) {
                    wooden = true;
                    break;
                }
                closest = fminf(closest, wood.d / s);
                s += fmaxf(0.72f * wood.d, 0.004f);
            }
        }
        float barrier = wooden ? s / ray : FAR_AWAY;
        int flying = -1;
        Strike found, first;
        for (int j = 0; j < loose_count; j++) {
            if (!strike(loose + LOOSE_VALUES * j, eye, d, (k + jitter) / samples * EXPOSED - 0.5f * EXPOSED, barrier, &found)) continue;
            barrier = found.k;
            first = found;
            flying = j;
            wooden = true;
        }
        reach = d.y > 0.62f ? barrier : travel(map, crests, n1, eye, d, w, jitter, barrier, &thick);
        bool solid = reach < FAR_AWAY;
        wooden = wooden && reach >= barrier;
        if (wooden && flying >= 0) {
            c = shade_loose(map, hull, planks, ship, loose, loose_count, flying, n1, n3, air, w, eye + d * reach, first.at);
        } else if (wooden) {
            float e = 0.006f + 0.0004f * s;
            Vec q = eye_aboard + direction * s, m = vec(0, 0, 0);
            const float signs[4][3] = {{1, -1, -1}, {-1, -1, 1}, {-1, 1, -1}, {1, 1, 1}};
            for (int j = 0; j < 4; j++) {
                Vec v = vec(signs[j][0], signs[j][1], signs[j][2]);
                m = m + v * timber(hull, planks, ship, q + v * e).d;
            }
            m = unit(m);
            if (dot(m, direction) > 0) m = unit(m + direction * (-1.02f * dot(m, direction)));
            c = shade_wood(map, hull, planks, ship, loose, loose_count, n1, n3, air, w, eye + straight * s, unit(ashore(ship, m)), q, m, wood);
        }
        if (solid && !wooden) c = shade_sand(map, lights, light_rows, light_columns, ripples, speckle, hull, planks, ship, loose, loose_count, n1, n3, air, w, eye + d * reach, straight, reach);
        if (!solid && d.y < 0) {
            solid = true;
            c = air.horizon;
        }
        if (solid) {
            float haze = 1 - expf(-reach * ray * (0.00030f + 0.00115f * w.storm) * (1 + 0.8f * expf(-fmaxf(to.h, 0.0f) / 90)));
            c = mix(c, air.horizon * 1.02f + air.tone * (0.50f * glow * w.light), haze);
        }
        float veil = 1 - expf(-thick * (0.012f + 0.30f * w.flow + 0.34f * w.storm * w.storm));
        c = c * (1 - veil) + (air.powder * 0.92f + air.tone * (w.light * (0.018f + 0.75f * glow + 0.085f * expf(-r / 1000)))) * veil;
        total = total + c;
        nearest = fminf(nearest, reach);
        taken++;
        edge = edge || (wooden && flying >= 0) || (!wooden && closest < 0.9f / (FOCAL * DENSITY));
        if (j < 2) {
            seen[j] = c;
            reached[j] = reach;
            touched[j] = wooden ? 2 + wood.kind : solid;
        }
    }
    store(output, size, index, total * (1.0f / taken));
    output[3 * size + index] = nearest;
}

extern "C" __global__ void blend(
    float* output, Image shared, Image storm, int storm_rows, int storm_columns, Image grains, Image words, int word_rows, Image average, int average_rows, int average_columns,
    Image shadows, int shadow_rows, int shadow_columns, Image soft, Image cast, Image rig, Image palette, Image n3, int rows, int columns, double light_level, double storm_level
) {
    PIXEL(rows, columns)
    float light = light_level, u = (column + 0.5f) / columns, v = (row + 0.5f) / rows, px = (column + 0.5f) / DENSITY, py = (row + 0.5f) / DENSITY;
    View at = look(rig, px, py);
    Color tone = load(palette), powder = load(palette + 15), grain = load(palette + 18), air = sample_image(storm, storm_rows, storm_columns, u * storm_columns, v * storm_rows), white = rgb(1, 1, 1);
    float mx, my, r = astray(rig, at, &mx, &my), glow = halo(r), wide = expf(-r / 560);
    Color scene = pixel(shared, size, index) * air.b + tone * (air.r * light * (0.012f + 0.85f * glow + (0.045f + 0.030f * (float)storm_level) * wide)) + powder * (air.g * (0.66f + 0.75f * wide));
    float dust = 1 - expf(-grains[index]), ink = 0;
    scene = scene * (1 - 0.35f * dust) + (grain * 0.20f + tone * (0.8f * glow * light + 0.10f * wide)) * dust;
    if (word_rows) {
        float dx = (px - CX) / rig[9], dy = (py - PIVOT) / rig[9], wx = CX + dx * rig[10] + dy * rig[11] + rig[12], wy = PIVOT + dy * rig[10] - dx * rig[11] + rig[13];
        if (wy > FLOOR) {
            float down = wy - FLOOR;
            Color shine = sample_image(cast, shadow_rows, shadow_columns, wx * shadow_columns / W, (FLOOR - 20 - 2.2f * down) * DENSITY / 4);
            scene = scene + shine * (0.055f * smoothstep(20.0f, 80.0f, down) * expf(-down / 130));
        }
        if (wy < WORDS_END) {
            float letter[4], above = sample_plane(shadows, shadow_rows, shadow_columns, wx * shadow_columns / W, wy * DENSITY / 4), sx = wx * DENSITY, sy = wy * DENSITY;
            sample_words(words, word_rows, columns, sx, sy, letter);
            ink = letter[3];
            Color ambient = sample_image(average, average_rows, average_columns, u * average_columns, v * average_rows);
            float level = (ambient.r + ambient.g + ambient.b) / 3 + 0.010f;
            Color tint = rgb(clamp(ambient.r / level, 0.0f, 2.0f), clamp(ambient.g / level, 0.0f, 2.0f), clamp(ambient.b / level, 0.0f, 2.0f));
            float gx = sample_plane(soft, word_rows, columns, sx + 1, sy) - sample_plane(soft, word_rows, columns, sx - 1, sy), gy = sample_plane(soft, word_rows, columns, sx, sy + 1) - sample_plane(soft, word_rows, columns, sx, sy - 1);
            float ax = wx - (CX + LIGHT_X), ay = wy - (HORIZON - LIGHT_H), far = sqrtf(ax * ax + ay * ay) + 1, facing = (gx * ax + gy * ay) / far * 2.6f * DENSITY;
            float rough = 0.95f + 0.05f * tanhf(1.5f * sample_noise(n3, wx / 610, wy / 330));
            Color lettering = rgb(letter[0], letter[1], letter[2]) * mix(white, tint, 0.14f) * (1.02f * rough * (1 + 0.34f * clamp(facing, -1.0f, 0.0f)));
            lettering = lettering + tone * (light * saturate(facing) * (0.16f + 0.70f * expf(-far / 420)) * ink * 0.50f);
            float shade = 1 - 0.80f * smoothstep(0.0f, 0.30f, above) * smoothstep(WORDS_END, FLOOR + 10.0f, wy);
            scene = scene * (shade * (1 - ink * 0.97f)) + lettering * 0.97f;
        }
    }
    store(output, size, index, scene);
    output[3 * size + index] = ink;
}

extern "C" __global__ void veil(float* image, Image storm, int storm_rows, int storm_columns, Image fine, Image soft, Image rig, Image palette, int rows, int columns, double light_level) {
    PIXEL(rows, columns)
    float light = light_level, u = (column + 0.5f) / columns, v = (row + 0.5f) / rows;
    View at = look(rig, (column + 0.5f) / DENSITY, (row + 0.5f) / DENSITY);
    Color tone = load(palette), powder = load(palette + 15), grain = load(palette + 18);
    float mx, my, glow = halo(astray(rig, at, &mx, &my)), near = saturate(sample_plane(storm + 3 * storm_rows * storm_columns, storm_rows, storm_columns, u * storm_columns, v * storm_rows));
    Color c = pixel(image, size, index) * (1 - near) + (powder * 1.05f + tone * (light * (0.012f + 0.32f * glow))) * near;
    float solid = 1 - expf(-(fine[index] + soft[index]));
    store(image, size, index, c * (1 - 0.45f * solid) + (grain * 0.26f + tone * (0.7f * glow * light)) * solid);
}
